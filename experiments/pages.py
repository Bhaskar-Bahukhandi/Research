"""Phase 3 Week 9: build the page store, measure recall on dev with oracle steps, choose FAISS's query set.

    python experiments/pages.py build              # runs/phase3/pages/ + results/phase3/pages/store.json
    python experiments/pages.py recall --split dev # runs/phase3/pages/recall_dev.json
    python experiments/pages.py choose             # results/phase3/pages/{recall_dev,faiss_query_set}.json

Protocol: notes/protocol.md, tenth note of 2026-11-30. Every command refuses uncommitted code and
records the commit. `recall` takes train or dev only; its step sequences come from the qtype labels (an
oracle encoder), so its numbers are diagnostics, not the gate. `choose` picks, per hop count, the
FAISS query set with the highest dev recall@10 (ties to the earlier set) and is written once.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3 import pages as P  # noqa: E402
from phase3.metaqa import load_data, sha256_bytes  # noqa: E402
from phase3.questions import HOPS, load_questions  # noqa: E402

STORE = ROOT / "runs/phase3/pages"
RESULTS = ROOT / "results/phase3/pages"
WEIGHTS = ROOT / "runs/phase3/retrain/cayley.pt"
WEIGHTS_RECORD = ROOT / "results/phase3/retrain/weights.json"
RETRAIN_RECORD = ROOT / "results/phase3/retrain/cayley.json"
KS = (1, 5, 10, 20, 50)
GATE_K = 10
RULES = "notes/protocol.md, tenth and twelfth notes of 2026-11-30"


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8")
    if done.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def clean_commit(allow_dirty: bool) -> str:
    if git("status", "--porcelain") and not allow_dirty:
        sys.exit("uncommitted changes: commit first")
    return git("rev-parse", "HEAD")


def write_once(path: Path, obj: dict) -> None:
    if path.exists():
        sys.exit(f"{path} exists: it is written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def versions() -> dict:
    import faiss
    import torch
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, faiss=faiss.__version__)


# ---------------------------------------------------------------------------- build

def build(args) -> None:
    import torch
    commit = clean_commit(args.allow_dirty)
    data = load_data()
    weights = Path(args.weights)
    raw = sha256_bytes(weights.read_bytes())
    want = json.loads(WEIGHTS_RECORD.read_text(encoding="utf-8"))["weights"]["sha256"]
    if raw != want:
        sys.exit(f"{weights} is not the retrained B ({WEIGHTS_RECORD})")
    values = json.loads(RETRAIN_RECORD.read_text(encoding="utf-8"))["values"]
    sd = torch.load(weights, map_location="cpu")
    kb = data.kb
    arrays = P.build_pages(kb.triples, kb.num_entities, kb.num_relations)
    arrays.update(states=sd["psi"].numpy().astype(np.float32), U=sd["U"].numpy().astype(np.float32),
                  V=sd["V"].numpy().astype(np.float32))
    per_entity = np.diff(arrays["entity_pages"])
    sizes = np.diff(arrays["offsets"])
    loops = int((kb.triples[:, 0] == kb.triples[:, 2]).sum())
    meta = dict(
        rules=RULES, page_size=P.PAGE_SIZE, rank=values["rank"],
        counts=dict(pages=int(len(arrays["anchor"])), triple_slots=int(len(arrays["triples"])),
                    kb_triples=int(len(kb.triples)), self_loops=loops, entities=kb.num_entities,
                    entities_with_several_pages=int((per_entity > 1).sum()), max_pages_per_entity=int(per_entity.max()),
                    page_triples_median=float(np.median(sizes)), full_pages=int((sizes == P.PAGE_SIZE).sum())),
        note_on_counts=("Each triple is on its head's and its tail's pages, except a self-loop, which touches its "
                        "anchor once and is stored once; so triple_slots = 2 x kb_triples - self_loops. The tenth "
                        "note's 267,164 was the degree sum, which counts the 11 self-loops twice."),
        sources=dict(kb_triples_sha256=json.loads((ROOT / "saved/metaqa/manifest.json").read_text(
                         encoding="utf-8"))["kb"]["triples_sha256"],
                     data_code_commit=data.provenance["data_code_commit"], weights_raw_sha256=raw,
                     weights=str(WEIGHTS_RECORD.relative_to(ROOT)).replace("\\", "/")),
        code=dict(commit=commit), versions=versions(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    record = not args.allow_dirty and Path(args.out).resolve() == STORE.resolve()
    if record and (RESULTS / "store.json").exists():
        sys.exit(f"{RESULTS / 'store.json'} exists: the store is built once")
    manifest = P.write_store(Path(args.out), arrays, meta)
    if record:
        write_once(RESULTS / "store.json", manifest)
    else:
        print("dry run: no record written to results/")
    c = manifest["counts"]
    print(f"{c['pages']:,} pages, {c['triple_slots']:,} triple slots, {manifest['bytes_on_disk']:,} bytes on disk; "
          f"{c['entities_with_several_pages']} entities with several pages (max {c['max_pages_per_entity']})")


# ---------------------------------------------------------------------------- recall

def resolve(questions, kb):
    eid = {e: i for i, e in enumerate(kb.entities)}
    out = []
    for q in questions:
        topic = eid.get(q.topic, -1)
        gold = [eid[a] for a in q.answers if a in eid]
        out.append((topic, gold, P.label_steps(q.label, kb.relations)))
    return out


def recall(args) -> None:
    commit = clean_commit(args.allow_dirty)
    if args.split not in ("train", "dev"):
        sys.exit("recall takes train or dev only")
    store = P.read_store(Path(args.store))
    data = load_data()
    kb = data.kb
    if store.manifest["sources"]["weights_raw_sha256"] != json.loads(WEIGHTS_RECORD.read_text(encoding="utf-8"))["weights"]["sha256"]:
        sys.exit("the store was not built from the retrained B")
    rotations = store.rotations()
    states = np.asarray(store.states)
    t0 = time.time()
    index = P.flat_index(P.page_keys(store))
    print(f"keys and flat index: {time.time() - t0:.0f} s", flush=True)
    kmax = max(KS)
    report = dict(rules=RULES, split=args.split, steps="oracle: the split's qtype labels",
                  gold_path="a path: no entity twice (twelfth note)", ks=list(KS), hops={})
    kb_adj = P.relation_adjacency(kb.triples)
    for hop in HOPS:
        t0 = time.time()
        qs = resolve(load_questions(hop, args.split), kb)
        if args.limit:
            qs = qs[:args.limit]
        n = len(qs)
        ok = np.array([t >= 0 and bool(g) and P.gold_path_exists(kb_adj, t, [r for r, _ in s], g) for t, g, s in qs])
        xs = [P.predicted_states(states, rotations, t, s) if t >= 0 else None for t, _, s in qs]
        page = {k: np.zeros(n, bool) for k in KS}
        loaded = {k: np.zeros(n, np.int64) for k in KS}
        fa = {qset: {k: np.zeros(n, bool) for k in KS} for qset in P.QUERY_SETS}
        nn = {}
        for qset in P.QUERY_SETS:
            vecs = [P.query_vectors(x, qset) for x in xs if x is not None]
            if vecs:
                _, flat = index.search(np.ascontiguousarray(np.concatenate(vecs), dtype=np.float32), kmax)
            pos, rows = 0, []
            for x in xs:
                m = 0 if x is None else len(P.query_vectors(x, qset))
                rows.append(flat[pos:pos + m])
                pos += m
            nn[qset] = rows
        for i, ((t, g, s), x) in enumerate(zip(qs, xs)):
            if not ok[i]:
                continue
            rel = [r for r, _ in s]
            for k in KS:
                pg = P.load_pages(store, x, t, s, k)
                loaded[k][i] = len(pg)
                page[k][i] = P.has_gold_path(store.union(pg), t, rel, g)
                for qset in P.QUERY_SETS:
                    fa[qset][k][i] = P.has_gold_path(store.union(P.take_pages(nn[qset][i], k)), t, rel, g)
        report["hops"][hop] = dict(
            questions=n, no_gold_path_in_kb=int((~ok).sum()), topic_not_in_kb=int(sum(t < 0 for t, _, _ in qs)),
            pages={str(k): dict(recall=float(page[k].mean()), pages_loaded_mean=float(loaded[k][ok].mean()))
                   for k in KS},
            faiss={qset: {str(k): float(fa[qset][k].mean()) for k in KS} for qset in P.QUERY_SETS},
            seconds=round(time.time() - t0, 1))
        r = report["hops"][hop]
        print(f"{hop} {args.split} ({n:,}): pages recall@10 {r['pages']['10']['recall']:.4f}; FAISS@10 "
              + ", ".join(f"{q} {r['faiss'][q]['10']:.4f}" for q in P.QUERY_SETS)
              + f"; no gold path {r['no_gold_path_in_kb']}; {r['seconds']:.0f} s", flush=True)
    report.update(code=dict(commit=commit), store_manifest_sha256=sha256_bytes((Path(args.store) / "manifest.json").read_bytes()),
                  limit=args.limit, versions=versions(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = Path(args.store) / f"recall_{args.split}{'_limit' + str(args.limit) if args.limit else ''}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("wrote", out.name)


# ---------------------------------------------------------------------------- choose

def choose_query_sets(report: dict) -> dict:
    """Per hop count, the query set with the highest recall@10; ties go to the earlier set."""
    out = {}
    for hop, r in report["hops"].items():
        best = max(P.QUERY_SETS, key=lambda q: (r["faiss"][q][str(GATE_K)], -P.QUERY_SETS.index(q)))
        out[hop] = dict(query_set=best, recall_at_10={q: r["faiss"][q][str(GATE_K)] for q in P.QUERY_SETS})
    return out


def choose(args) -> None:
    commit = clean_commit(False)
    report = json.loads((Path(args.store) / "recall_dev.json").read_text(encoding="utf-8"))
    if report.get("limit"):
        sys.exit("recall_dev.json was run with --limit")
    if report["code"]["commit"] != commit:
        sys.exit(f"recall_dev.json was made at {report['code']['commit'][:7]}, HEAD is {commit[:7]}: rerun recall")
    write_once(RESULTS / "recall_dev.json", report)
    choice = dict(rules=RULES, by="dev recall@10 with oracle steps; ties to the earlier set",
                  sets=dict(a="x_0 only", b="x_0 .. x_{h-1}", c="x_0 .. x_h"), choice=choose_query_sets(report),
                  code=dict(commit=commit), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_once(RESULTS / "faiss_query_set.json", choice)
    for hop, c in choice["choice"].items():
        print(hop, "->", c["query_set"], c["recall_at_10"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(STORE))
    b.add_argument("--weights", default=str(WEIGHTS))
    b.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    r = sub.add_parser("recall")
    r.add_argument("--split", required=True, choices=("train", "dev"))
    r.add_argument("--store", default=str(STORE))
    r.add_argument("--limit", type=int, default=0, help="first N questions per hop (dry runs)")
    r.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    c = sub.add_parser("choose")
    c.add_argument("--store", default=str(STORE))
    args = ap.parse_args()
    {"build": build, "recall": recall, "choose": choose}[args.cmd](args)


if __name__ == "__main__":
    main()
