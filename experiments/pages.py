"""Phase 3 Week 9: build the page store, measure recall on dev with oracle steps, choose FAISS's query set.

    python experiments/pages.py build              # runs/phase3/pages/ + results/phase3/pages/store.json
    python experiments/pages.py recall --split dev # runs/phase3/pages/recall_dev.json
    python experiments/pages.py choose             # results/phase3/pages/{recall_dev,faiss_query_set}.json
    python experiments/pages.py lsh --split dev    # results/phase3/pages/lsh_dev.json

Protocol: notes/protocol.md, tenth note of 2026-11-30. Every command refuses uncommitted code and
records the commit. `recall` takes train or dev only; its step sequences come from the qtype labels (an
oracle encoder), so its numbers are diagnostics, not the gate. `choose` picks, per hop count, the
FAISS query set with the highest dev recall@10 (ties to the earlier set) and is written once.

`lsh` (plan, Jan 7; reported only) uses FAISS's chosen query sets and the same keys:
  * Selection, on 2,000 of the split's query vectors (seed 0): every setting of bits {8..16 step 2},
    tables {4, 8, 16}, probes {0, 2, 4, 8} is scored by neighbour recall@10, the share of the exact
    flat index's 10 nearest pages that it returns. Chosen: among settings with mean neighbour
    recall@10 >= 0.90, the fewest mean candidates examined (ties: grid order); if none reaches 0.90,
    the highest neighbour recall.
  * The chosen setting then gives gold-path recall@k on the whole split, next to FAISS's, and lookup
    time per query vector for both, one vector at a time on one thread (LSH is Python, FAISS C++).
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


def clean_commit(allow_dirty: bool) -> tuple[str, bool]:
    """(HEAD, whether the tree is dirty); exits on a dirty tree unless allow_dirty (dry runs only)."""
    dirty = bool(git("status", "--porcelain"))
    if dirty and not allow_dirty:
        sys.exit("uncommitted changes: commit first")
    return git("rev-parse", "HEAD"), dirty


def write_json(path: Path, obj: dict) -> None:
    """LF line endings on every platform, so the file's bytes equal the committed blob's."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def write_once(path: Path, obj: dict) -> None:
    if path.exists():
        sys.exit(f"{path} exists: it is written once")
    write_json(path, obj)


def text_sha256(path: Path) -> str:
    """sha256 of a text file with CRLF read as LF: the same on a Windows (autocrlf) or an LF checkout."""
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def store_identity(store_dir: Path, recorded: Path | None = None) -> dict:
    """Which store a run used: its manifest's LF sha256, and whether that equals the store record."""
    recorded = RESULTS / "store.json" if recorded is None else recorded
    sha = text_sha256(Path(store_dir) / "manifest.json")
    return dict(manifest_sha256_lf=sha, is_recorded_store=recorded.exists() and sha == text_sha256(recorded))


def open_store(store_dir: Path, allow_dirty: bool):
    """The store, its identity, after checking it was built from the retrained B. A run that writes a
    record must use the recorded store (results/phase3/pages/store.json)."""
    store = P.read_store(Path(store_dir))
    want = json.loads(WEIGHTS_RECORD.read_text(encoding="utf-8"))["weights"]["sha256"]
    if store.manifest["sources"]["weights_raw_sha256"] != want:
        sys.exit("the store was not built from the retrained B")
    ident = store_identity(store_dir)
    if not ident["is_recorded_store"] and not allow_dirty:
        sys.exit(f"{store_dir} is not the recorded store (results/phase3/pages/store.json); use --allow-dirty for dry runs")
    return store, ident


def run_name(kind: str, split: str, limit: int, allow_dirty: bool) -> str:
    """Dry runs (--limit or --allow-dirty) never share a file name with a full clean run."""
    return f"{kind}_{split}{'_limit' + str(limit) if limit else ''}{'_dry' if allow_dirty else ''}.json"


def check_recordable(report: dict, head: str, recorded_store_sha: str) -> None:
    """Refuse to turn a report into a record unless it is a full, clean run at HEAD on the recorded store."""
    if report.get("limit"):
        raise ValueError("the run used --limit")
    if report.get("allow_dirty") or report.get("dirty"):
        raise ValueError("the run was a dry run (--allow-dirty or a dirty tree)")
    if report.get("code", {}).get("commit") != head:
        raise ValueError(f"the run was made at {str(report.get('code', {}).get('commit'))[:7]}, HEAD is {head[:7]}")
    if report.get("store", {}).get("manifest_sha256_lf") != recorded_store_sha:
        raise ValueError("the run did not use the recorded store")


def versions() -> dict:
    import faiss
    import torch
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, faiss=faiss.__version__)


# ---------------------------------------------------------------------------- build

def build(args) -> None:
    import torch
    commit, _ = clean_commit(args.allow_dirty)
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
    commit, dirty = clean_commit(args.allow_dirty)
    if args.split not in ("train", "dev"):
        sys.exit("recall takes train or dev only")
    store, ident = open_store(Path(args.store), args.allow_dirty)
    data = load_data()
    kb = data.kb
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
    report.update(code=dict(commit=commit), dirty=dirty, allow_dirty=args.allow_dirty, store=ident,
                  limit=args.limit, versions=versions(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = Path(args.store) / run_name("recall", args.split, args.limit, args.allow_dirty)
    write_json(out, report)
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
    commit, _ = clean_commit(False)
    report = json.loads((Path(args.store) / "recall_dev.json").read_text(encoding="utf-8"))
    try:
        check_recordable(report, commit, text_sha256(RESULTS / "store.json"))
    except ValueError as e:
        sys.exit(f"recall_dev.json cannot become a record: {e}")
    write_once(RESULTS / "recall_dev.json", report)
    choice = dict(rules=RULES, by="dev recall@10 with oracle steps; ties to the earlier set",
                  sets=dict(a="x_0 only", b="x_0 .. x_{h-1}", c="x_0 .. x_h"), choice=choose_query_sets(report),
                  code=dict(commit=commit), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_once(RESULTS / "faiss_query_set.json", choice)
    for hop, c in choice["choice"].items():
        print(hop, "->", c["query_set"], c["recall_at_10"])


# ---------------------------------------------------------------------------- LSH

LSH_GRID = [dict(bits=b, tables=t, probes=p) for b in (8, 10, 12, 14, 16) for t in (4, 8, 16) for p in (0, 2, 4, 8)]
LSH_SAMPLE, LSH_TARGET, LSH_TIMING = 2000, 0.90, 1000


def select_lsh(results: list[dict], target: float = LSH_TARGET) -> dict:
    """Fewest mean candidates among settings reaching `target` neighbour recall@10 (grid order breaks
    ties); else the highest neighbour recall."""
    ok = [r for r in results if r["neighbour_recall_at_10"] >= target]
    if ok:
        return min(ok, key=lambda r: r["mean_candidates"])
    return max(results, key=lambda r: r["neighbour_recall_at_10"])


def neighbour_recall(approx: np.ndarray, exact: np.ndarray) -> float:
    return float(np.mean([len(set(a[a >= 0]) & set(e)) / len(e) for a, e in zip(approx, exact)]))


def lsh(args) -> None:
    import faiss

    from phase3.lsh import MultiProbeLSH
    commit, dirty = clean_commit(args.allow_dirty)
    store, ident = open_store(Path(args.store), args.allow_dirty)
    kb = load_data().kb
    choice_path = RESULTS / "faiss_query_set.json"
    choice = json.loads(choice_path.read_text(encoding="utf-8"))["choice"]
    rotations, states = store.rotations(), np.asarray(store.states)
    keys = P.page_keys(store)
    index = P.flat_index(keys)
    kb_adj = P.relation_adjacency(kb.triples)
    kmax = max(KS)
    per_hop = {}
    for hop in HOPS:
        qs = resolve(load_questions(hop, args.split), kb)
        if args.limit:
            qs = qs[:args.limit]
        ok = np.array([t >= 0 and bool(g) and P.gold_path_exists(kb_adj, t, [r for r, _ in s], g) for t, g, s in qs])
        qset = choice[hop]["query_set"]
        vecs = [P.query_vectors(P.predicted_states(states, rotations, t, s), qset) if t >= 0 else np.zeros((0, keys.shape[1]))
                for t, _, s in qs]
        per_hop[hop] = dict(qs=qs, ok=ok, vecs=vecs, qset=qset)
    pool = np.concatenate([v for h in per_hop.values() for v in h["vecs"]]).astype(np.float32)
    rng = np.random.default_rng(0)
    sample = pool[rng.choice(len(pool), size=min(LSH_SAMPLE, len(pool)), replace=False)]
    _, exact10 = index.search(sample, GATE_K)

    t0 = time.time()
    grid, built = [], {}
    for g in LSH_GRID:
        key = (g["bits"], g["tables"])
        if key not in built:
            built = {key: MultiProbeLSH(keys, g["bits"], g["tables"], seed=0)}
        ids, n_cand = built[key].search(sample, GATE_K, g["probes"])
        grid.append(dict(g, neighbour_recall_at_10=neighbour_recall(ids, exact10), mean_candidates=float(n_cand.mean())))
    best = select_lsh(grid)
    print(f"selection over {len(grid)} settings on {len(sample):,} vectors ({time.time() - t0:.0f} s): "
          f"bits {best['bits']}, tables {best['tables']}, probes {best['probes']}, neighbour recall@10 "
          f"{best['neighbour_recall_at_10']:.3f}, {best['mean_candidates']:.0f} candidates", flush=True)
    table = MultiProbeLSH(keys, best["bits"], best["tables"], seed=0)

    report = dict(rules=RULES, split=args.split, steps="oracle: the split's qtype labels", reported_only=True,
                  selection=dict(sample=len(sample), seed=0, target=LSH_TARGET, grid=grid, chosen=best),
                  ks=list(KS), hops={})
    for hop, h in per_hop.items():
        t0 = time.time()
        qs, ok, vecs = h["qs"], h["ok"], h["vecs"]
        flat = np.concatenate(vecs).astype(np.float32)
        lsh_nn, _ = table.search(flat, kmax, best["probes"])
        _, exact_nn = index.search(flat, kmax)
        n = len(qs)
        rec = {name: {k: np.zeros(n, bool) for k in KS} for name in ("lsh", "faiss")}
        pos = 0
        for i, ((t, g, s), v) in enumerate(zip(qs, vecs)):
            rows = slice(pos, pos + len(v))
            pos += len(v)
            if not ok[i]:
                continue
            rel = [r for r, _ in s]
            for k in KS:
                rec["lsh"][k][i] = P.has_gold_path(store.union(P.take_pages(lsh_nn[rows], k)), t, rel, g)
                rec["faiss"][k][i] = P.has_gold_path(store.union(P.take_pages(exact_nn[rows], k)), t, rel, g)
        report["hops"][hop] = dict(
            questions=n, query_set=h["qset"], no_gold_path_in_kb=int((~ok).sum()),
            recall={name: {str(k): float(rec[name][k].mean()) for k in KS} for name in rec},
            neighbour_recall_at_10=neighbour_recall(lsh_nn[:, :GATE_K], exact_nn[:, :GATE_K]),
            seconds=round(time.time() - t0, 1))
        r = report["hops"][hop]
        print(f"{hop}: recall@10 LSH {r['recall']['lsh']['10']:.4f}, FAISS {r['recall']['faiss']['10']:.4f}; "
              f"neighbour recall@10 {r['neighbour_recall_at_10']:.3f}", flush=True)

    faiss.omp_set_num_threads(1)
    timing = sample[:LSH_TIMING]
    times = {"faiss": [], "lsh": []}
    for q in timing:
        t0 = time.perf_counter()
        index.search(q[None], kmax)
        times["faiss"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        table.search(q[None], kmax, best["probes"])
        times["lsh"].append(time.perf_counter() - t0)
    report["lookup_time_us"] = {name: dict(median=float(np.median(v) * 1e6), mean=float(np.mean(v) * 1e6))
                                for name, v in times.items()}
    report["lookup_time_note"] = (f"{len(timing)} query vectors, one at a time, k = {kmax}, one thread; LSH is "
                                  "Python + NumPy (hash, probe, exact re-rank), FAISS is the C++ flat index")
    lt = report["lookup_time_us"]
    print(f"lookup per vector (median): FAISS {lt['faiss']['median']:.0f} us, LSH {lt['lsh']['median']:.0f} us")
    report.update(code=dict(commit=commit), dirty=dirty, allow_dirty=args.allow_dirty, store=ident,
                  faiss_query_set_sha256_lf=text_sha256(choice_path), limit=args.limit, versions=versions(),
                  created=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = Path(args.store) / run_name("lsh", args.split, args.limit, args.allow_dirty)
    write_json(out, report)
    if args.split == "dev":
        try:
            check_recordable(report, git("rev-parse", "HEAD"), text_sha256(RESULTS / "store.json"))
        except ValueError as e:
            print(f"not recorded: {e}")
        else:
            write_once(RESULTS / "lsh_dev.json", report)
    print("wrote", out.name)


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
    s = sub.add_parser("lsh")
    s.add_argument("--split", required=True, choices=("train", "dev"))
    s.add_argument("--store", default=str(STORE))
    s.add_argument("--limit", type=int, default=0, help="first N questions per hop (dry runs)")
    s.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    args = ap.parse_args()
    {"build": build, "recall": recall, "choose": choose, "lsh": lsh}[args.cmd](args)


if __name__ == "__main__":
    main()
