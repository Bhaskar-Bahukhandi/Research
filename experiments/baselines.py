"""Phase 3 Week 10: baselines A and B (notes/protocol.md, fifteenth note of 2026-12-01).

    python experiments/baselines.py tokenizer                  # results/phase3/qa/baselines/tokenizer.json
    python experiments/baselines.py contexts --seed S          # B's contexts from encoder seed S (runs/ only)
    python experiments/baselines.py train --system A --trial 0 [--device cuda] [--max-hours H]   # trials 0..3
    python experiments/baselines.py select --system A          # results/phase3/qa/baselines/A/select.json
    python experiments/baselines.py train --system A --seed 1  # seeds 1 and 2, after select

The tokenizer is trained once from train data only (the train questions and one sentence per kb.txt
triple) and recorded with the library's version; A and B share it. `contexts` reads the train and dev
question texts with encoder seed S's predicted labels, FAISS's flat index over the recorded store's page
keys and the committed FAISS query sets, and writes B's full (untruncated) contexts to
runs/phase3/qa/baselines/contexts/seed_S.npz with their identity in seed_S.json; B's trials use seed 0's,
B's seed s uses seed s's. Trials and seeds train on train and use dev for early stopping and selection; no
test question is read. Every run writes its record to runs/phase3/qa/baselines/<system>/<name>.json and,
from a full, clean run at HEAD that completed, once to results/phase3/qa/baselines/<system>/<name>.json; B
needs contexts from a full, clean run on the recorded store with the committed query sets. A run whose
record exists is refused before any work. Dry runs (--limit N: N questions of each hop count and split,
every k-th in file order, and every k-th kb.txt triple as a fact sentence, 3N of them; --allow-dirty;
--max-epochs) get their own names and never reach results/. Weights go to
runs/phase3/qa/baselines/<system>/<name>.pt, their sha256 to the record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3 import artifacts  # noqa: E402
from phase3 import baselines as B  # noqa: E402
from phase3 import encoder as E  # noqa: E402
from phase3 import pages as P  # noqa: E402
from phase3.metaqa import load_data  # noqa: E402
from phase3.questions import HOPS, load_questions  # noqa: E402
from phase3.records import (check_recordable, code_state, git, run_name, sha256_file, text_sha256,  # noqa: E402
                            write_json, write_once)

RESULTS = ROOT / "results/phase3/qa/baselines"
RUNS = ROOT / "runs/phase3/qa/baselines"
CONTEXTS = RUNS / "contexts"
TOKENIZER = RESULTS / "tokenizer.json"
TOKENIZER_RECORD = RESULTS / "tokenizer_record.json"
QUESTIONS_RECORD = ROOT / "saved/metaqa/questions.json"
STORE_RECORD = ROOT / "results/phase3/pages/store.json"
RULES = "notes/protocol.md, fifteenth note of 2026-12-01"
CONTEXT_CODE = ("phase3", "experiments/baselines.py", "rtvm/rotations.py", "requirements.txt")
PRECISION = dict(training="TF32 allowed (in effect only on a GPU with TF32: Ampere or later)",
                 evaluation="strict FP32 (TF32 off)", contexts="the encoder's predictions in strict FP32 on the CPU")


def versions() -> dict:
    import faiss
    import tokenizers
    return dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                numpy=np.__version__, tokenizers=tokenizers.__version__, faiss=faiss.__version__)


def rel(path: Path) -> str:
    return Path(path).relative_to(ROOT).as_posix()


def kb_of():
    return load_data(ROOT / "data/metaqa/kb.txt", ROOT / "saved/metaqa").kb


def questions(split: str, limit: int) -> tuple[list, np.ndarray]:
    """(Questions, file hop counts) of a split, in hop order and file order. Train and dev only."""
    if split not in ("train", "dev"):
        raise SystemExit("the baselines read train and dev only")
    qs, hops = [], []
    for h, hop in enumerate(HOPS, 1):
        part = load_questions(hop, split)
        part = part[::max(1, len(part) // limit)][:limit] if limit else part   # spread: the files are grouped by label
        qs += part
        hops += [h] * len(part)
    return qs, np.array(hops, dtype=np.int64)


def texts_sha256(qs) -> str:
    return hashlib.sha256("\n".join(q.text for q in qs).encode("utf-8")).hexdigest()


def provenance(code: dict, limit: int) -> dict:
    return dict(rules=RULES, code=code, limit=limit, versions=versions(),
                questions_record_sha256_lf=text_sha256(QUESTIONS_RECORD),
                store_record_sha256_lf=text_sha256(STORE_RECORD) if STORE_RECORD.exists() else None,
                created=time.strftime("%Y-%m-%d %H:%M:%S"))


def finish(where: Path, runs: Path, name: str, file: str, report: dict, code: dict, limit: int,
           complete: bool = True) -> bool:
    """Write the run copy runs/<file>.json, then the record where/<name>.json once if the run is recordable
    (a full clean run: then file == name). True if recorded."""
    write_json(runs / f"{file}.json", report)
    print("wrote", rel(runs / f"{file}.json"))
    if not complete:
        print("not recorded: the run is incomplete (run the same command again to continue)")
        return False
    try:
        check_recordable(code, limit, git("rev-parse", "HEAD"))
    except ValueError as e:
        print(f"not recorded: {e}")
        return False
    write_once(where / f"{name}.json", report)
    print("recorded", rel(where / f"{name}.json"))
    return True


# ---------------------------------------------------------------------------- the tokenizer

def train_tokenizer(kb):
    qs, _ = questions("train", 0)                 # all of train: --limit never shortens the tokenizer's corpus
    corpus = B.tokenizer_corpus([q.text for q in qs], kb.entities, kb.relations, kb.triples)
    return B.train_tokenizer(corpus, kb.relations), len(qs)


def tokenizer_cmd(args) -> None:
    import tokenizers
    code = code_state(args.allow_dirty)
    file = run_name("tokenizer", 0, code["allow_dirty"])
    if file == "tokenizer" and (TOKENIZER.exists() or TOKENIZER_RECORD.exists()):
        raise SystemExit(f"{rel(TOKENIZER)} exists: the tokenizer is trained once")
    kb = kb_of()
    t0 = time.time()
    tok, n_questions = train_tokenizer(kb)
    out = RUNS / f"{file}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    tk = B.Tok.from_file(out, kb.relations)
    report = dict(system="tokenizer", file=rel(out), sha256_lf=text_sha256(out), sha256=sha256_file(out),
                  library="tokenizers", library_version=tokenizers.__version__, bpe_size=tk.bpe_size,
                  added_tokens=tk.added, vocab_size=tk.vocab_size, corpus=dict(train_questions=n_questions,
                  fact_sentences=int(len(kb.triples))), seconds=round(time.time() - t0, 1), **provenance(code, 0))
    write_json(RUNS / f"{file}_record.json", report)
    print("wrote", rel(out), "and", rel(RUNS / f"{file}_record.json"))
    try:
        check_recordable(code, 0, git("rev-parse", "HEAD"))
    except ValueError as e:
        print(f"not recorded: {e}")
        return
    if TOKENIZER.exists():
        raise SystemExit(f"{rel(TOKENIZER)} exists: it is written once")
    TOKENIZER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, TOKENIZER)
    write_once(TOKENIZER_RECORD, dict(report, file=rel(TOKENIZER)))
    print("recorded", rel(TOKENIZER), "and", rel(TOKENIZER_RECORD))


def load_tokenizer(args, kb) -> tuple[B.Tok, dict]:
    """The recorded tokenizer and its identity; a dry run without one trains it in memory from all of train,
    as `tokenizer` does."""
    import tokenizers
    if TOKENIZER.exists():
        record = json.loads(TOKENIZER_RECORD.read_text(encoding="utf-8"))
        sha = text_sha256(TOKENIZER)
        if sha != record["sha256_lf"]:
            raise SystemExit(f"{rel(TOKENIZER)} is not the file {rel(TOKENIZER_RECORD)} names")
        if record["library_version"] != tokenizers.__version__:
            raise SystemExit(f"the tokenizer was trained with tokenizers {record['library_version']}, this is "
                             f"{tokenizers.__version__}: install the pinned version")
        return B.Tok.from_file(TOKENIZER, kb.relations), dict(file=rel(TOKENIZER), sha256_lf=sha,
                                                               library_version=tokenizers.__version__)
    if args.allow_dirty or args.limit:
        tok, _ = train_tokenizer(kb)
        return B.Tok(tok, kb.relations), dict(file=None, sha256_lf=None, library_version=tokenizers.__version__,
                                              note="trained in memory for a dry run")
    raise SystemExit(f"{rel(TOKENIZER)} is missing: run `tokenizer` first")


# ---------------------------------------------------------------------------- B's contexts

def contexts_cmd(args) -> None:
    from rtvm.utils import count_parameters
    code = code_state(args.allow_dirty)
    file = run_name(f"seed_{args.seed}", args.limit, code["allow_dirty"])
    kb = kb_of()
    store, store_id = artifacts.open_store(kb.triples)
    if not store_id["is_recorded_store"] and not args.allow_dirty:
        raise SystemExit("the store is not the recorded store (results/phase3/pages/store.json); --allow-dirty for a dry run")
    sets, sets_id = artifacts.query_sets()
    if not sets_id["is_committed"] and not args.allow_dirty:
        raise SystemExit("results/phase3/pages/faiss_query_set.json differs from the committed file")
    splits = {s: questions(s, args.limit) for s in ("train", "dev")}
    model, vocab, encoder = artifacts.load_encoder(args.seed, device="cpu")
    rotations = store.rotations()
    t0 = time.time()
    index = P.flat_index(P.page_keys(store))
    print(f"FAISS keys and flat index: {time.time() - t0:.0f} s", flush=True)
    arrays, report = {}, {}
    for split, (qs, hops) in splits.items():
        t0 = time.time()
        texts = E.texts_of(qs)
        labels = E.predict(model, vocab, texts, "cpu")                  # inference: the texts alone
        ctx, topics = B.build_contexts(texts, labels, kb, store, rotations, index, sets)
        arrays.update({f"{split}__data": ctx.data, f"{split}__offsets": ctx.offsets, f"{split}__topics": topics,
                       f"{split}__labels": np.array(labels)})
        n = ctx.lengths()
        report[split] = dict(questions=len(qs), texts_sha256=texts_sha256(qs), contexts_sha256=ctx.sha256(),
                             topic_not_in_kb=int((topics < 0).sum()), facts_median=float(np.median(n)),
                             facts_max=int(n.max()), seconds=round(time.time() - t0, 1))
        print(f"{split}: {len(qs):,} questions, median {np.median(n):.0f} facts, {report[split]['seconds']:.0f} s",
              flush=True)
    CONTEXTS.mkdir(parents=True, exist_ok=True)
    npz = CONTEXTS / f"{file}.npz"
    np.savez_compressed(npz, **arrays)
    meta = dict(system="B contexts", run=f"seed_{args.seed}", encoder=encoder, store=store_id,
                faiss_query_sets=dict(sets={str(h): q for h, q in sets.items()}, **sets_id), k=B.K_PAGES,
                rule="FAISS's 10 pages for the query set of the predicted hop count; distinct triples in page order, "
                     "first occurrence kept; facts touching the topic moved to the front (untruncated)",
                encoder_parameters=count_parameters(model), splits=report,
                npz=dict(path=rel(npz), sha256=sha256_file(npz)), precision=PRECISION["contexts"],
                **provenance(code, args.limit))
    write_json(CONTEXTS / f"{file}.json", meta)
    print("wrote", rel(npz), "and", rel(CONTEXTS / f"{file}.json"))


def load_contexts(seed: int, args, splits: dict) -> tuple[dict, dict]:
    """B's full contexts {split: (Ragged, topics)} from encoder seed `seed`, and their identity. Refuses
    contexts for other questions, and, for a run that could be recorded, contexts from a dry run."""
    file = run_name(f"seed_{seed}", args.limit, args.allow_dirty)
    path = CONTEXTS / f"{file}.json"
    if not path.exists():
        raise SystemExit(f"{rel(path)} is missing: run `contexts --seed {seed}` with the same --limit and "
                         "--allow-dirty first")
    meta = json.loads(path.read_text(encoding="utf-8"))
    npz = ROOT / meta["npz"]["path"]
    if sha256_file(npz) != meta["npz"]["sha256"]:
        raise SystemExit(f"{meta['npz']['path']} is not the file {rel(path)} names")
    if meta["limit"] != args.limit:
        raise SystemExit(f"{rel(path)} was built with --limit {meta['limit']}")
    if not args.allow_dirty:
        c = meta["code"]
        if c.get("dirty") or c.get("allow_dirty"):           # the limit is matched above
            raise SystemExit(f"{rel(path)} comes from a dry run")
        if not (meta["store"]["is_recorded_store"] and meta["faiss_query_sets"]["is_committed"]):
            raise SystemExit(f"{rel(path)} did not use the recorded store and the committed FAISS query sets")
        changed = contexts_code_changed(c["commit"])
        if changed:
            raise SystemExit(f"{rel(path)} was built at {c['commit'][:7]}; the code that builds the contexts has "
                             f"changed since ({', '.join(changed)}): build them again")
    z = np.load(npz)
    out = {}
    for split, (qs, _) in splits.items():
        if meta["splits"][split]["texts_sha256"] != texts_sha256(qs):
            raise SystemExit(f"{rel(path)} holds contexts for other {split} questions")
        ctx = B.Ragged(z[f"{split}__data"], z[f"{split}__offsets"])
        if ctx.sha256() != meta["splits"][split]["contexts_sha256"]:
            raise SystemExit(f"{rel(path)}: the {split} contexts do not match their hash")
        out[split] = (ctx, z[f"{split}__topics"])
    ident = dict(file=rel(path), file_sha256_lf=text_sha256(path), npz_sha256=meta["npz"]["sha256"],
                 encoder_seed=seed, encoder_weights_sha256=meta["encoder"]["weights_sha256"],
                 encoder_record_sha256_lf=meta["encoder"]["record_sha256_lf"], store=meta["store"],
                 faiss_query_set_sha256_lf=meta["faiss_query_sets"]["sha256_lf"],
                 faiss_query_set_is_committed=meta["faiss_query_sets"]["is_committed"],
                 encoder_parameters=meta["encoder_parameters"], built_at=meta["code"]["commit"])
    return out, ident


def contexts_code_changed(commit: str) -> list[str]:
    """The files of the context-building code that differ between `commit` and HEAD (the commit must be in
    this clone's history)."""
    try:
        out = git("diff", "--name-only", commit, "HEAD", "--", *CONTEXT_CODE)
    except RuntimeError as e:
        raise SystemExit(f"cannot compare the contexts' commit {commit[:7]} with HEAD: {e}")
    return out.split()


# ---------------------------------------------------------------------------- training

def fact_subset(kb, limit: int) -> np.ndarray | None:
    """Dry runs: every k-th kb.txt triple, 3 * limit of them; a full run trains on every triple (None)."""
    if not limit:
        return None
    n = len(kb.triples)
    return np.arange(0, n, max(1, n // (3 * limit)))[:3 * limit]


def read_select(system: str) -> tuple[dict, str]:
    path = RESULTS / system / "select.json"
    if not path.exists():
        raise SystemExit(f"{rel(path)} is missing: record the 4 trials and run `select --system {system}` first")
    data = path.read_bytes()
    chosen = json.loads(data.decode("utf-8"))["chosen"]
    want = E.TRIALS[chosen["trial"]]
    if (chosen["lr"], chosen["dropout"]) != (want["lr"], want["dropout"]):
        raise SystemExit(f"{rel(path)}: the chosen learning rate and dropout are not its trial's")
    return chosen, hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def train_cmd(args) -> None:
    started = time.time()                         # --max-hours counts from here
    system = args.system
    if (args.trial is None) == (args.seed is None):
        raise SystemExit("give exactly one of --trial or --seed")
    if args.max_epochs and not (args.limit or args.allow_dirty):
        raise SystemExit("--max-epochs is for dry runs (--limit or --allow-dirty)")
    select_sha = None
    if args.trial is not None:
        if args.trial not in range(E.N_TRIALS):
            raise SystemExit(f"--trial takes 0..{E.N_TRIALS - 1}")
        name, values, seed = f"trial_{args.trial}", dict(E.TRIALS[args.trial]), E.MODEL_SEED
        encoder_seed = 0
    else:
        if args.seed not in (1, 2):
            raise SystemExit("--seed takes 1 or 2; seed 0 is the chosen trial's run")
        chosen, select_sha = read_select(system)
        name, values, seed = f"seed_{args.seed}", dict(trial=chosen["trial"], lr=chosen["lr"],
                                                       dropout=chosen["dropout"]), args.seed
        encoder_seed = args.seed
    code = code_state(args.allow_dirty)
    file = run_name(name, args.limit, code["allow_dirty"])
    if args.max_epochs:
        file += f"_epochs{args.max_epochs}"
    where, runs = RESULTS / system, RUNS / system
    record = where / f"{name}.json"

    def refuse_if_recorded() -> None:
        if file == name and record.exists():     # only a full clean run shares its names with a record
            raise SystemExit(f"{rel(record)} exists: the run is recorded once, and {rel(runs / f'{file}.pt')} "
                             "holds its weights")

    refuse_if_recorded()
    versions()                                    # a missing package stops the run before any work
    kb = kb_of()
    tk, tok_id = load_tokenizer(args, kb)
    splits = {s: questions(s, args.limit) for s in ("train", "dev")}
    (train_qs, _), (dev_qs, dev_hops) = splits["train"], splits["dev"]
    ctx, ctx_id, ctx_report = None, None, None
    if system == "B":
        ctx, ctx_id = load_contexts(encoder_seed, args, splits)
    t0 = time.time()
    data = B.train_data(tk, kb, train_qs, ctx["train"][0] if ctx else None, fact_subset(kb, args.limit))
    dev = B.eval_data(tk, kb, dev_qs, dev_hops, ctx["dev"][0] if ctx else None)
    train_labels = [q.label for hop in HOPS for q in load_questions(hop, "train")]   # the step tree: all 49 labels
    dec = B.build_decoding(tk, train_labels, kb.entities, kb.triples, kb.num_relations)
    if ctx:
        ctx_report = {s: B.context_report(ctx[s][0], d.prompts.contexts, kb, qs, hops, ctx[s][1])
                      for s, d, (qs, hops) in (("train", data, splits["train"]), ("dev", dev, splits["dev"]))}
    print(f"data: {len(data.facts):,} facts, {len(data.prompts):,} train and {len(dev.prompts):,} dev questions, "
          f"{len(dec.step_sequences)} step sequences; {time.time() - t0:.0f} s", flush=True)
    deadline = started + args.max_hours * 3600 if args.max_hours else None
    stopping = (B.EarlyStopping(max_epochs=args.max_epochs, min_epochs=min(args.max_epochs, 5))
                if args.max_epochs else None)
    key_extra = dict(commit=code["commit"], tokenizer=tok_id["sha256_lf"], train_data=data.sha256(),
                     dev_data=dev.sha256(), contexts=ctx_id["npz_sha256"] if ctx_id else None)
    try:
        res = B.train_run(system, tk, data, dev, dec, values["lr"], values["dropout"], seed, args.device,
                          checkpoint=runs / f"{file}.ckpt", deadline=deadline, stopping=stopping, key_extra=key_extra)
    except ValueError as e:
        raise SystemExit(f"{rel(runs / f'{file}.ckpt')}: {e}")
    model = res.pop("model")
    weights = runs / f"{file}.pt"
    if res["complete"]:
        refuse_if_recorded()                      # a second process may have recorded it meanwhile
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights)
    report = dict(system=system, run=name, trial=values["trial"], encoder_seed=encoder_seed if system == "B" else None,
                  **res, retrieval_encoder_parameters=ctx_id["encoder_parameters"] if ctx_id else None,
                  weights=dict(path=rel(weights), sha256=sha256_file(weights) if res["complete"] else None),
                  tokenizer=tok_id, contexts=ctx_id, context_report=ctx_report, precision=PRECISION,
                  data=dict(facts=len(data.facts), train_questions=len(data.prompts), dev_questions=len(dev.prompts),
                            step_sequences=len(dec.step_sequences), train_labels=len(set(train_labels)),
                            max_epochs=(stopping or B.EarlyStopping()).max_epochs),
                  max_epochs_dry_run=args.max_epochs or None, select_record_sha256_lf=select_sha,
                  **provenance(code, args.limit))
    finish(where, runs, name, file, report, code, args.limit, complete=res["complete"])


def check_trial_record(system: str, i: int, r: dict) -> list[str]:
    """Why a trial record cannot be selected from (empty if it can)."""
    want, code, bad = E.TRIALS[i], r.get("code") or {}, []
    if (r.get("system"), r.get("run"), r.get("trial")) != (system, f"trial_{i}", i):
        bad.append(f"not trial {i}'s record of {system}")
    if r.get("complete") is not True:
        bad.append("incomplete")
    if r.get("limit") != 0:
        bad.append("used --limit")
    if code.get("dirty") or code.get("allow_dirty") or not code.get("commit"):
        bad.append("not a clean run")
    if (r.get("lr"), r.get("dropout"), r.get("seed")) != (want["lr"], want["dropout"], E.MODEL_SEED):
        bad.append("its values are not the trial's")
    if not (r.get("tokenizer") or {}).get("sha256_lf"):
        bad.append("no tokenizer hash")
    if system == "B" and (r.get("encoder_seed") != 0 or not r.get("contexts")):
        bad.append("not on encoder seed 0's contexts")
    return bad


def select_cmd(args) -> None:
    system = args.system
    code = code_state(False)
    recs, hashes = [], {}
    for i in range(E.N_TRIALS):
        path = RESULTS / system / f"trial_{i}.json"
        if not path.exists():
            raise SystemExit(f"{rel(path)} is missing")
        data = path.read_bytes()                  # hash and content from the same bytes
        rec = json.loads(data.decode("utf-8"))
        bad = check_trial_record(system, i, rec)
        if bad:
            raise SystemExit(f"{rel(path)}: {'; '.join(bad)}")
        recs.append(rec)
        hashes[f"trial_{i}"] = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    if len({r["tokenizer"]["sha256_lf"] for r in recs}) != 1:
        raise SystemExit("the trial records name different tokenizers")
    chosen = B.select_trial(recs)
    keep = ("trial", "lr", "dropout", "best_epoch", "best_dev_metric", "best_dev_loss", "epochs_run", "still_improving")
    lrs = sorted(t["lr"] for t in E.TRIALS)
    report = dict(system=system,
                  rule="highest dev metric (mean of the hop counts' Hits@1) at the best epoch; ties to the lower dev "
                       "loss there, then the earlier trial; the chosen trial's run is seed 0",
                  chosen={k: chosen[k] for k in keep}, seed_0=f"trial_{chosen['trial']}",
                  chosen_lr_at_edge_of_grid=chosen["lr"] in (lrs[0], lrs[-1]),
                  trials=[dict({k: r[k] for k in keep}, dev_per_hop=(r.get("best_dev") or {}).get("per_hop"))
                          for r in recs],
                  trial_records_sha256_lf=hashes, tokenizer_sha256_lf=recs[0]["tokenizer"]["sha256_lf"],
                  **provenance(code, 0))
    finish(RESULTS / system, RUNS / system, "select", "select", report, code, 0)


def _count(text: str) -> int:
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("takes N >= 0")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tokenizer")
    p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    p = sub.add_parser("contexts")
    p.add_argument("--seed", type=int, required=True, choices=artifacts.SEEDS)
    p.add_argument("--limit", type=_count, default=0, help="N questions per hop count and split (dry runs)")
    p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    p = sub.add_parser("train")
    p.add_argument("--system", required=True, choices=B.SYSTEMS)
    p.add_argument("--trial", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-hours", type=float, default=0.0, help="hours from the start: no epoch is started that is predicted to end later "
                   "(its last epoch's time plus 10%%); the run continues when given again")
    p.add_argument("--limit", type=_count, default=0, help="N questions per hop count and split (dry runs)")
    p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    p.add_argument("--max-epochs", type=_count, default=0, help="dry runs only: cap the epochs")
    p = sub.add_parser("select")
    p.add_argument("--system", required=True, choices=B.SYSTEMS)
    args = ap.parse_args()
    dict(tokenizer=tokenizer_cmd, contexts=contexts_cmd, train=train_cmd, select=select_cmd)[args.cmd](args)


if __name__ == "__main__":
    main()
