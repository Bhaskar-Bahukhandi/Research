"""Phase 3 Week 10: the question encoder (notes/protocol.md, fifteenth note of 2026-12-01).

    python experiments/encoder.py vocab                        # results/phase3/qa/encoder/vocab.json
    python experiments/encoder.py lookup                       # results/phase3/qa/encoder/lookup_dev.json
    python experiments/encoder.py train --trial 0 [--device cuda] [--max-hours H]   # trials 0..3
    python experiments/encoder.py select                       # results/phase3/qa/encoder/select.json
    python experiments/encoder.py train --seed 1               # seeds 1 and 2, after select

The vocabulary and labels come from the train questions only. Trials and seeds use train for training
and dev for early stopping and selection; no test question is read. Every run writes its record to
runs/phase3/qa/encoder/<name>.json, and, from a full, clean run at HEAD that completed, once to
results/phase3/qa/encoder/<name>.json. A run whose record exists is refused before any work, so the
weights a record names are never retrained or overwritten. Dry runs (--limit N: N questions of each hop
count and split, every k-th in file order; --allow-dirty) get their own names and never reach results/.
The weights go to runs/phase3/qa/encoder/<name>.pt, their sha256 to the record. Seed 0 is the chosen
trial's run; seed records hold the LF sha256 of the selection record they read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3 import encoder as E  # noqa: E402
from phase3.questions import HOPS, load_questions  # noqa: E402
from phase3.records import (check_recordable, code_state, git, run_name, sha256_file, text_sha256,  # noqa: E402
                            write_json, write_once)

RESULTS = ROOT / "results/phase3/qa/encoder"
RUNS = ROOT / "runs/phase3/qa/encoder"
QUESTIONS_RECORD = ROOT / "saved/metaqa/questions.json"
STORE_RECORD = ROOT / "results/phase3/pages/store.json"
RULES = "notes/protocol.md, fifteenth note of 2026-12-01"


def versions() -> dict:
    return dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                numpy=np.__version__)


def questions(split: str, limit: int) -> tuple[list[str], list[str], list[str]]:
    """(texts, labels, hop counts) of a split, the hop counts pooled. Train and dev only."""
    if split not in ("train", "dev"):
        raise SystemExit("the encoder reads train and dev only")
    texts, labels, hops = [], [], []
    for hop in HOPS:
        qs = load_questions(hop, split)
        qs = qs[::max(1, len(qs) // limit)][:limit] if limit else qs     # spread: the files are grouped by label
        texts += E.texts_of(qs)
        labels += [q.label for q in qs]           # training targets and scoring only
        hops += [hop] * len(qs)
    return texts, labels, hops


def provenance(code: dict, limit: int) -> dict:
    return dict(rules=RULES, code=code, limit=limit, versions=versions(),
                questions_record_sha256_lf=text_sha256(QUESTIONS_RECORD),
                store_record_sha256_lf=text_sha256(STORE_RECORD) if STORE_RECORD.exists() else None,
                created=time.strftime("%Y-%m-%d %H:%M:%S"))


def finish(name: str, report: dict, code: dict, limit: int, complete: bool = True) -> None:
    """Write the run copy, then the record once if the run is recordable."""
    name = run_name(name, limit, code["allow_dirty"])
    write_json(RUNS / f"{name}.json", report)
    print("wrote", (RUNS / f"{name}.json").relative_to(ROOT).as_posix())
    if not complete:
        print("not recorded: the run is incomplete (run the same command again to continue)")
        return
    try:
        check_recordable(code, limit, git("rev-parse", "HEAD"))
    except ValueError as e:
        print(f"not recorded: {e}")
        return
    write_once(RESULTS / f"{name}.json", report)
    print("recorded", (RESULTS / f"{name}.json").relative_to(ROOT).as_posix())


def vocab_cmd(args) -> None:
    code = code_state(args.allow_dirty)
    texts, labels, _ = questions("train", args.limit)
    vocab = E.Vocab.build(texts, labels)
    report = dict(vocab.to_json(), words=len(vocab.tokens) - len(E.SPECIALS), labels_count=len(vocab.labels),
                  train_questions=len(texts), **provenance(code, args.limit))
    finish("vocab", report, code, args.limit)


def load_vocab(args) -> tuple[E.Vocab, str | None]:
    """The recorded vocabulary and its LF sha256; a dry run without one builds it in memory from all of
    train, as `vocab` does (--limit shortens training, not the vocabulary)."""
    path = RESULTS / "vocab.json"
    if path.exists():
        return E.Vocab.from_json(json.loads(path.read_text(encoding="utf-8"))), text_sha256(path)
    if args.allow_dirty or args.limit:
        texts, labels, _ = questions("train", 0)
        return E.Vocab.build(texts, labels), None
    raise SystemExit("results/phase3/qa/encoder/vocab.json is missing: run `vocab` first")


def lookup_cmd(args) -> None:
    code = code_state(args.allow_dirty)
    tr_texts, tr_labels, _ = questions("train", args.limit)
    texts, labels, hops = questions("dev", args.limit)
    pred = E.template_lookup(tr_texts, tr_labels, texts)
    report = dict(method="each dev question's train template label (most frequent; ties to code-point order)",
                  unseen_templates=sum(p is None for p in pred),
                  dev=E.accuracy_report([p or "" for p in pred], labels, hops), **provenance(code, args.limit))
    finish("lookup_dev", report, code, args.limit)


def read_select() -> tuple[dict, str]:
    """The recorded selection's chosen trial, and the record's LF sha256 from the same bytes."""
    path = RESULTS / "select.json"
    if not path.exists():
        raise SystemExit("results/phase3/qa/encoder/select.json is missing: record the 4 trials and run `select` first")
    data = path.read_bytes()
    chosen = json.loads(data.decode("utf-8"))["chosen"]
    want = E.TRIALS[chosen["trial"]]
    if (chosen["lr"], chosen["dropout"]) != (want["lr"], want["dropout"]):
        raise SystemExit("select.json: the chosen learning rate and dropout are not its trial's")
    return chosen, hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def train_cmd(args) -> None:
    if (args.trial is None) == (args.seed is None):
        raise SystemExit("give exactly one of --trial or --seed")
    select_sha = None
    if args.trial is not None:
        if args.trial not in range(E.N_TRIALS):
            raise SystemExit(f"--trial takes 0..{E.N_TRIALS - 1}")
        name, values, seed = f"trial_{args.trial}", dict(E.TRIALS[args.trial]), E.MODEL_SEED
    else:
        if args.seed not in (1, 2):
            raise SystemExit("--seed takes 1 or 2; seed 0 is the chosen trial's run")
        chosen, select_sha = read_select()
        name, values, seed = f"seed_{args.seed}", dict(trial=chosen["trial"], lr=chosen["lr"],
                                                       dropout=chosen["dropout"]), args.seed
    code = code_state(args.allow_dirty)
    file = run_name(name, args.limit, code["allow_dirty"])
    record = RESULTS / f"{name}.json"

    def refuse_if_recorded() -> None:
        if file == name and record.exists():      # only a full clean run shares its names with a record
            raise SystemExit(f"{record.relative_to(ROOT).as_posix()} exists: the run is recorded once, and "
                             f"{(RUNS / f'{file}.pt').relative_to(ROOT).as_posix()} holds its weights")

    refuse_if_recorded()
    vocab, vocab_sha = load_vocab(args)
    train = questions("train", args.limit)[:2]
    if not args.limit and E.Vocab.build(*train) != vocab:
        raise SystemExit("results/phase3/qa/encoder/vocab.json is not the vocabulary this code builds from the "
                         "train questions: record the vocabulary again before training")
    dev = questions("dev", args.limit)
    deadline = time.time() + args.max_hours * 3600 if args.max_hours else None
    try:
        res = E.train_run(vocab, train, dev, values["lr"], values["dropout"], seed, args.device,
                          checkpoint=RUNS / f"{file}.ckpt", deadline=deadline, key_extra=dict(commit=code["commit"]))
    except ValueError as e:
        raise SystemExit(f"{(RUNS / f'{file}.ckpt').relative_to(ROOT).as_posix()}: {e}")
    model = res.pop("model")
    weights = RUNS / f"{file}.pt"
    if res["complete"]:
        refuse_if_recorded()                      # a second process may have recorded it meanwhile
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights)
    report = dict(system="encoder", run=name, trial=values["trial"], **res,
                  weights=dict(path=weights.relative_to(ROOT).as_posix(),
                               sha256=sha256_file(weights) if res["complete"] else None),
                  vocab_sha256_lf=vocab_sha, select_record_sha256_lf=select_sha, **provenance(code, args.limit))
    finish(name, report, code, args.limit, complete=res["complete"])


def check_trial_record(i: int, r: dict) -> list[str]:
    """Why a trial record cannot be selected from (empty if it can)."""
    want, code, bad = E.TRIALS[i], r.get("code") or {}, []
    if (r.get("system"), r.get("run"), r.get("trial")) != ("encoder", f"trial_{i}", i):
        bad.append(f"not trial {i}'s record")
    if r.get("complete") is not True:
        bad.append("incomplete")
    if r.get("limit") != 0:
        bad.append("used --limit")
    if code.get("dirty") or code.get("allow_dirty") or not code.get("commit"):
        bad.append("not a clean run")
    if (r.get("lr"), r.get("dropout"), r.get("seed")) != (want["lr"], want["dropout"], E.MODEL_SEED):
        bad.append("its values are not the trial's")
    if not r.get("vocab_sha256_lf"):
        bad.append("no vocabulary hash")
    return bad


def select_cmd(args) -> None:
    code = code_state(False)
    recs, hashes = [], {}
    for i in range(E.N_TRIALS):
        path = RESULTS / f"trial_{i}.json"
        if not path.exists():
            raise SystemExit(f"{path.relative_to(ROOT).as_posix()} is missing")
        data = path.read_bytes()                  # hash and content from the same bytes
        rec = json.loads(data.decode("utf-8"))
        bad = check_trial_record(i, rec)
        if bad:
            raise SystemExit(f"trial_{i}.json: {'; '.join(bad)}")
        recs.append(rec)
        hashes[f"trial_{i}"] = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    if len({r["vocab_sha256_lf"] for r in recs}) != 1:
        raise SystemExit("the trial records name different vocabularies")
    chosen = E.select_trial(recs)
    keep = ("trial", "lr", "dropout", "best_epoch", "best_dev_accuracy", "best_dev_loss", "epochs_run",
            "still_improving")
    report = dict(rule="highest dev accuracy at the best epoch; ties to the lower dev loss there, then the "
                       "earlier trial; the chosen trial's run is seed 0",
                  chosen={k: chosen[k] for k in keep}, seed_0=f"trial_{chosen['trial']}",
                  trials=[{k: r[k] for k in keep} for r in recs], trial_records_sha256_lf=hashes,
                  vocab_sha256_lf=recs[0]["vocab_sha256_lf"], **provenance(code, 0))
    finish("select", report, code, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("vocab", "lookup", "train"):
        p = sub.add_parser(cmd)
        p.add_argument("--limit", type=int, default=0,
                       help="N questions per hop count and split, every k-th in file order (dry runs)")
        p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
        if cmd == "train":
            p.add_argument("--trial", type=int)
            p.add_argument("--seed", type=int)
            p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
            p.add_argument("--max-hours", type=float, default=0.0, help="stop after the epoch that passes this")
    sub.add_parser("select")
    args = ap.parse_args()
    dict(vocab=vocab_cmd, lookup=lookup_cmd, train=train_cmd, select=select_cmd)[args.cmd](args)


if __name__ == "__main__":
    main()
