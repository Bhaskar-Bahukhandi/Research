"""Phase 3 Week 10: the page system's answerer on dev (notes/protocol.md, fifteenth note of 2026-12-01).

    python experiments/answerer.py run --seed 0        # results/phase3/qa/answerer/dev_seed_0.json
    python experiments/answerer.py oracle              # results/phase3/qa/answerer/dev_oracle.json

`run`: encoder seed S (0 is the chosen trial's run) predicts each dev question's label from its text
alone; its steps drive the page system's loading (k = 10) and the answerer, over three page sets: the
page system's pages, FAISS's 10 pages (the query set chosen for the predicted hop count) and the
entity-id run (loading and answering by entity id). Reported per hop count (the file's): Hits@1, the
share answered by traversal, by the fallback and not at all with Hits@1 within each, pages loaded,
questions whose topic is not a kb.txt entity or whose predicted hop count differs from the file's, the
encoder's label accuracy, and for 1-hop the Hits@1 of questions whose topic has two or more release years.

`oracle`: the same with each question's true steps (its label) for loading and answering: the fifteenth
note's dev diagnostic, not a result of the page system.

Dev only: no test question is read. Each run writes runs/phase3/qa/answerer/<name>.json (and the per-
question answers as <name>.npz), and, from a full, clean run at HEAD on the recorded store with the
committed FAISS query sets, once to results/phase3/qa/answerer/<name>.json. Dry runs (--limit N: N
questions per hop count, every k-th in file order; --allow-dirty) get their own names. Every refusal
comes before the encoder is loaded. The encoder runs on the CPU in strict FP32 (fifteenth note).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3 import answerer as A  # noqa: E402
from phase3 import artifacts  # noqa: E402
from phase3 import encoder as E  # noqa: E402
from phase3 import pages as P  # noqa: E402
from phase3.metaqa import load_data  # noqa: E402
from phase3.questions import HOPS, load_questions  # noqa: E402
from phase3.records import check_recordable, code_state, git, run_name, write_json, write_once  # noqa: E402

RESULTS = ROOT / "results/phase3/qa/answerer"
RUNS = ROOT / "runs/phase3/qa/answerer"
RULES = "notes/protocol.md, fifteenth note of 2026-12-01 (loading: tenth and twelfth notes of 2026-11-30)"
PAGE_SET_NOTES = dict(pages="the page system's loading (tenth note), k = 10, ranked by distance",
                      faiss="FAISS's 10 pages, the query set chosen for the predicted hop count",
                      entity_id="the page system's loading and the answerer ranked by entity id alone")
DEVICE = "cpu"                                   # the encoder's inference device
PRECISION = "strict FP32 (TF32 off: phase3.encoder.logits_of)"


def versions() -> dict:
    import faiss
    import torch
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, faiss=faiss.__version__)


def rel(path: Path) -> str:
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def dev_questions(hop: str, limit: int) -> list:
    qs = load_questions(hop, "dev")
    return qs[::max(1, len(qs) // limit)][:limit] if limit else qs      # spread: the files are grouped by label


def predicted_labels(model, vocab, questions) -> list[str]:
    """Inference: the encoder reads only the question texts."""
    return E.predict(model, vocab, E.texts_of(questions), DEVICE)


def oracle_labels(questions) -> list[str]:
    """The diagnostic's true labels (an oracle encoder); never used by `run`."""
    return [q.label for q in questions]


def evaluate(args, base: str, setup) -> None:
    """`setup()` -> (labels_of, the encoder's identity or None); called only after every refusal."""
    code = code_state(args.allow_dirty)
    name = run_name(base, args.limit, code["allow_dirty"])
    record = RESULTS / f"{base}.json"
    if name == base and record.exists():
        raise SystemExit(f"{rel(record)} exists: the run is recorded once")
    kb = load_data(ROOT / "data/metaqa/kb.txt", ROOT / "saved/metaqa").kb
    store, store_id = artifacts.open_store(kb.triples)
    if not store_id["is_recorded_store"] and not args.allow_dirty:
        raise SystemExit("the store is not the recorded store (results/phase3/pages/store.json); --allow-dirty for a dry run")
    sets, sets_id = artifacts.query_sets()
    if not sets_id["is_committed"] and not args.allow_dirty:
        raise SystemExit("results/phase3/pages/faiss_query_set.json differs from the committed file")
    questions = {hop: dev_questions(hop, args.limit) for hop in HOPS}      # each file checked against its sha256
    labels_of, encoder = setup()
    rotations = store.rotations()
    t0 = time.time()
    index = P.flat_index(P.page_keys(store))
    print(f"FAISS keys and flat index: {time.time() - t0:.0f} s", flush=True)
    entity_index = {e: i for i, e in enumerate(kb.entities)}
    multi_year = A.multi_year_topics(kb.triples, kb.relations)
    hops, arrays = {}, {}
    for hop, qs in questions.items():
        t0 = time.time()
        labels = labels_of(qs)
        steps = [P.label_steps(lab, kb.relations) for lab in labels]
        res = A.answer_page_sets(E.texts_of(qs), steps, entity_index, store, rotations, index, sets)
        # scoring: the gold answers, the labels and the file's hop count are read only from here on
        correct = np.array([p == q.label for p, q in zip(labels, qs)], dtype=bool)
        rep = A.score(res, [q.answers for q in qs], kb.entities, int(hop[0]),
                      correct if encoder is not None else None, multi_year)
        rep["seconds"] = round(time.time() - t0, 1)
        hops[hop] = rep
        arrays.update({f"{hop}__{k}__{f}": v[f] for k in A.PAGE_SETS for f in ("entity", "source", "pages")
                       for v in [res[k]]})
        arrays.update({f"{hop}__topic": res["topic"], f"{hop}__h": res["h"], f"{hop}__label": np.array(labels)})
        print(f"{hop} ({rep['questions']:,}): Hits@1 " + ", ".join(f"{k} {rep[k]['hits_at_1']:.4f}" for k in A.PAGE_SETS)
              + f"; fallback {rep['pages']['sources']['fallback']['count']}, none {rep['pages']['sources']['none']['count']}"
              + f"; predicted h differs {rep['predicted_hop_differs']}; {rep['seconds']:.0f} s", flush=True)
    report = dict(rules=RULES, split="dev", system="page system answerer", run=base,
                  steps=("the encoder's predicted labels" if encoder is not None
                         else "oracle: each question's label (a dev diagnostic, not a result)"),
                  k=A.K, page_sets=PAGE_SET_NOTES, sources=list(A.SOURCES), encoder=encoder,
                  encoder_inference=(dict(device=DEVICE, precision=PRECISION, torch_threads=torch.get_num_threads())
                                     if encoder is not None else None),
                  store=store_id,
                  faiss_query_sets=dict(sets={str(h): q for h, q in sets.items()}, **sets_id), hops=hops,
                  code=code, limit=args.limit, versions=versions(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{name}.npz", **arrays)
    write_json(RUNS / f"{name}.json", report)
    print("wrote", rel(RUNS / f"{name}.json"))
    try:
        check_recordable(code, args.limit, git("rev-parse", "HEAD"))
        if not (store_id["is_recorded_store"] and sets_id["is_committed"]):
            raise ValueError("the run did not use the recorded store and the committed FAISS query sets")
    except ValueError as e:
        print(f"not recorded: {e}")
        return
    write_once(RESULTS / f"{base}.json", report)
    print("recorded", rel(RESULTS / f"{base}.json"))


def run_cmd(args) -> None:
    def setup():
        model, vocab, ident = artifacts.load_encoder(args.seed, device=DEVICE)
        return (lambda qs: predicted_labels(model, vocab, qs)), ident
    evaluate(args, f"dev_seed_{args.seed}", setup)


def oracle_cmd(args) -> None:
    evaluate(args, "dev_oracle", lambda: (oracle_labels, None))


def _count(text: str) -> int:
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("--limit takes N >= 0")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "oracle"):
        p = sub.add_parser(cmd)
        if cmd == "run":
            p.add_argument("--seed", type=int, required=True, choices=artifacts.SEEDS)
        p.add_argument("--limit", type=_count, default=0, help="N questions per hop count, every k-th (dry runs)")
        p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    args = ap.parse_args()
    dict(run=run_cmd, oracle=oracle_cmd)[args.cmd](args)


if __name__ == "__main__":
    main()
