"""The recorded Phase 3 artifacts a question-answering run reads, each with its identity.

  * The page store (runs/phase3/pages/), checked against the retrained B's weights record and against the
    kb.txt triples the caller maps names to ids with; a run that writes a record must use the recorded
    store (results/phase3/pages/store.json).
  * FAISS's query sets (results/phase3/pages/faiss_query_set.json), hashed (LF) from the bytes read and
    compared with the committed file (fifteenth note: that closes the fourteenth note's known gap).
  * An encoder seed's weights (fifteenth note: seed 0 is the chosen trial's run, seeds 1 and 2 rerun its
    settings), checked against its record, the vocabulary and the selection record.
Shared by the answerer and baseline B (notes/protocol.md, fifteenth note of 2026-12-01).
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from phase3 import pages as P
from phase3.metaqa import array_sha256
from phase3.records import text_sha256

ROOT = Path(__file__).resolve().parents[1]
STORE_DIR = "runs/phase3/pages"
STORE_RECORD = "results/phase3/pages/store.json"
WEIGHTS_RECORD = "results/phase3/retrain/weights.json"
QUERY_SET_RECORD = "results/phase3/pages/faiss_query_set.json"
ENCODER_RESULTS = "results/phase3/qa/encoder"
ENCODER_RUNS = "runs/phase3/qa/encoder"          # <run>.pt, as experiments/encoder.py writes them
SEEDS = (0, 1, 2)


def _lf_sha(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def committed_lf_sha(rel: str, root: Path = ROOT) -> str | None:
    """LF sha256 of the file as committed at HEAD (raw `git show` bytes, never stripped); None if absent."""
    done = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=root, capture_output=True)
    return _lf_sha(done.stdout) if done.returncode == 0 else None


# ---------------------------------------------------------------------------- the page store

def open_store(kb_triples: np.ndarray, root: Path = ROOT, store_dir: str = STORE_DIR) -> tuple[P.PageStore, dict]:
    """The store and its identity: its manifest's LF sha256, whether that equals the store record, and the
    sha256 of the kb.txt triples it was built from. Raises if the store was not built from the retrained B,
    or from the triples in `kb_triples` (load_data().kb.triples, whose entity ids name the answers)."""
    store = P.read_store(root / store_dir)
    sources = store.manifest["sources"]
    want = json.loads((root / WEIGHTS_RECORD).read_text(encoding="utf-8"))["weights"]["sha256"]
    if sources["weights_raw_sha256"] != want:
        raise ValueError("the store was not built from the retrained B")
    kb_sha = array_sha256(np.asarray(kb_triples))
    if sources.get("kb_triples_sha256") != kb_sha:
        raise ValueError("the store was not built from this kb.txt: its entity ids would name other entities")
    sha = text_sha256(root / store_dir / "manifest.json")
    recorded = root / STORE_RECORD
    return store, dict(manifest_sha256_lf=sha, is_recorded_store=recorded.exists() and sha == text_sha256(recorded),
                       kb_triples_sha256=kb_sha)


# ---------------------------------------------------------------------------- FAISS's query sets

def query_sets(root: Path = ROOT, rel: str = QUERY_SET_RECORD) -> tuple[dict, dict]:
    """({h: query set} for h = 1, 2, 3, identity). The identity's sha256 is of the bytes read (LF), and
    `is_committed` says whether they equal the file committed at HEAD."""
    data = (root / rel).read_bytes()
    choice = json.loads(data.decode("utf-8"))["choice"]
    sets = {h: choice[f"{h}-hop"]["query_set"] for h in (1, 2, 3)}
    if any(q not in P.QUERY_SETS for q in sets.values()):
        raise ValueError(f"{rel}: unknown query set in {sets}")
    sha = _lf_sha(data)
    return sets, dict(sha256_lf=sha, is_committed=sha == committed_lf_sha(rel, root))


# ---------------------------------------------------------------------------- the encoder

def encoder_run(seed: int, root: Path = ROOT) -> str:
    """The encoder run of a seed: seed 0 is the selection record's chosen trial; seeds 1, 2 are seed_1, seed_2."""
    if seed not in SEEDS:
        raise ValueError(f"encoder seeds are {SEEDS}")
    if seed == 0:
        return json.loads((root / ENCODER_RESULTS / "select.json").read_text(encoding="utf-8"))["seed_0"]
    return f"seed_{seed}"


def load_encoder(seed: int, root: Path = ROOT, device: str = "cpu"):
    """(model in eval mode, vocabulary, identity) of an encoder seed. Raises unless the selection record and
    the seed's record are complete, full, clean runs, the seed's record is the chosen trial's (seed 0: the
    very record the selection read) or names that selection record (seeds 1, 2), and the weights and
    vocabulary hashes match the files read."""
    import torch

    from phase3 import encoder as E
    res = root / ENCODER_RESULTS
    run = encoder_run(seed, root)
    rec_bytes = (res / f"{run}.json").read_bytes()
    rec = json.loads(rec_bytes.decode("utf-8"))
    select_bytes = (res / "select.json").read_bytes()
    select = json.loads(select_bytes.decode("utf-8"))
    vocab_bytes = (res / "vocab.json").read_bytes()
    vocab_sha = _lf_sha(vocab_bytes)
    weights = rec.get("weights") or {}
    bad = []
    if not _clean_full(select):
        bad.append("the selection record is not from a full, clean run")
    if select.get("vocab_sha256_lf") != vocab_sha:
        bad.append("the selection names another vocabulary")
    if rec.get("run") != run or rec.get("system") != "encoder":
        bad.append(f"it is not the record of {run}")
    if rec.get("complete") is not True or not _clean_full(rec):
        bad.append("it is not a complete, full, clean run")
    if rec.get("seed") != seed:
        bad.append(f"its seed is {rec.get('seed')}, not {seed}")
    if seed == 0 and rec.get("trial") != select["chosen"]["trial"]:
        bad.append("it is not the chosen trial")
    if seed == 0 and (select.get("trial_records_sha256_lf") or {}).get(run) != _lf_sha(rec_bytes):
        bad.append("it is not the trial record the selection read")
    if seed > 0 and rec.get("select_record_sha256_lf") != _lf_sha(select_bytes):
        bad.append("it names another selection record")
    if (rec.get("lr"), rec.get("dropout")) != (select["chosen"]["lr"], select["chosen"]["dropout"]):
        bad.append("its settings are not the chosen trial's")
    if rec.get("vocab_sha256_lf") != vocab_sha:
        bad.append("it names another vocabulary")
    if not (weights.get("path") and weights.get("sha256")):
        bad.append("it records no weights")
    elif weights["path"] != f"{ENCODER_RUNS}/{run}.pt":
        bad.append(f"its weights are not {ENCODER_RUNS}/{run}.pt")
    if bad:
        raise ValueError(f"encoder seed {seed} ({run}): " + "; ".join(bad))
    path = root / weights["path"]
    if not path.is_file():
        raise ValueError(f"encoder seed {seed} ({run}): {weights['path']} is missing (runs/ is not committed)")
    weights_bytes = path.read_bytes()                                  # hashed and loaded from the same bytes
    weights_sha = hashlib.sha256(weights_bytes).hexdigest()
    if weights_sha != weights["sha256"]:
        raise ValueError(f"encoder seed {seed} ({run}): {weights['path']} is not its weights")
    vocab = E.Vocab.from_json(json.loads(vocab_bytes.decode("utf-8")))
    model = E.QuestionEncoder(len(vocab.tokens), len(vocab.labels), rec["dropout"])
    model.load_state_dict(torch.load(io.BytesIO(weights_bytes), map_location=device, weights_only=True))
    model.to(device).eval()
    return model, vocab, dict(seed=seed, run=run, record_sha256_lf=_lf_sha(rec_bytes), weights_sha256=weights_sha,
                              vocab_sha256_lf=vocab_sha, select_record_sha256_lf=_lf_sha(select_bytes))


def _clean_full(record: dict) -> bool:
    """A record of a full run (limit 0) at a commit with a clean tree (as experiments/encoder.py requires)."""
    code = record.get("code") or {}
    return (record.get("limit") == 0 and bool(code.get("commit")) and code.get("dirty") is False
            and code.get("allow_dirty") is False)
