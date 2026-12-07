"""Abstention preview (notes/protocol.md, seventeenth note, 2026-12-06; the plan's Week 7 task):
risk-coverage curves of the defect and of max-softmax as abstention signals, on validation data only.

    python -B experiments/abstention_preview.py claims   --dataset fb15k237    # the answerer's claims; no label
    python -B experiments/abstention_preview.py signals  --dataset fb15k237    # paths, defects, rules; C fits
    python -B experiments/abstention_preview.py evaluate --dataset fb15k237 --dry-run   # random E labels
    python -B experiments/abstention_preview.py evaluate --dataset fb15k237    # the record: E labels, once
    (the same with --dataset metaqa)

The note is the specification; this docstring lists only what the code adds to it.

Data. FB15k-237's training and validation triples come from PyKEEN's archive through PyKEEN's own
reader (`_load_helper`, the reader `get_dataset` uses), and the test file is never opened: no
`get_dataset` route, no `g2_gate.load_split`, `rtvm.baselines.load_data` or
`g2_secondary.relation_labels`. MetaQA's knowledge base and split come from `phase3.metaqa.load_data`,
which opens no question file. The frozen G2 code (rtvm/, experiments/g2_gate.py) is imported unchanged.

Stages and what each one reads:
  * `claims` scores every entity for every C and E key, emits the top candidate, and stores its score
    and its log max-softmax at every grid temperature. It forms no gold set and reads no label.
  * `signals` reads C labels only: it fits the temperatures (rescoring C keys, never E keys) and the
    combiners, and computes paths, defects, nulls and (FB15k-237) S3's rules for every claim.
  * `evaluate --dry-run` gives E claims seeded random labels and never reads E's gold sets.
  * `evaluate` without --dry-run reads E labels. It runs only as the record: a full run (no --limit,
    10,000 resamples) on a clean tree, with `claims`, `signals` and a full dry run all made at HEAD,
    and no record yet. The checks come before any E gold set is formed.
Per-claim arrays go to runs/abstention/<dataset>/ with provenance; the record is
results/abstention/<dataset>/preview.json (written once, LF), with preview_curves.json and preview.png.

Implementation choices the note leaves open, fixed here before any label of the preview is computed:
  * Keys: tail keys first, then head keys, each sorted by anchor * R + relation. --limit N keeps the
    first N keys of each direction and half (development runs only; never a record).
  * SCORE is the claim's score in the same full-entity score row that chose it (RotatE:
    g2_secondary.baseline_scorers, as in S8; B: phase3.linkpred.cayley_scorers), as float64.
  * log p is computed with torch in float64; exp(-inf) = 0 removes non-candidates and the top itself.
  * Temperatures: exact ties of the NLL or of the AURC go to the grid value closest to T = 1 in
    log10 T (the grid's own scale, the one in which two values can be equally close), the smaller T
    if two are equally close. Both fits flag a T at either end of the grid.
  * NULL_own: theta = pi * (2u - 1), u = torch.rand((R, dim), generator=torch.Generator().manual_seed(0)),
    FP32, as 2 x 2 blocks laid out like g2_secondary.rotate_rotations; one draw serves every seed.
  * Defects are computed once per distinct claim triple (paths depend on the (h, t) pair only). MIN
    signals take the minimum of the same per-cycle values that rtvm.g2gate.triple_holonomy averages;
    the run checks that their mean equals triple_holonomy's output exactly.
  * Combiner columns: G2's STRUCTURE as G2 computes it (null holonomy without the exactly-closing
    rule), then "msp" (log p at T_s), "score", and "d_own" / "d_hol" after the exactly-closing rule (0
    when uncovered), or S3's rule_max, rule_mean, rule_rated.
  * RULE orders covered claims by the dense rank of (rule_max, rule_mean); uncovered claims come last.
  * AURC under bootstrap weights treats a weight as that many copies of the claim inside its tie block.
    Within-relation contrasts recompute each relation's AURC under the resample's weights and weight it
    by its keys' total weight in the resample (its number of E keys without resampling).
  * Bootstrap: the matrix default_rng(0).integers(0, G, (10000, G)) is drawn in row chunks (the same
    draws; a test checks it). A CI is np.percentile(..., [2.5, 97.5]) over resamples of the seed mean.
    A resample in which a view has total weight 0 is an error.
  * AUROC for "correct" is rank-based, ties counted 1/2, and has no bootstrap.
  * Dry-run labels: the distinct claimed E triples of all seeds, sorted by (h, r, t); with
    rng = default_rng(0), label = rng.random(n) < 0.5, then open-world = label & (rng.random(n) < 0.5).
    A dry run with fewer than 10,000 resamples carries _boot<N> in its name, so it never takes the
    full dry run's name (the record checks the full dry run's n_boot as well).
  * Labels: `label` carries secondary = false on FB15k-237 and true on MetaQA, whose every label is
    secondary; each entry of `secondary_labels` carries secondary = true.
  * Curve points: risk at coverage 0.01, 0.02, ..., 1.00 for every signal and seed on E (pooled).
  * Figure: COV_MSP is dotted and the null dashed, each drawn over the solid line it can coincide with
    (MSP_T, which differs from COV_MSP only on uncovered claims; D_own, which equals the null across the
    exactly-closing block), so both stay visible; ORACLE and RANDOM are dash-dotted.
  * Relation names: `claims` stores them (in id order) in its provenance, and MetaQA's `per_relation`
    carries `relation_names`, id -> name, beside its per-relation contrasts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import g2_gate as gate  # noqa: E402  (frozen; imported unchanged)
import g2_secondary as sec  # noqa: E402
from phase3 import records  # noqa: E402
from rtvm.g2data import K_PATHS, MAX_LEN, TrainGraph, check_no_leakage, count_paths, sample_paths  # noqa: E402
from rtvm.g2gate import (STRUCTURE, feature_matrix, fit_combiner, null_rotations, rotation_table,  # noqa: E402
                         structure_features, triple_holonomy)
from rtvm.holonomy_model import cycle_defect, path_transport, steps_from_codes, triple_scores_from_cycles  # noqa: E402

DATASETS = ("fb15k237", "metaqa")
SEEDS = (0, 1, 2)
GRID_X = np.linspace(-2.0, 2.0, 81)            # T = 10 ** x
T_ONE = 40                                      # GRID_X[40] == 0.0 exactly: T = 1
EXACT_CLOSE = 1e-4                              # G1's bound for consistent cycles
N_BOOT, BOOT_SEED, BOOT_CHUNK = 10_000, 0, 250
MIN_EFFECT = 0.01                               # m, in AURC
COVERAGES = tuple(round(0.1 * i, 1) for i in range(1, 10))
CURVE_COVERAGES = tuple(round(0.01 * i, 2) for i in range(1, 101))
BATCH = 256
NULL_OWN_SEED = 0
DRY_SEED = 0
B_TRIAL = 16
B_RUNS = {0: "trial_16", 1: "seed_1", 2: "seed_2"}
S3_PAIRS = (158_225, 513_471)                   # S3's rated and seen (relation, pattern) pairs
RULE_COLUMNS = ("rule_max", "rule_mean", "rule_rated")
EXPECTED = {                                    # the note's counts; checked on the full key set
    "fb15k237": dict(keys=(12_072, 8_029), C=(6_016, 4_057), E=(6_056, 3_972), E_relations=216, cross_half=6_351),
    "metaqa": dict(C=(5_600, 2_894), E=(5_577, 2_857)),
}
EXPECTED_ANCHOR_ONLY = {"fb15k237": dict(C=91, E=88)}
GAPS = [
    "RotatE's blocks commute and B's do not.",
    "G4's max-softmax is over the answerer's candidates for the question, not every entity.",
    "The preview's base risk is high (S8's filtered Hits@1 on test was 0.216); G4's will be lower.",
    "G4's defect for multi-hop claims is not yet defined; here it is the claim's own triple holonomy.",
    "No preview claim has its own edge, while an answerable G4 claim's fact is in the store and an "
    "unanswerable one's is removed.",
]
LABELS = {
    1: "no evidence either way",
    2: "against: the defect abstains worse than max-softmax",
    3: "structural: the gain comes from the no-cycle rule or from path structure, not from the learned rotations",
    4: "not consistent across seeds",
    5: "negligible",
    6: "favours H3",
}


# ---------------------------------------------------------------- small helpers

def array_sha256(a: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.int64).tobytes()).hexdigest()


def rel_path(path) -> str:
    """A path relative to the repository (no local absolute path ever goes into a record)."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name


def stage_suffix(limit: int, allow_dirty: bool) -> str:
    return f"{'_limit' + str(limit) if limit else ''}{'_dirty' if allow_dirty else ''}"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else str(x)
    return x


def grid_temperatures() -> np.ndarray:
    return 10.0 ** GRID_X


# ---------------------------------------------------------------- data

def load_fb15k237(saved: Path) -> dict:
    """Training and validation triples of FB15k-237, read with PyKEEN's reader from its archive; the test
    file is never opened. Checked against the G2 manifest, with the committed V1 and V2 indices."""
    from pykeen.datasets import FB15k237
    ds = FB15k237()                                             # lazy: nothing is parsed yet
    tf = ds._load_helper(ds.relative_training_path)
    vf = ds._load_helper(ds.relative_validation_path, entity_to_id=tf.entity_to_id,
                         relation_to_id=tf.relation_to_id)
    if getattr(ds, "_testing", None) is not None or getattr(ds, "_training", None) is not None:
        raise RuntimeError("PyKEEN parsed a split through the dataset object (the test split is never read here)")
    train = tf.mapped_triples.numpy().astype(np.int64)
    valid = vf.mapped_triples.numpy().astype(np.int64)
    folder = saved / "fb15k237"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, arr in (("train", train), ("valid", valid)):
        if array_sha256(arr) != manifest["inputs"][f"{name}_sha256"]:
            raise ValueError(f"FB15k-237 {name} triples differ from the manifest")
    if tf.num_entities != manifest["inputs"]["entities"] or tf.num_relations != manifest["inputs"]["relations"]:
        raise ValueError("FB15k-237 entity or relation count differs from the manifest")
    halves = {}
    for name in ("valid_v1_index", "valid_v2_index"):
        entry = manifest["files"][name]
        path = folder / entry["file"]
        if gate.sha256(path) != entry["sha256"]:
            raise ValueError(f"{path.name} does not match the manifest")
        halves[name] = np.load(path).astype(np.int64)
    v1, v2 = halves["valid_v1_index"], halves["valid_v2_index"]
    if not np.array_equal(np.sort(np.r_[v1, v2]), np.arange(len(valid))):
        raise ValueError("V1 and V2 do not partition the validation array")
    split = np.zeros(len(valid), np.int64)
    split[v2] = 1
    names = [r for r, _ in sorted(tf.relation_to_id.items(), key=lambda kv: kv[1])]
    return dict(dataset="fb15k237", train=train, held=valid, held_split=split, priority=np.arange(len(valid)),
                num_entities=int(tf.num_entities), num_relations=int(tf.num_relations), training=tf,
                relation_names=names,
                data=dict(archive=Path(ds.path).name, manifest_sha256=records.text_sha256(folder / "manifest.json"),
                          train_sha256=array_sha256(train), valid_sha256=array_sha256(valid),
                          v1_sha256=manifest["files"]["valid_v1_index"]["sha256"],
                          v2_sha256=manifest["files"]["valid_v2_index"]["sha256"]))


def load_metaqa(kb: Path, saved: Path) -> dict:
    """MetaQA's knowledge base and split (phase3.metaqa.load_data, which opens no question file).
    held = V_tune then V_select; a key's half is the split of its first row in held[order], with
    order = default_rng(0).permutation(len(held)): V_tune -> C, V_select -> E."""
    from phase3.metaqa import load_data
    d = load_data(kb, saved)
    held = np.concatenate([d.v_tune, d.v_select]).astype(np.int64)
    split = np.r_[np.zeros(len(d.v_tune), np.int64), np.ones(len(d.v_select), np.int64)]
    order = np.random.default_rng(0).permutation(len(held))
    priority = np.empty(len(held), np.int64)
    priority[order] = np.arange(len(held))
    return dict(dataset="metaqa", train=d.train.astype(np.int64), held=held, held_split=split, priority=priority,
                num_entities=int(d.kb.num_entities), num_relations=int(d.kb.num_relations), bakeoff_data=d,
                relation_names=list(d.kb.relations),
                data=dict(**d.provenance, train_sha256=array_sha256(d.train), held_sha256=array_sha256(held)))


def load_arm(args) -> dict:
    if args.dataset == "fb15k237":
        return load_fb15k237(Path(args.saved_g2))
    return load_metaqa(Path(args.kb), Path(args.saved_metaqa))


# ---------------------------------------------------------------- keys, answers, candidates

def make_keys(held: np.ndarray, priority: np.ndarray, held_split: np.ndarray, num_relations: int) -> dict:
    """The distinct query keys of the held-out positives: tail keys (h, r, ?) then head keys (?, r, t),
    each sorted by anchor * R + relation. A key's half is the split of its row with the lowest priority.
    Only the anchor, relation and row order are used: no answer is read."""
    held = np.asarray(held, np.int64)
    parts = []
    for direction, col in ((0, 0), (1, 2)):
        code = held[:, col] * num_relations + held[:, 1]
        order = np.lexsort((np.asarray(priority), code))
        first = np.r_[True, code[order][1:] != code[order][:-1]]
        rows = order[first]
        parts.append(dict(direction=np.full(len(rows), direction), anchor=held[rows, col], relation=held[rows, 1],
                          half=np.asarray(held_split)[rows], first_row=rows))
    return {k: np.concatenate([p[k] for p in parts]).astype(np.int64) for k in parts[0]}


def limit_keys(keys: dict, limit: int) -> dict:
    if not limit:
        return keys
    keep = np.zeros(len(keys["anchor"]), bool)
    for d in (0, 1):
        for h in (0, 1):
            keep[np.flatnonzero((keys["direction"] == d) & (keys["half"] == h))[:limit]] = True
    return {k: v[keep] for k, v in keys.items()}


def subset_keys(keys: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in keys.items()}


def key_counts(keys: dict, held: np.ndarray, held_split: np.ndarray, num_relations: int) -> dict:
    """Label-free counts of the key set, for the checks against the note."""
    d, h = keys["direction"], keys["half"]
    E = h == 1
    held = np.asarray(held, np.int64)
    side = {}
    for direction, col in ((0, 0), (1, 2)):           # each validation row's key half, per direction
        sel = d == direction
        code = keys["anchor"][sel] * num_relations + keys["relation"][sel]
        order = np.argsort(code)
        row_code = held[:, col] * num_relations + held[:, 1]
        pos = order[np.searchsorted(code[order], row_code)]
        side[direction] = h[sel][pos]
    return dict(keys=(int((d == 0).sum()), int((d == 1).sum())),
                C=(int(((d == 0) & ~E).sum()), int(((d == 1) & ~E).sum())),
                E=(int(((d == 0) & E).sum()), int(((d == 1) & E).sum())),
                E_relations=int(len(np.unique(keys["relation"][E]))),
                cross_half=int((side[0] != side[1]).sum()), self_triples=int((held[:, 0] == held[:, 2]).sum()))


def check_expected(dataset: str, counts: dict) -> None:
    for name, want in EXPECTED[dataset].items():
        got = counts[name]
        if (list(got) if isinstance(got, tuple) else got) != (list(want) if isinstance(want, tuple) else want):
            raise ValueError(f"{dataset}: {name} is {got}, the note says {want}")


def answer_pairs(anchor, relation, direction, triples, num_entities: int, num_relations: int):
    """(key row, entity) pairs: the answers each key has among `triples` (tail keys: their t; head: their h)."""
    anchor, relation, direction = (np.asarray(x, np.int64) for x in (anchor, relation, direction))
    rows, ents = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    triples = np.asarray(triples, np.int64).reshape(-1, 3)
    for d, query in ((0, "tail"), (1, "head")):
        sel = np.flatnonzero(direction == d)
        if not len(sel) or not len(triples):
            continue
        index = sec.answer_index(triples, query, num_entities, num_relations)
        r, e = sec.known_answers(index, anchor[sel] * num_relations + relation[sel])
        rows.append(sel[r])
        ents.append(np.asarray(e, np.int64))
    rows, ents = np.concatenate(rows), np.concatenate(ents)
    order = np.lexsort((ents, rows))
    return rows[order], ents[order]


def is_answer(rows: np.ndarray, ents: np.ndarray, claim: np.ndarray, num_entities: int) -> np.ndarray:
    """claim[i] is one of key i's answers, given as (row, entity) pairs."""
    known = np.unique(np.asarray(rows, np.int64) * num_entities + np.asarray(ents, np.int64))
    query = np.arange(len(claim), dtype=np.int64) * num_entities + np.asarray(claim, np.int64)
    return np.isin(query, known)


def neighbours(train: np.ndarray, num_entities: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR (indptr, entities): every entity with a direct training edge to each entity, any relation,
    either direction."""
    train = np.asarray(train, np.int64)
    pairs = np.unique(np.stack([np.r_[train[:, 0], train[:, 2]], np.r_[train[:, 2], train[:, 0]]], 1), axis=0)
    return np.searchsorted(pairs[:, 0], np.arange(num_entities + 1)), pairs[:, 1]


class Exclusions:
    """The entities that are not candidates for each key: its training answers, the anchor, and (on
    FB15k-237) every entity with a direct training edge to the anchor. Training data only."""

    def __init__(self, keys: dict, train: np.ndarray, num_entities: int, num_relations: int, linked: bool):
        self.num_entities = num_entities
        self.anchor = keys["anchor"]
        rows, self.ents = answer_pairs(keys["anchor"], keys["relation"], keys["direction"], train,
                                       num_entities, num_relations)
        self.ptr = np.searchsorted(rows, np.arange(len(self.anchor) + 1))
        self.nbr = neighbours(train, num_entities) if linked else None

    def mask(self, sel: np.ndarray) -> np.ndarray:
        m = np.zeros((len(sel), self.num_entities), bool)
        for i, k in enumerate(np.asarray(sel).tolist()):
            m[i, self.ents[self.ptr[k]:self.ptr[k + 1]]] = True
            a = int(self.anchor[k])
            m[i, a] = True
            if self.nbr is not None:
                ip, nb = self.nbr
                m[i, nb[ip[a]:ip[a + 1]]] = True
        return m

    def excludes(self, k: int, e: int) -> bool:
        """Whether entity e is not a candidate for key k (both sorted lists are searched)."""
        a = int(self.anchor[k])
        if e == a:
            return True
        own = self.ents[self.ptr[k]:self.ptr[k + 1]]
        i = np.searchsorted(own, e)
        if i < len(own) and own[i] == e:
            return True
        if self.nbr is not None:
            ip, nb = self.nbr
            near = nb[ip[a]:ip[a + 1]]
            j = np.searchsorted(near, e)
            return bool(j < len(near) and near[j] == e)
        return False


def gold_summary(rows: np.ndarray, ents: np.ndarray, anchor: np.ndarray, excl: Exclusions) -> dict:
    """Keys whose only held-out answer is the anchor, and held-out answers other than the anchor that
    the candidate filter removes (the note expects none)."""
    n = len(anchor)
    count = np.bincount(rows, minlength=n)
    other = np.bincount(rows, weights=(ents != anchor[rows]).astype(np.float64), minlength=n)
    removed = sum(1 for k, e in zip(rows.tolist(), ents.tolist()) if e != anchor[k] and excl.excludes(k, e))
    return dict(anchor_only_keys=int(((count > 0) & (other == 0)).sum()), answers_removed_by_the_filter=int(removed))


# ---------------------------------------------------------------- the answerer

def log_max_softmax(delta: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """log p of the top candidate at each temperature, in float64: -log1p(sum_i exp(-delta_i / T)),
    delta_i = s_top - s_i, with +inf for non-candidates and for the top itself. (n, len(temps))."""
    import torch
    d = torch.as_tensor(np.asarray(delta, np.float64))
    out = np.empty((d.shape[0], len(temps)))
    for j, T in enumerate(np.asarray(temps, np.float64).tolist()):
        out[:, j] = (-torch.log1p(torch.exp(-d / T).sum(dim=1))).numpy()
    return out


def top_candidates(scores: np.ndarray, excluded: np.ndarray, temps: np.ndarray) -> dict:
    """The claim of each row: the top-scored candidate, exact ties to the lowest entity id."""
    s = np.where(excluded, -np.inf, np.asarray(scores, np.float64))
    if np.isnan(s).any():
        raise ValueError("NaN score")
    rows = np.arange(len(s))
    top = np.argmax(s, axis=1)                    # first maximum = lowest id among exact ties
    best = s[rows, top]
    if not np.isfinite(best).all():
        raise ValueError("a key has no candidate")
    delta = best[:, None] - s
    delta[rows, top] = np.inf
    return dict(claim=top.astype(np.int64), score=best, n_tied=(s == best[:, None]).sum(axis=1),
                n_candidates=(~np.asarray(excluded)).sum(axis=1), logp=log_max_softmax(delta, temps))


def score_rows(scorers, direction: int, anchors: np.ndarray, relations: np.ndarray) -> np.ndarray:
    """Scores of every entity, (B, E) float64: tail keys score (anchor, r, e), head keys (e, r, anchor)."""
    tails, heads = scorers
    out = tails(anchors, relations) if direction == 0 else heads(relations, anchors)
    if hasattr(out, "detach"):
        out = out.detach().double().cpu().numpy()
    return np.asarray(out, np.float64)


def make_claims(keys: dict, scorers, excl: Exclusions, temps: np.ndarray, batch: int = BATCH, log=print) -> dict:
    n = len(keys["anchor"])
    out = dict(claim=np.empty(n, np.int64), score=np.empty(n), n_tied=np.empty(n, np.int64),
               n_candidates=np.empty(n, np.int64), logp=np.empty((n, len(temps))))
    t0 = time.time()
    for d in (0, 1):
        sel_all = np.flatnonzero(keys["direction"] == d)
        for s in range(0, len(sel_all), batch):
            sel = sel_all[s:s + batch]
            res = top_candidates(score_rows(scorers, d, keys["anchor"][sel], keys["relation"][sel]),
                                 excl.mask(sel), temps)
            for k, v in res.items():
                out[k][sel] = v
        log(f"  {'tail' if d == 0 else 'head'} keys: {len(sel_all)} claims ({time.time() - t0:.0f} s)")
    return out


def claim_triples(keys: dict, claim: np.ndarray) -> np.ndarray:
    """(h, r, t) of each claim: (anchor, r, claim) for tail keys, (claim, r, anchor) for head keys."""
    head = keys["direction"] == 1
    h = np.where(head, claim, keys["anchor"])
    t = np.where(head, keys["anchor"], claim)
    return np.stack([h, keys["relation"], t], axis=1).astype(np.int64)


def triple_codes(triples: np.ndarray, num_entities: int, num_relations: int) -> np.ndarray:
    t = np.asarray(triples, np.int64)
    return (t[:, 0] * num_relations + t[:, 1]) * num_entities + t[:, 2]


# ---------------------------------------------------------------- models

def fb_rotate_models(runs: Path, training) -> dict:
    """Seed -> RotatE run s (g2_gate.model_runs: committed config, best trial, seed runs), with scorers."""
    import torch
    from rtvm.baselines import BaselineConfig, build_model
    out = {}
    for s, stem in gate.model_runs(runs, "fb15k237", "rotate").items():
        rec = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        net = build_model(BaselineConfig(**rec["config"]), training)
        net.load_state_dict(torch.load(f"{stem}_best.pt", map_location="cpu", weights_only=True))
        net.eval()
        out[s] = dict(scorers=sec.baseline_scorers(net), config=rec["config"], source=rel_path(stem),
                      weights_sha256=gate.sha256(Path(f"{stem}_best.pt")))
    return out


def metaqa_b_models(bakeoff_runs: Path, decision_path: Path, arm: dict) -> dict:
    """Seed -> bake-off B's run s (trial 16, seed_1, seed_2), checked against the committed decision."""
    import torch
    from phase3 import bakeoff
    from phase3.linkpred import cayley_scorers
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision["chosen"] != "cayley":
        raise ValueError("the bake-off decision did not choose B")
    if decision["data_provenance"]["data_code_commit"] != arm["data"]["data_code_commit"]:
        raise ValueError("the knowledge-base record differs from the one the bake-off decision used")
    values = bakeoff.trials("cayley", ROOT)[B_TRIAL]
    out = {}
    for s, name in B_RUNS.items():
        run = decision["runs"]["cayley"][str(s)]
        if run["run"] != f"cayley/{name}" or run["seed"] != s or run["rank"] != values["rank"]:
            raise ValueError(f"the decision's seed-{s} run of B is not cayley/{name}")
        rec = json.loads((bakeoff_runs / "cayley" / f"{name}.json").read_text(encoding="utf-8"))
        if not rec.get("complete") or rec.get("seed") != s or rec.get("values") != values:
            raise ValueError(f"cayley/{name}: incomplete, or not trial {B_TRIAL}'s values with seed {s}")
        path = bakeoff_runs / "cayley" / f"{name}_best.pt"
        model = bakeoff.build("cayley", values, arm["num_entities"], arm["num_relations"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            table = model.table()
        out[s] = dict(scorers=cayley_scorers(model), table=table, source=rel_path(path.parent / name),
                      weights_sha256=gate.sha256(path), rank=values["rank"])
    return out


def answerer_models(args, arm: dict) -> dict:
    if args.dataset == "fb15k237":
        return fb_rotate_models(Path(args.runs), arm["training"])
    return metaqa_b_models(Path(args.bakeoff), Path(args.decision), arm)


# ---------------------------------------------------------------- paths and defects

def claim_paths(graph: TrainGraph, triples: np.ndarray, num_entities: int) -> np.ndarray:
    """The frozen sampler on each claim, its stream keyed by the pair: sample_paths(graph, [[h, r, t]],
    seed=h * N_E + t). The same (h, t) always gets the same paths."""
    triples = np.asarray(triples, np.int64)
    out = np.zeros((len(triples), K_PATHS, MAX_LEN), np.int32)
    for i, (h, r, t) in enumerate(triples.tolist()):
        out[i] = sample_paths(graph, np.array([[h, r, t]], np.int64), seed=h * num_entities + t)[0]
    return out


def cycle_values(table, relations: np.ndarray, steps: np.ndarray, device: str = "cpu", chunk: int = 16384):
    """(triple index, ||H_c - I||_F) of every saved cycle, computed exactly as rtvm.g2gate.triple_holonomy
    computes them: once per distinct (steps, closing relation) pattern, FP32, TF32 off."""
    import torch
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            steps, relations = np.asarray(steps, np.int64), np.asarray(relations, np.int64)
            base = table.shape[0]
            tri, slot = np.nonzero((steps != base - 1).any(axis=-1))
            if len(tri) == 0:
                return tri, np.zeros(0)
            cyc = steps[tri, slot]
            key = relations[tri].copy()
            for j in range(cyc.shape[1]):
                key = key * base + cyc[:, j]
            _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
            u_steps, u_rel = cyc[first], relations[tri[first]]
            table = table.to(device=device, dtype=torch.float32)
            u_def = np.empty(len(first))
            for s in range(0, len(first), chunk):
                st = torch.as_tensor(u_steps[s:s + chunk], device=device)
                rel = torch.as_tensor(u_rel[s:s + chunk], device=device)
                u_def[s:s + chunk] = cycle_defect(table, path_transport(table, st), rel).double().cpu().numpy()
            return tri, u_def[inverse.reshape(-1)]
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def defect_mean_min(table, relations: np.ndarray, steps: np.ndarray, device: str = "cpu") -> dict:
    """The triple holonomy score through the frozen triple_holonomy (mean over cycles), and the minimum
    over the same cycles; both 0 when uncovered. Checks that the per-cycle values reproduce the mean."""
    mean, covered = triple_holonomy(table, relations, steps, device)
    tri, values = cycle_values(table, relations, steps, device)
    again, covered2 = triple_scores_from_cycles(len(mean), tri, values)
    if not (np.array_equal(again, mean) and np.array_equal(covered, covered2)):
        raise RuntimeError("per-cycle defects do not reproduce triple_holonomy")
    mn = np.full(len(mean), np.inf)
    np.minimum.at(mn, tri, values)
    mn[~covered] = 0.0
    return dict(mean=mean, min=mn, covered=covered)


def phase_rotations(theta) -> "torch.Tensor":
    """(R, dim, 2, 2) rotations by phase theta, laid out as g2_secondary.rotate_rotations."""
    import torch
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def null_phase_rotations(num_relations: int, dim: int, seed: int = NULL_OWN_SEED):
    """NULL_own's rotations: theta ~ U(-pi, pi) per relation and coordinate, one torch generator, FP32."""
    import torch
    gen = torch.Generator().manual_seed(seed)
    u = torch.rand((num_relations, dim), generator=gen, dtype=torch.float32)
    return phase_rotations((2.0 * u - 1.0) * math.pi)


def closed(defect: np.ndarray) -> np.ndarray:
    """The exactly-closing rule: a defect below 1e-4 is exactly 0."""
    d = np.asarray(defect, np.float64)
    return np.where(d < EXACT_CLOSE, 0.0, d)


# ---------------------------------------------------------------- orderings and AURC

_HARMONIC = np.zeros(1)


def harmonic(x: np.ndarray) -> np.ndarray:
    """H(k) = 1 + 1/2 + ... + 1/k for integer-valued k >= 0 (H(0) = 0), from a cached table."""
    global _HARMONIC
    k = np.asarray(x).astype(np.int64)
    top = int(k.max()) if k.size else 0
    if top >= len(_HARMONIC):
        n = max(top + 1, 2 * len(_HARMONIC), 1024)
        _HARMONIC = np.r_[0.0, np.cumsum(1.0 / np.arange(1, n, dtype=np.float64))]
    return _HARMONIC[k]


class Ordering:
    """The order in which a signal answers claims (higher confidence first), its exact-tie blocks, and
    optionally a grouping (each group ordered separately, for within-relation values)."""

    def __init__(self, conf: np.ndarray, groups: np.ndarray | None = None):
        conf = np.asarray(conf, np.float64)
        if np.isnan(conf).any():
            raise ValueError("NaN confidence")
        if not len(conf):
            raise ValueError("an ordering of no claims")
        g = np.zeros(len(conf), np.int64) if groups is None else np.asarray(groups, np.int64)
        self.order = np.lexsort((-conf, g))
        c, gg = conf[self.order], g[self.order]
        self.start = np.flatnonzero(np.r_[True, (c[1:] != c[:-1]) | (gg[1:] != gg[:-1])])
        bg = gg[self.start]
        self.group_first = np.flatnonzero(np.r_[True, bg[1:] != bg[:-1]])
        self.groups = bg[self.group_first]
        sizes = np.diff(np.r_[self.group_first, len(bg)])
        self.block_base = np.repeat(self.group_first, sizes)

    def stats(self, err_sorted: np.ndarray, W: np.ndarray, coverages=()) -> dict:
        """AURC per group under integer weights W (b, n) given in sorted order, the groups' total
        weights, and (one group only) the risk at each coverage. err_sorted: (n,) in sorted order."""
        nb = np.add.reduceat(W, self.start, axis=1)
        mb = np.add.reduceat(W * err_sorted, self.start, axis=1)
        bn, bm = np.cumsum(nb, axis=1) - nb, np.cumsum(mb, axis=1) - mb
        C0, M0 = bn - bn[:, self.block_base], bm - bm[:, self.block_base]
        C = C0 + nb
        rho = np.divide(mb, nb, out=np.zeros_like(mb), where=nb > 0)
        term = mb + (M0 - rho * C0) * (harmonic(C) - harmonic(C0))
        num = np.add.reduceat(term, self.group_first, axis=1)
        den = np.add.reduceat(nb, self.group_first, axis=1)
        out = dict(aurc=np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0), weight=den)
        if coverages:
            if len(self.groups) != 1:
                raise ValueError("risk at coverage is defined for one group")
            total, r = den[:, 0], np.arange(len(W))
            if np.any(total <= 0):
                raise ValueError("a resample has total weight 0")
            risk = np.empty((len(W), len(coverages)))
            for i, c in enumerate(coverages):
                x = c * total
                j = (C < x[:, None]).sum(axis=1)          # the block holding the cut
                risk[:, i] = (M0[r, j] + (x - C0[r, j]) * rho[r, j]) / x
            out["risk"] = risk
        return out


def aurc(conf: np.ndarray, err: np.ndarray, weights: np.ndarray | None = None) -> float:
    """AURC = mean over k = 1..W of the expected error share of the k most confident claims, uniformly
    random order inside exact ties; integer weights count as copies."""
    o = Ordering(conf)
    w = np.ones(len(conf)) if weights is None else np.asarray(weights, np.float64)
    return float(o.stats(np.asarray(err, np.float64)[o.order], w[o.order][None])["aurc"][0, 0])


def risk_at(conf: np.ndarray, err: np.ndarray, coverages, weights: np.ndarray | None = None) -> np.ndarray:
    o = Ordering(conf)
    w = np.ones(len(conf)) if weights is None else np.asarray(weights, np.float64)
    return o.stats(np.asarray(err, np.float64)[o.order], w[o.order][None], tuple(coverages))["risk"][0]


def auroc(conf: np.ndarray, correct: np.ndarray) -> float:
    """AUROC of the confidence for "correct" (ties 1/2); NaN if one class is empty."""
    from scipy.stats import rankdata
    correct = np.asarray(correct, bool)
    n1, n0 = int(correct.sum()), int((~correct).sum())
    if not n1 or not n0:
        return float("nan")
    r = rankdata(np.asarray(conf, np.float64))
    return float((r[correct].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pick_grid(values: np.ndarray, xs: np.ndarray = GRID_X) -> dict:
    """The lowest value; exact ties go to the x closest to 0 (T closest to 1 in log10 T), the smaller x
    if two are equally close."""
    values = np.asarray(values, np.float64)
    tied = np.flatnonzero(values == np.nanmin(values))
    i = int(min(tied.tolist(), key=lambda j: (abs(xs[j]), xs[j])))
    return dict(index=i, T=float(10.0 ** xs[i]), log10_T=float(xs[i]), tied=[int(j) for j in tied],
                tie=bool(len(tied) > 1), at_grid_edge=bool(i in (0, len(xs) - 1)))


def nll_curve(logp: np.ndarray, pair_key: np.ndarray, pair_delta: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """Gold-set NLL at each temperature: the mean over the keys that have a gold candidate of
    -log sum_g p(g) = -(log p_top + logsumexp_g(-delta_g / T)), delta_g = s_top - s_g >= 0."""
    pair_key, pair_delta = np.asarray(pair_key), np.asarray(pair_delta, np.float64)
    order = np.argsort(pair_key, kind="stable")
    k, dl = pair_key[order], pair_delta[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    uk, counts = k[starts], np.diff(np.r_[starts, len(k)])
    out = np.empty(len(temps))
    for j, T in enumerate(np.asarray(temps, np.float64).tolist()):
        z = -dl / T
        m = np.maximum.reduceat(z, starts)
        lse = m + np.log(np.add.reduceat(np.exp(z - np.repeat(m, counts)), starts))
        out[j] = float(np.mean(-(logp[uk, j] + lse)))
    return out


# ---------------------------------------------------------------- confidences (higher = answered first)

def defect_confidence(defect: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """A higher defect abstains earlier; uncovered claims abstain first, as one tie block ("No paths");
    exactly-closing claims form one tie block at defect 0."""
    return np.where(np.asarray(covered, bool), 0.0 - closed(defect), -np.inf)


def coverage_first(conf: np.ndarray, covered: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(covered, bool), np.asarray(conf, np.float64), -np.inf)


def lexicographic(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Dense rank of (primary, secondary), higher = larger: equal pairs tie, nothing else does."""
    _, inv = np.unique(np.stack([np.asarray(primary, np.float64), np.asarray(secondary, np.float64)], 1),
                       axis=0, return_inverse=True)
    return inv.reshape(-1).astype(np.float64)


def confidences(v: dict, correct: np.ndarray, dataset: str) -> dict:
    """Every signal's confidence for one seed's claims. v holds the claims' raw values."""
    cov = v["covered"]
    out = dict(MSP_T=v["msp_t"], MSP_1=v["msp_1"], MSP_A=v["msp_a"], SCORE=v["score"],
               D_own=defect_confidence(v["d_own"], cov), COV_MSP=coverage_first(v["msp_t"], cov),
               COV_MSP_A=coverage_first(v["msp_a"], cov),
               ORACLE=np.asarray(correct, np.float64), RANDOM=np.zeros(len(cov)))
    if dataset == "fb15k237":
        out.update(D_hol=defect_confidence(v["d_hol"], cov), NULL_own=defect_confidence(v["null_own"], cov),
                   NULL_g2=defect_confidence(v["null_g2"], cov),
                   RULE=coverage_first(lexicographic(v["rule_max"], v["rule_mean"]), cov),
                   A0=v["A0"], A1=v["A1"], A1_hol=v["A1_hol"], A_rule=v["A_rule"],
                   MIN_own=defect_confidence(v["min_own"], cov), MIN_hol=defect_confidence(v["min_hol"], cov))
    else:
        out["NULL_B"] = defect_confidence(v["null_b"], cov)
    return out


def arm_signals(dataset: str) -> tuple[str, ...]:
    if dataset == "fb15k237":
        return ("MSP_T", "MSP_1", "MSP_A", "SCORE", "D_own", "D_hol", "NULL_own", "NULL_g2", "COV_MSP",
                "COV_MSP_A", "RULE", "A0", "A1", "A1_hol", "A_rule", "MIN_own", "MIN_hol", "ORACLE", "RANDOM")
    return ("MSP_T", "MSP_1", "MSP_A", "SCORE", "D_own", "NULL_B", "COV_MSP", "COV_MSP_A", "ORACLE", "RANDOM")


def arm_contrasts(dataset: str) -> dict:
    """Name -> (A, B): AURC(A) - AURC(B), negative when A gives fewer incorrect claims."""
    null = "NULL_own" if dataset == "fb15k237" else "NULL_B"
    out = dict(delta=("D_own", "MSP_T"), wc=("D_own", "COV_MSP"), no_cycle=("COV_MSP", "MSP_T"),
               nl=("D_own", null), n_null=(null, "MSP_T"), d_own_minus_score=("D_own", "SCORE"),
               msp1_minus_mspt=("MSP_1", "MSP_T"), mspa_minus_mspt=("MSP_A", "MSP_T"),
               delta_a=("D_own", "MSP_A"), wc_a=("D_own", "COV_MSP_A"), no_cycle_a=("COV_MSP_A", "MSP_A"))
    if dataset == "fb15k237":
        out.update(hol_delta=("D_hol", "MSP_T"), hol_wc=("D_hol", "COV_MSP"), hol_nl=("D_hol", "NULL_g2"),
                   null_g2_minus_mspt=("NULL_g2", "MSP_T"), a1_minus_a0=("A1", "A0"),
                   a1hol_minus_a0=("A1_hol", "A0"), arule_minus_a0=("A_rule", "A0"),
                   rule_minus_mspt=("RULE", "MSP_T"), d_own_minus_rule=("D_own", "RULE"),
                   min_own_minus_mspt=("MIN_own", "MSP_T"), min_own_minus_d_own=("MIN_own", "D_own"),
                   min_hol_minus_d_hol=("MIN_hol", "D_hol"))
    return out


def arm_views(dataset: str) -> dict:
    """View -> the contrasts computed in it (None: every contrast)."""
    out = dict(pooled=None, tail=None, head=None, covered=("delta", "nl"), open_world=("delta", "nl"))
    if dataset == "fb15k237":
        out.update(overlap_dropped=("a1_minus_a0", "a1hol_minus_a0", "arule_minus_a0"),
                   within_relation=("delta", "nl"))
    else:
        out["within_relation"] = ("delta", "wc", "nl")
    return out


# ---------------------------------------------------------------- bootstrap

def cluster_draws(G: int, n_boot: int = N_BOOT, chunk: int = BOOT_CHUNK, seed: int = BOOT_SEED):
    """The rows of default_rng(seed).integers(0, G, size=(n_boot, G)), drawn in row chunks."""
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, chunk):
        yield rng.integers(0, G, size=(min(chunk, n_boot - start), G))


def draw_counts(draws: np.ndarray, G: int) -> np.ndarray:
    """counts[b, g]: how often resample b drew cluster g."""
    b = len(draws)
    flat = (np.asarray(draws, np.int64) + np.arange(b)[:, None] * G).ravel()
    return np.bincount(flat, minlength=b * G).reshape(b, G).astype(np.float64)


@dataclass
class Job:
    key: tuple
    columns: np.ndarray            # claim positions in the arm's E arrays, in the ordering's sorted order
    ordering: Ordering
    err_sorted: np.ndarray
    coverages: tuple = ()

    @classmethod
    def make(cls, key, idx, conf, err, groups=None, coverages=()):
        idx = np.asarray(idx, np.int64)
        o = Ordering(np.asarray(conf)[idx], None if groups is None else np.asarray(groups)[idx])
        return cls(key, idx[o.order], o, np.asarray(err, np.float64)[idx][o.order], tuple(coverages))

    def stats(self, W_all: np.ndarray) -> dict:
        return self.ordering.stats(self.err_sorted, W_all[:, self.columns], self.coverages)


def run_jobs(jobs: list[Job], cluster: np.ndarray, G: int, n_boot: int, chunk: int = BOOT_CHUNK, log=print):
    """Point values (every weight 1) and the bootstrap values of every job, on the same draws."""
    cluster = np.asarray(cluster, np.int64)
    point = {j.key: j.stats(np.ones((1, len(cluster)))) for j in jobs}
    parts = {j.key: [] for j in jobs}
    t0, done = time.time(), 0
    for draws in cluster_draws(G, n_boot, chunk):
        W = draw_counts(draws, G)[:, cluster]
        for j in jobs:
            res = j.stats(W)
            if np.any(res["weight"].sum(axis=1) <= 0):
                raise ValueError(f"{j.key}: a resample has total weight 0")
            parts[j.key].append(res)
        done += len(draws)
        if done % 2500 == 0 or done == n_boot:
            log(f"  bootstrap {done}/{n_boot} ({time.time() - t0:.0f} s)")
    boot = {k: {name: np.concatenate([p[name] for p in v]) for name in v[0]} for k, v in parts.items()}
    return point, boot


def weighted_groups(diff: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per row: sum_g w_g d_g / sum_g w_g over the groups with weight."""
    w = np.where(weight > 0, weight, 0.0)
    return np.where(w > 0, diff * w, 0.0).sum(axis=1) / w.sum(axis=1)


def contrast(point: dict, boot: dict, view: str, a: str, b: str, seeds=SEEDS) -> dict:
    """AURC(a) - AURC(b) in a view: per seed, the seed mean, and the 95% percentile CI of the seed mean
    over the resamples (within-relation views: relation-weighted)."""
    per_seed, per_boot = [], []
    for s in seeds:
        pa, pb, ba, bb = point[view, a, s], point[view, b, s], boot[view, a, s], boot[view, b, s]
        if pa["aurc"].shape[1] == 1:
            per_seed.append(float(pa["aurc"][0, 0] - pb["aurc"][0, 0]))
            per_boot.append(ba["aurc"][:, 0] - bb["aurc"][:, 0])
        else:
            per_seed.append(float(weighted_groups(pa["aurc"] - pb["aurc"], pa["weight"])[0]))
            per_boot.append(weighted_groups(ba["aurc"] - bb["aurc"], ba["weight"]))
    mean_boot = np.mean(per_boot, axis=0)
    lo, hi = (float(x) for x in np.percentile(mean_boot, [2.5, 97.5]))
    return dict(a=a, b=b, per_seed=per_seed, mean=float(np.mean(per_seed)), ci95=[lo, hi],
                contains_zero=bool(lo <= 0 <= hi))


def per_group_contrast(point: dict, boot: dict, view: str, a: str, b: str, groups: np.ndarray, seeds=SEEDS) -> dict:
    """Each group's AURC(a) - AURC(b): per seed, seed mean, and CI over the resamples that drew it."""
    out = {}
    for i, g in enumerate(np.asarray(groups).tolist()):
        per_seed = [float(point[view, a, s]["aurc"][0, i] - point[view, b, s]["aurc"][0, i]) for s in seeds]
        w = boot[view, a, seeds[0]]["weight"][:, i]
        mean_boot = np.mean([boot[view, a, s]["aurc"][:, i] - boot[view, b, s]["aurc"][:, i] for s in seeds], axis=0)
        lo, hi = (float(x) for x in np.percentile(mean_boot[w > 0], [2.5, 97.5]))
        out[int(g)] = dict(per_seed=per_seed, mean=float(np.mean(per_seed)), ci95=[lo, hi],
                           contains_zero=bool(lo <= 0 <= hi), n_keys=int(point[view, a, seeds[0]]["weight"][0, i]))
    return out


def risk_contrast(point: dict, boot: dict, a: str, b: str, seeds=SEEDS) -> dict:
    """Risk(a) - risk(b) at each coverage in COVERAGES, pooled: per seed, mean and CI."""
    out = {}
    for i, c in enumerate(COVERAGES):
        per_seed = [float(point["pooled", a, s]["risk"][0, i] - point["pooled", b, s]["risk"][0, i]) for s in seeds]
        mean_boot = np.mean([boot["pooled", a, s]["risk"][:, i] - boot["pooled", b, s]["risk"][:, i] for s in seeds],
                            axis=0)
        lo, hi = (float(x) for x in np.percentile(mean_boot, [2.5, 97.5]))
        out[str(c)] = dict(per_seed=per_seed, mean=float(np.mean(per_seed)), ci95=[lo, hi],
                           contains_zero=bool(lo <= 0 <= hi))
    return out


# ---------------------------------------------------------------- the reading rule

def reading_label(delta: dict, wc: dict, nl: dict, m: float = MIN_EFFECT) -> dict:
    """The note's six labels, checked in order. Each argument: a contrast (per_seed, mean, ci95)."""
    lo, hi = delta["ci95"]
    if lo <= 0 <= hi:
        rule = 1
    elif lo > 0:
        rule = 2
    elif not (wc["ci95"][1] < 0 and nl["ci95"][1] < 0):
        rule = 3
    elif any(d >= 0 for d in delta["per_seed"]) or any(x >= 0 for x in nl["per_seed"]):
        rule = 4
    elif delta["mean"] > -m or nl["mean"] > -m:
        rule = 5
    else:
        rule = 6
    return dict(label=LABELS[rule], rule=rule, m=m, delta_bar=delta["mean"], delta_ci95=delta["ci95"],
                wc_ci95=wc["ci95"], nl=nl["mean"], nl_ci95=nl["ci95"], delta_per_seed=delta["per_seed"],
                nl_per_seed=nl["per_seed"], delta_ci_upper_le_minus_m=bool(hi <= -m),
                nl_ci_upper_le_minus_m=bool(nl["ci95"][1] <= -m))


def relation_mix(delta: dict, nl: dict, wr_delta: dict, wr_nl: dict) -> dict:
    """Carried beside the label, never changing it: is the pooled difference partly relation mix?"""
    a = wr_delta["contains_zero"] and not delta["contains_zero"]
    b = wr_nl["contains_zero"] and not nl["contains_zero"]
    return dict(partly_relation_mix=bool(a or b), within_relation_delta_ci_contains_0_while_pooled_does_not=bool(a),
                within_relation_nl_ci_contains_0_while_pooled_does_not=bool(b),
                text=("the pooled difference, gain or loss, is partly relation mix" if (a or b) else None))


# ---------------------------------------------------------------- labels for E

def dry_run_labels(triples_by_seed: list[np.ndarray], seed: int = DRY_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded random labels for the dry run: one Bernoulli(0.5) per distinct claimed triple (sorted by
    h, r, t), shared by every seed and key that claims it; open-world = it AND a second Bernoulli(0.5)."""
    allt = np.concatenate([np.asarray(t, np.int64) for t in triples_by_seed])
    uniq, inv = np.unique(allt, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    rng = np.random.default_rng(seed)
    label = rng.random(len(uniq)) < 0.5
    open_world = label & (rng.random(len(uniq)) < 0.5)
    out, start = [], 0
    for t in triples_by_seed:
        part = inv[start:start + len(t)]
        out.append((label[part], open_world[part]))
        start += len(t)
    return out


# ---------------------------------------------------------------- stage files and guards

def out_dir(args) -> Path:
    d = Path(args.out) / args.dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_path(args, stage: str) -> Path:
    return out_dir(args) / f"{stage}{stage_suffix(args.limit, args.allow_dirty)}.npz"


def stage_provenance(args, stage: str, code: dict, **extra) -> dict:
    return dict(stage=stage, dataset=args.dataset, limit=int(args.limit or 0), code=code,
                script_sha256=records.text_sha256(Path(__file__)), versions=gate.versions(),
                created=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)


def read_stage(path: Path) -> tuple[dict, dict]:
    if not path.exists():
        raise SystemExit(f"{rel_path(path)} is missing: run the earlier stage first")
    z = np.load(path)
    return {k: z[k] for k in z.files if k != "provenance"}, json.loads(str(z["provenance"]))


def check_record_allowed(args, code: dict, provs: list[dict], dry: dict | None, targets: list[Path],
                         stage_sha: dict) -> None:
    """The record reads E labels once: a full run, clean, every stage at HEAD, after a full dry run made
    from the same claims and signals files. Called before any E gold set is formed."""
    head = code["commit"]
    problems = []
    if args.limit or args.allow_dirty or code["dirty"]:
        problems.append("the record needs a full run (no --limit) on a clean tree")
    if args.n_boot != N_BOOT:
        problems.append(f"the record uses {N_BOOT} resamples")
    for p in provs:
        c = p["code"]
        if p.get("limit") or c.get("dirty") or c.get("allow_dirty") or c.get("commit") != head:
            problems.append(f"`{p['stage']}` was not a full clean run at HEAD ({str(c.get('commit'))[:7]})")
    if dry is None:
        problems.append("no full dry run (evaluate --dry-run) at HEAD")
    else:
        c = dry["code"]
        if dry.get("limit") or c.get("dirty") or c.get("allow_dirty") or c.get("commit") != head \
                or dry.get("n_boot") != N_BOOT:
            problems.append("the dry run was not a full clean run at HEAD")
        if any(dry.get(stage, {}).get("sha256") != sha for stage, sha in stage_sha.items()):
            problems.append("the dry run was made from other claims or signals files")
    for t in targets:
        if t.exists():
            problems.append(f"{rel_path(t)} exists: the record is written once")
    if problems:
        raise SystemExit("record refused (no E label was read): " + "; ".join(problems))


# ---------------------------------------------------------------- claims

def cmd_claims(args, log=print) -> None:
    code = records.code_state(args.allow_dirty)
    arm = load_arm(args)
    NE, NR = arm["num_entities"], arm["num_relations"]
    keys = make_keys(arm["held"], arm["priority"], arm["held_split"], NR)
    counts = key_counts(keys, arm["held"], arm["held_split"], NR)
    check_expected(args.dataset, counts)
    keys = limit_keys(keys, args.limit)
    log(f"{args.dataset}: {len(keys['anchor'])} keys ({counts})")
    excl = Exclusions(keys, arm["train"], NE, NR, linked=args.dataset == "fb15k237")
    temps = grid_temperatures()
    arrays = {f"keys/{k}": v for k, v in keys.items()}
    models, tied = {}, {}
    for s, m in answerer_models(args, arm).items():
        log(f"seed {s}: {m['source']}")
        c = make_claims(keys, m["scorers"], excl, temps, args.batch, log)
        for k, v in c.items():
            arrays[f"{k}{s}"] = v
        models[s] = dict(source=m["source"], weights_sha256=m["weights_sha256"])
        if args.dataset == "fb15k237":
            models[s].update(dim=m["config"]["dim"], gamma=m["config"]["gamma"])
        half = keys["half"]
        tied[s] = dict(C=int((c["n_tied"][half == 0] > 1).sum()), E=int((c["n_tied"][half == 1] > 1).sum()))
    target = stage_path(args, "claims")
    if len(arm["relation_names"]) != NR:
        raise ValueError("one relation name per relation id is needed")
    gate.save_npz(target, arrays, jsonable(stage_provenance(
        args, "claims", code, data=arm["data"], models=models, grid_x=GRID_X, key_counts=counts,
        keys_with_tied_top=tied, n_keys=len(keys["anchor"]), relation_names=list(arm["relation_names"]))))
    log(f"wrote {rel_path(target)}")


# ---------------------------------------------------------------- signals

def rescored_gold(keys: dict, claims: dict, s: int, scorers, excl: Exclusions, rows: np.ndarray, ents: np.ndarray,
                  batch: int) -> tuple[np.ndarray, np.ndarray]:
    """For the keys given (C keys only): rescore every entity, check that the claim and its score are
    reproduced, and return (key, delta_g = s_top - s_g) for every gold answer g that is a candidate."""
    pk, pd = [], []
    ptr = np.searchsorted(rows, np.arange(len(keys["anchor"]) + 1))
    for d in (0, 1):
        sel_all = np.flatnonzero(keys["direction"] == d)
        for b in range(0, len(sel_all), batch):
            sel = sel_all[b:b + batch]
            sc = np.where(excl.mask(sel), -np.inf,
                          score_rows(scorers, d, keys["anchor"][sel], keys["relation"][sel]))
            top = np.argmax(sc, axis=1)
            best = sc[np.arange(len(sel)), top]
            if not (np.array_equal(top, claims[f"claim{s}"][sel]) and np.array_equal(best, claims[f"score{s}"][sel])):
                raise RuntimeError(f"seed {s}: rescoring C keys does not reproduce the stored claims")
            for i, k in enumerate(sel.tolist()):
                g = ents[ptr[k]:ptr[k + 1]]
                sg = sc[i, g]
                ok = np.isfinite(sg)
                pk.append(np.full(int(ok.sum()), k))
                pd.append(best[i] - sg[ok])
    return np.concatenate(pk).astype(np.int64), np.concatenate(pd)


def cmd_signals(args, log=print) -> None:
    import torch
    code = records.code_state(args.allow_dirty)
    claims_path = stage_path(args, "claims")
    Z, cprov = read_stage(claims_path)
    if cprov["dataset"] != args.dataset or cprov["limit"] != int(args.limit or 0):
        raise SystemExit("the claims file was made for another dataset or limit")
    arm = load_arm(args)
    if jsonable(arm["data"]) != cprov["data"]:
        raise SystemExit("the data differ from the ones the claims were made from")
    fb = args.dataset == "fb15k237"
    NE, NR, train = arm["num_entities"], arm["num_relations"], arm["train"]
    keys = {k.split("/", 1)[1]: v for k, v in Z.items() if k.startswith("keys/")}
    Ci = np.flatnonzero(keys["half"] == 0)
    temps = grid_temperatures()
    t0 = time.time()

    # C labels: a claim is correct if it is one of the key's held-out answers (either half)
    ckeys = subset_keys(keys, Ci)
    rows, ents = answer_pairs(ckeys["anchor"], ckeys["relation"], ckeys["direction"], arm["held"], NE, NR)
    excl_c = Exclusions(ckeys, train, NE, NR, linked=fb)
    correct_c = {s: is_answer(rows, ents, Z[f"claim{s}"][Ci], NE) for s in SEEDS}
    c_info = dict(n_keys=int(len(Ci)), **gold_summary(rows, ents, ckeys["anchor"], excl_c),
                  anchor_only_expected=EXPECTED_ANCHOR_ONLY.get(args.dataset, {}).get("C"),
                  correct_share={s: float(correct_c[s].mean()) for s in SEEDS})
    log(f"C labels read ({time.time() - t0:.0f} s): {c_info}")

    # temperatures, per seed: NLL (C keys with a gold candidate) and AURC (all C claims)
    models = answerer_models(args, arm)
    temperatures = {}
    for s in SEEDS:
        if models[s]["weights_sha256"] != cprov["models"][str(s)]["weights_sha256"]:
            raise SystemExit(f"seed {s}: the model differs from the one that made the claims")
        pk, pdelta = rescored_gold(ckeys, {f"claim{s}": Z[f"claim{s}"][Ci], f"score{s}": Z[f"score{s}"][Ci]}, s,
                                   models[s]["scorers"], excl_c, rows, ents, args.batch)
        logp_c = Z[f"logp{s}"][Ci]
        nll = nll_curve(logp_c, pk, pdelta, temps)
        err = (~correct_c[s]).astype(np.float64)
        aurcs = np.array([aurc(logp_c[:, j], err) for j in range(len(temps))])
        n_fit = int(len(np.unique(pk)))
        temperatures[s] = dict(nll=dict(**pick_grid(nll), curve=nll, n_keys=n_fit, n_left_out=int(len(Ci) - n_fit)),
                               aurc=dict(**pick_grid(aurcs), curve=aurcs))
        log(f"seed {s}: T_s = {temperatures[s]['nll']['T']:.4g} (NLL), T_A = {temperatures[s]['aurc']['T']:.4g} "
            f"(AURC on C) ({time.time() - t0:.0f} s)")

    # distinct claim triples, their paths from the training graph, and their structure
    tri = {s: claim_triples(keys, Z[f"claim{s}"]) for s in SEEDS}
    U, inv = np.unique(np.concatenate([tri[s] for s in SEEDS]), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    arrays = {f"claim_u{s}": inv[i * len(keys["anchor"]):(i + 1) * len(keys["anchor"])] for i, s in enumerate(SEEDS)}
    graph = TrainGraph.from_training(train, NE)
    counts = count_paths(graph, U)
    paths = claim_paths(graph, U, NE)
    check_no_leakage(paths, train, arm["held"])
    if fb and counts[:, 0].any():
        raise RuntimeError("a filtered FB15k-237 claim has a direct training edge (n1 > 0)")
    struct = structure_features(U, counts, paths, graph.degree())
    covered = struct["covered"] > 0
    steps = steps_from_codes(paths, train[:, 1], NR)
    null_g2, cov2 = triple_holonomy(rotation_table(null_rotations(NR)), U[:, 1], steps)
    if not np.array_equal(cov2, covered):
        raise RuntimeError("null holonomy coverage differs from the path counts")
    struct["null_holonomy"] = null_g2
    arrays.update({"U": U, "U/counts": counts, "U/paths": paths, "U/covered": covered, "U/null_g2": null_g2})
    arrays.update({f"U/struct/{k}": v for k, v in struct.items()})
    log(f"{len(U)} distinct claims, {covered.mean():.4f} covered ({time.time() - t0:.0f} s)")

    # defects: the answerer's own rotations, the matched nulls, and (FB15k-237) the holonomy runs
    sources = {}
    if fb:
        rot = sec.baseline_tables(Path(args.runs), "fb15k237", "rotate")
        hol = sec.holonomy_model_tables(Path(args.runs), "fb15k237")
        dims = {cprov["models"][str(s)]["dim"] for s in SEEDS}
        if len(dims) != 1:
            raise RuntimeError("the RotatE runs differ in dimension")
        null_own = defect_mean_min(rotation_table(null_phase_rotations(NR, dims.pop())), U[:, 1], steps)
        arrays["U/null_own"] = null_own["mean"]
        for s in SEEDS:
            d_own = defect_mean_min(rot[s][0], U[:, 1], steps)
            d_hol = defect_mean_min(hol[s][0], U[:, 1], steps)
            arrays.update({f"U/d_own{s}": d_own["mean"], f"U/min_own{s}": d_own["min"],
                           f"U/d_hol{s}": d_hol["mean"], f"U/min_hol{s}": d_hol["min"]})
            sources[s] = dict(rotate=rel_path(rot[s][1]), holonomy=rel_path(hol[s][1]),
                              holonomy_weights_sha256=gate.sha256(Path(f"{hol[s][1]}_best.pt")))
            log(f"seed {s}: D_own, D_hol ({time.time() - t0:.0f} s)")
    else:
        for s in SEEDS:
            d_own = defect_mean_min(models[s]["table"], U[:, 1], steps)
            arrays[f"U/d_own{s}"] = d_own["mean"]
        log(f"D_own ({time.time() - t0:.0f} s)")

    # S3's typed path rules (FB15k-237), from training only
    s3 = None
    if fb:
        cache = Path(args.s3_cache)
        edges = sec.estimation_set(train, NR)
        est, source = None, "rebuilt from scratch"
        if cache.exists():
            z = np.load(cache)
            if np.array_equal(z["edges"], edges):
                cand = {k: z[k] for k in ("edges", "pos", "neg", "fallback", "pos_paths", "neg_paths")}
                tk, tc, seen = sec.rules_from_estimation(cand, train, NR)
                if (len(tk), seen) == S3_PAIRS:
                    est, source = cand, "S3's cached estimation set"
        if est is None:
            est = sec.build_estimation(dict(train=train, num_relations=NR, num_entities=NE))
            tk, tc, seen = sec.rules_from_estimation(est, train, NR)
        rules = sec.rule_features(sec.pattern_keys(paths, train[:, 1], NR), U[:, 1], tk, tc, NR)
        arrays.update({f"U/{k}": v for k, v in rules.items()})
        s3 = dict(source=source, pairs_rated=int(len(tk)), pairs_seen=int(seen), expected=list(S3_PAIRS),
                  reproduces_s3=bool((len(tk), seen) == S3_PAIRS))
        log(f"rules: {s3} ({time.time() - t0:.0f} s)")

    # combiners (FB15k-237), fitted per seed on C claims with label = correct
    combiners = {}
    if fb:
        for s in SEEDS:
            u = arrays[f"claim_u{s}"]
            cols = {k: struct[k][u] for k in STRUCTURE}
            cols.update(msp=Z[f"logp{s}"][:, temperatures[s]["nll"]["index"]], score=Z[f"score{s}"],
                        d_own=closed(arrays[f"U/d_own{s}"])[u], d_hol=closed(arrays[f"U/d_hol{s}"])[u],
                        **{k: arrays[f"U/{k}"][u] for k in RULE_COLUMNS})
            base = STRUCTURE + ("msp", "score")
            combiners[s] = {}
            for name, names in (("A0", base), ("A1", base + ("d_own",)), ("A1_hol", base + ("d_hol",)),
                                ("A_rule", base + RULE_COLUMNS)):
                X = feature_matrix(cols, names)
                comb = fit_combiner(X[Ci], correct_c[s].astype(np.float64), names)
                arrays[f"comb/{name}/{s}"] = comb.decision(X)
                combiners[s][name] = comb.to_dict()
        log(f"combiners fitted ({time.time() - t0:.0f} s)")

    for s in SEEDS:
        arrays[f"c_correct{s}"] = correct_c[s]
    target = stage_path(args, "signals")
    gate.save_npz(target, arrays, jsonable(stage_provenance(
        args, "signals", code, claims_file=rel_path(claims_path), claims_sha256=gate.sha256(claims_path),
        data=arm["data"], c_labels=c_info, temperatures=temperatures, n_distinct_claims=len(U),
        covered_share=float(covered.mean()), rules=s3, combiners=combiners, defect_sources=sources,
        torch_threads=torch.get_num_threads())))
    log(f"wrote {rel_path(target)} ({time.time() - t0:.0f} s)")


# ---------------------------------------------------------------- evaluate

def seed_values(Z: dict, S: dict, sprov: dict, s: int, idx: np.ndarray, dataset: str) -> dict:
    """Raw per-claim values of seed s for the keys idx."""
    t = sprov["temperatures"][str(s)]
    u = S[f"claim_u{s}"][idx]
    logp = Z[f"logp{s}"][idx]
    v = dict(msp_t=logp[:, t["nll"]["index"]], msp_1=logp[:, T_ONE], msp_a=logp[:, t["aurc"]["index"]],
             score=Z[f"score{s}"][idx], covered=S["U/covered"][u], d_own=S[f"U/d_own{s}"][u],
             triples=S["U"][u])
    if dataset == "fb15k237":
        v.update(d_hol=S[f"U/d_hol{s}"][u], null_own=S["U/null_own"][u], null_g2=S["U/null_g2"][u],
                 min_own=S[f"U/min_own{s}"][u], min_hol=S[f"U/min_hol{s}"][u],
                 rule_max=S["U/rule_max"][u], rule_mean=S["U/rule_mean"][u],
                 **{name: S[f"comb/{name}/{s}"][idx] for name in ("A0", "A1", "A1_hol", "A_rule")})
    else:
        v["null_b"] = S["U/null_g2"][u]
    return v


def signal_table(point: dict, confs: dict, labels: dict, signals, defect_like, values: dict) -> dict:
    out = {}
    for name in signals:
        per = {}
        for s in SEEDS:
            p = point["pooled", name, s]
            per[s] = dict(aurc=float(p["aurc"][0, 0]),
                          aurc_minus_oracle=float(p["aurc"][0, 0] - point["pooled", "ORACLE", s]["aurc"][0, 0]),
                          auroc_correct=auroc(confs[s][name], labels[s]),
                          risk_at={str(c): float(x) for c, x in zip(COVERAGES, p["risk"][0])})
            if name in defect_like:
                raw = values[s][defect_like[name]]
                cov = values[s]["covered"]
                per[s]["exactly_closing_share"] = float((cov & (raw < EXACT_CLOSE)).mean())
                per[s]["uncovered_share"] = float((~cov).mean())
        out[name] = dict(per_seed=per, mean_aurc=float(np.mean([per[s]["aurc"] for s in SEEDS])))
    return out


def figure_signals(fb: bool) -> list[str]:
    """Plot order: a line that can coincide with an earlier one (COV_MSP with MSP_T, the null with D_own)
    comes after it and is drawn broken, so the solid line shows through."""
    return [x for x in ("MSP_T", "D_own", "NULL_own" if fb else "NULL_B", "SCORE", "COV_MSP",
                        "D_hol" if fb else None, "ORACLE", "RANDOM") if x]


FIGURE_STYLE = {"COV_MSP": dict(ls=":", lw=2.0), "NULL_own": dict(ls="--"), "NULL_B": dict(ls="--"),
                "ORACLE": dict(ls="-.", lw=1.0), "RANDOM": dict(ls="-.", lw=1.0)}


def line_style(name: str) -> dict:
    return {"ls": "-", "lw": 1.4, **FIGURE_STYLE.get(name, {})}


def write_figure(path: Path, curves: dict, title: str, names) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = np.array(CURVE_COVERAGES)
    for name in names:
        ax.plot(xs, curves[name]["seed_mean"], label=name, **line_style(name))
    ax.set_xlabel("coverage (share of E claims answered)")
    ax.set_ylabel("risk (incorrect share of answered claims)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)


def cmd_evaluate(args, log=print) -> None:
    code = records.code_state(args.allow_dirty)
    fb = args.dataset == "fb15k237"
    claims_path, signals_path = stage_path(args, "claims"), stage_path(args, "signals")
    Z, cprov = read_stage(claims_path)
    if "relation_names" not in cprov:
        raise SystemExit(f"{rel_path(claims_path)} has no relation names: rerun `claims` with this code")
    S, sprov = read_stage(signals_path)
    if sprov["claims_sha256"] != gate.sha256(claims_path):
        raise SystemExit("the signals were made from another claims file")
    record = not args.dry_run
    suffix = stage_suffix(args.limit, args.allow_dirty)
    if record:
        res_dir = Path(args.results) / args.dataset
        targets = [res_dir / "preview.json", res_dir / "preview_curves.json", res_dir / "preview.png"]
        dry_path = out_dir(args) / "evaluate_dryrun.json"
        dry = json.loads(dry_path.read_text(encoding="utf-8"))["provenance"] if dry_path.exists() else None
        check_record_allowed(args, code, [cprov, sprov], dry, targets,
                             dict(claims=gate.sha256(claims_path), signals=gate.sha256(signals_path)))
    else:
        boot = "" if args.n_boot == N_BOOT else f"_boot{args.n_boot}"    # never replaces the full dry run
        targets = [out_dir(args) / f"evaluate_dryrun{suffix}{boot}{ext}" for ext in (".json", "_curves.json", ".png")]
    keys = {k.split("/", 1)[1]: v for k, v in Z.items() if k.startswith("keys/")}
    Ei = np.flatnonzero(keys["half"] == 1)
    Ci = np.flatnonzero(keys["half"] == 0)
    ekeys = subset_keys(keys, Ei)
    nE = len(Ei)
    values = {s: seed_values(Z, S, sprov, s, Ei, args.dataset) for s in SEEDS}
    t0 = time.time()

    # E labels: seeded random ones (dry run), or the held-out answers (the record, read here first)
    extra = {}
    if args.dry_run:
        labs = dry_run_labels([values[s]["triples"] for s in SEEDS])
        correct = {s: labs[i][0] for i, s in enumerate(SEEDS)}
        open_world = {s: labs[i][1] for i, s in enumerate(SEEDS)}
        label_kind = "dry run: seeded random labels; E's gold sets were not read"
    else:
        arm = load_arm(args)
        if jsonable(arm["data"]) != cprov["data"]:
            raise SystemExit("the data differ from the ones the claims were made from")
        NE, NR = arm["num_entities"], arm["num_relations"]
        rows, ents = answer_pairs(ekeys["anchor"], ekeys["relation"], ekeys["direction"], arm["held"], NE, NR)
        held_e = arm["held"][arm["held_split"] == 1]
        rows2, ents2 = answer_pairs(ekeys["anchor"], ekeys["relation"], ekeys["direction"], held_e, NE, NR)
        held_c = arm["held"][arm["held_split"] == 0]
        rows3, ents3 = answer_pairs(ekeys["anchor"], ekeys["relation"], ekeys["direction"], held_c, NE, NR)
        correct = {s: is_answer(rows, ents, Z[f"claim{s}"][Ei], NE) for s in SEEDS}
        open_world = {s: is_answer(rows2, ents2, Z[f"claim{s}"][Ei], NE) for s in SEEDS}
        excl_e = Exclusions(ekeys, arm["train"], NE, NR, linked=fb)
        c_side_triples = claim_triples(subset_keys(ekeys, rows3), ents3)
        extra = dict(**gold_summary(rows, ents, ekeys["anchor"], excl_e),
                     anchor_only_expected=EXPECTED_ANCHOR_ONLY.get(args.dataset, {}).get("E"),
                     keys_with_c_side_answers=dict(tail=int(len(np.unique(rows3[ekeys["direction"][rows3] == 0]))),
                                                   head=int(len(np.unique(rows3[ekeys["direction"][rows3] == 1])))),
                     c_side_label_triples=int(len(np.unique(c_side_triples, axis=0))),
                     c_side_key_answer_pairs=int(len(rows3)),
                     open_world_flipped={s: int((correct[s] & ~open_world[s]).sum()) for s in SEEDS})
        label_kind = "held-out answers of each E key (either half); open world: the E-side split's answers only"
    log(f"E labels ({label_kind}) ({time.time() - t0:.0f} s)")

    # every signal's confidence on E, per seed
    confs = {s: confidences(values[s], correct[s], args.dataset) for s in SEEDS}
    signals = arm_signals(args.dataset)
    contrasts = arm_contrasts(args.dataset)
    views = arm_views(args.dataset)
    relation = ekeys["relation"]
    if fb:
        _, cluster = np.unique(relation, return_inverse=True)
    else:
        _, cluster = np.unique(ekeys["anchor"], return_inverse=True)
    cluster = cluster.reshape(-1)
    G = int(cluster.max()) + 1
    overlap = {}                       # per seed: E claims whose triple is also one of run s's C claims
    for s in SEEDS:
        c_tri = claim_triples(subset_keys(keys, Ci), Z[f"claim{s}"][Ci])
        e_tri = values[s]["triples"]
        big = int(max(c_tri.max(), e_tri.max())) + 1
        overlap[s] = np.isin(triple_codes(e_tri, big, big), triple_codes(c_tri, big, big))

    jobs, all_idx = [], np.arange(nE)
    needed = {}
    for view, names in views.items():
        sel = names if names is not None else tuple(contrasts)
        needed[view] = sorted({x for c in sel for x in contrasts[c]} | (set(signals) if view == "pooled" else set()))
    for s in SEEDS:
        err = 1.0 - correct[s].astype(np.float64)
        err_ow = 1.0 - open_world[s].astype(np.float64)
        subsets = dict(pooled=all_idx, tail=np.flatnonzero(ekeys["direction"] == 0),
                       head=np.flatnonzero(ekeys["direction"] == 1),
                       covered=np.flatnonzero(values[s]["covered"]), open_world=all_idx,
                       overlap_dropped=np.flatnonzero(~overlap[s]), within_relation=all_idx)
        for view in views:
            for name in needed[view]:
                jobs.append(Job.make((view, name, s), subsets[view], confs[s][name],
                                     err_ow if view == "open_world" else err,
                                     groups=relation if view == "within_relation" else None,
                                     coverages=COVERAGES if view == "pooled" else ()))
    log(f"{len(jobs)} orderings, {G} clusters, {args.n_boot} resamples")
    point, boot = run_jobs(jobs, cluster, G, args.n_boot, args.chunk, log)

    # contrasts and labels
    res_contrasts = {view: {c: contrast(point, boot, view, *contrasts[c])
                            for c in (names if names is not None else contrasts)} for view, names in views.items()}
    pooled = res_contrasts["pooled"]
    primary = reading_label(pooled["delta"], pooled["wc"], pooled["nl"])
    wr = res_contrasts["within_relation"]
    primary["relation_mix"] = relation_mix(pooled["delta"], pooled["nl"], wr["delta"], wr["nl"])
    secondary = {}
    if fb:
        secondary["D_hol"] = reading_label(pooled["hol_delta"], pooled["hol_wc"], pooled["hol_nl"])
        secondary["D_own_vs_MSP_A"] = reading_label(pooled["delta_a"], pooled["wc_a"], pooled["nl"])
    else:
        secondary["within_relation"] = reading_label(wr["delta"], wr["wc"], wr["nl"])
    primary["secondary"] = not fb                  # every label of the MetaQA arm is secondary (the note)
    for lab in secondary.values():
        lab["secondary"] = True
    oracle = {s: point["pooled", "ORACLE", s]["aurc"][0, 0] for s in SEEDS}
    a_msp = {s: point["pooled", "MSP_T", s]["aurc"][0, 0] for s in SEEDS}
    a_def = {s: point["pooled", "D_own", s]["aurc"][0, 0] for s in SEEDS}
    headroom = dict(per_seed=[float((a_msp[s] - a_def[s]) / (a_msp[s] - oracle[s])) for s in SEEDS],
                    of_seed_means=float((np.mean(list(a_msp.values())) - np.mean(list(a_def.values())))
                                        / (np.mean(list(a_msp.values())) - np.mean(list(oracle.values())))))
    defect_like = {"D_own": "d_own", "MIN_own": "min_own", "D_hol": "d_hol", "MIN_hol": "min_hol",
                   "NULL_own": "null_own", "NULL_g2": "null_g2", "NULL_B": "null_b"}
    table = signal_table(point, confs, correct, signals, {k: v for k, v in defect_like.items() if k in signals},
                         values)
    logp0 = {s: dict(E=[float(x) for x in (Z[f"logp{s}"][Ei] == 0).mean(axis=0)],
                     C=[float(x) for x in (Z[f"logp{s}"][Ci] == 0).mean(axis=0)]) for s in SEEDS}
    curves = {}
    for name in signals:
        per = {s: risk_at(confs[s][name], 1.0 - correct[s].astype(np.float64), CURVE_COVERAGES) for s in SEEDS}
        curves[name] = dict(per_seed={s: per[s].tolist() for s in SEEDS},
                            seed_mean=np.mean([per[s] for s in SEEDS], axis=0).tolist())
    out = dict(
        kind=("abstention preview, notes/protocol.md seventeenth note of 2026-12-06 (plan, Week 7); "
              "decides nothing" + ("; DRY RUN with random E labels, not a result" if args.dry_run else "")),
        dataset=args.dataset, dry_run=bool(args.dry_run), labels=label_kind,
        arm=("primary arm: `label` is the preview's primary label" if fb else
             "secondary arm: every label here is secondary, and the pooled `label` is read only beside "
             "secondary_labels.within_relation"),
        label=primary, secondary_labels=secondary, headroom_closed=headroom,
        contrasts=res_contrasts, risk_difference_d_own_minus_msp_t=risk_contrast(point, boot, "D_own", "MSP_T"),
        signals=table, log_p_exactly_0_share_per_grid_T=logp0, grid_x=GRID_X.tolist(),
        temperatures=sprov["temperatures"], c_labels=sprov["c_labels"], e_labels=extra,
        counts=dict(n_E_keys=int(nE), n_clusters=G, cluster_unit="relation" if fb else "anchor entity",
                    key_counts=cprov["key_counts"], keys_with_tied_top=cprov["keys_with_tied_top"],
                    overlap_drop_set={s: int(overlap[s].sum()) for s in SEEDS},
                    E_correct_share={s: float(correct[s].mean()) for s in SEEDS},
                    E_covered_share={s: float(values[s]["covered"].mean()) for s in SEEDS}),
        bootstrap=dict(n_boot=int(args.n_boot), seed=BOOT_SEED, ci="95% percentile of the seed mean"),
        gaps_to_g4=GAPS,
        provenance=dict(code=code, script_sha256=records.text_sha256(Path(__file__)), limit=int(args.limit or 0),
                        n_boot=int(args.n_boot), claims=dict(file=rel_path(claims_path), sha256=gate.sha256(claims_path),
                                                             provenance=cprov),
                        signals=dict(file=rel_path(signals_path), sha256=gate.sha256(signals_path),
                                     provenance={k: v for k, v in sprov.items() if k not in ("temperatures", "c_labels")}),
                        versions=gate.versions(), created=time.strftime("%Y-%m-%d %H:%M:%S")))
    if not fb:
        out["per_relation"] = dict(delta=per_group_contrast(point, boot, "within_relation", "D_own", "MSP_T",
                                                            np.unique(relation)),
                                   nl=per_group_contrast(point, boot, "within_relation", "D_own", "NULL_B",
                                                         np.unique(relation)),
                                   relation_names={int(g): cprov["relation_names"][int(g)]
                                                   for g in np.unique(relation)})
    curve_doc = dict(dataset=args.dataset, dry_run=bool(args.dry_run), coverages=list(CURVE_COVERAGES),
                     curves=curves, note="risk at each coverage on E (pooled), exact ties in expectation")
    if record:
        records.check_recordable(code, int(args.limit or 0), records.git("rev-parse", "HEAD"))
        records.write_once(targets[0], jsonable(out))
        records.write_once(targets[1], jsonable(curve_doc))
    else:
        records.write_json(targets[0], jsonable(out))
        records.write_json(targets[1], jsonable(curve_doc))
    write_figure(targets[2], curves, f"{args.dataset}: risk-coverage on E, seed means"
                 + (" (DRY RUN, random labels)" if args.dry_run else ""), figure_signals(fb))
    log(f"{args.dataset}: {primary['label']} (delta-bar {primary['delta_bar']:+.5f}, CI "
        f"{primary['delta_ci95'][0]:+.5f} .. {primary['delta_ci95'][1]:+.5f}); wrote {rel_path(targets[0])}")


# ---------------------------------------------------------------- main

def main(argv=None) -> None:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False   # strict FP32
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["claims", "signals", "evaluate"])
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--dry-run", action="store_true", help="evaluate: seeded random E labels; E gold is not read")
    ap.add_argument("--limit", type=int, default=0, help="first N keys per direction and half (never a record)")
    ap.add_argument("--allow-dirty", action="store_true", help="run on uncommitted code (never a record)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--chunk", type=int, default=BOOT_CHUNK)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--runs", default=str(ROOT / "runs/g2"))
    ap.add_argument("--saved-g2", default=str(ROOT / "saved/g2"))
    ap.add_argument("--s3-cache", default=str(ROOT / "runs/g2secondary/fb15k237/s3_estimation.npz"))
    ap.add_argument("--kb", default=str(ROOT / "data/metaqa/kb.txt"))
    ap.add_argument("--saved-metaqa", default=str(ROOT / "saved/metaqa"))
    ap.add_argument("--bakeoff", default=str(ROOT / "runs/bakeoff"))
    ap.add_argument("--decision", default=str(ROOT / "results/phase3/bakeoff/decision.json"))
    ap.add_argument("--out", default=str(ROOT / "runs/abstention"))
    ap.add_argument("--results", default=str(ROOT / "results/abstention"))
    args = ap.parse_args(argv)
    if args.dry_run and args.command != "evaluate":
        ap.error("--dry-run belongs to evaluate")
    {"claims": cmd_claims, "signals": cmd_signals, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
