"""Tests for experiments/abstention_preview.py (notes/protocol.md, seventeenth note of 2026-12-06).

Synthetic data only: no FB15k-237, WN18RR or MetaQA file is read here.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rtvm.g2data import TrainGraph, sample_paths
from rtvm.g2gate import null_rotations, rotation_table, triple_holonomy
from rtvm.holonomy_model import cycle_defect, path_transport

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)


def _module():
    spec = importlib.util.spec_from_file_location("abstention_preview", ROOT / "experiments" / "abstention_preview.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                   # dataclasses look the module up while it loads
    spec.loader.exec_module(mod)
    return mod


AP = _module()


# ---------------------------------------------------------------- brute-force references

def brute_aurc(conf, err):
    """Mean over every order of the claims (ties broken by that order) of mean_k errors(top k) / k."""
    conf, err = np.asarray(conf, float), np.asarray(err, float)
    vals = []
    for perm in itertools.permutations(range(len(conf))):
        p = np.array(perm)
        o = p[np.argsort(-conf[p], kind="stable")]
        vals.append((np.cumsum(err[o]) / np.arange(1, len(o) + 1)).mean())
    return float(np.mean(vals))


def brute_risk(conf, err, c):
    """Expected error share of the first c * n units, the straddling claim pro rata, over all tie orders."""
    conf, err = np.asarray(conf, float), np.asarray(err, float)
    n, vals = len(conf), []
    x = c * n
    for perm in itertools.permutations(range(n)):
        p = np.array(perm)
        o = p[np.argsort(-conf[p], kind="stable")]
        fl = int(np.floor(x))
        e = err[o[:fl]].sum() + ((x - fl) * err[o[fl]] if fl < n else 0.0)
        vals.append(e / x)
    return float(np.mean(vals))


# ---------------------------------------------------------------- grid, keys, answers, candidates

def test_grid_has_t_one_exactly_and_81_values():
    assert len(AP.GRID_X) == 81 and AP.GRID_X[0] == -2.0 and AP.GRID_X[-1] == 2.0
    assert AP.GRID_X[AP.T_ONE] == 0.0 and AP.grid_temperatures()[AP.T_ONE] == 1.0


def test_make_keys_take_the_half_of_the_first_row_by_priority():
    held = np.array([[0, 0, 1], [0, 0, 2], [3, 1, 2], [0, 0, 5], [4, 0, 2]])
    split = np.array([1, 0, 0, 1, 1])
    keys = AP.make_keys(held, np.arange(5), split, num_relations=2)
    # tail keys (0,0,?) rows 0,1,3 -> first row 0 -> half 1; (3,1,?) -> row 2; (4,0,?) -> row 4
    tail = keys["direction"] == 0
    assert keys["anchor"][tail].tolist() == [0, 3, 4] and keys["relation"][tail].tolist() == [0, 1, 0]
    assert keys["half"][tail].tolist() == [1, 0, 1] and keys["first_row"][tail].tolist() == [0, 2, 4]
    # head keys (?,0,1), (?,0,2) rows 1,4 -> row 1, (?,1,2) row 2, (?,0,5) row 3; sorted by t * R + r
    head = ~tail
    assert keys["anchor"][head].tolist() == [1, 2, 2, 5] and keys["relation"][head].tolist() == [0, 0, 1, 0]
    assert keys["first_row"][head].tolist() == [0, 1, 2, 3]
    # with another priority, the (0, 0, ?) key's first row is row 3 (half 1) or row 1 (half 0)
    pri = np.array([4, 0, 1, 2, 3])
    again = AP.make_keys(held, pri, split, 2)
    assert again["first_row"][again["direction"] == 0][0] == 1 and again["half"][again["direction"] == 0][0] == 0


def test_limit_keys_keeps_the_first_n_per_direction_and_half():
    keys = dict(direction=np.array([0, 0, 0, 0, 1, 1, 1]), half=np.array([0, 1, 0, 1, 0, 0, 1]),
                anchor=np.arange(7))
    got = AP.limit_keys(keys, 1)
    assert got["anchor"].tolist() == [0, 1, 4, 6]
    assert AP.limit_keys(keys, 0) is keys


def test_key_counts_cross_half_by_hand():
    held = np.array([[0, 0, 1], [2, 0, 1], [0, 0, 3]])
    split = np.array([0, 1, 1])
    keys = AP.make_keys(held, np.arange(3), split, 1)
    c = AP.key_counts(keys, held, split, 1)
    # tail keys: (0,0,?) first row 0 -> C; (2,0,?) -> E. head keys: (?,0,1) first row 0 -> C; (?,0,3) -> E
    # row 0: C/C; row 1: tail E, head C -> cross; row 2: tail C, head E -> cross
    assert c["keys"] == (2, 2) and c["C"] == (1, 1) and c["E"] == (1, 1) and c["cross_half"] == 2


def test_answer_pairs_and_is_answer():
    triples = np.array([[0, 0, 1], [0, 0, 2], [3, 0, 1], [0, 1, 1]])
    anchor, relation, direction = np.array([0, 1, 7]), np.array([0, 0, 0]), np.array([0, 1, 0])
    rows, ents = AP.answer_pairs(anchor, relation, direction, triples, 8, 2)
    assert list(zip(rows.tolist(), ents.tolist())) == [(0, 1), (0, 2), (1, 0), (1, 3)]
    assert AP.is_answer(rows, ents, np.array([2, 3, 1]), 8).tolist() == [True, True, False]


def test_exclusions_remove_training_answers_anchor_and_linked_entities():
    train = np.array([[0, 0, 1], [2, 1, 0], [3, 0, 4], [0, 0, 5]])
    keys = dict(anchor=np.array([0, 4]), relation=np.array([0, 0]), direction=np.array([0, 1]))
    plain = AP.Exclusions(keys, train, 6, 2, linked=False)
    m = plain.mask(np.array([0, 1]))
    assert np.flatnonzero(m[0]).tolist() == [0, 1, 5]          # anchor 0, training answers 1, 5 of (0, 0, ?)
    assert np.flatnonzero(m[1]).tolist() == [3, 4]             # anchor 4, training answer 3 of (?, 0, 4)
    linked = AP.Exclusions(keys, train, 6, 2, linked=True)
    m = linked.mask(np.array([0, 1]))
    assert np.flatnonzero(m[0]).tolist() == [0, 1, 2, 5]       # + 2, linked to 0 through (2, 1, 0)
    for ex in (plain, linked):
        mm = ex.mask(np.array([0, 1]))
        for k in (0, 1):
            assert [ex.excludes(k, e) for e in range(6)] == mm[k].tolist()


def test_gold_summary_counts_anchor_only_keys_and_removed_answers():
    train = np.array([[0, 0, 1]])
    keys = dict(anchor=np.array([0, 2, 3]), relation=np.array([0, 0, 0]), direction=np.array([0, 0, 0]))
    ex = AP.Exclusions(keys, train, 5, 1, linked=True)
    rows, ents = np.array([0, 0, 1, 2]), np.array([0, 1, 2, 4])   # key 0: anchor + entity 1 (linked); key 1: anchor
    got = AP.gold_summary(rows, ents, keys["anchor"], ex)
    assert got == dict(anchor_only_keys=1, answers_removed_by_the_filter=1)


def test_claim_triples():
    keys = dict(anchor=np.array([4, 5]), relation=np.array([1, 2]), direction=np.array([0, 1]))
    assert AP.claim_triples(keys, np.array([7, 8])).tolist() == [[4, 1, 7], [8, 2, 5]]


# ---------------------------------------------------------------- the answerer

def test_log_max_softmax_matches_logsumexp():
    from scipy.special import logsumexp
    rng = np.random.default_rng(0)
    delta = rng.exponential(2.0, size=(6, 30))
    delta[:, 0] = np.inf                                       # the top itself
    delta[rng.random((6, 30)) < 0.2] = np.inf                  # non-candidates
    temps = np.array([0.01, 0.3, 1.0, 7.0, 100.0])
    got = AP.log_max_softmax(delta, temps)
    for j, T in enumerate(temps):
        want = -np.logaddexp(0.0, logsumexp(np.where(np.isfinite(delta), -delta / T, -np.inf), axis=1))
        assert np.allclose(got[:, j], want, rtol=0, atol=1e-12)


def test_top_candidates_ties_exclusions_and_log_p():
    scores = np.array([[1.0, 3.0, 3.0, 2.0], [5.0, 1.0, 0.0, 4.0]])
    excluded = np.array([[False, False, False, False], [True, False, False, False]])
    temps = np.array([0.5, 1.0, 4.0])
    res = AP.top_candidates(scores, excluded, temps)
    assert res["claim"].tolist() == [1, 3] and res["n_tied"].tolist() == [2, 1]
    assert res["n_candidates"].tolist() == [4, 3] and res["score"].tolist() == [3.0, 4.0]
    for j, T in enumerate(temps):
        for i in range(2):
            cand = np.flatnonzero(~excluded[i])
            ls = torch.log_softmax(torch.tensor(scores[i, cand] / T, dtype=torch.float64), 0).numpy()
            assert res["logp"][i, j] == pytest.approx(ls[list(cand).index(res["claim"][i])], abs=1e-12)
    only = AP.top_candidates(np.array([[1.0, 2.0]]), np.array([[True, False]]), temps)
    assert np.all(only["logp"] == 0.0)                          # one candidate: log p = 0 exactly
    with pytest.raises(ValueError):
        AP.top_candidates(np.array([[1.0, 2.0]]), np.array([[True, True]]), temps)


def test_make_claims_with_a_scorer_in_batches():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(2, 6, 9))                               # [direction][anchor, entity]

    def tails(h, r):
        return S[0][h] + r[:, None]

    def heads(r, t):
        return torch.as_tensor(S[1][t] - r[:, None], dtype=torch.float64)

    keys = dict(anchor=np.array([0, 1, 2, 3, 4, 5]), relation=np.array([0, 1, 0, 1, 0, 1]),
                direction=np.array([0, 0, 0, 1, 1, 1]), half=np.zeros(6, np.int64))
    train = np.array([[0, 0, 3], [7, 1, 4]])
    ex = AP.Exclusions(keys, train, 9, 2, linked=False)
    temps = AP.grid_temperatures()[::20]
    got = AP.make_claims(keys, (tails, heads), ex, temps, batch=2, log=lambda *_: None)
    full = np.stack([S[0][a] + r if d == 0 else S[1][a] - r
                     for a, r, d in zip(keys["anchor"], keys["relation"], keys["direction"])])
    want = AP.top_candidates(full, ex.mask(np.arange(6)), temps)
    for k in want:
        assert np.array_equal(got[k], want[k])


# ---------------------------------------------------------------- AURC, risk, AUROC

def test_aurc_closed_form_equals_the_average_over_tie_orders():
    rng = np.random.default_rng(2)
    for _ in range(60):
        n = int(rng.integers(1, 7))
        conf = rng.integers(0, 3, n).astype(float)
        conf[rng.random(n) < 0.2] = -np.inf
        err = rng.integers(0, 2, n).astype(float)
        assert AP.aurc(conf, err) == pytest.approx(brute_aurc(conf, err), abs=1e-12)


def test_aurc_weights_are_copies_and_a_constant_signal_gives_the_base_rate():
    rng = np.random.default_rng(3)
    conf, err = rng.normal(size=40).round(1), rng.integers(0, 2, 40).astype(float)
    w = rng.integers(0, 4, 40)
    w[0] = 1
    assert AP.aurc(conf, err, w) == pytest.approx(AP.aurc(np.repeat(conf, w), np.repeat(err, w)), abs=1e-12)
    assert AP.aurc(np.zeros(40), err) == pytest.approx(err.mean(), abs=1e-12)
    oracle = AP.aurc(1.0 - err, err)
    assert oracle <= AP.aurc(conf, err) + 1e-12


def test_risk_at_coverage_matches_brute_force_with_ties_and_straddles():
    rng = np.random.default_rng(4)
    for _ in range(30):
        n = int(rng.integers(1, 7))
        conf, err = rng.integers(0, 3, n).astype(float), rng.integers(0, 2, n).astype(float)
        cs = (0.1, 0.35, 0.5, 0.9, 1.0)
        got = AP.risk_at(conf, err, cs)
        for c, g in zip(cs, got):
            assert g == pytest.approx(brute_risk(conf, err, c), abs=1e-12)
    conf, err, w = rng.normal(size=12).round(1), rng.integers(0, 2, 12).astype(float), rng.integers(1, 4, 12)
    assert np.allclose(AP.risk_at(conf, err, (0.3, 0.7), w), AP.risk_at(np.repeat(conf, w), np.repeat(err, w), (0.3, 0.7)),
                       atol=1e-12)


def test_grouped_ordering_gives_each_groups_own_aurc():
    rng = np.random.default_rng(5)
    conf, err, g = rng.normal(size=50).round(1), rng.integers(0, 2, 50).astype(float), rng.integers(0, 4, 50) * 3 + 2
    o = AP.Ordering(conf, g)
    st = o.stats(err[o.order], np.ones((1, 50)))
    assert o.groups.tolist() == sorted(set(g.tolist()))
    for i, grp in enumerate(o.groups):
        assert st["aurc"][0, i] == pytest.approx(AP.aurc(conf[g == grp], err[g == grp]), abs=1e-12)
        assert st["weight"][0, i] == (g == grp).sum()


def roc_auc_score(y, conf):
    """Brute force: the share of (correct, incorrect) pairs ordered right, ties 1/2."""
    pos, neg = np.asarray(conf)[np.asarray(y, bool)], np.asarray(conf)[~np.asarray(y, bool)]
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def test_auroc_matches_pair_counting_and_handles_minus_infinity():
    rng = np.random.default_rng(6)
    conf, y = rng.normal(size=80).round(1), rng.random(80) < 0.4
    assert AP.auroc(conf, y) == pytest.approx(roc_auc_score(y, conf), abs=1e-12)
    conf2 = conf.copy()
    conf2[:10] = -np.inf
    low = np.where(np.isinf(conf2), conf.min() - 1, conf2)
    assert AP.auroc(conf2, y) == pytest.approx(roc_auc_score(y, low), abs=1e-12)
    assert np.isnan(AP.auroc(conf, np.ones(80, bool)))


# ---------------------------------------------------------------- temperatures

def test_pick_grid_tie_rule_and_edges():
    xs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    got = AP.pick_grid(np.array([1.0, 0.0, 0.0, 2.0, 0.0]), xs)
    assert got["index"] == 2 and got["tie"] and got["T"] == 1.0 and got["tied"] == [1, 2, 4]
    got = AP.pick_grid(np.array([3.0, 0.0, 1.0, 0.0, 2.0]), xs)
    assert got["index"] == 1 and got["tie"]                    # x = -0.5 and 0.5 equally close: the smaller T
    got = AP.pick_grid(np.array([0.0, 1.0, 1.0, 1.0, 1.0]), xs)
    assert got["index"] == 0 and got["at_grid_edge"] and not got["tie"]


def test_nll_curve_is_the_gold_set_nll_over_candidates():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=(5, 12)) * 2
    excluded = rng.random((5, 12)) < 0.25
    excluded[:, 0] = False
    temps = np.array([0.2, 1.0, 3.0])
    res = AP.top_candidates(scores, excluded, temps)
    gold = {0: [0, 3], 1: [5], 2: [], 3: [0, 1, 2], 4: [res["claim"][4]]}
    pk, pd = [], []
    for k, gs in gold.items():
        for g in gs:
            if not excluded[k, g]:
                pk.append(k)
                pd.append(res["score"][k] - scores[k, g])
    got = AP.nll_curve(res["logp"], np.array(pk), np.array(pd), temps)
    for j, T in enumerate(temps):
        vals = []
        for k, gs in gold.items():
            gs = [g for g in gs if not excluded[k, g]]
            if not gs:
                continue
            cand = ~excluded[k]
            p = np.exp(scores[k] / T - np.log(np.exp(scores[k][cand] / T).sum()))
            vals.append(-np.log(p[gs].sum()))
        assert got[j] == pytest.approx(np.mean(vals), abs=1e-10)


# ---------------------------------------------------------------- defects and confidences

def test_defect_confidence_coverage_first_and_exact_closing():
    d = np.array([0.5, 5e-5, 2e-4, 0.0, 0.3])
    cov = np.array([True, True, True, False, True])
    conf = AP.defect_confidence(d, cov)
    assert conf.tolist() == [-0.5, 0.0, -2e-4, -np.inf, -0.3]
    assert np.all(AP.closed(np.array([9e-5, 1e-4])) == np.array([0.0, 1e-4]))
    assert AP.coverage_first(np.array([1.0, 2.0]), np.array([False, True])).tolist() == [-np.inf, 2.0]


def test_lexicographic_ranks_pairs():
    got = AP.lexicographic(np.array([0.5, 0.5, 0.2, 0.5, 0.0]), np.array([0.1, 0.3, 0.9, 0.1, 0.0]))
    assert got.tolist() == [2.0, 3.0, 1.0, 2.0, 0.0]


def _random_steps(n, R, rng, empty_share=0.3):
    steps = rng.integers(0, 2 * R, size=(n, 6, 3))
    lengths = rng.integers(1, 4, size=(n, 6))
    for j in range(3):
        steps[:, :, j] = np.where(j < lengths, steps[:, :, j], 2 * R)
    steps[rng.random((n, 6)) < empty_share] = 2 * R
    steps[0] = 2 * R                                           # one uncovered triple
    return steps


def test_defect_mean_min_reproduces_triple_holonomy_and_takes_the_minimum():
    R = 3
    rng = np.random.default_rng(8)
    table = rotation_table(null_rotations(R, seed=5))
    steps, rel = _random_steps(20, R, rng), rng.integers(0, R, 20)
    got = AP.defect_mean_min(table, rel, steps)
    mean, cov = triple_holonomy(table, rel, steps)
    assert np.array_equal(got["mean"], mean) and np.array_equal(got["covered"], cov)
    assert not cov[0] and got["min"][0] == 0.0
    for i in np.flatnonzero(cov):
        vals = [float(cycle_defect(table, path_transport(table, torch.as_tensor(steps[i, j][None])),
                                   torch.as_tensor([rel[i]]))[0])
                for j in range(6) if (steps[i, j] != 2 * R).any()]
        assert got["min"][i] == pytest.approx(min(vals), rel=1e-6)
        assert got["min"][i] <= got["mean"][i] + 1e-12


def test_null_phase_rotations_are_commuting_rotations_in_rotates_layout():
    sec = AP.sec
    Rm = AP.null_phase_rotations(5, 4)
    assert Rm.shape == (5, 4, 2, 2) and torch.equal(Rm, AP.null_phase_rotations(5, 4))
    eye = torch.eye(2).expand(5, 4, 2, 2)
    assert torch.allclose(Rm @ Rm.transpose(-1, -2), eye, atol=1e-6)
    assert torch.allclose(torch.linalg.det(Rm), torch.ones(5, 4), atol=1e-6)
    assert torch.allclose(Rm[0] @ Rm[1], Rm[1] @ Rm[0], atol=1e-6)
    gen = torch.Generator().manual_seed(0)
    theta = (2 * torch.rand((5, 4), generator=gen) - 1) * np.pi
    assert torch.equal(Rm, AP.phase_rotations(theta))
    gamma, dim = 9.0, 4
    weights = theta / (np.pi / ((gamma + 2.0) / dim))
    assert torch.allclose(sec.rotate_rotations(weights, gamma, dim), Rm, atol=1e-5)


def test_claim_paths_are_keyed_by_the_pair_and_independent_of_order():
    rng = np.random.default_rng(9)
    NE = 25
    train = np.unique(np.array([(int(a), int(rng.integers(0, 3)), int(b))
                                for a, b in rng.integers(0, NE, (90, 2)) if a != b]), axis=0)
    graph = TrainGraph.from_training(train, NE)
    U = np.array([[0, 1, 5], [3, 0, 7], [0, 2, 5], [9, 1, 11]])
    got = AP.claim_paths(graph, U, NE)
    for i, (h, r, t) in enumerate(U.tolist()):
        assert np.array_equal(got[i], sample_paths(graph, np.array([[h, r, t]]), seed=h * NE + t)[0])
    assert np.array_equal(got[0], got[2])                      # the relation plays no part
    assert np.array_equal(AP.claim_paths(graph, U[::-1], NE), got[::-1])


# ---------------------------------------------------------------- bootstrap

def test_cluster_draws_in_chunks_equal_the_single_call_and_counts():
    G, B = 7, 23
    chunks = list(AP.cluster_draws(G, B, chunk=5, seed=0))
    assert [len(c) for c in chunks] == [5, 5, 5, 5, 3]
    whole = np.random.default_rng(0).integers(0, G, size=(B, G))
    assert np.array_equal(np.concatenate(chunks), whole)
    counts = AP.draw_counts(whole, G)
    assert np.array_equal(counts, np.stack([np.bincount(row, minlength=G) for row in whole]).astype(float))


def test_run_jobs_equal_explicit_reweighting():
    rng = np.random.default_rng(10)
    n, G = 30, 5
    cluster = rng.integers(0, G, n)
    conf, err = rng.normal(size=n).round(1), rng.integers(0, 2, n).astype(float)
    groups = rng.integers(0, 3, n)
    idx = np.flatnonzero(rng.random(n) < 0.7)
    jobs = [AP.Job.make(("pooled", "x", 0), np.arange(n), conf, err, coverages=(0.2, 0.6)),
            AP.Job.make(("sub", "x", 0), idx, conf, err),
            AP.Job.make(("grp", "x", 0), np.arange(n), conf, err, groups=groups)]
    point, boot = AP.run_jobs(jobs, cluster, G, n_boot=9, chunk=4, log=lambda *_: None)
    assert point["pooled", "x", 0]["aurc"][0, 0] == pytest.approx(AP.aurc(conf, err), abs=1e-12)
    draws = np.random.default_rng(0).integers(0, G, size=(9, G))
    for b in range(9):
        w = AP.draw_counts(draws[b:b + 1], G)[0][cluster]
        if w.sum() == 0:
            continue
        assert boot["pooled", "x", 0]["aurc"][b, 0] == pytest.approx(AP.aurc(conf, err, w), abs=1e-12)
        assert np.allclose(boot["pooled", "x", 0]["risk"][b], AP.risk_at(conf, err, (0.2, 0.6), w), atol=1e-12)
        if w[idx].sum():
            assert boot["sub", "x", 0]["aurc"][b, 0] == pytest.approx(AP.aurc(conf[idx], err[idx], w[idx]), abs=1e-12)
        for i, g in enumerate(range(3)):
            m = groups == g
            if w[m].sum():
                assert boot["grp", "x", 0]["aurc"][b, i] == pytest.approx(AP.aurc(conf[m], err[m], w[m]), abs=1e-12)
            assert boot["grp", "x", 0]["weight"][b, i] == w[m].sum()


def _fake_results(a_vals, b_vals, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    point, boot = {}, {}
    for s, (a, b) in enumerate(zip(a_vals, b_vals)):
        point["pooled", "A", s] = dict(aurc=np.array([[a]]), weight=np.array([[10.0]]))
        point["pooled", "B", s] = dict(aurc=np.array([[b]]), weight=np.array([[10.0]]))
        boot["pooled", "A", s] = dict(aurc=a + rng.normal(0, 0.01, (n_boot, 1)), weight=np.full((n_boot, 1), 10.0))
        boot["pooled", "B", s] = dict(aurc=b + rng.normal(0, 0.01, (n_boot, 1)), weight=np.full((n_boot, 1), 10.0))
    return point, boot


def test_contrast_is_the_seed_mean_with_a_percentile_ci():
    point, boot = _fake_results([0.5, 0.4, 0.6], [0.45, 0.42, 0.5])
    got = AP.contrast(point, boot, "pooled", "A", "B")
    assert got["per_seed"] == pytest.approx([0.05, -0.02, 0.1])
    assert got["mean"] == pytest.approx(np.mean([0.05, -0.02, 0.1]))
    mb = np.mean([boot["pooled", "A", s]["aurc"][:, 0] - boot["pooled", "B", s]["aurc"][:, 0] for s in SEEDS], axis=0)
    assert got["ci95"] == pytest.approx(list(np.percentile(mb, [2.5, 97.5])))


def test_within_relation_contrast_weights_each_relation_by_its_keys():
    diff = np.array([[0.1, -0.2, np.nan], [0.3, 0.0, 0.5]])
    weight = np.array([[2.0, 1.0, 0.0], [1.0, 0.0, 3.0]])
    assert AP.weighted_groups(diff, weight).tolist() == pytest.approx([(0.2 - 0.2) / 3, (0.3 + 1.5) / 4])


# ---------------------------------------------------------------- the reading rule

def _c(per_seed, ci):
    return dict(per_seed=list(per_seed), mean=float(np.mean(per_seed)), ci95=list(ci),
                contains_zero=bool(ci[0] <= 0 <= ci[1]))


@pytest.mark.parametrize("delta, wc, nl, rule", [
    (_c([-0.02] * 3, [-0.03, 0.0]), _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), 1),
    (_c([0.02] * 3, [0.01, 0.03]), _c([0.0] * 3, [-0.1, 0.1]), _c([0.0] * 3, [-0.1, 0.1]), 2),
    (_c([-0.02] * 3, [-0.03, -0.01]), _c([-0.01] * 3, [-0.02, 0.01]), _c([-0.02] * 3, [-0.03, -0.01]), 3),
    (_c([-0.02] * 3, [-0.03, -0.01]), _c([-0.01] * 3, [-0.02, -0.001]), _c([-0.02] * 3, [-0.03, 0.0]), 3),
    (_c([-0.03, -0.03, 0.0], [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), 4),
    (_c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.03, -0.03, 0.001], [-0.04, -0.001]), 4),
    (_c([-0.005] * 3, [-0.008, -0.002]), _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), 5),
    (_c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.009] * 3, [-0.012, -0.006]), 5),
    (_c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.02] * 3, [-0.03, -0.005]), 6),
])
def test_reading_label_rules_in_order(delta, wc, nl, rule):
    got = AP.reading_label(delta, wc, nl)
    assert got["rule"] == rule and got["label"] == AP.LABELS[rule]


def test_reading_label_records_whether_ci_upper_bounds_reach_minus_m():
    got = AP.reading_label(_c([-0.02] * 3, [-0.03, -0.011]), _c([-0.02] * 3, [-0.03, -0.01]),
                           _c([-0.02] * 3, [-0.03, -0.005]))
    assert got["rule"] == 6 and got["delta_ci_upper_le_minus_m"] and not got["nl_ci_upper_le_minus_m"]


def test_relation_mix_flag():
    pooled, inside = _c([-0.02] * 3, [-0.03, -0.01]), _c([-0.01] * 3, [-0.02, 0.01])
    assert AP.relation_mix(pooled, pooled, inside, pooled)["partly_relation_mix"]
    assert AP.relation_mix(pooled, pooled, pooled, inside)["partly_relation_mix"]
    assert not AP.relation_mix(pooled, pooled, pooled, pooled)["partly_relation_mix"]
    assert not AP.relation_mix(inside, inside, inside, inside)["partly_relation_mix"]


# ---------------------------------------------------------------- dry run and guards

def test_dry_run_labels_are_shared_per_triple_and_open_world_implies_correct():
    t0 = np.array([[1, 0, 2], [3, 1, 4], [0, 0, 9]])
    t1 = np.array([[3, 1, 4], [5, 0, 5], [1, 0, 2], [2, 2, 2]])
    got = AP.dry_run_labels([t0, t1])
    uniq = np.unique(np.concatenate([t0, t1]), axis=0)
    rng = np.random.default_rng(0)
    lab = rng.random(len(uniq)) < 0.5
    ow = lab & (rng.random(len(uniq)) < 0.5)
    for (lab_s, ow_s), t in zip(got, (t0, t1)):
        pos = [int(np.flatnonzero((uniq == row).all(1))[0]) for row in t]
        assert lab_s.tolist() == lab[pos].tolist() and ow_s.tolist() == ow[pos].tolist()
        assert not np.any(ow_s & ~lab_s)
    assert got[0][0][1] == got[1][0][0] and got[0][0][0] == got[1][0][2]


def _record_args(**kw):
    base = dict(limit=0, allow_dirty=False, n_boot=AP.N_BOOT)
    base.update(kw)
    return argparse.Namespace(**base)


def test_check_record_allowed_refuses_every_shortcut(tmp_path):
    head = "a" * 40
    code = dict(commit=head, dirty=False, allow_dirty=False)
    stage = lambda name, **kw: dict(stage=name, limit=0, code=dict(code, **kw))       # noqa: E731
    sha = dict(claims="c1", signals="s1")
    dry = dict(limit=0, n_boot=AP.N_BOOT, code=code, claims=dict(sha256="c1"), signals=dict(sha256="s1"))
    target = tmp_path / "preview.json"
    AP.check_record_allowed(_record_args(), code, [stage("claims"), stage("signals")], dry, [target], sha)
    bad = [
        (_record_args(limit=50), code, [stage("claims"), stage("signals")], dry),
        (_record_args(allow_dirty=True), code, [stage("claims"), stage("signals")], dry),
        (_record_args(n_boot=100), code, [stage("claims"), stage("signals")], dry),
        (_record_args(), dict(code, dirty=True), [stage("claims"), stage("signals")], dry),
        (_record_args(), code, [stage("claims", commit="b" * 40), stage("signals")], dry),
        (_record_args(), code, [stage("claims"), stage("signals", dirty=True)], dry),
        (_record_args(), code, [stage("claims"), stage("signals")], None),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, limit=100)),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, signals=dict(sha256="other"))),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, claims=dict(sha256="other"))),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, n_boot=500)),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, code=dict(code, commit="b" * 40))),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, code=dict(code, dirty=True))),
        (_record_args(), code, [stage("claims"), stage("signals")], dict(dry, code=dict(code, allow_dirty=True))),
        (_record_args(), code, [dict(stage("claims"), limit=50), stage("signals")], dry),
        (_record_args(), code, [stage("claims"), stage("signals", allow_dirty=True)], dry),
    ]
    for args, c, provs, d in bad:
        with pytest.raises(SystemExit, match="record refused"):
            AP.check_record_allowed(args, c, provs, d, [target], sha)
    target.write_text("{}")
    with pytest.raises(SystemExit, match="written once"):
        AP.check_record_allowed(_record_args(), code, [stage("claims"), stage("signals")], dry, [target], sha)


# ---------------------------------------------------------------- figure

@pytest.mark.parametrize("fb", [True, False])
def test_figure_draws_a_coinciding_line_broken_and_after_its_solid_one(fb):
    names = AP.figure_signals(fb)
    null = "NULL_own" if fb else "NULL_B"
    assert {"MSP_T", "D_own", null, "COV_MSP", "ORACLE", "RANDOM"} <= set(names) and len(set(names)) == len(names)
    for under, over in (("MSP_T", "COV_MSP"), ("D_own", null)):
        assert names.index(under) < names.index(over)
        assert AP.line_style(under)["ls"] == "-" and AP.line_style(over)["ls"] != "-"


def _blue_pixels(path):
    import matplotlib.image as mpimg
    img = mpimg.imread(path)[..., :3]
    blue = np.array([0x1F, 0x77, 0xB4]) / 255                       # the first line's colour (MSP_T's)
    return int((np.abs(img - blue).max(-1) < 0.02).sum())


def test_msp_t_stays_visible_under_an_identical_cov_msp(tmp_path):
    xs = np.array(AP.CURVE_COVERAGES)
    y = (0.5 - 0.2 * xs * (1 - xs)).tolist()
    curves = {"MSP_T": {"seed_mean": y}, "COV_MSP": {"seed_mean": y}}
    AP.write_figure(tmp_path / "alone.png", curves, "t", ["MSP_T"])
    AP.write_figure(tmp_path / "both.png", curves, "t", ["MSP_T", "COV_MSP"])
    alone, both = _blue_pixels(tmp_path / "alone.png"), _blue_pixels(tmp_path / "both.png")
    assert alone > 200 and both > 0.25 * alone


# ---------------------------------------------------------------- end to end on a synthetic knowledge graph

def _synthetic(dataset, NE=40, NR=4, n_train=150, n_held=72, seed=0, scored=None):
    """A small knowledge graph and fake answerers. Every (direction, anchor, relation) a scorer is asked
    for is appended to `scored`, if given. Relation id 0 is never used and the names are not in sorted
    order, so a name looked up by position or a sorted name list would show."""
    rng = np.random.default_rng(seed)
    seen, rows = set(), []
    while len(rows) < n_train + n_held:
        h, t = (int(x) for x in rng.integers(0, NE, 2))
        r = int(rng.integers(0, NR)) + 1
        if h != t and (h, r, t) not in seen:
            seen.add((h, r, t))
            rows.append((h, r, t))
    allt = np.array(rows, np.int64)
    train, held = allt[:n_train], allt[n_train:]
    split = np.r_[np.zeros(n_held // 2, np.int64), np.ones(n_held - n_held // 2, np.int64)]
    if dataset == "metaqa":
        order = np.random.default_rng(0).permutation(n_held)
        priority = np.empty(n_held, np.int64)
        priority[order] = np.arange(n_held)
    else:
        priority = np.arange(n_held)
    arm = dict(dataset=dataset, train=train, held=held, held_split=split, priority=priority, num_entities=NE,
               num_relations=NR + 1, training=None, relation_names=[f"name{NR - i}" for i in range(NR + 1)],
               data=dict(train_sha256=AP.array_sha256(train),
                                                          held_sha256=AP.array_sha256(held)))
    answers = {}
    for h, r, t in held.tolist():
        answers.setdefault((0, h, r), set()).add(t)
        answers.setdefault((1, t, r), set()).add(h)

    def models(args, arm_):
        out = {}
        for s in SEEDS:
            g = np.random.default_rng(100 + s)
            E, Rv = g.normal(size=(NE, 3)), g.normal(size=(NR + 1, 3))

            def make(direction, E=E, Rv=Rv, s=s):
                def fn(a, b):
                    anchors, rels = (a, b) if direction == 0 else (b, a)
                    base = -np.abs(E[anchors][:, None, :] + Rv[rels][:, None, :] - E[None]).sum(-1)
                    for i, (an, r) in enumerate(zip(np.asarray(anchors).tolist(), np.asarray(rels).tolist())):
                        if scored is not None:
                            scored.append((direction, an, r))
                        if (an + r + s) % 2 == 0:
                            for e in answers.get((direction, an, r), ()):
                                base[i, e] += 5.0
                    return base
                return fn
            out[s] = dict(scorers=(make(0), make(1)), table=rotation_table(null_rotations(NR + 1, seed=10 + s)),
                          source=f"fake/{s}", weights_sha256=f"w{s}", config=dict(dim=3, gamma=9.0))
        return out
    return arm, models


def _args(tmp, dataset, command, **kw):
    base = dict(command=command, dataset=dataset, dry_run=False, limit=0, allow_dirty=True, n_boot=24, chunk=10,
                batch=7, runs=str(tmp / "runs_g2"), saved_g2="x", s3_cache=str(tmp / "none.npz"), kb="x",
                saved_metaqa="x", bakeoff="x", decision="x", out=str(tmp / "out"), results=str(tmp / "results"))
    base.update(kw)
    return argparse.Namespace(**base)


def _brute_e_labels(arm, Z, s):
    """Per E key of the claims file: the claim is one of its held-out answers (either half), and one of
    its answers in the E-side split (open world); and whether its triple is one of run s's C claims."""
    held, split = arm["held"].tolist(), arm["held_split"].tolist()
    keys = {k.split("/", 1)[1]: v for k, v in Z.items() if k.startswith("keys/")}
    claim = Z[f"claim{s}"]

    def triple(i):
        a, r, c = int(keys["anchor"][i]), int(keys["relation"][i]), int(claim[i])
        return (a, r, c) if keys["direction"][i] == 0 else (c, r, a)
    every = {tuple(x) for x in held}
    e_side = {tuple(x) for x, h in zip(held, split) if h == 1}
    c_claims = {triple(i) for i in np.flatnonzero(keys["half"] == 0)}
    E = np.flatnonzero(keys["half"] == 1)
    return (np.array([triple(i) in every for i in E]), np.array([triple(i) in e_side for i in E]),
            np.array([triple(i) in c_claims for i in E]))


@pytest.mark.parametrize("dataset", ["metaqa", "fb15k237"])
def test_pipeline_end_to_end_on_synthetic_data(tmp_path, monkeypatch, dataset):
    scored, stage = [], {"now": None}
    arm, models = _synthetic(dataset, scored=scored)
    NR = arm["num_relations"]
    keys = AP.make_keys(arm["held"], arm["priority"], arm["held_split"], NR)
    c_keys = {(int(d), int(a), int(r)) for d, a, r, h in
              zip(keys["direction"], keys["anchor"], keys["relation"], keys["half"]) if h == 0}
    held_rows = {tuple(x) for x in arm["held"].tolist()}
    real_answer_pairs = AP.answer_pairs

    def watched_answer_pairs(anchor, relation, direction, triples, *rest):
        """Held-out answers are formed only in `signals`, and only for C keys."""
        if any(tuple(x) in held_rows for x in np.asarray(triples).reshape(-1, 3).tolist()):
            assert stage["now"] == "signals", f"held-out answers formed in {stage['now']}"
            assert all((int(d), int(a), int(r)) in c_keys for d, a, r in zip(direction, anchor, relation))
        return real_answer_pairs(anchor, relation, direction, triples, *rest)
    monkeypatch.setattr(AP, "answer_pairs", watched_answer_pairs)
    monkeypatch.setattr(AP, "load_arm", lambda args: arm)
    monkeypatch.setattr(AP, "answerer_models", models)
    monkeypatch.setattr(AP, "EXPECTED", {"fb15k237": {}, "metaqa": {}})
    if dataset == "fb15k237":
        rot = {s: (rotation_table(AP.phase_rotations(torch.rand((NR, 3), generator=torch.Generator().manual_seed(s)) * 6 - 3)),
                   tmp_path / f"rot{s}") for s in SEEDS}
        hol = {s: (rotation_table(null_rotations(NR, seed=30 + s)), tmp_path / f"hol{s}") for s in SEEDS}
        for s in SEEDS:
            (tmp_path / f"hol{s}_best.pt").write_bytes(b"x")
        monkeypatch.setattr(AP.sec, "baseline_tables", lambda runs, ds, b: rot)
        monkeypatch.setattr(AP.sec, "holonomy_model_tables", lambda runs, ds: hol)
    quiet = lambda *a, **k: None                                          # noqa: E731
    stage["now"] = "claims"
    AP.cmd_claims(_args(tmp_path, dataset, "claims"), log=quiet)
    assert len(scored) == 3 * len(keys["anchor"])                         # claims score every key once per seed
    _, cprov = AP.read_stage(tmp_path / "out" / dataset / "claims_dirty.npz")
    assert cprov["relation_names"] == arm["relation_names"]
    scored.clear()
    stage["now"] = "signals"
    AP.cmd_signals(_args(tmp_path, dataset, "signals"), log=quiet)
    assert scored and set(scored) <= c_keys                               # signals rescore C keys only

    # the dry run never forms an E gold set: the data and the answer lists are out of reach
    def refuse(*a, **k):
        raise AssertionError("E gold read in a dry run")
    stage["now"] = "dry run"
    monkeypatch.setattr(AP, "load_arm", refuse)
    monkeypatch.setattr(AP, "answer_pairs", refuse)
    AP.cmd_evaluate(_args(tmp_path, dataset, "evaluate", dry_run=True), log=quiet)
    assert not (tmp_path / "out" / dataset / "evaluate_dryrun_dirty.json").exists()   # 24 resamples: not that name
    out = json.loads((tmp_path / "out" / dataset / "evaluate_dryrun_dirty_boot24.json").read_text(encoding="utf-8"))
    assert out["dry_run"] and out["label"]["label"] in AP.LABELS.values()
    assert out["label"]["secondary"] is (dataset == "metaqa")
    assert all(lab["secondary"] is True for lab in out["secondary_labels"].values())
    assert set(out["contrasts"]) == set(AP.arm_views(dataset))
    assert set(out["contrasts"]["pooled"]) == set(AP.arm_contrasts(dataset))
    d = out["contrasts"]["pooled"]["delta"]
    assert d["mean"] == pytest.approx(np.mean(d["per_seed"])) and d["ci95"][0] <= d["ci95"][1]
    sig = out["signals"]
    for s in map(str, SEEDS):
        assert sig["MSP_T"]["per_seed"][s]["aurc"] - sig["D_own"]["per_seed"][s]["aurc"] == pytest.approx(-d["per_seed"][int(s)])
        assert sig["ORACLE"]["per_seed"][s]["aurc_minus_oracle"] == 0.0
    assert (tmp_path / "out" / dataset / "evaluate_dryrun_dirty_boot24.png").exists()
    curves = json.loads((tmp_path / "out" / dataset / "evaluate_dryrun_dirty_boot24_curves.json")
                        .read_text(encoding="utf-8"))
    assert len(curves["curves"]["MSP_T"]["seed_mean"]) == 100
    if dataset == "metaqa":
        assert set(out["secondary_labels"]) == {"within_relation"} and out["per_relation"]["delta"]
        names = out["per_relation"]["relation_names"]
        assert set(names) == set(out["per_relation"]["delta"]) == set(out["per_relation"]["nl"])
        assert all(names[g] == arm["relation_names"][int(g)] for g in names) and "0" not in names
    else:
        assert set(out["secondary_labels"]) == {"D_hol", "D_own_vs_MSP_A"}

    # the record is refused before any E label is read (here: a dirty tree, no full dry run)
    with pytest.raises(SystemExit, match="record refused"):
        AP.cmd_evaluate(_args(tmp_path, dataset, "evaluate"), log=quiet)
    assert not (tmp_path / "results").exists()

    # the record's own path, with both guards bypassed: its E labels against brute force
    stage["now"] = "record"
    monkeypatch.setattr(AP, "load_arm", lambda args: arm)
    monkeypatch.setattr(AP, "answer_pairs", real_answer_pairs)
    monkeypatch.setattr(AP, "check_record_allowed", lambda *a, **k: None)
    monkeypatch.setattr(AP.records, "check_recordable", lambda *a, **k: None)
    AP.cmd_evaluate(_args(tmp_path, dataset, "evaluate"), log=quiet)
    res = tmp_path / "results" / dataset
    rec = json.loads((res / "preview.json").read_text(encoding="utf-8"))
    assert (res / "preview_curves.json").exists() and (res / "preview.png").exists()
    assert not rec["dry_run"] and rec["label"]["secondary"] is (dataset == "metaqa")
    Z, _ = AP.read_stage(tmp_path / "out" / dataset / "claims_dirty.npz")
    for s in SEEDS:
        correct, open_world, overlap = _brute_e_labels(arm, Z, s)
        assert rec["counts"]["E_correct_share"][str(s)] == pytest.approx(correct.mean())
        assert rec["e_labels"]["open_world_flipped"][str(s)] == int((correct & ~open_world).sum())
        assert rec["counts"]["overlap_drop_set"][str(s)] == int(overlap.sum())
    assert 0 < np.mean([rec["counts"]["E_correct_share"][str(s)] for s in SEEDS]) < 1
    with pytest.raises(SystemExit, match="written once"):
        AP.cmd_evaluate(_args(tmp_path, dataset, "evaluate"), log=quiet)
