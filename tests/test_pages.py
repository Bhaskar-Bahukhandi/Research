"""Tests for the Phase 3 page store, loading, FAISS baseline, recall and the question guard.

Protocol: notes/protocol.md, tenth note of 2026-11-30.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3 import pages as P  # noqa: E402
from phase3 import questions as Q  # noqa: E402

RELS = sorted(set(P.TYPE_RELATION.values()))


def _toy(n_ent=30, n_rel=3, n=120, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, [n_ent, n_rel, n_ent], size=(n, 3))
    t = np.unique(np.vstack([t, [[i, 0, (i + 1) % n_ent] for i in range(n_ent)], [[3, 1, 3]]]), axis=0)
    return t


def _store(tmp_path, triples, n_ent, n_rel, page_size=P.PAGE_SIZE, d=8, rank=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    arrays = P.build_pages(triples, n_ent, n_rel, page_size)
    arrays.update(states=torch.randn(n_ent, d, generator=g).numpy().astype(np.float32),
                  U=torch.randn(n_rel, 2, d // 2, rank, generator=g).numpy().astype(np.float32),
                  V=torch.randn(n_rel, 2, d // 2, rank, generator=g).numpy().astype(np.float32))
    P.write_store(tmp_path / "store", arrays, dict(rules="test"))
    return P.read_store(tmp_path / "store"), arrays


def test_label_steps_follow_the_type_chain():
    assert P.label_steps("movie_to_actor_to_movie", RELS) == [(RELS.index("starred_actors"), 1),
                                                              (RELS.index("starred_actors"), -1)]
    assert P.label_steps("tag_to_movie", RELS) == [(RELS.index("has_tags"), -1)]
    assert P.label_steps("movie_to_tags", RELS) == [(RELS.index("has_tags"), 1)]
    assert P.label_steps("writer_to_movie_to_imdbvotes", RELS) == [(RELS.index("written_by"), -1),
                                                                   (RELS.index("has_imdb_votes"), 1)]
    with pytest.raises(ValueError):
        P.label_steps("actor_to_writer", RELS)


@pytest.mark.parametrize("page_size", [64, 4])
def test_pages_hold_each_triple_on_its_head_and_tail_pages(page_size):
    triples = _toy()
    a = P.build_pages(triples, 30, 3, page_size)
    sizes = np.diff(a["offsets"])
    assert sizes.max() <= page_size and sizes.min() >= 1
    loops = int((triples[:, 0] == triples[:, 2]).sum())
    assert loops >= 1 and len(a["triples"]) == 2 * len(triples) - loops
    page_of_slot = np.repeat(np.arange(len(sizes)), sizes)
    anchors = a["anchor"][page_of_slot]
    rows = a["triples"].astype(np.int64)
    assert ((rows[:, 0] == anchors) | (rows[:, 2] == anchors)).all()
    for e in range(30):
        pages = range(a["entity_pages"][e], a["entity_pages"][e + 1])
        assert all(a["anchor"][p] == e for p in pages)
        got = np.concatenate([rows[a["offsets"][p]:a["offsets"][p + 1]] for p in pages])
        want = triples[(triples[:, 0] == e) | (triples[:, 2] == e)]
        assert sorted(map(tuple, got)) == sorted(map(tuple, want))
        # order: relation, then anchor as head before anchor as tail, then the other entity
        key = [(r, 0 if h == e else 1, t if h == e else h) for h, r, t in got]
        assert key == sorted(key)
        # only the last page of an entity may be short
        assert all(a["offsets"][p + 1] - a["offsets"][p] == page_size for p in list(pages)[:-1])
    for p in range(len(sizes)):
        rels = set(rows[a["offsets"][p]:a["offsets"][p + 1], 1].tolist())
        assert {r for r in range(3) if (int(a["relation_mask"][p]) >> r) & 1} == rels


def test_store_round_trip_and_tamper_check(tmp_path):
    store, arrays = _store(tmp_path, _toy(), 30, 3)
    for name in P.ARRAYS:
        assert np.array_equal(np.asarray(getattr(store, name)), arrays[name])
        assert getattr(store, name).dtype == arrays[name].dtype
    with pytest.raises(FileExistsError):
        P.write_store(tmp_path / "store", arrays, {})
    del store                                  # release the memory maps (Windows locks mapped files)
    import gc
    gc.collect()
    path = tmp_path / "store" / "states.npy"
    blob = bytearray(path.read_bytes())
    blob[-1] ^= 1
    path.write_bytes(bytes(blob))
    with pytest.raises(ValueError, match="does not match"):
        P.read_store(tmp_path / "store")


def test_rotations_match_the_model_and_steps_invert(tmp_path):
    store, _ = _store(tmp_path, _toy(), 30, 3)
    R = store.rotations()
    from rtvm.holonomy_model import HolonomyModel
    m = HolonomyModel(30, 3, n_blocks=2, b=4, rank=2)
    with torch.no_grad():
        m.psi.copy_(torch.from_numpy(np.array(store.states)))
        m.U.copy_(torch.from_numpy(np.array(store.U)))
        m.V.copy_(torch.from_numpy(np.array(store.V)))
        assert np.allclose(m.rotations().numpy(), R, atol=1e-6)
        x = P.predicted_states(store.states, R, 5, [(1, 1)])
        d_model = m.single_distance(torch.tensor([5]), torch.tensor([1]), torch.tensor([7])).item()
    assert np.isclose(np.linalg.norm(x[1] - store.states[7]), d_model, atol=1e-5)
    x = P.predicted_states(store.states, R, 5, [(2, 1), (2, -1), (0, -1), (0, 1)])
    assert np.allclose(x[2], x[0], atol=1e-5) and np.allclose(x[4], x[0], atol=1e-5)


def test_split_budget():
    assert P.split_budget(9, 2) == [5, 4]
    assert P.split_budget(10, 3) == [4, 3, 3]
    assert P.split_budget(0, 2) == [0, 0]
    assert P.split_budget(10, 1) == [10]
    assert P.split_budget(5, 0) == []


def _line_kb():
    # topic 0 -r0-> {1, 2}; 1 -r1-> 3; 2 -r1-> 4; 5 is unrelated
    return np.array([[0, 0, 1], [0, 0, 2], [1, 1, 3], [2, 1, 4], [5, 2, 0]])


def test_load_pages_follows_steps_and_ranks_by_distance(tmp_path):
    store, arrays = _store(tmp_path, _line_kb(), 6, 3)
    R = store.rotations()
    steps = [(0, 1), (1, 1)]
    x = P.predicted_states(store.states, R, 0, steps)
    # level 0: the topic's pages with r0; level 1: one page, the candidate nearest x_1
    pages = P.load_pages(store, x, 0, steps, k=2)
    assert len(pages) == 2 and pages[0] == store.pages_of(0)[0]
    d1, d2 = (np.linalg.norm(store.states[e] - x[1]) for e in (1, 2))
    assert store.anchor[pages[1]] == (1 if d1 <= d2 else 2)
    # with room for both, both candidates load and every gold path is recalled
    pages = P.load_pages(store, x, 0, steps, k=5)
    assert sorted(int(store.anchor[p]) for p in pages) == [0, 1, 2]
    assert P.has_gold_path(store.union(pages), 0, [0, 1], [3]) and P.has_gold_path(store.union(pages), 0, [0, 1], [4])
    # 1-hop loads level 0 only; k = 1 never exceeds the budget
    assert P.load_pages(store, x[:2], 0, steps[:1], k=10) == [store.pages_of(0)[0]]
    assert len(P.load_pages(store, x, 0, steps, k=1)) == 1


def test_load_pages_respects_k_on_hubs(tmp_path):
    hub = np.array([[0, 0, i] for i in range(1, 40)] + [[i, 1, 39 + i] for i in range(1, 40)])
    store, _ = _store(tmp_path, hub, 79, 2, page_size=4)
    steps = [(0, 1), (1, 1)]
    x = P.predicted_states(store.states, store.rotations(), 0, steps)
    for k in (1, 3, 10, 20):
        pages = P.load_pages(store, x, 0, steps, k)
        assert len(pages) == len(set(pages)) <= k
        assert all(store.anchor[p] == 0 for p in pages[:min(k, 10)])   # the hub's 10 pages come first


def test_take_pages_gives_k_distinct_split_over_queries():
    nn = np.array([[0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8, 9], [1, 0, 10, 11, 12, 13]])
    assert P.take_pages(nn, 6) == [0, 1, 6, 7, 10, 11]
    assert P.take_pages(nn[:1], 4) == [0, 1, 2, 3]
    for k in range(1, 7):
        got = P.take_pages(nn, k)
        assert len(got) == len(set(got)) == k


def test_flat_index_is_exact_and_keys_are_page_means(tmp_path):
    store, _ = _store(tmp_path, _toy(), 30, 3)
    keys = P.page_keys(store)
    p = 7
    ents = np.unique(store.page(p)[:, [0, 2]])
    assert np.allclose(keys[p], np.asarray(store.states)[ents].mean(0), atol=1e-6)
    q = np.random.default_rng(1).normal(size=(3, keys.shape[1])).astype(np.float32)
    _, nn = P.flat_index(keys).search(q, 5)
    brute = np.argsort(((keys[None] - q[:, None]) ** 2).sum(-1), axis=1, kind="stable")[:, :5]
    assert np.array_equal(nn, brute)
    assert len(P.faiss_pages(P.flat_index(keys), q, 5)) == 5


def test_gold_path_needs_the_relation_sequence_in_either_direction():
    t = np.array([[10, 0, 1], [2, 1, 1], [2, 0, 3]])
    assert P.has_gold_path(t, 10, [0, 1], [2])          # 10 -r0-> 1 <-r1- 2
    assert not P.has_gold_path(t, 10, [1, 0], [2])      # wrong order
    assert not P.has_gold_path(t, 10, [0], [2])         # wrong length
    assert P.has_gold_path(t, 1, [0], [10])             # backward edge
    assert not P.has_gold_path(t[:1], 10, [0, 1], [2])  # edge missing


def test_gold_path_visits_no_entity_twice():
    # movie 0 starred actor 1 (r0), released in year 2 (r1); movie 3 also starred 1, released in 4
    t = np.array([[0, 0, 1], [0, 1, 2], [3, 0, 1], [3, 1, 4]])
    seq = [0, 0, 1]                                     # movie_to_actor_to_movie_to_year
    assert not P.has_gold_path(t, 0, seq, [2])          # 0 -> 1 -> back to 0 -> 2: a walk, not a path
    assert P.has_gold_path(t, 0, seq, [4])              # 0 -> 1 -> 3 -> 4
    assert not P.has_gold_path(t[:2], 0, seq, [2, 4])   # one page around the topic: no 3-hop path
    loop = np.array([[5, 2, 5]])
    assert not P.has_gold_path(loop, 5, [2], [5])       # a self-loop puts the topic twice
    # back to the topic through a different relation is still a revisit
    t2 = np.array([[0, 0, 1], [0, 1, 1], [0, 2, 7]])
    assert not P.has_gold_path(t2, 0, [0, 1, 2], [7])
    adj = P.relation_adjacency(t)
    assert P.gold_path_exists(adj, 0, seq, [4]) and not P.gold_path_exists(adj, 0, seq, [2])


def test_query_vectors():
    x = np.arange(12.0).reshape(4, 3)  # h = 3
    assert len(P.query_vectors(x, "a")) == 1 and len(P.query_vectors(x, "b")) == 3 and len(P.query_vectors(x, "c")) == 4
    assert len(P.query_vectors(x[:2], "b")) == 1


def test_choose_prefers_recall_then_the_earlier_set():
    spec = importlib.util.spec_from_file_location("pages_cli", ROOT / "experiments" / "pages.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    rep = {"hops": {"1-hop": {"faiss": {"a": {"10": 0.5}, "b": {"10": 0.5}, "c": {"10": 0.4}}},
                    "2-hop": {"faiss": {"a": {"10": 0.1}, "b": {"10": 0.3}, "c": {"10": 0.6}}}}}
    got = cli.choose_query_sets(rep)
    assert got["1-hop"]["query_set"] == "a" and got["2-hop"]["query_set"] == "c"


# ---------------------------------------------------------------------------- questions and the guard

def test_parse_questions():
    qs = Q.parse_questions("what did [Ann Lee] direct\tX|Y\nwho wrote [Z]\tW\n", "director_to_movie\nmovie_to_writer\n")
    assert qs[0] == Q.Question("what did [Ann Lee] direct", "Ann Lee", ("X", "Y"), "director_to_movie")
    with pytest.raises(ValueError):
        Q.parse_questions("no topic\tX\n", "movie_to_year\n")
    with pytest.raises(ValueError):
        Q.parse_questions("[a]\tX\n", "")


def _repo(tmp_path, protocol: str):
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "protocol.md").write_text(protocol, encoding="utf-8")
    run("add", ".")
    run("commit", "-qm", "x")
    return run


def test_test_questions_are_closed_without_a_test_run_line(tmp_path):
    _repo(tmp_path, "- note with ρ: `G3 test run: commit <40 hex>`\n")
    with pytest.raises(PermissionError, match="no `G3 test run"):
        Q.check_test_allowed(tmp_path)


def test_test_questions_open_only_for_the_named_code(tmp_path):
    run = _repo(tmp_path, "start\n")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    run("add", ".")
    run("commit", "-qm", "code")
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    protocol = tmp_path / "notes" / "protocol.md"
    protocol.write_text(f"start\nG3 test run: commit {code}\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="not clean"):
        Q.check_test_allowed(tmp_path)
    run("commit", "-qam", "the test-run note")       # HEAD = the note's commit, C = the code's
    assert Q.check_test_allowed(tmp_path) == code
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    run("commit", "-qam", "code changed after the named commit")
    with pytest.raises(PermissionError, match="outside notes"):
        Q.check_test_allowed(tmp_path)
    protocol.write_text(f"start\nG3 test run: commit {'f' * 40}\n", encoding="utf-8")
    run("commit", "-qam", "names an unknown commit")
    with pytest.raises(PermissionError, match="not HEAD or an ancestor"):
        Q.check_test_allowed(tmp_path)


def test_real_test_questions_are_closed():
    with pytest.raises(PermissionError):
        Q.load_questions("1-hop", "test")


def test_question_files_are_checked_against_the_record(tmp_path):
    rec = {"files": {"1-hop/dev": {"questions": {"file": "q.txt", "sha256": "0" * 64},
                                   "qtype": {"file": "t.txt", "sha256": "0" * 64}}}}
    (tmp_path / "rec.json").write_text(json.dumps(rec), encoding="utf-8")
    (tmp_path / "q.txt").write_text("[a]\tb\n", encoding="utf-8")
    (tmp_path / "t.txt").write_text("movie_to_year\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        Q.load_questions("1-hop", "dev", data=tmp_path, record=tmp_path / "rec.json")


# ---------------------------------------------------------------------------- LSH

def _keys(n=400, d=16, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)


def test_lsh_finds_a_key_from_itself_and_reranks_exactly():
    from phase3.lsh import MultiProbeLSH
    keys = _keys()
    lsh = MultiProbeLSH(keys, bits=8, tables=4, seed=0)
    ids, n_cand = lsh.search(keys[:20], 5, probes=0)
    assert (ids[:, 0] == np.arange(20)).all() and (n_cand >= 1).all()
    for q, row in zip(keys[:20], ids):
        found = row[row >= 0]
        d = ((keys[found] - q) ** 2).sum(1)
        assert (np.diff(d) >= 0).all()                  # nearest first among candidates
        cand = lsh.candidates(q, 0)
        best = cand[np.argsort(((keys[cand] - q) ** 2).sum(1), kind="stable")[:5]]
        assert set(best) == set(found)


def test_lsh_probes_add_the_nearest_single_bit_flips():
    from phase3.lsh import MultiProbeLSH
    keys = _keys()
    lsh = MultiProbeLSH(keys, bits=6, tables=2, seed=1)
    q = np.random.default_rng(5).normal(size=16).astype(np.float32)
    c0, c2, call = (set(lsh.candidates(q, p).tolist()) for p in (0, 2, 6))
    assert c0 <= c2 <= call
    proj = lsh._project(q[None])[0]
    codes = lsh._codes(proj[None])[0]
    want = set()
    for t in range(2):
        for code in [int(codes[t])] + [int(codes[t]) ^ (1 << b) for b in range(6)]:
            want |= set(lsh.buckets[t].get(code, np.zeros(0, int)).tolist())
    assert call == want


def test_lsh_pads_when_few_candidates():
    from phase3.lsh import MultiProbeLSH
    keys = _keys(n=10)
    lsh = MultiProbeLSH(keys, bits=16, tables=1, seed=0)
    ids, n_cand = lsh.search(keys[:1], 8, probes=0)
    assert ids[0, 0] == 0 and (ids[0, n_cand[0]:] == -1).all()


def test_lsh_with_one_bit_and_all_probes_is_exact():
    from phase3.lsh import MultiProbeLSH
    keys = _keys(n=50)
    lsh = MultiProbeLSH(keys, bits=1, tables=1, seed=0)
    ids, n_cand = lsh.search(keys[:5] + 0.01, 10, probes=1)
    assert (n_cand == 50).all()
    exact = np.argsort(((keys[None] - (keys[:5] + 0.01)[:, None]) ** 2).sum(-1), axis=1, kind="stable")[:, :10]
    assert np.array_equal(ids, exact)


def test_lsh_selection_rule():
    spec = importlib.util.spec_from_file_location("pages_cli2", ROOT / "experiments" / "pages.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    rows = [dict(bits=8, neighbour_recall_at_10=0.95, mean_candidates=900.0),
            dict(bits=10, neighbour_recall_at_10=0.91, mean_candidates=300.0),
            dict(bits=12, neighbour_recall_at_10=0.91, mean_candidates=300.0),
            dict(bits=14, neighbour_recall_at_10=0.70, mean_candidates=50.0)]
    assert cli.select_lsh(rows)["bits"] == 10                       # fewest candidates, then grid order
    assert cli.select_lsh(rows, target=0.99)["bits"] == 8           # none reaches: highest recall
    assert cli.neighbour_recall(np.array([[1, 2, -1]]), np.array([[2, 3, 1]])) == pytest.approx(2 / 3)
    assert len(cli.LSH_GRID) == 60
