"""Tests for the page system's answerer and the Phase 3 artifact loaders.

Protocol: notes/protocol.md, fifteenth note of 2026-12-01.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3 import answerer as A  # noqa: E402
from phase3 import artifacts  # noqa: E402
from phase3 import encoder as E  # noqa: E402
from phase3 import pages as P  # noqa: E402
from phase3.metaqa import array_sha256  # noqa: E402
from phase3.questions import Question  # noqa: E402

STARRED, DIRECTED, LOOP = 0, 1, 2


def _small_kb():
    """Films F=0, G=1; actor a=2; directors dF=3, dG=4; F has a self-loop under relation 2."""
    return np.array([[0, STARRED, 2], [1, STARRED, 2], [0, DIRECTED, 3], [1, DIRECTED, 4], [0, LOOP, 0]])


def _store(tmp_path, triples, n_ent, n_rel, page_size=P.PAGE_SIZE, d=8, rank=2, seed=0, states=None):
    g = torch.Generator().manual_seed(seed)
    arrays = P.build_pages(np.asarray(triples), n_ent, n_rel, page_size)
    arrays.update(states=(torch.randn(n_ent, d, generator=g).numpy() if states is None else states).astype(np.float32),
                  U=torch.randn(n_rel, 2, d // 2, rank, generator=g).numpy().astype(np.float32),
                  V=torch.randn(n_rel, 2, d // 2, rank, generator=g).numpy().astype(np.float32))
    P.write_store(tmp_path / "store", arrays, dict(rules="test"))
    return P.read_store(tmp_path / "store")


# ---------------------------------------------------------------------------- the rule

def test_step_follows_the_direction():
    T = _small_kb()
    assert A.step(T, [0], (STARRED, 1)).tolist() == [2]
    assert A.step(T, [2], (STARRED, -1)).tolist() == [0, 1]
    assert A.step(T, [2], (STARRED, 1)).tolist() == []
    assert A.step(T, [0, 1], (DIRECTED, 1)).tolist() == [3, 4]


def test_traverse_removes_the_topic_from_step_two_on():
    T = _small_kb()
    # movie_to_actor_to_movie from F: A_1 = {a}, A_2 = {F, G} minus F
    assert A.traverse(T, 0, [(STARRED, 1), (STARRED, -1)]).tolist() == [1]
    # ... to_director: F was removed at step 2, so F's director is not reached through F
    assert A.traverse(T, 0, [(STARRED, 1), (STARRED, -1), (DIRECTED, 1)]).tolist() == [4]
    # 1-hop keeps the topic (A_1 = step(s_1, {t})): the self-loop reaches F itself
    assert A.traverse(T, 0, [(LOOP, 1)]).tolist() == [0]
    # a later step that comes back to the topic loses it: F -> a -> {F, G} - F = {G} -> a -> {F, G} - F
    assert A.traverse(T, 0, [(STARRED, 1), (STARRED, -1), (STARRED, 1), (STARRED, -1)]).tolist() == [1]
    with pytest.raises(ValueError):
        A.traverse(T, 0, [])


def test_traverse_over_a_subset_reaches_a_subset():
    T = _small_kb()
    full = set(A.traverse(T, 2, [(STARRED, -1), (DIRECTED, 1)]).tolist())
    part = set(A.traverse(T[[0, 2]], 2, [(STARRED, -1), (DIRECTED, 1)]).tolist())
    assert full == {3, 4} and part == {3}


def test_fallback_takes_the_answer_side_and_drops_the_topic_from_two_hops():
    T = _small_kb()
    assert A.fallback(T, 2, [(DIRECTED, 1)]).tolist() == [3, 4]                 # tails of a forward step
    assert A.fallback(T, 2, [(STARRED, -1)]).tolist() == [0, 1]                 # heads of a backward step
    assert A.fallback(T, 0, [(STARRED, 1), (STARRED, -1)]).tolist() == [1]      # h >= 2: topic F dropped
    assert A.fallback(T, 0, [(STARRED, -1)]).tolist() == [0, 1]                 # h = 1: kept


def test_rank_by_distance_ties_to_the_lower_id_or_by_id_alone():
    states = np.array([[0.0, 0], [3, 0], [1, 0], [1, 0], [5, 0]], dtype=np.float32)
    x = np.array([1.0, 0.0])
    assert A.rank([4, 3, 2, 1, 0], x, states).tolist() == [2, 3, 0, 1, 4]
    assert A.rank([4, 3, 2, 3], None, None, "entity_id").tolist() == [2, 3, 4]
    assert A.rank([], x, states).tolist() == []
    with pytest.raises(ValueError):
        A.rank([1], x, states, "holonomy")


def test_answer_prefers_the_traversal_then_the_fallback_then_none():
    T = _small_kb()
    states = np.zeros((5, 2), dtype=np.float32)
    states[3] = [0.1, 0]                                  # dF: nearest x_h, but only the fallback holds it
    states[4] = [9.0, 0]
    x = np.zeros(2)
    a = A.answer(T, 0, [(STARRED, 1), (STARRED, -1), (DIRECTED, 1)], x, states)
    assert a == A.Answer(4, "traversal", 1)
    b = A.answer(T[[0, 2, 3]], 0, [(STARRED, 1), (STARRED, -1), (DIRECTED, 1)], x, states)
    assert b == A.Answer(3, "fallback", 2)                 # traversal reaches nothing; fallback ranks dF, dG
    c = A.answer(T[[0, 1]], 0, [(STARRED, 1), (STARRED, -1), (DIRECTED, 1)], x, states)
    assert c == A.Answer(None, "none", 0)


def test_one_hop_falls_back_too():
    T = _small_kb()
    states = np.zeros((5, 2), dtype=np.float32)
    states[4] = [0.1, 0]
    # actor a is the head of no directed_by triple: the 1-hop traversal reaches nothing; the fallback ranks dF, dG
    assert A.answer(T, 2, [(DIRECTED, 1)], np.array([0.1, 0.0]), states) == A.Answer(4, "fallback", 2)


def test_the_entity_id_ranking_holds_in_the_fallback_too():
    T = _small_kb()[[0, 2, 3]]                     # F -> a; F -> dF; G -> dG: from F, a leads back only to F
    states = np.zeros((5, 2), dtype=np.float32)
    states[3], states[4] = [9, 0], [0.1, 0]        # distance prefers dG (4), id prefers dF (3)
    steps, x = [(STARRED, 1), (STARRED, -1), (DIRECTED, 1)], np.zeros(2)
    assert A.answer(T, 0, steps, x, states, "entity_id") == A.Answer(3, "fallback", 2)
    assert A.answer(T, 0, steps, x, states, "distance") == A.Answer(4, "fallback", 2)


def test_rank_distances_are_float64():
    states = np.array([[0, 0], [1, 0]], dtype=np.float32)
    x = np.array([0.5 + 1e-12, 0.0])               # nearer entity 1 in float64; a tie (to id 0) in float32
    assert A.rank([0, 1], x, states).tolist() == [1, 0]


def test_the_rule_keeps_ids_beyond_int16():
    T = _small_kb() + np.array([40_000, 0, 40_000])    # kb.txt has 43,234 entities
    assert A.step(T, [40_002], (STARRED, -1)).tolist() == [40_000, 40_001]
    assert A.traverse(T, 40_000, [(STARRED, 1), (STARRED, -1), (DIRECTED, 1)]).tolist() == [40_004]
    assert A.fallback(T, 40_002, [(DIRECTED, 1)]).dtype == np.int64


def _metaqa_available() -> bool:
    return (ROOT / "data/metaqa/kb.txt").exists() and (ROOT / "data/metaqa/2-hop/vanilla/qa_train.txt").exists()


def _comma_split(got: set, gold: set) -> bool:
    """A 1-hop gold set outside the rule's set only by titles with a comma that the gold set splits ('Paris,
    Texas' as 'Paris' and 'Texas'): one of the fifteenth note's exceptions. Over all of 1-hop train 40 gold
    sets are not inside the rule's set: 38 of these and 2 tag inconsistencies (neither in the draws below);
    on dev 2, both comma splits (checked once over the full files, 2026-12-04)."""
    pieces = {p.strip() for n in got if "," in n for p in n.split(",")}
    return (gold - got) <= pieces


@pytest.mark.skipif(not _metaqa_available(), reason="MetaQA files not present")
def test_traverse_reproduces_metaqa_train_gold_sets():
    """The fifteenth note: over all of kb.txt the rule gives every 2- and 3-hop gold set exactly, and for
    1-hop a superset (title merges) apart from the note's comma-split titles and tag inconsistencies.
    Checked on 300 train questions per hop for two fixed draws."""
    from phase3.metaqa import load_data
    from phase3.questions import load_questions
    kb = load_data(ROOT / "data/metaqa/kb.txt", ROOT / "saved/metaqa").kb
    eid = {e: i for i, e in enumerate(kb.entities)}
    for hop in ("1-hop", "2-hop", "3-hop"):
        qs = load_questions(hop, "train")
        for seed in (0, 182):                      # 182 draws two 1-hop comma splits ('Suddenly, Last Summer')
            for i in np.random.default_rng(seed).choice(len(qs), 300, replace=False):
                q = qs[int(i)]
                got = {kb.entities[e] for e in
                       A.traverse(kb.triples, eid[q.topic], P.label_steps(q.label, kb.relations)).tolist()}
                gold = set(q.answers)
                if hop == "1-hop":
                    assert gold <= got or _comma_split(got, gold), q.text
                else:
                    assert got == gold, q.text


# ---------------------------------------------------------------------------- page sets

class _Spy:
    """A FAISS index that records the query vectors it is given."""

    def __init__(self, index):
        self.index, self.queries = index, []

    def search(self, q, k):
        self.queries.append(np.array(q))
        return self.index.search(q, k)


def _toy_world(tmp_path, page_size=2):
    rng = np.random.default_rng(1)
    n_ent, n_rel = 24, 3
    T = np.unique(np.vstack([rng.integers(0, [n_ent, n_rel, n_ent], size=(90, 3)),
                             [[i, 0, (i + 1) % n_ent] for i in range(n_ent)]]), axis=0)
    store = _store(tmp_path, T, n_ent, n_rel, page_size=page_size)
    names = [f"e{i}" for i in range(n_ent)]
    return store, names, {n: i for i, n in enumerate(names)}


def test_answer_page_sets_matches_its_parts_and_picks_faiss_queries_by_predicted_h(tmp_path):
    store, names, eid = _toy_world(tmp_path)
    rot = store.rotations()
    spy = _Spy(P.flat_index(P.page_keys(store)))
    texts = ["what about [e3]", "who is [e7] with", "and [nobody] here", "then [e11]"]
    steps = [[(0, 1)], [(0, 1), (1, -1)], [(0, 1)], [(0, 1), (2, 1), (0, -1)]]
    sets = {1: "c", 2: "a", 3: "b"}
    out = A.answer_page_sets(texts, steps, eid, store, rot, spy, sets, k=4)
    assert out["topic"].tolist() == [3, 7, -1, 11] and out["h"].tolist() == [1, 2, 1, 3]
    # one batch, exactly each question's own query set (h=1 set c, h=2 set a, h=3 set b; no topic: none)
    want = np.ascontiguousarray(np.concatenate(
        [P.query_vectors(P.predicted_states(store.states, rot, t, s), sets[len(s)])
         for t, s in [(3, steps[0]), (7, steps[1]), (11, steps[3])]]), dtype=np.float32)
    assert len(spy.queries) == 1 and np.array_equal(spy.queries[0], want)
    _, nn = spy.index.search(want, 4)
    rows = {0: nn[0:2], 1: nn[2:3], 3: nn[3:6]}
    for i, t in [(0, 3), (1, 7), (3, 11)]:
        s = steps[i]
        x = P.predicted_states(store.states, rot, t, s)
        for name, pg, ranking in [("pages", P.load_pages(store, x, t, s, 4), "distance"),
                                  ("faiss", P.take_pages(rows[i], 4), "distance"),
                                  ("entity_id", P.load_pages(store, x, t, s, 4, order="entity_id"), "entity_id")]:
            a = A.answer(store.union(pg), t, s, x[-1], store.states, ranking)
            assert out[name]["entity"][i] == (-1 if a.entity is None else a.entity)
            assert A.SOURCES[out[name]["source"][i]] == a.source
            assert out[name]["pages"][i] == len(pg)
    for name in A.PAGE_SETS:                              # no topic: no pages, no answer
        assert (out[name]["entity"][2], A.SOURCES[out[name]["source"][2]], out[name]["pages"][2]) == (-1, "none", 0)


def test_entity_id_run_reads_no_state_or_rotation(tmp_path):
    store, names, eid = _toy_world(tmp_path)
    rot = store.rotations()
    texts, steps = ["q [e5]", "q [e9]"], [[(0, 1), (1, -1)], [(0, 1), (2, 1), (0, -1)]]
    base = A.answer_page_sets(texts, steps, eid, store, rot, None, {}, k=3, page_sets=("entity_id",))
    scrambled = dataclasses.replace(store, states=np.random.default_rng(7).normal(size=store.states.shape))
    other = A.answer_page_sets(texts, steps, eid, scrambled, rot[::-1].copy(), None, {}, k=3, page_sets=("entity_id",))
    assert np.array_equal(base["entity_id"]["entity"], other["entity_id"]["entity"])
    assert np.array_equal(base["entity_id"]["pages"], other["entity_id"]["pages"])


def test_entity_id_run_ignores_states_where_distance_would_differ(tmp_path):
    store, rot, eid = _ranking_world(tmp_path)
    cases = [(["q [e0]"], [[(0, 1)]], 5), (["q [e0]"], [[(0, 1), (1, 1)]], 2)]   # ranking; loading (k = 2)
    for texts, steps, k in cases:
        base = A.answer_page_sets(texts, steps, eid, store, rot, None, {}, k=k, page_sets=("pages", "entity_id"))
        assert base["pages"]["entity"][0] != base["entity_id"]["entity"][0]       # the world tells them apart
        flipped = dataclasses.replace(store, states=-np.asarray(store.states))
        other = A.answer_page_sets(texts, steps, eid, flipped, -rot, None, {}, k=k, page_sets=("entity_id",))
        assert other["entity_id"]["entity"][0] == base["entity_id"]["entity"][0]


def test_load_pages_entity_id_order(tmp_path):
    # topic 0 -> {1, 2, 3} by relation 0; each of 1..3 has one relation-1 page; states put 3 nearest
    T = np.array([[0, 0, 1], [0, 0, 2], [0, 0, 3], [1, 1, 4], [2, 1, 5], [3, 1, 6]])
    states = np.zeros((7, 8), dtype=np.float32)
    states[1, 0], states[2, 0], states[3, 0] = 9, 8, 0
    store = _store(tmp_path, T, 7, 2, page_size=1, states=states)
    rot = np.broadcast_to(np.eye(4, dtype=np.float32), (2, 2, 4, 4)).copy()
    x = P.predicted_states(store.states, rot, 0, [(0, 1), (1, 1)])
    by_dist = P.load_pages(store, x, 0, [(0, 1), (1, 1)], 4)
    by_id = P.load_pages(store, x, 0, [(0, 1), (1, 1)], 4, order="entity_id")
    anchors = lambda pg: [int(store.anchor[p]) for p in pg]      # noqa: E731
    assert anchors(by_dist) == [0, 0, 0, 3] and anchors(by_id) == [0, 0, 0, 1]
    with pytest.raises(ValueError):
        P.load_pages(store, x, 0, [(0, 1)], 4, order="holonomy")


def _ranking_world(tmp_path):
    """0 -r0-> {1, 2}; 1 -r1-> 3; 2 -r1-> 4; d = 2, one block, U_r0 = -I and U_r1 = I. So x_1 = -psi_0 sits
    on entity 2, while entity 1 is next to x_0 = psi_0."""
    T = np.array([[0, 0, 1], [0, 0, 2], [1, 1, 3], [2, 1, 4]])
    states = np.array([[1, 0], [0.9, 0.1], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
    store = _store(tmp_path, T, 5, 2, d=2, states=states)
    rot = np.zeros((2, 1, 2, 2))
    rot[0, 0], rot[1, 0] = -np.eye(2), np.eye(2)
    return store, rot, {f"e{i}": i for i in range(5)}


def test_page_sets_rank_by_x_h_and_the_entity_id_run_by_id(tmp_path):
    store, rot, eid = _ranking_world(tmp_path)
    idx = P.flat_index(P.page_keys(store))
    out = A.answer_page_sets(["q [e0]"], [[(0, 1)]], eid, store, rot, idx, {1: "c", 2: "c", 3: "c"}, k=5)
    assert out["pages"]["entity"][0] == 2 and out["faiss"]["entity"][0] == 2    # nearest x_1, not x_0
    assert out["entity_id"]["entity"][0] == 1                                    # the lower id


def test_the_entity_id_run_loads_by_id(tmp_path):
    store, rot, eid = _ranking_world(tmp_path)
    # k = 2: the topic's page and one level-1 page; by distance entity 2's page (nearest x_1), by id entity 1's
    out = A.answer_page_sets(["q [e0]"], [[(0, 1), (1, 1)]], eid, store, rot, None, {}, k=2,
                             page_sets=("pages", "entity_id"))
    assert out["pages"]["entity"][0] == 4 and out["entity_id"]["entity"][0] == 3


def test_topic_name():
    assert A.topic_name("which films did [Tom Hanks] star in") == "Tom Hanks"
    with pytest.raises(ValueError):
        A.topic_name("no topic here")
    with pytest.raises(ValueError):
        A.topic_name("[a] and [b]")


def test_inference_reaches_neither_the_label_nor_the_hop_count():
    params = list(inspect.signature(A.answer_page_sets).parameters)
    assert params[:2] == ["texts", "steps"] and not {"labels", "questions", "hops", "answers"} & set(params)
    cli = _cli()
    vocab = E.Vocab(E.SPECIALS + ("<t>", "who", "what", "directed"), ("movie_to_actor", "movie_to_directed_by"))
    torch.manual_seed(0)
    model = E.QuestionEncoder(len(vocab.tokens), len(vocab.labels)).eval()
    qs = [Question("who directed [X]", "X", ("a",), "movie_to_actor"), Question("what [Y]", "Y", ("b",), "movie_to_actor")]
    other = [dataclasses.replace(q, label="movie_to_directed_by", answers=("zzz",)) for q in qs]
    assert cli.predicted_labels(model, vocab, qs) == cli.predicted_labels(model, vocab, other)


# ---------------------------------------------------------------------------- scoring

def test_score_counts_sources_hits_and_groups():
    names = ["F", "G", "a", "d1", "d2"]
    res = dict(topic=np.array([0, 1, -1, 0]), h=np.array([1, 2, 1, 1]))
    for name in A.PAGE_SETS:
        res[name] = dict(entity=np.array([2, 3, -1, 4]), source=np.array([0, 1, 2, 0], dtype=np.int8),
                         pages=np.array([3, 5, 0, 2]))
    gold = [("a",), ("d2",), ("a",), ("d2", "x")]
    rep = A.score(res, gold, names, 1, np.array([True, False, True, True]), multi_year={0})
    assert rep["questions"] == 4 and rep["topic_not_in_kb"] == 1 and rep["predicted_hop_differs"] == 1
    assert rep["label_accuracy"] == 0.75
    r = rep["pages"]
    assert r["hits_at_1"] == 0.5 and r["pages_loaded_mean"] == pytest.approx(10 / 3)
    assert r["sources"]["traversal"] == dict(count=2, share=0.5, hits_at_1=1.0)
    assert r["sources"]["fallback"] == dict(count=1, share=0.25, hits_at_1=0.0)
    assert r["sources"]["none"] == dict(count=1, share=0.25, hits_at_1=0.0)
    assert r["multi_release_year_topic"] == dict(questions=2, hits_at_1=1.0)
    rep2 = A.score(res, gold, names, 2, None, multi_year={0})
    assert "label_accuracy" not in rep2 and "multi_release_year_topic" not in rep2["pages"]
    assert rep2["predicted_hop_differs"] == 3


def test_score_a_miss_never_matches_the_last_entity_name():
    names = ["F", "G", "a"]
    res = dict(topic=np.array([0, -1]), h=np.array([1, 1]))
    for name in A.PAGE_SETS:
        res[name] = dict(entity=np.array([-1, -1]), source=np.array([2, 2], dtype=np.int8), pages=np.array([1, 0]))
    assert A.score(res, [("a",), ("a",)], names, 1)["pages"]["hits_at_1"] == 0.0     # -1 is no answer, not names[-1]


def test_score_matches_names_exactly_and_averages_pages_over_questions_with_a_topic():
    names = ["aamir khan", "F"]
    res = dict(topic=np.array([1, 1, -1]), h=np.array([1, 1, 1]))
    for name in A.PAGE_SETS:     # a topic with pages loaded but no answer still counts in the pages mean
        res[name] = dict(entity=np.array([0, -1, -1]), source=np.array([0, 2, 2], dtype=np.int8),
                         pages=np.array([4, 6, 0]))
    rep = A.score(res, [("Aamir Khan",), ("x",), ("x",)], names, 1)
    assert rep["pages"]["hits_at_1"] == 0.0 and rep["pages"]["pages_loaded_mean"] == 5.0


def test_multi_year_topics():
    rels = ["directed_by", "release_year"]
    T = np.array([[0, 1, 5], [0, 1, 6], [1, 1, 5], [2, 0, 7], [2, 0, 8]])
    assert A.multi_year_topics(T, rels) == {0}


# ---------------------------------------------------------------------------- artifacts

def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                   cwd=root, check=True, capture_output=True)


def test_query_sets_are_hashed_from_the_bytes_read_and_checked_against_the_commit(tmp_path):
    rel = artifacts.QUERY_SET_RECORD
    f = tmp_path / rel
    f.parent.mkdir(parents=True)
    body = json.dumps(dict(choice={f"{h}-hop": dict(query_set=q) for h, q in ((1, "c"), (2, "a"), (3, "c"))}),
                      indent=1) + "\n"
    f.write_bytes(body.encode())
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "x")
    sets, ident = artifacts.query_sets(tmp_path)
    assert sets == {1: "c", 2: "a", 3: "c"} and ident["is_committed"]
    f.write_bytes(body.replace("\n", "\r\n").encode())               # a CRLF checkout is the same file
    assert artifacts.query_sets(tmp_path)[1]["is_committed"]
    f.write_bytes(body.replace('"a"', '"b"').encode())
    sets, ident = artifacts.query_sets(tmp_path)
    assert sets[2] == "b" and not ident["is_committed"]


def test_query_sets_not_at_head_or_unknown(tmp_path):
    f = tmp_path / artifacts.QUERY_SET_RECORD
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(dict(choice={f"{h}-hop": dict(query_set="a") for h in (1, 2, 3)})) + "\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    (tmp_path / "x").write_text("x")
    _git(tmp_path, "add", "x")
    _git(tmp_path, "commit", "-qm", "x")
    assert not artifacts.query_sets(tmp_path)[1]["is_committed"]          # the file is not in HEAD
    f.write_text(json.dumps(dict(choice={f"{h}-hop": dict(query_set="z") for h in (1, 2, 3)})), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown query set"):
        artifacts.query_sets(tmp_path)


def _store_root(tmp_path, T, weights_sha="w" * 64, kb_sha=True):
    arrays = P.build_pages(T, 3, 1)
    arrays.update(states=np.zeros((3, 2), np.float32), U=np.zeros((1, 2, 1, 1), np.float32),
                  V=np.zeros((1, 2, 1, 1), np.float32))
    sources = dict(weights_raw_sha256=weights_sha) | (dict(kb_triples_sha256=array_sha256(T)) if kb_sha else {})
    P.write_store(tmp_path / artifacts.STORE_DIR, arrays, dict(rules="t", sources=sources))
    wr = tmp_path / artifacts.WEIGHTS_RECORD
    wr.parent.mkdir(parents=True)
    wr.write_text(json.dumps(dict(weights=dict(sha256="w" * 64))), encoding="utf-8")
    sr = tmp_path / artifacts.STORE_RECORD
    sr.parent.mkdir(parents=True, exist_ok=True)
    return sr


def test_open_store_identity(tmp_path):
    T = np.array([[0, 0, 1], [1, 0, 2]])
    sr = _store_root(tmp_path, T)
    assert artifacts.open_store(T, tmp_path)[1]["is_recorded_store"] is False      # no store record
    sr.write_text("{}\n", encoding="utf-8")                                         # the record of another store
    assert artifacts.open_store(T, tmp_path)[1]["is_recorded_store"] is False
    sr.write_bytes((tmp_path / artifacts.STORE_DIR / "manifest.json").read_bytes().replace(b"\n", b"\r\n"))
    _, ident = artifacts.open_store(T, tmp_path)
    assert ident["is_recorded_store"] is True and ident["kb_triples_sha256"] == array_sha256(T)


def test_open_store_refuses_another_model_or_another_kb(tmp_path):
    T = np.array([[0, 0, 1], [1, 0, 2]])
    _store_root(tmp_path, T)
    with pytest.raises(ValueError, match="this kb.txt"):
        artifacts.open_store(T[::-1].copy(), tmp_path)
    (tmp_path / artifacts.WEIGHTS_RECORD).write_text(json.dumps(dict(weights=dict(sha256="v" * 64))), encoding="utf-8")
    with pytest.raises(ValueError, match="retrained B"):
        artifacts.open_store(T, tmp_path)


def test_open_store_refuses_a_store_that_records_no_kb(tmp_path):
    T = np.array([[0, 0, 1], [1, 0, 2]])
    _store_root(tmp_path, T, kb_sha=False)
    with pytest.raises(ValueError, match="this kb.txt"):
        artifacts.open_store(T, tmp_path)


CLEAN = dict(commit="c" * 40, dirty=False, allow_dirty=False)


def _write_json(path, obj) -> bytes:
    body = (json.dumps(obj) + "\n").encode("utf-8")
    path.write_bytes(body)
    return body


def _encoder_root(tmp_path, seed=1):
    res = tmp_path / artifacts.ENCODER_RESULTS
    res.mkdir(parents=True)
    vocab = E.Vocab(E.SPECIALS + ("<t>", "who"), ("movie_to_actor", "movie_to_year"))
    vocab_sha = artifacts._lf_sha(_write_json(res / "vocab.json", vocab.to_json()))
    sel = dict(chosen=dict(trial=2, lr=E.lr_of(2), dropout=0.0), seed_0="trial_2", vocab_sha256_lf=vocab_sha,
               limit=0, code=dict(CLEAN))
    select_sha = artifacts._lf_sha(_write_json(res / "select.json", sel))
    torch.manual_seed(0)
    model = E.QuestionEncoder(len(vocab.tokens), len(vocab.labels))
    w = tmp_path / "runs/phase3/qa/encoder/seed_1.pt"
    w.parent.mkdir(parents=True)
    torch.save(model.state_dict(), w)
    rec = dict(system="encoder", run="seed_1", trial=2, seed=1, lr=E.lr_of(2), dropout=0.0, complete=True, limit=0,
               code=dict(CLEAN),
               weights=dict(path="runs/phase3/qa/encoder/seed_1.pt", sha256=artifacts.hashlib.sha256(w.read_bytes()).hexdigest()),
               vocab_sha256_lf=vocab_sha, select_record_sha256_lf=select_sha)
    _write_json(res / "seed_1.json", rec)
    return res, rec, model, w


def _seed0_root(tmp_path):
    """The chosen trial's record (trial_2.json, seed 0), with select.json holding its hash."""
    res, rec, _, w = _encoder_root(tmp_path)
    w.rename(w.with_name("trial_2.pt"))
    rec0 = {k: v for k, v in rec.items() if k != "select_record_sha256_lf"} | dict(
        run="trial_2", seed=0, weights=dict(rec["weights"], path="runs/phase3/qa/encoder/trial_2.pt"))
    sel = json.loads((res / "select.json").read_text(encoding="utf-8"))
    sel["trial_records_sha256_lf"] = {"trial_2": artifacts._lf_sha(_write_json(res / "trial_2.json", rec0))}
    _write_json(res / "select.json", sel)
    return res, rec0, sel


def test_load_encoder_checks_its_record_and_weights(tmp_path):
    res, rec, model, w = _encoder_root(tmp_path)
    got, vocab, ident = artifacts.load_encoder(1, tmp_path)
    assert ident["run"] == "seed_1" and ident["weights_sha256"] == rec["weights"]["sha256"]
    assert all(torch.equal(a, b) for a, b in zip(got.state_dict().values(), model.state_dict().values()))
    assert not got.training
    assert artifacts.encoder_run(0, tmp_path) == "trial_2"
    with pytest.raises(ValueError):
        artifacts.encoder_run(3, tmp_path)
    w.write_bytes(w.read_bytes() + b"x")                               # tampered weights
    with pytest.raises(ValueError, match="is not its weights"):
        artifacts.load_encoder(1, tmp_path)


@pytest.mark.parametrize("field,value,message", [
    ("select_record_sha256_lf", "0" * 64, "another selection record"),
    ("select_record_sha256_lf", None, "another selection record"),
    ("vocab_sha256_lf", "0" * 64, "it names another vocabulary"),
    ("complete", False, "complete, full, clean"),
    ("limit", 300, "complete, full, clean"),
    ("code", dict(CLEAN, dirty=True), "complete, full, clean"),
    ("code", dict(CLEAN, allow_dirty=True), "complete, full, clean"),
    ("code", dict(CLEAN, commit=None), "complete, full, clean"),
    ("code", None, "complete, full, clean"),
    ("run", "seed_2", "not the record of seed_1"),
    ("system", "a", "not the record of seed_1"),
    ("seed", 2, "its seed is 2"),
    ("lr", 1e-3, "settings are not the chosen trial's"),
    ("dropout", 0.1, "settings are not the chosen trial's"),
    ("weights", None, "records no weights"),
])
def test_load_encoder_refuses_a_record_that_does_not_fit(tmp_path, field, value, message):
    res, rec, _, _ = _encoder_root(tmp_path)
    rec[field] = value
    _write_json(res / "seed_1.json", rec)
    with pytest.raises(ValueError, match=message):
        artifacts.load_encoder(1, tmp_path)


@pytest.mark.parametrize("field,value,message", [
    ("limit", 300, "selection record is not from a full, clean run"),
    ("code", dict(CLEAN, dirty=True), "selection record is not from a full, clean run"),
    ("vocab_sha256_lf", "0" * 64, "the selection names another vocabulary"),
])
def test_load_encoder_refuses_a_selection_that_does_not_fit(tmp_path, field, value, message):
    res, _, _, _ = _encoder_root(tmp_path)
    sel = json.loads((res / "select.json").read_text(encoding="utf-8"))
    sel[field] = value
    _write_json(res / "select.json", sel)
    with pytest.raises(ValueError, match=message):
        artifacts.load_encoder(1, tmp_path)


def test_load_encoder_seed_0_is_the_trial_record_the_selection_read(tmp_path):
    res, rec0, sel = _seed0_root(tmp_path)
    assert artifacts.load_encoder(0, tmp_path)[2]["run"] == "trial_2"
    _write_json(res / "trial_2.json", dict(rec0, created="later"))      # another complete, clean record of trial 2
    with pytest.raises(ValueError, match="not the trial record the selection read"):
        artifacts.load_encoder(0, tmp_path)
    sel["trial_records_sha256_lf"]["trial_2"] = artifacts._lf_sha(_write_json(res / "trial_2.json", dict(rec0, trial=3)))
    _write_json(res / "select.json", sel)
    with pytest.raises(ValueError, match="not the chosen trial"):
        artifacts.load_encoder(0, tmp_path)
    sel["trial_records_sha256_lf"]["trial_2"] = artifacts._lf_sha(_write_json(res / "trial_2.json", dict(rec0, seed=1)))
    _write_json(res / "select.json", sel)
    with pytest.raises(ValueError, match="its seed is 1, not 0"):
        artifacts.load_encoder(0, tmp_path)


def test_load_encoder_reads_crlf_records_and_names_missing_weights(tmp_path):
    res, _, _, w = _encoder_root(tmp_path)
    lf = {f: (res / f).read_bytes() for f in ("select.json", "vocab.json", "seed_1.json")}
    for f, body in lf.items():                                            # a CRLF checkout is the same file
        (res / f).write_bytes(body.replace(b"\n", b"\r\n"))
    ident = artifacts.load_encoder(1, tmp_path)[2]
    assert ident["record_sha256_lf"] == artifacts.hashlib.sha256(lf["seed_1.json"]).hexdigest()
    assert ident["select_record_sha256_lf"] == artifacts.hashlib.sha256(lf["select.json"]).hexdigest()
    assert ident["vocab_sha256_lf"] == artifacts.hashlib.sha256(lf["vocab.json"]).hexdigest()
    w.unlink()
    with pytest.raises(ValueError, match="is missing"):
        artifacts.load_encoder(1, tmp_path)


def test_load_encoder_reads_a_crlf_seed_0(tmp_path):
    res, _, _ = _seed0_root(tmp_path)
    for f in ("select.json", "vocab.json", "trial_2.json"):
        (res / f).write_bytes((res / f).read_bytes().replace(b"\n", b"\r\n"))
    assert artifacts.load_encoder(0, tmp_path)[2]["run"] == "trial_2"


def test_load_encoder_refuses_another_runs_weights(tmp_path):
    res, rec, _, w = _encoder_root(tmp_path)
    other = w.with_name("seed_2.pt")
    other.write_bytes(w.read_bytes())                                     # valid weights, but seed 2's file
    _write_json(res / "seed_1.json", dict(rec, weights=dict(rec["weights"], path="runs/phase3/qa/encoder/seed_2.pt")))
    with pytest.raises(ValueError, match="its weights are not runs/phase3/qa/encoder/seed_1.pt"):
        artifacts.load_encoder(1, tmp_path)


# ---------------------------------------------------------------------------- the CLI

def _cli():
    spec = importlib.util.spec_from_file_location("answerer_cli", ROOT / "experiments/answerer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fail(*a, **k):
    pytest.fail("work started")


def test_a_recorded_run_is_refused_before_any_work(tmp_path, monkeypatch):
    cli = _cli()
    (tmp_path / "dev_seed_0.json").write_text("{}\n")
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    monkeypatch.setattr(cli, "code_state", lambda allow_dirty: dict(CLEAN))
    monkeypatch.setattr(cli, "load_data", _fail)
    monkeypatch.setattr(cli.artifacts, "load_encoder", _fail)
    with pytest.raises(SystemExit, match="recorded once"):
        cli.evaluate(SimpleNamespace(limit=0, allow_dirty=False), "dev_seed_0", _fail)
    with pytest.raises(SystemExit, match="recorded once"):                # `run` loads no encoder first
        cli.run_cmd(SimpleNamespace(seed=0, limit=0, allow_dirty=False))


def _cli_world(tmp_path, monkeypatch, committed=True, recorded=True):
    """The CLI over fakes: a toy kb, one question per file with label movie_to_director (1 hop), and a spy
    in place of answer_page_sets that keeps the steps and query sets it is given."""
    cli = _cli()
    kb = SimpleNamespace(entities=["F", "d", "a", "y"], relations=["directed_by", "release_year", "starred_actors"],
                         triples=np.array([[0, 0, 1], [0, 2, 2], [0, 1, 3]]))
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(cli, "code_state", lambda allow_dirty: dict(CLEAN, allow_dirty=allow_dirty))
    monkeypatch.setattr(cli, "load_data", lambda *a, **k: SimpleNamespace(kb=kb))
    monkeypatch.setattr(cli.artifacts, "open_store", lambda kb_triples: (
        SimpleNamespace(rotations=lambda: None), dict(is_recorded_store=recorded, kb_triples_sha256="k")))
    monkeypatch.setattr(cli.artifacts, "query_sets",
                        lambda: ({1: "c", 2: "a", 3: "c"}, dict(sha256_lf="s", is_committed=committed)))
    monkeypatch.setattr(cli.P, "page_keys", lambda store: None)
    monkeypatch.setattr(cli.P, "flat_index", lambda keys: None)
    monkeypatch.setattr(cli, "versions", lambda: {})
    monkeypatch.setattr(cli, "git", lambda *a: CLEAN["commit"])
    qs = {h: [Question(f"who directed [F] {h}", "F", ("d",), "movie_to_director")] for h in ("1-hop", "2-hop", "3-hop")}
    monkeypatch.setattr(cli, "dev_questions", lambda hop, limit: qs[hop])
    seen, written = [], []

    def spy(texts, steps, entity_index, store, rotations, index, query_sets, **kw):
        seen.append(([list(s) for s in steps], dict(query_sets)))
        n = len(texts)          # each page set its own answer (its index), so the saved arrays can be told apart
        out = {k: dict(entity=np.full(n, i), source=np.full(n, i, np.int8), pages=np.full(n, i, np.int16))
               for i, k in enumerate(A.PAGE_SETS)}
        out.update(topic=np.zeros(n, np.int64), h=np.array([len(s) for s in steps], np.int8))
        return out
    monkeypatch.setattr(cli.A, "answer_page_sets", spy)
    monkeypatch.setattr(cli, "write_once", lambda path, rep: written.append((path, rep)))
    return cli, kb, seen, written


def test_evaluate_answers_with_the_predicted_steps_and_query_sets_keyed_by_predicted_h(tmp_path, monkeypatch):
    cli, kb, seen, written = _cli_world(tmp_path, monkeypatch)
    predicted = "movie_to_actor_to_movie"                                # 2 hops; every file's label is 1 hop
    cli.evaluate(SimpleNamespace(limit=0, allow_dirty=False), "dev_seed_0",
                 lambda: ((lambda qs: [predicted] * len(qs)), dict(seed=0)))
    assert len(seen) == 3
    for steps, sets in seen:
        assert steps == [P.label_steps(predicted, kb.relations)]          # never the label's steps
        assert sets == {1: "c", 2: "a", 3: "c"}                           # keyed by h, not the file's
    (path, rep), = written
    assert path.name == "dev_seed_0.json"
    assert rep["hops"]["1-hop"]["label_accuracy"] == 0.0 and rep["hops"]["1-hop"]["predicted_hop_differs"] == 1
    assert rep["hops"]["2-hop"]["predicted_hop_differs"] == 0
    assert rep["encoder_inference"]["device"] == "cpu" and rep["encoder_inference"]["precision"].startswith("strict FP32")
    saved = np.load(tmp_path / "runs/dev_seed_0.npz")
    for i, k in enumerate(A.PAGE_SETS):
        assert [saved[f"1-hop__{k}__{f}"].tolist() for f in ("entity", "source", "pages")] == [[i], [i], [i]]
    assert saved["1-hop__label"].tolist() == [predicted] and saved["1-hop__h"].tolist() == [2]


def test_every_dev_file_is_checked_before_the_encoder(tmp_path, monkeypatch):
    cli, *_ = _cli_world(tmp_path, monkeypatch)
    good = cli.dev_questions

    def questions(hop, limit):
        if hop == "3-hop":
            raise ValueError("data/metaqa/3-hop/vanilla/qa_dev.txt does not match its sha256")
        return good(hop, limit)
    monkeypatch.setattr(cli, "dev_questions", questions)
    with pytest.raises(ValueError, match="sha256"):
        cli.evaluate(SimpleNamespace(limit=0, allow_dirty=False), "dev_seed_0", _fail)


@pytest.mark.parametrize("committed,recorded,message", [(True, False, "not the recorded store"),
                                                         (False, True, "differs from the committed")])
def test_evaluate_refuses_another_store_or_query_set_before_the_encoder(tmp_path, monkeypatch, committed, recorded,
                                                                         message):
    cli, *_ = _cli_world(tmp_path, monkeypatch, committed=committed, recorded=recorded)
    with pytest.raises(SystemExit, match=message):
        cli.evaluate(SimpleNamespace(limit=0, allow_dirty=False), "dev_seed_0", _fail)


@pytest.mark.parametrize("committed,recorded", [(False, True), (True, False)])
def test_a_dry_run_on_another_store_or_query_set_is_not_recorded(tmp_path, monkeypatch, committed, recorded):
    cli, kb, seen, written = _cli_world(tmp_path, monkeypatch, committed=committed, recorded=recorded)
    monkeypatch.setattr(cli, "check_recordable", lambda code, limit, head: None)    # as if full and clean at HEAD
    cli.evaluate(SimpleNamespace(limit=0, allow_dirty=True), "dev_seed_0",
                 lambda: ((lambda qs: [q.label for q in qs]), dict(seed=0)))
    assert written == [] and len(seen) == 3


def test_the_oracle_reports_no_label_accuracy_and_no_encoder(tmp_path, monkeypatch):
    cli, kb, seen, written = _cli_world(tmp_path, monkeypatch)
    monkeypatch.setattr(cli.artifacts, "load_encoder", _fail)
    cli.oracle_cmd(SimpleNamespace(limit=0, allow_dirty=False))
    for steps, _ in seen:
        assert steps == [P.label_steps("movie_to_director", kb.relations)]
    (path, rep), = written
    assert path.name == "dev_oracle.json" and rep["encoder"] is None and rep["encoder_inference"] is None
    assert all("label_accuracy" not in r for r in rep["hops"].values())


def test_a_limited_run_on_a_clean_tree_is_not_recorded(tmp_path, monkeypatch):
    cli, kb, seen, written = _cli_world(tmp_path, monkeypatch)
    cli.evaluate(SimpleNamespace(limit=5, allow_dirty=False), "dev_seed_0",
                 lambda: ((lambda qs: [q.label for q in qs]), dict(seed=0)))
    assert written == [] and (tmp_path / "runs/dev_seed_0_limit5.json").exists()


def test_evaluate_scores_the_real_answerer_end_to_end(tmp_path, monkeypatch):
    """The CLI over a real toy store and the real answerer (no spy on the results). Films F (two release
    years) and G share actor a; seven pages in all, so FAISS's 10 pages are every page."""
    cli = _cli()
    names = ["F", "G", "dF", "dG", "y1", "y2", "a"]
    rels = ["directed_by", "release_year", "starred_actors"]
    T = np.array([[0, 0, 2], [1, 0, 3], [0, 1, 4], [0, 1, 5], [0, 2, 6], [1, 2, 6]])
    store = _store(tmp_path, T, len(names), len(rels))
    assert len(P.page_keys(store)) == 7 < A.K
    kb = SimpleNamespace(entities=names, relations=rels, triples=T)
    store_id = dict(manifest_sha256_lf="m", is_recorded_store=True, kb_triples_sha256="k")
    sets_id = dict(sha256_lf="s", is_committed=True)
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(cli, "code_state", lambda allow_dirty: dict(CLEAN))
    monkeypatch.setattr(cli, "git", lambda *a: CLEAN["commit"])
    monkeypatch.setattr(cli, "versions", lambda: {})
    monkeypatch.setattr(cli, "load_data", lambda *a, **k: SimpleNamespace(kb=kb))
    monkeypatch.setattr(cli.artifacts, "open_store", lambda kb_triples: (store, dict(store_id)))
    monkeypatch.setattr(cli.artifacts, "query_sets", lambda: ({1: "c", 2: "a", 3: "c"}, dict(sets_id)))
    qs = {"1-hop": [Question("who directed [F]", "F", ("dF",), "movie_to_director"),
                    Question("who directed [G]", "G", ("zz", "dG"), "movie_to_director"),
                    Question("when was [G] released", "G", ("y1",), "movie_to_year")],
          "2-hop": [Question("films sharing actors with [F]", "F", ("G",), "movie_to_actor_to_movie"),
                    Question("other films of the actors of [F]", "F", ("G",), "movie_to_actor_to_movie")],
          "3-hop": [Question("directors of films sharing actors with [F]", "F", ("dG",),
                             "movie_to_actor_to_movie_to_director")]}
    monkeypatch.setattr(cli, "dev_questions", lambda hop, limit: qs[hop])
    predicted = {q.text: q.label for v in qs.values() for q in v} | {
        "when was [G] released": "movie_to_director",                     # wrong relation
        "other films of the actors of [F]": "movie_to_actor"}             # a prefix of its label: still wrong
    calls, written, real = [], [], A.answer_page_sets
    monkeypatch.setattr(cli.A, "answer_page_sets", lambda *a, **k: calls.append((len(a), k)) or real(*a, **k))
    monkeypatch.setattr(cli, "write_once", lambda path, rep: written.append((path, rep)))
    cli.evaluate(SimpleNamespace(limit=0, allow_dirty=False), "dev_seed_0",
                 lambda: ((lambda batch: [predicted[q.text] for q in batch]), dict(seed=0)))
    assert calls == [(7, {})] * 3                                   # the defaults: k = 10, every page set
    (path, rep), = written
    h1 = rep["hops"]["1-hop"]
    assert h1["label_accuracy"] == pytest.approx(2 / 3) and h1["predicted_hop_differs"] == 0
    for name in A.PAGE_SETS:     # F: hit; G: hit on its second gold answer; G's year asked as its director: miss
        assert h1[name]["hits_at_1"] == pytest.approx(2 / 3)
        assert h1[name]["sources"]["traversal"]["count"] == 3
        assert h1[name]["multi_release_year_topic"] == dict(questions=1, hits_at_1=1.0)
        assert rep["hops"]["2-hop"][name]["hits_at_1"] == 0.5 and rep["hops"]["3-hop"][name]["hits_at_1"] == 1.0
    h2 = rep["hops"]["2-hop"]
    assert h2["label_accuracy"] == 0.5 and h2["predicted_hop_differs"] == 1
    assert rep["store"] == store_id and rep["faiss_query_sets"] == dict(sets={"1": "c", "2": "a", "3": "c"}, **sets_id)
    saved = np.load(tmp_path / "runs/dev_seed_0.npz")
    assert saved["1-hop__label"].tolist() == ["movie_to_director"] * 3 and saved["1-hop__h"].tolist() == [1, 1, 1]
    assert saved["1-hop__pages__entity"].tolist() == [2, 3, 3]


def test_dev_questions_spread_over_the_file(monkeypatch):
    cli = _cli()
    monkeypatch.setattr(cli, "load_questions", lambda hop, split: list(range(100)) if split == "dev" else _fail())
    assert cli.dev_questions("1-hop", 10) == list(range(0, 100, 10))
    assert cli.dev_questions("1-hop", 0) == list(range(100))
    monkeypatch.setattr(cli, "load_questions", lambda hop, split: list(range(105)))
    assert cli.dev_questions("1-hop", 10) == list(range(0, 100, 10))      # exactly N, not every k-th to the end


def test_a_negative_limit_is_refused(monkeypatch):
    cli = _cli()
    monkeypatch.setattr(sys, "argv", ["answerer.py", "oracle", "--limit", "-3"])
    monkeypatch.setattr(cli, "evaluate", _fail)
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2


def test_oracle_labels_are_used_only_by_the_oracle_command():
    src = (ROOT / "experiments/answerer.py").read_text(encoding="utf-8")
    run_body = inspect.getsource(_cli().run_cmd)
    assert "oracle_labels" not in run_body and "label" not in run_body.replace("predicted_labels", "")
    assert src.count("oracle_labels") == 2                              # its definition and oracle_cmd
