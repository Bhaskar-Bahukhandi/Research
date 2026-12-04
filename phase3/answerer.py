"""The page system's answerer (notes/protocol.md, fifteenth note of 2026-12-01). No trainable parameters.

  * Input: the triples of a set of loaded pages, the topic t and the steps s_1 .. s_h (each a relation and
    a direction: +1 forward, head to tail; -1 backward, tail to head).
  * Candidates: MetaQA's rule over those triples: A_1 = step(s_1, {t}), and A_j = step(s_j, A_{j-1})
    minus t for j >= 2.
  * Ranking: by ||x_h - psi_e|| ascending, ties to the lower entity id, where x_0 = psi_t and
    x_j = U_{s_j} x_{j-1} (U^T for a backward step): phase3.pages.predicted_states. The top candidate is
    the answer. The entity-id run ranks by entity id alone.
  * When the traversal reaches nothing: the same ranking over the entities on the answer side of the last
    step's relation in the loaded pages (tails for a forward step, heads for a backward one), the topic
    excluded when h >= 2. If there are none, the question gets no answer (a miss).
  * Page sets (`answer_page_sets`): the page system's loading (phase3.pages.load_pages, k = 10), FAISS's
    k pages (the query set chosen for the predicted hop count h, never the file's), and the entity-id run
    (loading and answering by entity id, no state or rotation). A question whose topic is not a kb.txt
    entity gets no pages and no answer.
At inference the answerer gets only the question text (for its bracketed topic) and the steps; the label
and the file's hop count reach only the scoring code (`score`), and the oracle diagnostic (true steps) is
a separate caller of the same functions.

Choices the fifteenth note leaves open, fixed here before any run:
  * Distances are computed in float64 from the store's float32 states, as the page loading does.
  * Hits@1 counts the top answer if its kb.txt name equals one of the question's gold answers exactly.
  * FAISS's queries for all questions are searched in one batch per page set (the flat index is exact),
    as the recorded recall runs did.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from phase3 import pages as P

K = 10                                           # pages per question (tenth note)
RANKINGS = ("distance", "entity_id")
PAGE_SETS = ("pages", "faiss", "entity_id")      # page system; FAISS's pages; the entity-id run
SOURCES = ("traversal", "fallback", "none")
_TOPIC = re.compile(r"\[([^\]]+)\]")


# ---------------------------------------------------------------------------- the rule

def step(triples: np.ndarray, frontier, s) -> np.ndarray:
    """The entities one step s = (relation, direction) away from `frontier` through `triples`, sorted."""
    r, direction = s
    rows = triples[triples[:, 1] == r]
    src, dst = (rows[:, 0], rows[:, 2]) if direction > 0 else (rows[:, 2], rows[:, 0])
    return np.unique(dst[np.isin(src, np.asarray(frontier, dtype=np.int64))]).astype(np.int64)


def traverse(triples: np.ndarray, topic: int, steps) -> np.ndarray:
    """MetaQA's rule: A_1 = step(s_1, {t}); A_j = step(s_j, A_{j-1}) minus t for j >= 2. Returns A_h."""
    steps = list(steps)
    if not steps:
        raise ValueError("no steps")
    a = step(triples, [topic], steps[0])
    for s in steps[1:]:
        a = step(triples, a, s)
        a = a[a != topic]
    return a


def fallback(triples: np.ndarray, topic: int, steps) -> np.ndarray:
    """The entities on the answer side of the last step's relation (tails if forward, heads if backward),
    the topic excluded when h >= 2."""
    steps = list(steps)
    r, direction = steps[-1]
    rows = triples[triples[:, 1] == r]
    out = np.unique(rows[:, 2] if direction > 0 else rows[:, 0]).astype(np.int64)
    return out[out != topic] if len(steps) >= 2 else out


def rank(candidates, x_h: np.ndarray | None, states, ranking: str = "distance") -> np.ndarray:
    """Candidates by ||x_h - psi_e|| ascending, ties to the lower id; or by id alone ("entity_id")."""
    if ranking not in RANKINGS:
        raise ValueError(f"ranking must be one of {RANKINGS}")
    c = np.unique(np.asarray(candidates, dtype=np.int64))
    if ranking == "entity_id" or len(c) == 0:
        return c
    dist = np.linalg.norm(np.asarray(states[c], dtype=np.float64) - np.asarray(x_h, dtype=np.float64), axis=1)
    return c[np.lexsort((c, dist))]


@dataclass(frozen=True)
class Answer:
    entity: int | None             # kb.txt entity id, or None (no answer: a miss)
    source: str                    # traversal, fallback or none
    candidates: int                # how many candidates were ranked


def answer(triples: np.ndarray, topic: int, steps, x_h, states, ranking: str = "distance") -> Answer:
    """The top-ranked candidate of the traversal, else of the fallback, else no answer."""
    cand, source = traverse(triples, topic, steps), "traversal"
    if not len(cand):
        cand, source = fallback(triples, topic, steps), "fallback"
    if not len(cand):
        return Answer(None, "none", 0)
    return Answer(int(rank(cand, x_h, states, ranking)[0]), source, int(len(cand)))


# ---------------------------------------------------------------------------- page sets

def topic_name(text: str) -> str:
    """The question's bracketed topic (exactly one)."""
    found = _TOPIC.findall(text)
    if len(found) != 1:
        raise ValueError(f"expected one [topic] in {text!r}")
    return found[0]


def answer_page_sets(texts: list[str], steps: list, entity_index: dict, store: P.PageStore,
                     rotations: np.ndarray, index, query_sets: dict, k: int = K,
                     page_sets=PAGE_SETS) -> dict:
    """For each page set, per question: the answer (entity id or -1), its source and the pages loaded.

    `texts`: the question texts (only their bracketed topic is read); `steps`: each question's steps
    (predicted at inference, the label's in the oracle diagnostic); `entity_index`: kb.txt name -> id;
    `index`: FAISS's flat index over the page keys; `query_sets`: hop count h (1, 2, 3) -> FAISS query set
    (a, b or c), looked up with each question's own h = len(steps)."""
    n = len(texts)
    if len(steps) != n:
        raise ValueError("one step list per question")
    states = store.states
    topics = [entity_index.get(topic_name(t), -1) for t in texts]
    xs = [P.predicted_states(states, rotations, t, s) if t >= 0 else None for t, s in zip(topics, steps)]
    out = {}
    nn = _faiss_rows(index, xs, steps, query_sets, k) if "faiss" in page_sets else None
    for name in page_sets:
        ent = np.full(n, -1, dtype=np.int64)
        src = np.full(n, SOURCES.index("none"), dtype=np.int8)
        loaded = np.zeros(n, dtype=np.int16)
        for i, (t, s, x) in enumerate(zip(topics, steps, xs)):
            if t < 0:
                continue
            if name == "pages":
                pg = P.load_pages(store, x, t, s, k)
            elif name == "entity_id":
                pg = P.load_pages(store, x, t, s, k, order="entity_id")
            elif name == "faiss":
                pg = P.take_pages(nn[i], k)
            else:
                raise ValueError(f"unknown page set {name!r}")
            a = answer(store.union(pg), t, s, x[-1], states, "entity_id" if name == "entity_id" else "distance")
            ent[i] = -1 if a.entity is None else a.entity
            src[i] = SOURCES.index(a.source)
            loaded[i] = len(pg)
        out[name] = dict(entity=ent, source=src, pages=loaded)
    out["topic"] = np.array(topics, dtype=np.int64)
    out["h"] = np.array([len(s) for s in steps], dtype=np.int8)
    return out


def _faiss_rows(index, xs, steps, query_sets: dict, k: int) -> list:
    """Each question's FAISS neighbours (one row per query vector, nearest first), its query set chosen by
    its own h; None for a question without a topic."""
    vecs = [P.query_vectors(x, query_sets[len(s)]) if x is not None else None for x, s in zip(xs, steps)]
    flat = [v for v in vecs if v is not None]
    if not flat:
        return [None] * len(xs)
    _, nn = index.search(np.ascontiguousarray(np.concatenate(flat), dtype=np.float32), k)
    rows, pos = [], 0
    for v in vecs:
        if v is None:
            rows.append(None)
            continue
        rows.append(nn[pos:pos + len(v)])
        pos += len(v)
    return rows


# ---------------------------------------------------------------------------- scoring (labels and gold answers)

def multi_year_topics(triples: np.ndarray, relations: list[str]) -> set:
    """Entities that are the head of two or more release_year triples in kb.txt (fifteenth note: the
    1-hop flag standing in for the title collisions)."""
    r = relations.index("release_year")
    heads, counts = np.unique(triples[triples[:, 1] == r][:, 0], return_counts=True)
    return set(heads[counts >= 2].tolist())


def _share(mask: np.ndarray, hit: np.ndarray) -> dict:
    n = int(mask.sum())
    return dict(count=n, share=n / len(mask) if len(mask) else None,
                hits_at_1=float(hit[mask].mean()) if n else None)


def score(result: dict, gold_answers: list, entities: list[str], file_hop: int,
          label_correct: np.ndarray | None = None, multi_year: set | None = None) -> dict:
    """Per page set: Hits@1 (the top answer's name among the gold answers), the share answered by traversal,
    by the fallback and not at all with Hits@1 within each, and the pages loaded. Also: questions whose
    topic is not a kb.txt entity, whose predicted h differs from the file's, the encoder's label accuracy
    (when `label_correct` is given), and for 1-hop the multi-release-year topics' Hits@1."""
    n = len(gold_answers)
    topic, h = result["topic"], result["h"]
    rep = dict(questions=n, topic_not_in_kb=int((topic < 0).sum()),
               predicted_hop_differs=int((h != file_hop).sum()))
    if label_correct is not None:
        rep["label_accuracy"] = float(np.mean(label_correct)) if n else None
    flag = np.array([t in multi_year for t in topic.tolist()], dtype=bool) if multi_year is not None and file_hop == 1 else None
    gold = [set(g) for g in gold_answers]
    for name in PAGE_SETS:
        if name not in result:
            continue
        r = result[name]
        hit = np.array([e >= 0 and entities[e] in g for e, g in zip(r["entity"].tolist(), gold)], dtype=bool)
        rep[name] = dict(hits_at_1=float(hit.mean()) if n else None,
                         sources={s: _share(r["source"] == i, hit) for i, s in enumerate(SOURCES)},
                         pages_loaded_mean=float(r["pages"][topic >= 0].mean()) if (topic >= 0).any() else None)
        if flag is not None:
            rep[name]["multi_release_year_topic"] = dict(questions=int(flag.sum()),
                                                         hits_at_1=float(hit[flag].mean()) if flag.any() else None)
    return rep
