"""Baselines A and B (notes/protocol.md, fifteenth note of 2026-12-01), on toy data: no data file is read."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import inspect
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase3 import baselines as B
from phase3 import pages as P
from phase3.metaqa import parse_kb
from phase3.questions import Question
from rtvm.utils import count_parameters

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))]
RELATIONS = ["directed_by", "has_genre", "has_imdb_rating", "has_imdb_votes", "has_tags", "in_language",
             "release_year", "starred_actors", "written_by"]
KB_TEXT = "\n".join([
    "12|directed_by|Nikita Mikhalkov", "12 Angry Men|directed_by|Sidney Lumet", "12 Angry Men|release_year|1957",
    "Paris, Texas|directed_by|Wim Wenders", "Paris, Texas|has_tags|wim wenders", "Paris, Texas|release_year|1984",
    "Wings of Desire|directed_by|Wim Wenders", "Wings of Desire|written_by|Wim Wenders",
    "Wings of Desire|starred_actors|Bruno Ganz", "Downfall|starred_actors|Bruno Ganz",
    "Lagaan|starred_actors|Aamir Khan", "Lagaan|has_tags|aamir khan", "Lagaan|in_language|Hindi",
    "Downfall|has_genre|War", "Lagaan|has_imdb_rating|good", "Lagaan|has_imdb_votes|famous", "12|release_year|2007",
]) + "\n"
QUESTIONS = [
    ("who directed [Paris, Texas]", ("Wim Wenders",), "movie_to_director"),
    ("which films did [Wim Wenders] direct", ("Paris, Texas", "Wings of Desire"), "director_to_movie"),
    ("what films share actors with [Downfall]", ("Wings of Desire",), "movie_to_actor_to_movie"),
    ("when was [12 Angry Men] released", ("1957",), "movie_to_year"),
    ("[Lagaan] is in which language", ("Hindi",), "movie_to_language"),
    ("who starred in [Lagaan]", ("Aamir Khan",), "movie_to_actor"),
    ("the films of the director of [Wings of Desire]", ("Paris, Texas",), "movie_to_director_to_movie"),
    ("what genre are the films of the actors of [Wings of Desire]", ("War",),
     "movie_to_actor_to_movie_to_genre"),
]


def toy_kb():
    kb = parse_kb(KB_TEXT)
    assert kb.relations == RELATIONS
    return kb


def toy_questions():
    return [Question(t, B.topic_of(t), a, lab) for t, a, lab in QUESTIONS]


@pytest.fixture(scope="module")
def tk():
    kb = toy_kb()
    corpus = B.tokenizer_corpus([q.text for q in toy_questions()], kb.entities, kb.relations, kb.triples)
    return B.Tok(B.train_tokenizer(corpus, kb.relations, bpe_size=290), kb.relations)


def toy_model(tk, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    return B.DecoderLM(tk.vocab_size).to(dtype).eval()


# ---------------------------------------------------------------------------- tokenizer

def test_the_corpus_is_the_questions_then_one_sentence_per_triple_each_with_a_leading_space():
    kb = toy_kb()
    out = list(B.tokenizer_corpus(["who directed [X]"], kb.entities, kb.relations, kb.triples[:2]))
    h, r, t = kb.triples[0]
    assert out == [" who directed [X]", f" {kb.entities[h]} {kb.relations[r]} {kb.entities[t]}",
                   " " + " ".join([kb.entities[kb.triples[1][0]], kb.relations[kb.triples[1][1]],
                                   kb.entities[kb.triples[1][2]]])]


def test_the_26_added_tokens_follow_the_bpe_in_the_fixed_order(tk):
    assert len(tk.added) == 26 and tk.vocab_size == tk.bpe_size + 26 == 290 + 26
    assert tk.added[:4] == ["<+directed_by>", "<-directed_by>", "<+has_genre>", "<-has_genre>"]
    assert tk.added[18:] == list(B.WORDS)
    assert (tk.Q, tk.PAD) == (tk.bpe_size + 18, tk.bpe_size + 25)
    assert tk.step_tokens([(0, +1), (8, -1)]) == [tk.bpe_size, tk.bpe_size + 17]


def test_the_real_vocabulary_gives_the_notes_parameter_count():
    model = B.DecoderLM(B.BPE_SIZE + 26)
    n = count_parameters(model)
    assert n == 5_000_704 and abs(n - 4_999_089) / 4_999_089 < 0.01
    names = [k for k, _ in model.named_parameters()]
    assert not any("bias" in k and "tok" in k for k in names)              # tied, no output bias
    h = torch.randn(3, B.D)
    assert torch.equal(model.logits(h), h @ model.tok.weight.T)


def test_case_is_kept_and_a_name_has_the_same_tokens_everywhere(tk):
    assert tk.piece("Aamir Khan") != tk.piece("aamir khan")
    name = tk.piece("Paris, Texas")
    q = tk.questions(["who directed [Paris, Texas]"])[0]
    i = q.index(tk.TOPIC)
    assert q[i + 1:q.index(tk.TOPIC_END)] == name
    fact = tk.facts(["Paris, Texas", "Wim Wenders"], RELATIONS, np.array([[0, 0, 1]]))[0]
    assert fact[:len(name)] == name and fact[-len(tk.piece("Wim Wenders")):] == tk.piece("Wim Wenders")
    assert tk.piece("  Paris, Texas ") == name and tk.piece("   ") == []


def test_a_question_is_q_before_topic_after_steps(tk):
    q = tk.questions(["[Lagaan] is in which language"])[0]
    assert q[0] == tk.Q and q[1] == tk.TOPIC and q[-1] == tk.STEPS
    assert q[2:q.index(tk.TOPIC_END)] == tk.piece("Lagaan")
    assert q[q.index(tk.TOPIC_END) + 1:-1] == tk.piece("is in which language")
    with pytest.raises(ValueError):
        tk.questions(["no topic here"])


def test_added_tokens_written_in_text_stay_text(tk):
    assert not set(tk.piece("<q> <end>")) & set(range(tk.bpe_size, tk.vocab_size))
    assert tk.bpe.decode(tk.piece("<q> <end>"), skip_special_tokens=False).strip() == "<q> <end>"


# ---------------------------------------------------------------------------- network

def test_a_block_is_the_pre_norm_gelu_encoder_layer_with_a_causal_mask():
    torch.manual_seed(1)
    block = B.Block(0.0).double().eval()
    ref = torch.nn.TransformerEncoderLayer(B.D, B.HEADS, B.FF, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True).double().eval()
    with torch.no_grad():
        ref.self_attn.in_proj_weight.copy_(block.qkv.weight)
        ref.self_attn.in_proj_bias.copy_(block.qkv.bias)
        ref.self_attn.out_proj.weight.copy_(block.proj.weight)
        ref.self_attn.out_proj.bias.copy_(block.proj.bias)
        for a, b in ((ref.linear1, block.ff1), (ref.linear2, block.ff2), (ref.norm1, block.ln1), (ref.norm2, block.ln2)):
            a.weight.copy_(b.weight)
            a.bias.copy_(b.bias)
    x = torch.randn(2, 7, B.D, dtype=torch.float64)
    mask = torch.nn.Transformer.generate_square_subsequent_mask(7, dtype=torch.float64)
    torch.testing.assert_close(block(x), ref(x, src_mask=mask, is_causal=True))


def test_embeddings_are_scaled_and_positions_are_sin_then_cos():
    pe = B.sinusoid(torch.arange(3))
    assert pe.shape == (3, B.D)
    torch.testing.assert_close(pe[0], torch.cat([torch.zeros(128), torch.ones(128)]))
    torch.testing.assert_close(pe[2, 1], torch.tensor(math.sin(2 * 10000 ** (-1 / 128))))
    model = B.DecoderLM(300)
    assert abs(float(model.tok.weight.detach().std()) - B.D ** -0.5) < 0.005
    ids = torch.tensor([[5, 6]])
    torch.testing.assert_close(model.embed(ids, torch.arange(2)), model.tok(ids) * 16 + B.sinusoid(torch.arange(2)))


def test_right_padding_never_reaches_a_real_token():
    torch.manual_seed(0)
    model = B.DecoderLM(300).double().eval()
    a = torch.tensor([[3, 4, 5, 6]])
    b = torch.tensor([[3, 4, 5, 6, 299, 299]])
    torch.testing.assert_close(model(a)[0], model(b)[0, :4])


# ---------------------------------------------------------------------------- prefix trees and decoding

def test_the_forest_closes_names_and_keeps_longer_names_through_a_node():
    f = B.build_forest({"x": [(0, [5, 9]), (1, [5, 7, 9]), (2, [6, 9])]})
    assert f.children(f.roots["x"])[0].tolist() == [5, 6]
    n5 = f.walk(f.roots["x"], [5])
    assert f.children(n5)[0].tolist() == [7, 9]
    assert f.leaf[f.walk(f.roots["x"], [5, 9])] == 0 and f.leaf[f.walk(f.roots["x"], [5, 7, 9])] == 1
    assert f.walk(f.roots["x"], [8]) == -1 and f.depth == 3
    with pytest.raises(ValueError):
        B.build_forest({"x": [(0, [5, 9]), (1, [5, 9])]})


def test_the_answer_trees_hold_the_answer_side_of_each_relation_and_direction(tk):
    kb = toy_kb()
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    r = RELATIONS.index("directed_by")

    def names(key):
        f, out = dec.answer_forest, set()
        stack = [f.roots[key]]
        while stack:
            n = stack.pop()
            if f.leaf[n] >= 0:
                out.add(dec.names[f.leaf[n]])
            stack += f.children(n)[1].tolist()
        return out
    assert names((r, +1)) == {"Nikita Mikhalkov", "Sidney Lumet", "Wim Wenders"}
    assert names((r, -1)) == {"12", "12 Angry Men", "Paris, Texas", "Wings of Desire"}
    assert len(dec.step_sequences) == len({tuple(P.label_steps(lab, RELATIONS)) for _, _, lab in QUESTIONS})
    assert all(1 <= len(s) <= 3 for s in dec.step_sequences)


def naive_decode(model, prompt, topic, dec, tk):
    """The reference: every forward pass recomputed over the whole sequence; the rules of choice 9."""
    fs, fa = dec.steps_forest, dec.answer_forest

    device = next(model.parameters()).device                              # the decoder's own device and kernels

    def last_logits(seq):
        with torch.no_grad():
            return model.logits(model(torch.tensor([seq], device=device))[0, -1])
    seq, node = list(prompt), fs.roots["steps"]
    while True:
        toks, kids = fs.children(node)
        logits = last_logits(seq).float()
        j = int(torch.argmax(logits[torch.from_numpy(toks).to(device)]))  # first maximum: the lowest token id
        seq.append(int(toks[j]))
        node = int(kids[j])
        if toks[j] == tk.ANS:
            break
    steps = dec.step_sequences[int(fs.leaf[node])]
    root = fa.roots[tuple(steps[-1])]
    banned = fa.walk(root, list(topic) + [tk.END]) if len(steps) >= 2 else -1
    beams, best, best_leaf = [(0.0, [], root)], -math.inf, -1
    while beams:
        cands = []
        for b, (sc, toks_b, n) in enumerate(beams):
            logp = torch.log_softmax(last_logits(seq + toks_b).float(), -1).double()
            for t, child in zip(*fa.children(n)):
                if child != banned:
                    cands.append((sc + float(logp[int(t)]), b, int(t), int(child), toks_b))
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        new = []
        for sc, _, t, child, toks_b in cands[:B.BEAM]:
            if t == tk.END:
                if sc > best:
                    best, best_leaf = sc, int(fa.leaf[child])
            else:
                new.append((sc, toks_b + [t], child))
        if not new or max(c[0] for c in new) <= best:
            break
        beams = new
    return tuple(steps), (dec.names[best_leaf] if best_leaf >= 0 else None), best


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cached_batched_decoding_equals_the_naive_reference(tk, seed, device):
    kb = toy_kb()
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    model = toy_model(tk, seed=seed)
    qs = toy_questions()
    ev = B.eval_data(tk, kb, qs, [1] * len(qs))
    rng = np.random.default_rng(seed)
    prompts = [np.concatenate([rng.integers(0, tk.bpe_size, int(rng.integers(0, 30))), ev.prompts[i]])
               for i in range(len(qs))]                                   # prompts of different lengths
    run = copy.deepcopy(model).to(device)          # the reference runs on the same device: the same kernels
    got = B.decode_batch(run, prompts, ev.topics, dec, tk, device)
    for p, t, (steps, name, score) in zip(prompts, ev.topics, got):
        ref = naive_decode(run, p.tolist(), t, dec, tk)
        assert (tuple(steps), name) == ref[:2]
        assert score == pytest.approx(ref[2], abs=1e-9 if device == "cpu" else 1e-6)
    one = [B.decode_batch(run, [p], [t], dec, tk, device)[0] for p, t in zip(prompts, ev.topics)]
    assert [(tuple(s), n) for s, n, _ in one] == [(tuple(s), n) for s, n, _ in got]


def test_the_topic_cannot_close_when_the_decoded_h_is_2_or_more(tk):
    kb = parse_kb("12|directed_by|Nikita Mikhalkov\n12 Angry Men|directed_by|Sidney Lumet\n")
    tk2 = B.Tok(tk.bpe, RELATIONS)
    q = "the director's other films of [12]"
    for label, closable in (("movie_to_director_to_movie", {"12 Angry Men"}), ("director_to_movie", {"12", "12 Angry Men"})):
        dec = B.build_decoding(tk2, [label], kb.entities, kb.triples, kb.num_relations)
        ev = B.eval_data(tk2, kb, [Question(q, "12", ("x",), label)], [2])
        for seed in range(6):
            steps, name, _ = B.decode_batch(toy_model(tk2, seed=seed), [ev.prompts[0]], ev.topics, dec, tk2, "cpu")[0]
            assert len(steps) == (2 if label.count("_to_") == 2 else 1) and name in closable


def test_decode_keeps_input_order_over_length_sorted_batches(tk):
    kb = toy_kb()
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    model = toy_model(tk, dtype=torch.float32)
    qs = toy_questions()
    ev = B.eval_data(tk, kb, qs, [1] * len(qs))
    whole = B.decode(model, ev.prompts, ev.topics, dec, tk)
    singles = [B.decode_batch(model, [ev.prompts[i]], [ev.topics[i]], dec, tk, "cpu")[0] for i in range(len(qs))]
    assert [(tuple(s), n) for s, n, _ in whole] == [(tuple(s), n) for s, n, _ in singles]
    assert B._batches_by_length(np.array([5, 1, 3]), budget=6, rows=4)[0].tolist() == [1, 2]


# ---------------------------------------------------------------------------- data, batches and loss

def toy_train(tk, contexts=None):
    return B.train_data(tk, toy_kb(), toy_questions(), contexts)


def test_question_examples_hold_the_labels_steps_and_a_gold_answer(tk):
    data = toy_train(tk)
    assert len(data.facts) == len(toy_kb().triples) and all(data.facts[i][-1] == tk.END for i in range(3))
    choice = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    seq, start = B.example(data, len(data.facts) + 1, choice)             # 'which films did [Wim Wenders] direct'
    prompt = data.prompts[1]
    assert seq[start] == tk.STEPS and start == len(prompt) - 1
    assert seq[len(prompt):].tolist() == (tk.step_tokens([(0, -1)]) + [tk.ANS] + tk.piece("Wings of Desire")
                                          + [tk.END])
    fact, s0 = B.example(data, 0, choice)
    assert s0 == 0 and fact.tolist() == data.facts[0].tolist()


def test_lengths_and_loss_tokens_match_the_loss_mask(tk):
    data = toy_train(tk)
    choice = B.draw_answers(data.answers.lengths(), torch.Generator().manual_seed(3))
    lengths, loss_tokens = B.sequence_lengths(data, choice)
    for j in range(len(lengths)):
        seq, start = B.example(data, j, choice)
        ids, mask = B.collate([seq], [start], tk.PAD)
        assert len(seq) == lengths[j] and int(mask.sum()) == loss_tokens[j]
    assert (loss_tokens[:len(data.facts)] == lengths[:len(data.facts)] - 1).all()


def test_answers_are_drawn_from_each_questions_gold_set():
    counts = np.array([1, 2, 5, 3])
    for s in range(20):
        c = B.draw_answers(counts, torch.Generator().manual_seed(s))
        assert ((0 <= c) & (c < counts)).all()


def test_an_epoch_has_the_notes_1809_batches_each_chunk_sorted_and_every_sequence_once():
    rng = np.random.default_rng(0)
    lengths = rng.integers(5, 60, 462_864)
    batches = B.plan_epoch(lengths, torch.Generator().manual_seed(0))
    assert len(batches) == 1809 and sorted(len(b) for b in batches)[0] == 16
    assert sum(len(b) for b in batches) == 462_864 and len(np.unique(np.concatenate(batches))) == 462_864
    again = B.plan_epoch(lengths, torch.Generator().manual_seed(0))
    assert all((a == b).all() for a, b in zip(batches, again))
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(lengths), generator=g).numpy()
    chunk = perm[:B.CHUNK]
    first = chunk[np.argsort(lengths[chunk], kind="stable")][:B.BATCH]
    assert any((b == first).all() for b in batches if len(b) == B.BATCH)


def test_b_micro_batches_give_the_same_gradient_as_one_batch(tk):
    data = toy_train(tk)
    data = dataclasses.replace(data, facts=B.Ragged.from_rows([data.facts[i % len(data.facts)] for i in range(40)]))
    choice = np.zeros(len(data.prompts), dtype=np.int64)
    idx = np.arange(len(data.facts) + len(data.prompts))
    grads = []
    for micro in (B.BATCH, B.MICRO_B, 5):
        torch.manual_seed(0)
        model = B.DecoderLM(tk.vocab_size).double()
        loss, n = B.step_gradients(model, data, idx, choice, micro, "cpu")
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    torch.testing.assert_close(grads[0], grads[1])
    torch.testing.assert_close(grads[0], grads[2])


# ---------------------------------------------------------------------------- B's contexts

def test_truncation_drops_whole_facts_from_the_end_until_the_question_fits():
    ctx = B.Ragged.from_rows([[0, 1, 2], [], [2, 2, 1, 0], [1]])
    cost = np.array([3, 4, 5])                   # tokens with the <fact>
    q = np.array([10, 10, 2, 17])
    kept = B.truncate(ctx, cost, q, budget=20)
    ref = []
    for i in range(len(ctx)):
        used, k = 0, 0
        for f in ctx[i]:
            if used + cost[f] + q[i] > 20:
                break
            used += cost[f]
            k += 1
        ref.append(ctx[i][:k].tolist())
    assert [kept[i].tolist() for i in range(len(kept))] == ref == [[0, 1], [], [2, 2, 1, 0], []]
    with pytest.raises(ValueError):
        B.truncate(ctx, cost, np.array([21, 0, 0, 0]), budget=20)


def test_b_prompts_are_the_kept_facts_each_closed_by_fact_then_the_question(tk):
    kb = toy_kb()
    qs = toy_questions()
    ctx = B.Ragged.from_rows([[3, 1], [], [0], [0, 1, 2]] + [[]] * (len(qs) - 4))
    data = toy_train(tk, ctx)
    facts = tk.facts(kb.entities, kb.relations, kb.triples)
    q0 = tk.questions([qs[0].text])[0]
    assert data.prompts[0].tolist() == facts[3] + [tk.FACT] + facts[1] + [tk.FACT] + q0
    assert data.prompts[1].tolist() == tk.questions([qs[1].text])[0]
    assert data.prompts.lengths().tolist() == [len(data.prompts[i]) for i in range(len(qs))]
    a = toy_train(tk)
    assert a.prompts[0].tolist() == q0 and a.facts.sha256() == data.facts.sha256()


def toy_store(kb):
    arrays = P.build_pages(kb.triples, kb.num_entities, kb.num_relations, page_size=2)
    d = 8
    return P.PageStore(**arrays, states=np.zeros((kb.num_entities, d), np.float32), U=np.zeros((9, 1, d, 1)),
                       V=np.zeros((9, 1, d, 1)), manifest={})


def test_context_facts_follow_the_pages_first_occurrence_kept_and_the_topics_moved_first():
    kb = toy_kb()
    store = toy_store(kb)
    e = {n: i for i, n in enumerate(kb.entities)}
    p_ww = list(store.pages_of(e["Wim Wenders"]))
    p_pt = list(store.pages_of(e["Paris, Texas"]))
    nn = np.array([[p_ww[0], p_pt[0], p_pt[1] if len(p_pt) > 1 else p_pt[0]]])
    rows = B.context_triples(store, nn, e["Paris, Texas"], k=2)
    union = store.union(P.take_pages(nn, 2))
    _, first = np.unique(union, axis=0, return_index=True)
    distinct = union[np.sort(first)]
    touch = (distinct[:, 0] == e["Paris, Texas"]) | (distinct[:, 2] == e["Paris, Texas"])
    assert rows.tolist() == distinct[touch].tolist() + distinct[~touch].tolist()
    assert len({tuple(r) for r in rows.tolist()}) == len(rows)
    idx = B.triple_index(kb.triples, rows, kb.num_entities, kb.num_relations)
    assert kb.triples[idx].tolist() == rows.tolist()
    with pytest.raises(ValueError):
        B.triple_index(kb.triples, np.array([[0, 5, 0]]), kb.num_entities, kb.num_relations)


def test_build_contexts_reads_only_the_topics_and_the_given_labels(monkeypatch):
    import phase3.answerer as A
    kb = toy_kb()
    store = toy_store(kb)
    seen = []

    def fake_rows(index, xs, steps, query_sets, k):
        seen.append([tuple(s) for s in steps])
        return [np.array([[0, 1]]) if x is not None else None for x in xs]
    monkeypatch.setattr(A, "_faiss_rows", fake_rows)
    texts = ["who directed [Paris, Texas]", "who is [Nobody]"]
    ctx, topics = B.build_contexts(texts, ["movie_to_writer", "movie_to_actor"], kb, store,
                                   np.zeros((9, 1, 8, 8)), None, {1: "c"}, k=2)
    assert seen == [[((8, 1),), ((7, 1),)]]
    assert topics.tolist() == [kb.entities.index("Paris, Texas"), -1] and len(ctx[1]) == 0
    assert list(inspect.signature(B.build_contexts).parameters)[:2] == ["texts", "labels"]


def test_the_context_report_counts_cut_contexts_and_lost_gold_paths():
    kb = toy_kb()
    e = {n: i for i, n in enumerate(kb.entities)}
    t = {tuple(r): i for i, r in enumerate(kb.triples.tolist())}
    pt_ww = t[(e["Paris, Texas"], 0, e["Wim Wenders"])]
    other = t[(e["12"], 0, e["Nikita Mikhalkov"])]
    qs = [Question("who directed [Paris, Texas]", "Paris, Texas", ("Wim Wenders",), "movie_to_director")] * 2
    full = B.Ragged.from_rows([[other, pt_ww], [pt_ww, other]])
    kept = B.Ragged.from_rows([[other], [pt_ww]])
    rep = B.context_report(full, kept, kb, qs, [1, 1], np.array([e["Paris, Texas"]] * 2))["1-hop"]
    assert (rep["contexts_cut"], rep["gold_path_in_pages"], rep["gold_path_cut"]) == (2, 2, 1)


# ---------------------------------------------------------------------------- no label at inference

def test_inference_reaches_neither_the_label_nor_the_hop_count(tk):
    kb = toy_kb()
    qs = toy_questions()
    other = [dataclasses.replace(q, label="movie_to_actor_to_movie", answers=("zzz",)) for q in qs]
    a = B.eval_data(tk, kb, qs, [1] * len(qs))
    b = B.eval_data(tk, kb, other, [3] * len(qs))
    assert all((a.prompts[i] == b.prompts[i]).all() for i in range(len(qs))) and a.topics == b.topics
    for f in (B.decode_batch, B.decode):
        params = set(inspect.signature(f).parameters)
        assert not {"labels", "label", "gold", "answers", "file_hops", "hops", "ev"} & params
    for f in (B.decode_batch, B.decode, B._run_step, B.Block.step):
        src = inspect.getsource(f)
        assert not any(w in src for w in ("label", "gold", "file_hop", "answers"))
    src = inspect.getsource(B.evaluate)
    assert "decode(model, ev.prompts, ev.topics, dec, tk, device)" in src
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    model = toy_model(tk, dtype=torch.float32)
    assert B.decode(model, a.prompts, a.topics, dec, tk) == B.decode(model, b.prompts, b.topics, dec, tk)


def test_the_cli_builds_contexts_from_predicted_labels_only():
    spec = importlib.util.spec_from_file_location("baselines_cli", ROOT / "experiments/baselines.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    src = inspect.getsource(cli.contexts_cmd)
    assert "E.predict(model, vocab, texts" in src and ".label" not in src
    assert "B.build_contexts(texts, labels," in src


# ---------------------------------------------------------------------------- scoring, selection, training

def test_score_counts_exact_names_per_file_hop_and_the_metric_is_their_mean():
    ev = B.EvalData(prompts=None, topics=None, gold=[("a",), ("b", "c"), ("d",)],
                    gold_steps=[((0, 1),), ((0, 1), (0, -1)), ((1, 1),)], file_hops=np.array([1, 2, 2]),
                    loss_targets=None)
    pred = [(((0, 1),), "a", -1.0), (((0, 1),), "c", -2.0), (((1, 1),), None, -math.inf)]
    rep = B.score(pred, ev)
    assert rep["per_hop"]["1-hop"]["hits_at_1"] == 1.0 and rep["per_hop"]["2-hop"]["hits_at_1"] == 0.5
    assert rep["metric"] == 0.75
    assert rep["per_hop"]["2-hop"]["steps_accuracy"] == 0.5 and rep["per_hop"]["2-hop"]["predicted_hop_differs"] == 2
    assert rep["per_hop"]["2-hop"]["no_answer"] == 1


def test_selection_takes_the_highest_metric_then_lower_loss_then_earlier_trial():
    recs = [dict(trial=i, best_dev_metric=m, best_dev_loss=l)
            for i, (m, l) in enumerate([(0.5, 1.0), (0.7, 2.0), (0.7, 1.5), (float("nan"), 0.1)])]
    assert B.select_trial(recs)["trial"] == 2
    recs[2]["best_dev_loss"] = float("nan")
    assert B.select_trial(recs)["trial"] == 1
    with pytest.raises(ValueError):
        B.select_trial(recs[:3])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("system", ["A", "B"])
def test_a_run_resumed_from_its_checkpoint_equals_an_uninterrupted_run(tk, tmp_path, system, device):
    kb = toy_kb()
    qs = toy_questions()
    ctx = B.Ragged.from_rows([[0, 1], [2]] + [[3]] * (len(qs) - 2)) if system == "B" else None
    data = B.train_data(tk, kb, qs, ctx)
    dev = B.eval_data(tk, kb, qs[:4], [1, 1, 2, 1], B.Ragged.from_rows([[0], [], [1], [2]]) if system == "B" else None)
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    stop = lambda: B.EarlyStopping(max_epochs=3, min_epochs=1)  # noqa: E731
    run = lambda **kw: B.train_run(system, tk, data, dev, dec, 1e-3, 0.1, 0, device, stopping=stop(),  # noqa: E731
                                   log=lambda s: None, **kw)
    full = run(checkpoint=tmp_path / "full.ckpt")
    ck = tmp_path / "run.ckpt"
    part = run(checkpoint=ck, deadline=0.0)
    assert part["complete"] is False and part["epochs_run"] == 1
    with pytest.raises(ValueError):
        B.train_run(system, tk, data, dev, dec, 2e-3, 0.1, 0, device, checkpoint=ck, stopping=stop(), log=lambda s: None)
    rest = run(checkpoint=ck)
    assert rest["complete"] is True and rest["epochs_run"] == 3 and rest["epochs_this_process"] == 2
    losses = lambda r: [h["train_loss"] for h in r["history"]]  # noqa: E731
    if device == "cpu":
        assert losses(rest) == losses(full)
        last = [torch.load(f, weights_only=False)["model"] for f in (tmp_path / "full.ckpt", ck)]
        for state in ([last[0], last[1]], [full["model"].state_dict(), rest["model"].state_dict()]):
            for (k, a), b in zip(state[0].items(), state[1].values()):   # the last epoch's and the best weights
                assert torch.equal(a, b), k
    else:
        # Memory-efficient attention's backward may sum in any order on a GPU, so only the losses are compared
        # (a missing CUDA RNG restore changes them by about 1e-3); the CPU case checks the weights exactly.
        assert losses(rest) == pytest.approx(losses(full), rel=1e-4)
        assert rest["sessions"][-1]["peak_gpu_memory_gib"] > 0
    assert full["parameters"] == count_parameters(B.DecoderLM(tk.vocab_size))
    assert full["micro_batch"] == (32 if system == "B" else 256) and full["steps"] == 3
    assert full["best_dev"]["metric"] == max(h["dev_metric"] for h in full["history"])


def test_a_deadline_stops_a_run_before_an_epoch_predicted_to_pass_it(tk, tmp_path):
    kb = toy_kb()
    qs = toy_questions()
    data, dev = B.train_data(tk, kb, qs), B.eval_data(tk, kb, qs[:4], [1, 1, 2, 1])
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    ck = tmp_path / "run.ckpt"
    run = lambda deadline: B.train_run("A", tk, data, dev, dec, 1e-3, 0.0, 0, checkpoint=ck, deadline=deadline,  # noqa: E731
                                       stopping=B.EarlyStopping(max_epochs=3, min_epochs=1), log=lambda s: None)
    first = run(0.0)                                  # no epoch yet: the first one runs
    assert (first["complete"], first["epochs_run"], first["best_dev"]) == (False, 1, None)
    assert math.isnan(first["best_dev_metric"])       # an unfinished run is not evaluated again
    again = run(0.0)                                  # its next epoch would end after the deadline
    assert (again["epochs_this_process"], again["epochs_run"], len(again["sessions"])) == (0, 1, 1)
    rest = run(time.time() + 3600)
    assert rest["complete"] and rest["epochs_run"] == 3 and rest["best_dev"] is not None
    assert rest["sessions"][-1]["peak_gpu_memory_gib"] is None   # on the CPU


# ---------------------------------------------------------------------------- review additions: behaviour, not source text

def _cli(name="baselines_cli_b"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/baselines.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def relabelled(qs):
    """Same texts, other labels and answers."""
    return [dataclasses.replace(q, label="movie_to_actor_to_movie", answers=("zzz",)) for q in qs]


@pytest.mark.parametrize("system", ["A", "B"])
def test_evaluate_predictions_do_not_depend_on_labels_answers_or_file_hops(tk, monkeypatch, system):
    kb = toy_kb()
    qs = toy_questions()
    n = len(qs)
    ctx = B.Ragged.from_rows([[0] * 400, [1, 2], [], [3] * 300] + [[4, 5]] * (n - 4)) if system == "B" else None
    a = B.eval_data(tk, kb, qs, [1] * n, ctx)
    b = B.eval_data(tk, kb, relabelled(qs), [3] * n, ctx)
    if system == "B":
        assert a.prompts.contexts.lengths()[0] < 400                       # truncated
    assert all((a.prompts[i] == b.prompts[i]).all() for i in range(n)) and a.topics == b.topics
    dec = B.build_decoding(tk, [lab for _, _, lab in QUESTIONS], kb.entities, kb.triples, kb.num_relations)
    model = toy_model(tk, dtype=torch.float32)
    seen, real = [], B.score
    monkeypatch.setattr(B, "score", lambda pred, ev: seen.append([(tuple(s), nm) for s, nm, _ in pred]) or real(pred, ev))
    B.evaluate(model, a, dec, tk)
    B.evaluate(model, b, dec, tk)
    assert seen[0] == seen[1]


def test_contexts_cmd_passes_predicted_labels_and_the_committed_query_sets(monkeypatch):
    import phase3.encoder as E
    cli = _cli()
    kb = toy_kb()
    qs = relabelled(toy_questions())                       # the files' labels: all 2-hop
    sets = {1: "c", 2: "a", 3: "b"}
    predicted = ["movie_to_director"] * len(qs)
    monkeypatch.setattr(cli, "code_state", lambda allow_dirty: dict(commit="x", dirty=False, allow_dirty=allow_dirty))
    monkeypatch.setattr(cli, "kb_of", lambda: kb)
    monkeypatch.setattr(cli, "questions", lambda split, limit: (qs, np.full(len(qs), 3)))
    monkeypatch.setattr(cli.artifacts, "open_store", lambda triples: (toy_store(kb), dict(is_recorded_store=True)))
    monkeypatch.setattr(cli.artifacts, "query_sets", lambda: (dict(sets), dict(is_committed=True)))
    monkeypatch.setattr(cli.artifacts, "load_encoder", lambda seed, device="cpu": (None, None, {}))
    monkeypatch.setattr(cli.P, "flat_index", lambda keys: None)
    monkeypatch.setattr(E, "predict", lambda model, vocab, texts, device="cpu": list(predicted))
    got = []

    class Stop(Exception):
        pass

    def fake_build(texts, labels, kb_, store, rotations, index, query_sets, *a, **k):
        got.append((list(texts), list(labels), dict(query_sets)))
        raise Stop
    monkeypatch.setattr(B, "build_contexts", fake_build)
    with pytest.raises(Stop):
        cli.contexts_cmd(argparse.Namespace(seed=0, limit=0, allow_dirty=True))
    texts, labels, qsets = got[0]
    assert texts == [q.text for q in qs] and labels == predicted and qsets == sets


def test_load_contexts_pairs_the_limit_and_refuses_dry_or_unrecorded_contexts(tmp_path, monkeypatch):
    cli = _cli("baselines_cli_c")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "CONTEXTS", tmp_path / "ctx")
    monkeypatch.setattr(cli, "contexts_code_changed", lambda commit: [])
    qs = toy_questions()
    splits = {"train": (qs[:5], None), "dev": (qs[5:], None)}
    ctx = {"train": B.Ragged.from_rows([[0, 1], [], [2], [3], [4]]), "dev": B.Ragged.from_rows([[1], [2], []])}

    def write(name, limit, **over):
        (tmp_path / "ctx").mkdir(exist_ok=True)
        npz = tmp_path / "ctx" / f"{name}.npz"
        np.savez(npz, **{f"{s}__{k}": v for s, c in ctx.items()
                         for k, v in (("data", c.data), ("offsets", c.offsets), ("topics", np.zeros(len(c), np.int64)))})
        meta = dict(npz=dict(path=f"ctx/{name}.npz", sha256=cli.sha256_file(npz)), limit=limit,
                    code=dict(commit="a" * 40, dirty=False, allow_dirty=False), store=dict(is_recorded_store=True),
                    faiss_query_sets=dict(sha256_lf="f", is_committed=True), encoder_parameters=4_999_089,
                    encoder=dict(weights_sha256="w", record_sha256_lf="r"),
                    splits={s: dict(texts_sha256=cli.texts_sha256(splits[s][0]), contexts_sha256=c.sha256())
                            for s, c in ctx.items()})
        for k, v in over.items():
            meta[k] = v
        cli.write_json(tmp_path / "ctx" / f"{name}.json", meta)

    ns = lambda limit, dirty=False: argparse.Namespace(limit=limit, allow_dirty=dirty)  # noqa: E731
    write("seed_0_limit20", 20)
    out, ident = cli.load_contexts(0, ns(20), splits)                   # a clean --limit run takes its own contexts
    assert out["train"][0].sha256() == ctx["train"].sha256() and ident["encoder_parameters"] == 4_999_089
    write("seed_0", 0, code=dict(commit="a" * 40, dirty=False, allow_dirty=True))
    with pytest.raises(SystemExit, match="dry run"):
        cli.load_contexts(0, ns(0), splits)
    write("seed_0", 0, store=dict(is_recorded_store=False))
    with pytest.raises(SystemExit, match="recorded store"):
        cli.load_contexts(0, ns(0), splits)
    write("seed_0", 7)
    with pytest.raises(SystemExit, match="--limit 7"):
        cli.load_contexts(0, ns(0), splits)
    write("seed_0", 0)
    with pytest.raises(SystemExit, match="other train questions"):
        cli.load_contexts(0, ns(0), {"train": (qs[1:6], None), "dev": splits["dev"]})
    assert cli.load_contexts(0, ns(0), splits)[1]["built_at"] == "a" * 40
