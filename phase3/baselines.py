"""Baselines A and B (notes/protocol.md, fifteenth note of 2026-12-01).

One network for both: a decoder-only Transformer trained on every kb.txt triple as a fact sentence and
every MetaQA train question as a question example. B also reads, before each question, the facts of the
10 pages that the gate's FAISS system retrieves with the predicted states of the encoder of the same seed.
As the note fixes them:
  * Network: pre-layer-norm, a final layer norm, tied input and output embeddings (no output bias),
    sinusoidal positions; d = 256, 4 heads, 4 layers, feed-forward 896 (5,000,704 trainable parameters
    with the 8,218-token vocabulary, within 1% of the encoder's 4,999,089).
  * Tokenizer: a byte-level BPE of 8,192 tokens with no normaliser, trained once on train data only (the
    train questions and one sentence per KB triple), plus 26 added tokens: the 18 step tokens (9 relations
    x 2 directions) and <q> <steps> <ans> <end> <fact> <topic> </topic> <pad>. Text is split at the added
    tokens and each piece is BPE-encoded with one leading space.
  * Sequences: a question example is <q> question <steps> s_1 .. s_h <ans> answer <end>, the question being
    the file's text with <topic> .. </topic> in place of its brackets; a fact sentence is head relation tail
    <end>; in B's question examples the facts come first, each head relation tail <fact>.
  * Training data: every fact sentence (133,582) and every train question example (329,282), the steps
    being the label's and the answer one gold answer drawn anew for each question in each epoch.
  * Loss: next-token cross-entropy on the target of question examples (everything after <steps>, <end>
    included) and on every token of fact sentences; the output layer only where the loss is. A step's loss
    is the summed cross-entropy over its loss tokens divided by their number; B accumulates 8 micro-batches
    of 32, each divided by the step's total number of loss tokens. The dev loss is the same token-weighted
    mean over all dev question examples, each with its first gold answer in file order.
  * Epochs and batches: every sequence once (462,864), shuffled together by one generator seeded once with
    the run's seed; cut in that order into chunks of 25,600, each stably sorted by token length and cut
    into batches of 256 (the last holds 16); the batches' order shuffled with the same generator. A's
    batches and B's micro-batches are padded to their longest sequence. 1,809 steps per epoch.
  * Optimizer and tuning: as the encoder (phase3.encoder): AdamW (0.9, 0.98), weight decay 0.01, 1,000
    warm-up steps then a constant rate; 4 trials (learning rate 1e-4 * 20^(i/3), dropout 0 / 0.1 / 0 / 0.1),
    model seed 0; up to 20 epochs, early stopping on the dev metric (the mean of the three hop counts'
    Hits@1 over all of dev) with patience 3, never before epoch 5, strict improvement, the earliest best
    epoch kept. Selection: the highest dev metric at the best epoch; ties to the lower dev loss there, then
    the earlier trial; seeds 1 and 2 rerun its settings.
  * Answering: the steps are decoded greedily through a prefix tree of the 49 train labels' step
    sequences, each closed by <ans>; the answer by beam search of width 10 through a prefix tree of the
    names of the kb.txt entities on the answer side of the last decoded step's relation (tails for a
    forward step, heads for a backward one), each closed by <end>. When the decoded h is 2 or more, the
    topic's name cannot be closed (longer names through its node stay). The complete name with the highest
    log-probability is the answer; Hits@1 counts it if it equals a gold answer exactly.
  * B's context: the distinct triples of FAISS's 10 pages (the query set chosen for the encoder's predicted
    hop count), in the order FAISS takes the pages and each page's own order, the first occurrence kept;
    then the facts touching the topic moved to the front, keeping that order. Whole facts are dropped from
    the end until the facts, their separators and the question fit in 2,048 tokens.
  * Precision: training allows TF32 (a no-op where the GPU has none); every evaluation, and the encoder's
    predictions that build B's contexts, run in strict FP32 (TF32 off).
At inference A and B get only their input (the prompt, and the topic's name for the rule above) and decode
their own steps. The label, its steps and the file's hop count reach only the scoring code.

Choices the fifteenth note leaves open, fixed here before any trial:
  1. The tokenizer's corpus: each train question's text as it is in the file (the part before the tab,
     brackets kept), in hop order (1, 2, 3) and file order, then one sentence `head relation tail` per KB
     triple in kb.txt id order, each string with one leading space as the pieces have. The BPE is the
     `tokenizers` library's BpeTrainer with the byte-level pre-tokenizer (no prefix space added: the space
     is in the text), the 256 byte symbols as initial alphabet, minimum frequency 0, no unknown token.
  2. The 26 added tokens get ids 8,192 to 8,217 in this order: `<+r>` then `<-r>` (forward, backward) for
     each relation r in kb.txt's order, then <q> <steps> <ans> <end> <fact> <topic> </topic> <pad>.
  3. The pieces of a question are the text before the bracketed topic, the topic, and the text after it;
     each is stripped of spaces at both ends and encoded as one space followed by the piece (an empty piece
     gives no tokens). A fact's text `head relation tail` is one piece.
  4. Embeddings start N(0, 1/256) and are multiplied by 16 (the square root of d) before the positions are
     added, the original Transformer's scheme for tied embeddings; position p's encoding is sin(p w_i) on
     the first 128 dimensions and cos(p w_i) on the last 128, w_i = 10000^(-i/128). Linear layers and layer
     norms keep PyTorch's default initialisation.
  5. Each block is torch's TransformerEncoderLayer(norm_first=True) with a causal mask, written out so that
     decoding can cache keys and values: one fused q, k, v projection with bias, an output projection with
     bias, a GELU feed-forward. Dropout (trials 1, 3) acts on the attention weights, inside the feed-forward
     and on both residual branches; the embeddings get none.
  6. A fact sentence has no start token, so its loss covers every token after the first.
  7. B's 2,048 tokens hold the facts with their <fact> separators and the question from <q> to <steps>.
  8. Each epoch the run's generator first draws one uniform u per train question (float64; the answer is
     gold answer floor(u m) of its m, in file order), then the permutation, then the batches' order. Before
     the permutation the sequences are the facts in kb.txt id order, then the questions in hop order and
     file order. The batch of 16 (the last chunk's final batch) is shuffled with the others, as the note's
     procedure for an epoch says, so it falls wherever the shuffle puts it. The note's loss and batch-size
     sentences call it "an epoch's last step"; the code follows the procedure, and the difference is left
     for the next protocol note.
  9. Decoding: step ties go to the lower token id. In the beam search every live partial name is extended
     by each token the tree allows; the 10 best extensions by total log-probability (log-softmax in FP32,
     summed in float64) are kept, ties to the earlier beam and then the lower token id; an extension closed
     by <end> is a complete name and leaves the beam. A question's search stops when no partial name is
     left or the best one scores no higher than the best complete name (scores only fall). Ties between
     complete names go to the first found.
  10. One AdamW parameter group: weight decay 0.01 on every parameter, as the encoder's.
  11. Dev decoding runs in batches sorted by prompt length, the dev loss in batches sorted by its sequence
      length (prompt and target); each batch holds at most 1,024 rows and at most 131,072 tokens counted
      as rows x its longest length. Right padding never reaches a real token under the causal mask.
  12. Determinism: torch.use_deterministic_algorithms(True, warn_only=True), CUBLAS_WORKSPACE_CONFIG set
      before CUDA starts, as in phase3/encoder.py.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before CUDA starts (deterministic cuBLAS)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from phase3 import pages as P  # noqa: E402
from phase3.encoder import (BETAS, MODEL_SEED, N_TRIALS, TRIALS, WEIGHT_DECAY, EarlyStopping,  # noqa: E402,F401
                            _rng_state, _set_rng_state, set_tf32, warmup_factor)

SYSTEMS = ("A", "B")
BPE_SIZE = 8192
WORDS = ("<q>", "<steps>", "<ans>", "<end>", "<fact>", "<topic>", "</topic>", "<pad>")
D, HEADS, LAYERS, FF = 256, 4, 4, 896
DH = D // HEADS
BATCH, MICRO_B, CHUNK = 256, 32, 25_600
CONTEXT = 2048                    # B: facts, separators and the question
BEAM = 10
K_PAGES = 10
EVAL_TOKENS, EVAL_ROWS = 131_072, 1024   # dev batches: rows x longest length sorted on, and rows
_TOPIC = re.compile(r"\[([^\]]+)\]")


# ---------------------------------------------------------------------------- tokenizer

def added_tokens(relations) -> list[str]:
    """The 26 added tokens, in id order (choice 2)."""
    return [f"<{sign}{r}>" for r in relations for sign in "+-"] + list(WORDS)


def tokenizer_corpus(question_texts, kb_entities, kb_relations, kb_triples):
    """The BPE's training strings (choice 1): the train questions as in the file, then one sentence per
    triple, each with one leading space."""
    for text in question_texts:
        yield " " + text
    for h, r, t in np.asarray(kb_triples).tolist():
        yield f" {kb_entities[h]} {kb_relations[r]} {kb_entities[t]}"


def train_tokenizer(corpus, relations, bpe_size: int = BPE_SIZE):
    """A byte-level BPE of `bpe_size` tokens with no normaliser, then the 26 added tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=bpe_size, min_frequency=0, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[])
    tok.train_from_iterator(corpus, trainer)
    if tok.get_vocab_size() != bpe_size:
        raise ValueError(f"the BPE has {tok.get_vocab_size()} tokens, not {bpe_size}")
    tok.add_special_tokens(added_tokens(relations))
    return tok


class Tok:
    """The tokenizer as A and B use it: pieces, questions, facts, steps and names."""

    def __init__(self, tokenizer, relations):
        self.bpe = tokenizer
        self.bpe.encode_special_tokens = True          # an added token's text inside a piece is plain text
        self.relations = list(relations)
        self.added = added_tokens(self.relations)
        self.bpe_size = tokenizer.get_vocab_size(with_added_tokens=False)
        ids = [tokenizer.token_to_id(t) for t in self.added]
        if ids != list(range(self.bpe_size, self.bpe_size + len(self.added))):
            raise ValueError("the added tokens do not follow the BPE's ids in the fixed order")
        self.vocab_size = self.bpe_size + len(self.added)
        self.id = {t: i for t, i in zip(self.added, ids)}
        self.Q, self.STEPS, self.ANS, self.END, self.FACT, self.TOPIC, self.TOPIC_END, self.PAD = (
            self.id[w] for w in WORDS)

    @classmethod
    def from_file(cls, path, relations) -> "Tok":
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(str(path)), relations)

    def pieces(self, texts: list[str]) -> list[list[int]]:
        """Each text stripped and encoded with one leading space; an empty one gives []."""
        texts = [t.strip() for t in texts]
        out: list[list[int]] = [[] for _ in texts]
        todo = [i for i, t in enumerate(texts) if t]
        for i, enc in zip(todo, self.bpe.encode_batch([" " + texts[i] for i in todo], add_special_tokens=False)):
            out[i] = enc.ids
        return out

    def piece(self, text: str) -> list[int]:
        return self.pieces([text])[0]

    def questions(self, texts: list[str]) -> list[list[int]]:
        """<q> before <topic> topic </topic> after <steps>, for each question text."""
        parts = []
        for text in texts:
            found = list(_TOPIC.finditer(text))
            if len(found) != 1:
                raise ValueError(f"expected one [topic] in {text!r}")
            m = found[0]
            parts += [text[:m.start()], m.group(1), text[m.end():]]
        enc = self.pieces(parts)
        return [[self.Q, *enc[3 * i], self.TOPIC, *enc[3 * i + 1], self.TOPIC_END, *enc[3 * i + 2], self.STEPS]
                for i in range(len(texts))]

    def facts(self, entities, relations, triples) -> list[list[int]]:
        """The tokens of `head relation tail` for each triple (no closing token)."""
        return self.pieces([f"{entities[h]} {relations[r]} {entities[t]}" for h, r, t in np.asarray(triples).tolist()])

    def step_tokens(self, steps) -> list[int]:
        return [self.id[f"<{'+' if d > 0 else '-'}{self.relations[r]}>"] for r, d in steps]


def topic_of(text: str) -> str:
    found = _TOPIC.findall(text)
    if len(found) != 1:
        raise ValueError(f"expected one [topic] in {text!r}")
    return found[0]


# ---------------------------------------------------------------------------- ragged arrays

@dataclass
class Ragged:
    """Rows of int32 tokens, concatenated, with offsets."""
    data: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_rows(cls, rows) -> "Ragged":
        rows = [np.asarray(r, dtype=np.int32) for r in rows]
        lengths = np.array([len(r) for r in rows], dtype=np.int64)
        data = np.concatenate(rows).astype(np.int32) if rows else np.zeros(0, np.int32)
        return cls(data, np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self.data[self.offsets[i]:self.offsets[i + 1]]

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def take(self, idx) -> "Ragged":
        return Ragged.from_rows([self[int(i)] for i in idx])

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.offsets, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.data, dtype=np.int32).tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------- prefix trees

@dataclass
class Forest:
    """Prefix trees over token sequences, flattened: node n's children are edges ptr[n] .. ptr[n+1]-1,
    sorted by token; leaf[n] is the index of the sequence that ends at n (after its closing token)."""
    ptr: np.ndarray
    tok: np.ndarray
    child: np.ndarray
    leaf: np.ndarray
    roots: dict
    depth: int

    def children(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        return self.tok[self.ptr[n]:self.ptr[n + 1]], self.child[self.ptr[n]:self.ptr[n + 1]]

    def walk(self, root: int, tokens) -> int:
        """The node reached from `root` along `tokens`, or -1."""
        n = root
        for t in tokens:
            toks, kids = self.children(n)
            j = int(np.searchsorted(toks, t))
            if j >= len(toks) or toks[j] != t:
                return -1
            n = int(kids[j])
        return n


def build_forest(groups: dict) -> Forest:
    """`groups`: key -> list of (sequence index, token sequence incl. its closing token). Each key gets its
    own tree; a sequence index may repeat across keys."""
    nodes: list[dict] = []
    leaf: list[int] = []
    roots, depth = {}, 0

    def new() -> int:
        nodes.append({})
        leaf.append(-1)
        return len(nodes) - 1

    for key, seqs in groups.items():
        roots[key] = root = new()
        for index, seq in seqs:
            n = root
            for t in seq:
                t = int(t)
                if t not in nodes[n]:
                    nodes[n][t] = new()
                n = nodes[n][t]
            if leaf[n] != -1 and leaf[n] != index:
                raise ValueError(f"two sequences end at one node under {key!r}")
            leaf[n] = index
            depth = max(depth, len(seq))
    ptr, tok, child = [0], [], []
    for kids in nodes:
        for t in sorted(kids):
            tok.append(t)
            child.append(kids[t])
        ptr.append(len(tok))
    return Forest(np.array(ptr, np.int64), np.array(tok, np.int64), np.array(child, np.int64),
                  np.array(leaf, np.int64), roots, depth)


@dataclass
class Decoding:
    """What answering needs: the step tree (one root) and its sequences, and the answer trees, one per
    (relation, direction), with the entity names their leaves index."""
    steps_forest: Forest
    step_sequences: list            # leaf index -> tuple of (relation, direction)
    answer_forest: Forest           # roots keyed by (relation, direction)
    names: list                     # leaf index -> entity name


def build_decoding(tk: Tok, labels, entities, triples, num_relations: int) -> Decoding:
    """The step tree of the given labels' step sequences (each closed by <ans>) and, for each relation and
    direction, the tree of the names on its answer side (tails forward, heads backward; each closed by
    <end>)."""
    seqs = sorted({tuple(P.label_steps(lab, tk.relations)) for lab in labels})
    steps_forest = build_forest({"steps": [(i, tk.step_tokens(s) + [tk.ANS]) for i, s in enumerate(seqs)]})
    name_tokens = tk.pieces(list(entities))
    triples = np.asarray(triples)
    groups = {}
    for r in range(num_relations):
        rows = triples[triples[:, 1] == r]
        for d, side in ((+1, rows[:, 2]), (-1, rows[:, 0])):
            groups[(r, d)] = [(int(e), name_tokens[int(e)] + [tk.END]) for e in np.unique(side)]
    return Decoding(steps_forest, seqs, build_forest(groups), list(entities))


# ---------------------------------------------------------------------------- network

def sinusoid(positions: torch.Tensor) -> torch.Tensor:
    """(..., D): sin on the first half, cos on the second (choice 4)."""
    half = D // 2
    w = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=positions.device) / half)
    angle = positions.to(torch.float32)[..., None] * w
    return torch.cat([torch.sin(angle), torch.cos(angle)], -1)


class Block(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ff1, self.ff2 = nn.Linear(D, FF), nn.Linear(FF, D)
        self.p = dropout

    def _drop(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x, self.p, self.training)

    def _ff(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._drop(self.ff2(self._drop(F.gelu(self.ff1(self.ln2(x))))))

    def forward(self, x: torch.Tensor, kv: list | None = None) -> torch.Tensor:
        """Causal self-attention over (N, L, D); appends this layer's (k, v), each (N, H, L, DH), to `kv`."""
        n, length, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(n, length, 3, HEADS, DH).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self._drop(self.proj(a.transpose(1, 2).reshape(n, length, D)))
        if kv is not None:
            kv.append((k, v))
        return self._ff(x)

    def step(self, x: torch.Tensor, shared: list, beam: list, beam_valid: torch.Tensor) -> torch.Tensor:
        """One new token per (row, beam): x (R, W, D). `shared`: [(K, V, valid)] with K, V (R, H, L, DH)
        and valid (R, L), attended by every beam of a row; `beam` = [K, V] with K, V (R, W, H, G, DH), to
        which this token's k, v are appended in place; `beam_valid` (R, W, G + 1) includes the new token."""
        rows, width, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(rows, width, 3, HEADS, DH).unbind(2)    # (R, W, H, DH)
        beam[0] = torch.cat([beam[0], k.unsqueeze(3)], 3)
        beam[1] = torch.cat([beam[1], v.unsqueeze(3)], 3)
        scale = DH ** -0.5
        scores = [torch.einsum("rwhd,rhld->rwhl", q, K).masked_fill(~valid[:, None, None, :], float("-inf"))
                  for K, _, valid in shared]
        scores.append(torch.einsum("rwhd,rwhgd->rwhg", q, beam[0]).masked_fill(~beam_valid[:, :, None, :],
                                                                               float("-inf")))
        p = torch.softmax(torch.cat([s * scale for s in scores], -1), -1)
        out, start = 0, 0
        for (_, V, _), s in zip(shared, scores[:-1]):
            out = out + torch.einsum("rwhl,rhld->rwhd", p[..., start:start + s.shape[-1]], V)
            start += s.shape[-1]
        out = out + torch.einsum("rwhg,rwhgd->rwhd", p[..., start:], beam[1])
        x = x + self.proj(out.reshape(rows, width, D))
        return self._ff(x)


class DecoderLM(nn.Module):
    def __init__(self, vocab_size: int, dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, D)
        nn.init.normal_(self.tok.weight, std=D ** -0.5)
        self.blocks = nn.ModuleList(Block(dropout) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(D)

    def embed(self, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.tok(ids) * math.sqrt(D) + sinusoid(positions)

    def forward(self, ids: torch.Tensor, kv: list | None = None) -> torch.Tensor:
        """(N, L) token ids -> (N, L, D) final hidden states (after the last layer norm)."""
        x = self.embed(ids, torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x, kv)
        return self.norm(x)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.tok.weight)


# ---------------------------------------------------------------------------- data

class Prompts:
    """Each question's prompt: for B, its kept facts each followed by <fact>, then the question
    (<q> .. <steps>); for A the question alone. Built on demand from the fact tokens."""

    def __init__(self, questions: Ragged, contexts: Ragged | None = None, fact_ctx: Ragged | None = None):
        if (contexts is None) != (fact_ctx is None):
            raise ValueError("B's prompts need both the contexts and the facts' tokens")
        if contexts is not None and len(contexts) != len(questions):
            raise ValueError("one context per question")
        self.questions, self.contexts, self.fact_ctx = questions, contexts, fact_ctx
        self._lengths = None

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, i: int) -> np.ndarray:
        q = self.questions[i]
        if self.contexts is None or self.contexts.offsets[i] == self.contexts.offsets[i + 1]:
            return q
        return np.concatenate([self.fact_ctx[int(j)] for j in self.contexts[i]] + [q])

    def lengths(self) -> np.ndarray:
        if self._lengths is None:
            n = self.questions.lengths()
            if self.contexts is not None:
                n = n + segment_sums(self.fact_ctx.lengths()[self.contexts.data], self.contexts.offsets)
            self._lengths = n
        return self._lengths

    def sha256(self) -> str:
        h = hashlib.sha256(self.questions.sha256().encode())
        if self.contexts is not None:
            h.update(self.contexts.sha256().encode())
            h.update(self.fact_ctx.sha256().encode())
        return h.hexdigest()


def segment_sums(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(values, dtype=np.int64)])
    return c[offsets[1:]] - c[offsets[:-1]]


def truncate(contexts: Ragged, fact_cost: np.ndarray, question_lengths: np.ndarray, budget: int = CONTEXT) -> Ragged:
    """Each context's leading facts that fit: whole facts dropped from the end until the facts (each costing
    its tokens plus its <fact>) and the question fit in `budget` tokens."""
    room = budget - np.asarray(question_lengths, dtype=np.int64)
    if (room < 0).any():
        raise ValueError("a question alone is longer than the context")
    cost = np.asarray(fact_cost, dtype=np.int64)[contexts.data]
    c = np.cumsum(cost)
    start = np.concatenate([[0], c])[contexts.offsets[:-1]]               # each row's cost before it
    row = np.repeat(np.arange(len(contexts)), contexts.lengths())
    fits = (c - start[row]) <= room[row]                  # costs are positive, so the kept facts are a prefix
    kept = segment_sums(fits.astype(np.int64), contexts.offsets)
    return Ragged(contexts.data[fits], np.concatenate([[0], np.cumsum(kept)]).astype(np.int64))


@dataclass
class TrainData:
    facts: Ragged          # fact sentence tokens, <end> included
    prompts: Prompts       # per train question: (B: facts with <fact>,) <q> .. <steps>
    targets: Ragged        # per train question: the label's step tokens, then <ans>
    answers: Ragged        # per train question: indices into `names` of its gold answers, in file order
    names: Ragged          # answer name tokens (no closing token)
    end: int               # the <end> token
    pad: int

    def sha256(self) -> str:
        h = hashlib.sha256()
        for part in (self.facts, self.prompts, self.targets, self.answers, self.names):
            h.update(part.sha256().encode())
        return h.hexdigest()


@dataclass
class EvalData:
    prompts: Prompts            # input: (B: facts,) <q> .. <steps>
    topics: list                # input: the topic's name tokens (for the h >= 2 rule)
    gold: list                  # scoring: gold answer names
    gold_steps: list            # scoring: the label's steps
    file_hops: np.ndarray       # scoring: 1, 2 or 3
    loss_targets: Ragged        # scoring (dev loss): label's step tokens, <ans>, first gold answer, <end>

    def sha256(self) -> str:
        h = hashlib.sha256(self.prompts.sha256().encode())
        h.update(self.loss_targets.sha256().encode())
        return h.hexdigest()


def question_names(answer_lists: list) -> tuple[list[str], list[list[int]]]:
    """Unique answer names in first-seen order, and each question's answers as indices into them."""
    index: dict[str, int] = {}
    rows = []
    for answers in answer_lists:
        rows.append([index.setdefault(a, len(index)) for a in answers])
    return list(index), rows


def _fact_rows(tk: Tok, kb, closing: int) -> Ragged:
    return Ragged.from_rows([row + [closing] for row in tk.facts(kb.entities, kb.relations, kb.triples)])


def train_data(tk: Tok, kb, questions: list, contexts: Ragged | None = None,
               fact_index: np.ndarray | None = None) -> TrainData:
    """A's (contexts None) or B's training data. `questions`: the train Questions in hop and file order;
    `contexts`: B's full contexts (kb triple indices, `build_contexts`), truncated here; `fact_index`: the
    kb.txt triples trained on as fact sentences, in id order (dry runs only; None: every triple)."""
    q_tokens = Ragged.from_rows(tk.questions([q.text for q in questions]))
    prompts = _prompts(tk, kb, q_tokens, contexts)
    targets = Ragged.from_rows([tk.step_tokens(P.label_steps(q.label, tk.relations)) + [tk.ANS] for q in questions])
    names, rows = question_names([q.answers for q in questions])
    facts = _fact_rows(tk, kb, tk.END)
    if fact_index is not None:
        facts = facts.take(np.sort(np.asarray(fact_index)))
    return TrainData(facts, prompts, targets, Ragged.from_rows(rows), Ragged.from_rows(tk.pieces(names)),
                     tk.END, tk.PAD)


def eval_data(tk: Tok, kb, questions: list, file_hops, contexts: Ragged | None = None) -> EvalData:
    """Dev (or test) data: the inputs (prompt, topic name) apart from the scoring parts."""
    q_tokens = Ragged.from_rows(tk.questions([q.text for q in questions]))
    prompts = _prompts(tk, kb, q_tokens, contexts)
    topics = tk.pieces([topic_of(q.text) for q in questions])
    gold_steps = [tuple(P.label_steps(q.label, tk.relations)) for q in questions]
    first = tk.pieces([q.answers[0] for q in questions])
    loss_targets = Ragged.from_rows([tk.step_tokens(s) + [tk.ANS] + a + [tk.END] for s, a in zip(gold_steps, first)])
    return EvalData(prompts, topics, [tuple(q.answers) for q in questions], gold_steps,
                    np.asarray(file_hops, dtype=np.int64), loss_targets)


def _prompts(tk: Tok, kb, q_tokens: Ragged, contexts: Ragged | None) -> Prompts:
    if contexts is None:
        return Prompts(q_tokens)
    fact_ctx = _fact_rows(tk, kb, tk.FACT)
    return Prompts(q_tokens, truncate(contexts, fact_ctx.lengths(), q_tokens.lengths()), fact_ctx)


# ---------------------------------------------------------------------------- B's contexts

def triple_keys(triples, num_entities: int, num_relations: int) -> np.ndarray:
    """One int64 per (h, r, t), increasing in (h, r, t) order."""
    a = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
    return (a[:, 0] * num_relations + a[:, 1]) * num_entities + a[:, 2]


def triple_index(kb_triples: np.ndarray, rows: np.ndarray, num_entities: int, num_relations: int,
                 kb_keys: np.ndarray | None = None) -> np.ndarray:
    """Indices into kb_triples (sorted by head, relation, tail) of the given (h, r, t) rows. `kb_keys`:
    triple_keys(kb_triples), computed once by a caller with many rows to look up."""
    keys = triple_keys(kb_triples, num_entities, num_relations) if kb_keys is None else kb_keys
    want = triple_keys(rows, num_entities, num_relations)
    idx = np.minimum(np.searchsorted(keys, want), max(len(keys) - 1, 0))
    if len(want) and (keys[idx] != want).any():
        raise ValueError("a retrieved triple is not a kb.txt triple")
    return idx


def context_triples(store: P.PageStore, nn_rows: np.ndarray, topic: int, k: int = K_PAGES) -> np.ndarray:
    """B's facts for one question as (n, 3) kb id triples: the distinct triples of FAISS's k pages
    (`take_pages` order, each page's own order, first occurrence kept), then those touching the topic moved
    to the front, keeping that order."""
    rows = np.asarray(store.union(P.take_pages(nn_rows, k)), dtype=np.int64)
    if len(rows) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    if rows.min() < 0 or rows[:, 1].max() >= 1 << 8 or rows[:, 2].max() >= 1 << 24:
        raise ValueError("ids out of the range the dedup key holds")
    _, first = np.unique((rows[:, 0] << 32) | (rows[:, 1] << 24) | rows[:, 2], return_index=True)
    rows = rows[np.sort(first)]
    touch = (rows[:, 0] == topic) | (rows[:, 2] == topic)
    return np.concatenate([rows[touch], rows[~touch]])


def build_contexts(texts: list[str], labels: list[str], kb, store: P.PageStore, rotations: np.ndarray, index,
                   query_sets: dict, k: int = K_PAGES, chunk: int = 20_000) -> tuple[Ragged, np.ndarray]:
    """B's full (untruncated) contexts as kb triple indices, and each question's topic id (-1 if its topic is
    not a kb.txt entity: no facts). Inference: `labels` are the encoder's predicted labels, and only the
    texts' bracketed topics are read. FAISS's queries are searched in chunks (the flat index is exact)."""
    from phase3.answerer import _faiss_rows
    entity_index = {e: i for i, e in enumerate(kb.entities)}
    topics = np.array([entity_index.get(topic_of(t), -1) for t in texts], dtype=np.int64)
    kb_keys = triple_keys(kb.triples, kb.num_entities, kb.num_relations)
    rows = []
    for c in range(0, len(texts), chunk):
        steps = [P.label_steps(lab, kb.relations) for lab in labels[c:c + chunk]]
        xs = [P.predicted_states(store.states, rotations, int(t), s) if t >= 0 else None
              for t, s in zip(topics[c:c + chunk], steps)]
        for t, nn in zip(topics[c:c + chunk], _faiss_rows(index, xs, steps, query_sets, k)):
            if t < 0:
                rows.append(np.zeros(0, np.int64))
                continue
            rows.append(triple_index(kb.triples, context_triples(store, nn, int(t), k), kb.num_entities,
                                     kb.num_relations, kb_keys))
    return Ragged.from_rows(rows), topics


def context_report(full: Ragged, kept: Ragged, kb, questions: list, file_hops, topics: np.ndarray) -> dict:
    """Scoring only (labels and gold answers): per file hop count, the questions without a kb.txt topic,
    the facts retrieved and kept, the contexts cut, and the gold paths (twelfth note's definition, the
    label's relations) held by the pages and lost to the cut."""
    entity_index = {e: i for i, e in enumerate(kb.entities)}
    file_hops = np.asarray(file_hops)
    n_full, n_kept = full.lengths(), kept.lengths()
    out = {}
    for hop in sorted(set(file_hops.tolist())):
        idx = np.flatnonzero(file_hops == hop)
        held = lost = 0
        for i in idx:
            if topics[i] < 0 or n_full[i] == 0:
                continue
            rels = [r for r, _ in P.label_steps(questions[i].label, kb.relations)]
            gold = [entity_index[a] for a in questions[i].answers if a in entity_index]
            if P.has_gold_path(kb.triples[full[i]], int(topics[i]), rels, gold):
                held += 1
                if n_kept[i] < n_full[i] and not P.has_gold_path(kb.triples[kept[i]], int(topics[i]), rels, gold):
                    lost += 1
        f, kp = n_full[idx], n_kept[idx]
        out[f"{hop}-hop"] = dict(
            questions=int(len(idx)), topic_not_in_kb=int((topics[idx] < 0).sum()),
            facts_retrieved=dict(median=float(np.median(f)) if len(f) else None, p95=float(np.percentile(f, 95)) if len(f) else None,
                                 max=int(f.max()) if len(f) else None),
            facts_kept=dict(median=float(np.median(kp)) if len(kp) else None, max=int(kp.max()) if len(kp) else None),
            contexts_cut=int((kp < f).sum()), gold_path_in_pages=held, gold_path_cut=lost)
    return out


# ---------------------------------------------------------------------------- batches

def plan_epoch(lengths: np.ndarray, gen: torch.Generator, batch: int = BATCH, chunk: int = CHUNK) -> list[np.ndarray]:
    """One epoch's batches (indices into the sequences): a permutation by `gen`, cut into chunks, each stably
    sorted by length and cut into batches; then the batches' order shuffled by `gen`."""
    perm = torch.randperm(len(lengths), generator=gen).numpy()
    batches = []
    for c in range(0, len(perm), chunk):
        idx = perm[c:c + chunk]
        idx = idx[np.argsort(lengths[idx], kind="stable")]
        batches += [idx[b:b + batch] for b in range(0, len(idx), batch)]
    order = torch.randperm(len(batches), generator=gen).numpy()
    return [batches[i] for i in order]


def draw_answers(counts: np.ndarray, gen: torch.Generator) -> np.ndarray:
    """One gold answer per question: index floor(u m), u uniform in [0, 1) (float64), m answers."""
    u = torch.rand(len(counts), generator=gen, dtype=torch.float64).numpy()
    return np.minimum(np.floor(u * counts).astype(np.int64), counts - 1)


def example(data: TrainData, j: int, choice: np.ndarray) -> tuple[np.ndarray, int]:
    """Sequence j of the epoch (facts first, then the questions) and its first loss position."""
    nf = len(data.facts)
    if j < nf:
        return data.facts[j], 0
    q = j - nf
    name = data.names[int(data.answers[q][choice[q]])]
    prompt = data.prompts[q]
    seq = np.concatenate([prompt, data.targets[q], name, [data.end]]).astype(np.int64)
    return seq, len(prompt) - 1


def sequence_lengths(data: TrainData, choice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every sequence's length and its number of loss tokens, for this epoch's answers."""
    names = data.names.lengths()
    chosen = data.answers.data[data.answers.offsets[:-1] + choice].astype(np.int64)
    q_len = data.prompts.lengths() + data.targets.lengths() + names[chosen] + 1
    q_loss = data.targets.lengths() + names[chosen] + 1
    f_len = data.facts.lengths()
    return np.concatenate([f_len, q_len]), np.concatenate([f_len - 1, q_loss])


def collate(seqs: list, starts: list, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, L) ids padded to the longest; (N, L) loss mask: position i predicts token i + 1."""
    length = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), length), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.bool)
    for i, (s, start) in enumerate(zip(seqs, starts)):
        ids[i, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64))
        mask[i, start:len(s) - 1] = True
    return ids, mask


def summed_loss(model: DecoderLM, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Summed next-token cross-entropy at the masked positions; the output layer only there."""
    h = model(ids)
    target = ids[:, 1:][mask[:, :-1]]
    return F.cross_entropy(model.logits(h[mask]).float(), target, reduction="sum")


def step_gradients(model: DecoderLM, data: TrainData, idx: np.ndarray, choice: np.ndarray, micro: int,
                   device) -> tuple[float, int]:
    """Add one optimizer step's gradients: the batch `idx` in consecutive micro-batches of `micro`, each
    micro-batch's summed cross-entropy divided by the step's total number of loss tokens. Returns the
    summed loss and that number."""
    parts = [example(data, int(j), choice) for j in idx]
    n_tokens = sum(len(s) - 1 - start for s, start in parts)
    total = 0.0
    for m in range(0, len(parts), micro):
        chunk = parts[m:m + micro]
        ids, mask = collate([s for s, _ in chunk], [st for _, st in chunk], data.pad)
        loss = summed_loss(model, ids.to(device), mask.to(device))
        (loss / n_tokens).backward()
        total += float(loss.detach())
    return total, n_tokens


# ---------------------------------------------------------------------------- decoding

def _batches_by_length(lengths: np.ndarray, budget: int = EVAL_TOKENS, rows: int = EVAL_ROWS) -> list[np.ndarray]:
    order = np.argsort(lengths, kind="stable")
    out, start = [], 0
    while start < len(order):
        end = start + 1
        while end < len(order) and end - start < rows and (end - start + 1) * lengths[order[end]] <= budget:
            end += 1
        out.append(order[start:end])
        start = end
    return out


def _pad(rows: list, pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    lens = torch.tensor([len(r) for r in rows], dtype=torch.long)
    ids = torch.full((len(rows), int(lens.max())), pad, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.from_numpy(np.asarray(r, dtype=np.int64))
    return ids.to(device), lens.to(device)


def _run_step(model: DecoderLM, tokens: np.ndarray, positions: torch.Tensor, shared: list, beam: list,
              beam_valid: torch.Tensor, device) -> torch.Tensor:
    """Feed one token per (row, beam) through every layer; returns the final hidden states (R, W, D)."""
    x = model.embed(torch.from_numpy(tokens).to(device), positions)
    for layer, block in enumerate(model.blocks):
        x = block.step(x, shared[layer], beam[layer], beam_valid)
    return model.norm(x)


@torch.no_grad()
def decode_batch(model: DecoderLM, prompts: list, topics: list, dec: Decoding, tk: Tok, device) -> list:
    """Greedy steps, then the beam search for the answer, for a batch of prompts (each ending in <steps>).
    Returns per prompt (steps tuple, name or None, score)."""
    fs, fa = dec.steps_forest, dec.answer_forest
    rows = len(prompts)
    ar = torch.arange(rows, device=device)
    ids, lens = _pad(prompts, tk.PAD, device)
    kv: list = []
    h = model(ids, kv)
    valid_p = torch.arange(ids.shape[1], device=device)[None, :] < lens[:, None]
    prompt_parts = [(k, v, valid_p) for k, v in kv]
    last = h[ar, lens - 1]

    # the steps: greedy through the step tree, one beam per row
    node = np.full(rows, fs.roots["steps"], np.int64)
    done = np.zeros(rows, bool)
    seq = np.full(rows, -1, np.int64)
    fed = np.zeros(rows, np.int64)
    beam = [[k.new_zeros(rows, 1, HEADS, 0, DH), k.new_zeros(rows, 1, HEADS, 0, DH)] for k, _ in kv]
    valid_s = torch.zeros(rows, 1, 0, dtype=torch.bool, device=device)
    h_ans = last.new_zeros(rows, D)
    logits = model.logits(last)
    for _ in range(fs.depth):
        if done.all():
            break
        allowed = torch.zeros(rows, logits.shape[-1], dtype=torch.bool)
        for r in np.flatnonzero(~done):
            allowed[r, torch.from_numpy(fs.children(int(node[r]))[0])] = True
        choice = logits.float().masked_fill(~allowed.to(device), float("-inf")).argmax(-1).cpu().numpy()
        feeding = ~done
        tokens = np.where(feeding, choice, tk.PAD)
        for r in np.flatnonzero(feeding):
            toks, kids = fs.children(int(node[r]))
            node[r] = kids[int(np.searchsorted(toks, choice[r]))]
        valid_s = torch.cat([valid_s, torch.from_numpy(feeding).to(device)[:, None, None]], -1)
        positions = (lens + torch.from_numpy(fed).to(device))[:, None]
        hs = _run_step(model, tokens[:, None], positions, [[p] for p in prompt_parts], beam, valid_s, device)[:, 0]
        fed += feeding
        just = feeding & (choice == tk.ANS)
        if just.any():
            jt = torch.from_numpy(just).to(device)
            h_ans[jt] = hs[jt]
            seq[just] = fs.leaf[node[just]]
        done |= just
        logits = model.logits(hs)
    if not done.all():
        raise RuntimeError("the step tree's depth was exceeded")
    steps = [dec.step_sequences[int(s)] for s in seq]
    steps_parts = [(K[:, 0], V[:, 0], valid_s[:, 0]) for K, V in beam]
    shared = [[prompt_parts[i], steps_parts[i]] for i in range(len(kv))]

    # the answer: beam search through the tree of the last step's answer side
    W = BEAM
    roots = np.array([fa.roots[tuple(s[-1])] for s in steps], np.int64)
    topic_node = np.array([fa.walk(int(rt), list(t) + [tk.END]) if (t is not None and len(s) >= 2) else -1
                           for rt, t, s in zip(roots, topics, steps)], np.int64)
    # topic_node is the node *after* the topic's <end>: that completion is banned (h >= 2)
    bnode = np.full((rows, W), -1, np.int64)
    bnode[:, 0] = roots
    bscore = np.full((rows, W), -np.inf)
    bscore[:, 0] = 0.0
    best = np.full(rows, -np.inf)
    best_leaf = np.full(rows, -1, np.int64)
    finished = np.zeros(rows, bool)
    hb = h_ans[:, None, :].expand(rows, W, D).contiguous()
    beamk = [[k.new_zeros(rows, W, HEADS, 0, DH), k.new_zeros(rows, W, HEADS, 0, DH)] for k, _ in kv]
    valid_b = torch.zeros(rows, W, 0, dtype=torch.bool, device=device)
    base = lens + torch.from_numpy(fed).to(device)
    for it in range(fa.depth + 1):
        live = (bnode >= 0) & ~finished[:, None]
        if not live.any():
            break
        logp = torch.log_softmax(model.logits(hb).float(), -1).reshape(rows * W, -1)
        flat = np.flatnonzero(live.ravel())
        nodes = bnode.ravel()[flat]
        cnt = fa.ptr[nodes + 1] - fa.ptr[nodes]
        beam_of = np.repeat(flat, cnt)
        edge = np.repeat(fa.ptr[nodes], cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        ctok, cchild = fa.tok[edge], fa.child[edge]
        row = beam_of // W
        keep = ~(cchild == topic_node[row])                    # the topic's name cannot be closed (h >= 2)
        beam_of, ctok, cchild, row = beam_of[keep], ctok[keep], cchild[keep], row[keep]
        lp = logp[torch.from_numpy(beam_of).to(device), torch.from_numpy(ctok).to(device)].double().cpu().numpy()
        cscore = bscore.ravel()[beam_of] + lp
        order = np.lexsort((np.arange(len(cscore)), -cscore, row))
        srow = row[order]
        rank = np.arange(len(order)) - np.searchsorted(srow, srow, side="left")
        sel = order[rank < W]
        is_end = ctok[sel] == tk.END
        for e in sel[is_end]:
            r = row[e]
            if cscore[e] > best[r]:
                best[r], best_leaf[r] = cscore[e], fa.leaf[cchild[e]]
        cont = sel[~is_end]
        crow = row[cont]
        slot = np.arange(len(cont)) - np.searchsorted(crow, crow, side="left")
        nnode = np.full((rows, W), -1, np.int64)
        nscore = np.full((rows, W), -np.inf)
        parent = np.zeros((rows, W), np.int64)
        ntok = np.full((rows, W), tk.PAD, np.int64)
        nnode[crow, slot] = cchild[cont]
        nscore[crow, slot] = cscore[cont]
        parent[crow, slot] = beam_of[cont] % W
        ntok[crow, slot] = ctok[cont]
        finished |= (nnode < 0).all(1) | (nscore.max(1) <= best)
        bnode = np.where(finished[:, None], -1, nnode)
        bscore = nscore
        if not (bnode >= 0).any():
            break
        pidx = torch.from_numpy(parent).to(device)
        beamk = [[K[ar[:, None], pidx], V[ar[:, None], pidx]] for K, V in beamk]
        valid_b = torch.cat([valid_b[ar[:, None], pidx], torch.from_numpy(bnode >= 0).to(device)[..., None]], -1)
        positions = (base + it)[:, None].expand(rows, W)
        hb = _run_step(model, ntok, positions, shared, beamk, valid_b, device)
    return [(steps[r], dec.names[int(best_leaf[r])] if best_leaf[r] >= 0 else None, float(best[r]))
            for r in range(rows)]


@torch.no_grad()
def decode(model: DecoderLM, prompts: Ragged, topics: list, dec: Decoding, tk: Tok, device="cpu") -> list:
    """decode_batch over all prompts, in batches sorted by prompt length; results in input order."""
    out: list = [None] * len(prompts)
    for idx in _batches_by_length(prompts.lengths()):
        res = decode_batch(model, [prompts[int(i)] for i in idx], [topics[int(i)] for i in idx], dec, tk, device)
        for i, r in zip(idx, res):
            out[int(i)] = r
    return out


@torch.no_grad()
def dev_loss(model: DecoderLM, ev: EvalData, pad: int, device="cpu") -> float:
    """The token-weighted mean cross-entropy over the dev question examples (first gold answer)."""
    total, tokens = 0.0, 0
    lengths = ev.prompts.lengths() + ev.loss_targets.lengths()
    for idx in _batches_by_length(lengths):
        seqs = [np.concatenate([ev.prompts[int(i)], ev.loss_targets[int(i)]]) for i in idx]
        starts = [len(ev.prompts[int(i)]) - 1 for i in idx]
        ids, mask = collate(seqs, starts, pad)
        total += float(summed_loss(model, ids.to(device), mask.to(device)))
        tokens += int(mask.sum())
    return total / tokens if tokens else float("nan")


def score(pred: list, ev: EvalData) -> dict:
    """Hits@1, the steps' accuracy and the questions whose decoded hop count differs from the file's, per
    file hop count; the dev metric is the mean of the hop counts' Hits@1."""
    hit = np.array([name is not None and name in set(g) for (_, name, _), g in zip(pred, ev.gold)], bool)
    steps_ok = np.array([tuple(s) == tuple(g) for (s, _, _), g in zip(pred, ev.gold_steps)], bool)
    differs = np.array([len(s) != h for (s, _, _), h in zip(pred, ev.file_hops)], bool)
    per = {}
    for hop in sorted(set(ev.file_hops.tolist())):
        m = ev.file_hops == hop
        per[f"{hop}-hop"] = dict(questions=int(m.sum()), hits_at_1=float(hit[m].mean()),
                                 steps_accuracy=float(steps_ok[m].mean()), predicted_hop_differs=int(differs[m].sum()),
                                 no_answer=int(sum(pred[i][1] is None for i in np.flatnonzero(m))))
    metric = float(np.mean([v["hits_at_1"] for v in per.values()])) if per else float("nan")
    return dict(metric=metric, per_hop=per)


def evaluate(model: DecoderLM, ev: EvalData, dec: Decoding, tk: Tok, device="cpu") -> dict:
    """Decoding and the dev loss in strict FP32 (TF32 off), in eval mode."""
    set_tf32(False)
    was = model.training
    model.eval()
    try:
        pred = decode(model, ev.prompts, ev.topics, dec, tk, device)
        loss = dev_loss(model, ev, tk.PAD, device)
    finally:
        model.train(was)
    return dict(score(pred, ev), loss=loss)


# ---------------------------------------------------------------------------- training

def select_trial(records: list[dict]) -> dict:
    """The chosen trial: the highest dev metric at its best epoch; ties to the lower dev loss there (NaN as
    the highest), then the earlier trial. Each record needs trial, best_dev_metric and best_dev_loss."""
    if len(records) != N_TRIALS or sorted(r["trial"] for r in records) != list(range(N_TRIALS)):
        raise ValueError(f"selection needs the {N_TRIALS} trials, each once")
    ok = [r for r in records if not math.isnan(r["best_dev_metric"])]
    if not ok:
        raise ValueError("no trial has a dev metric")
    loss = lambda r: math.inf if math.isnan(r["best_dev_loss"]) else r["best_dev_loss"]  # noqa: E731
    return min(ok, key=lambda r: (-r["best_dev_metric"], loss(r), r["trial"]))


def train_run(system: str, tk: Tok, data: TrainData, dev: EvalData, dec: Decoding, lr: float, dropout: float,
              seed: int, device: str = "cpu", checkpoint: str | Path | None = None, deadline: float | None = None,
              log=print, stopping: EarlyStopping | None = None, key_extra: dict | None = None) -> dict:
    """One run of A or B. Resumes from `checkpoint` if it exists and was made for the same run (`key_extra`,
    e.g. the code commit and the data's identity, is part of that key). With `deadline` (a time.time()
    value) it does not start an epoch predicted to end after it (an epoch is predicted to take its last
    epoch's time plus 10%; a run with no epoch yet runs its first), and the result has complete=False. The
    best weights are evaluated again only when the run is complete."""
    from rtvm.utils import count_parameters, seed_everything
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    micro = MICRO_B if system == "B" else BATCH
    device = torch.device(device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    tf32_effective = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    session = dict(device=device_name, tf32_effective=tf32_effective, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                   numpy=np.__version__, first_epoch=None, last_epoch=None, seconds=0.0, peak_gpu_memory_gib=None)
    sessions: list[dict] = []
    seed_everything(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = DecoderLM(tk.vocab_size, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=BETAS, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_factor)
    gen = torch.Generator().manual_seed(seed)
    stop = stopping or EarlyStopping()
    history, best_weights, step = [], None, 0
    key = dict(system=system, lr=lr, dropout=dropout, seed=seed, n_facts=len(data.facts),
               n_questions=len(data.prompts), n_dev=len(dev.prompts), stopping=asdict(stop), **(key_extra or {}))

    ckpt = Path(checkpoint) if checkpoint else None
    if ckpt and ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        if saved["key"] != key:
            old = saved["key"]
            diff = sorted(k for k in old.keys() | key.keys() if old.get(k) != key.get(k))
            raise ValueError(f"the checkpoint was made for a different run ({', '.join(diff)}): resume it at its "
                             "own commit, or move it aside to start the run again")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        stop, history, best_weights, step = EarlyStopping(**saved["stopping"]), saved["history"], saved["best"], saved["step"]
        sessions = saved["sessions"]
        _set_rng_state(saved["rng"], gen, device)
        log(f"resumed after epoch {stop.epoch}")

    counts = data.answers.lengths()
    first_epoch = stop.epoch
    while not stop.done():
        if deadline is not None and history and time.time() + 1.1 * history[-1]["seconds"] > deadline:
            break
        t0 = time.time()
        set_tf32(True)
        model.train()
        choice = draw_answers(counts, gen)
        lengths, loss_tokens = sequence_lengths(data, choice)
        total, seen_tokens = 0.0, 0
        for idx in plan_epoch(lengths, gen):
            loss, n_tokens = step_gradients(model, data, idx, choice, micro, device)
            if n_tokens != int(loss_tokens[idx].sum()):
                raise RuntimeError("a batch's loss tokens differ from the planned count")
            total += loss
            seen_tokens += n_tokens
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        res = evaluate(model, dev, dec, tk, device)
        improved = stop.update(res["metric"])
        if improved:
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=stop.epoch, train_loss=total / max(seen_tokens, 1), dev_metric=res["metric"],
                            dev_per_hop=res["per_hop"], dev_loss=res["loss"], steps=step,
                            seconds=round(time.time() - t0, 1), device=device_name))
        session.update(first_epoch=session["first_epoch"] or stop.epoch, last_epoch=stop.epoch,
                       seconds=round(session["seconds"] + time.time() - t0, 1))
        if device.type == "cuda":
            session["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
        log(f"epoch {stop.epoch}: train loss {total / max(seen_tokens, 1):.4f}  dev metric {res['metric']:.4f}  "
            + "  ".join(f"{h} {v['hits_at_1']:.4f}" for h, v in res["per_hop"].items())
            + f"  dev loss {res['loss']:.4f}{'  best' if improved else ''}  [{time.time() - t0:.0f} s]")
        if ckpt:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".tmp")
            torch.save(dict(key=key, model=model.state_dict(), optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(), stopping=asdict(stop), history=history,
                            best=best_weights, step=step, rng=_rng_state(gen, device),
                            sessions=sessions + [session]), tmp)
            tmp.replace(ckpt)

    complete = stop.done()
    if best_weights is not None:
        model.load_state_dict(best_weights)
    best = evaluate(model, dev, dec, tk, device) if complete and best_weights is not None else None
    sessions = sessions + ([session] if session["last_epoch"] is not None else [])
    return dict(lr=lr, dropout=dropout, seed=seed, complete=complete, epochs_run=stop.epoch,
                epochs_this_process=stop.epoch - first_epoch, best_epoch=stop.best_epoch,
                still_improving=stop.still_improving(), steps=step, history=history,
                best_dev_metric=best["metric"] if best else float("nan"),
                best_dev_loss=best["loss"] if best else float("nan"), best_dev=best,
                parameters=count_parameters(model), sessions=sessions,
                train_seconds=round(sum(s["seconds"] for s in sessions), 1),
                devices=list(dict.fromkeys(s["device"] for s in sessions)),
                micro_batch=micro, training_precision="TF32 allowed; in effect only where a session's tf32_effective is true",
                evaluation_precision="strict FP32", deterministic_algorithms="warn_only",
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), model=model)
