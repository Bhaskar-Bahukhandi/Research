"""The question encoder (notes/protocol.md, fifteenth note of 2026-12-01).

  * Input: the question with its bracketed topic replaced by a placeholder, lowercased and split on
    spaces. The vocabulary is the train questions' words (the placeholder among them, alone and with a
    trailing comma) plus padding, unknown and a classification token; the classification token comes
    first in every input. An input longer than the 32 positions is cut (none is: questions have at most
    16 words).
  * Network: a Transformer encoder, d = 320, 8 heads, 4 layers, feed-forward 1,280 with GELU, pre-layer-
    norm with a final layer norm, and 32 learned positions. The classification token's output goes to
    one linear layer over the train labels (49).
  * Output: a label, which gives the hop count h and the steps s_1 .. s_h through
    phase3.pages.label_steps.
  * Training: cross-entropy on the train labels, the hop counts pooled. AdamW (0.9, 0.98), weight decay
    0.01, 1,000 warm-up steps (the rate rises linearly over steps 1..1,000) then a constant rate; batches
    of 256 questions, in a new order each epoch from one generator seeded once with the run's seed. Up to
    20 epochs, with early stopping on dev label accuracy (pooled) after each epoch: patience 3, never
    before epoch 5. An epoch improves a run only if its accuracy is strictly higher than the best so
    far; the run keeps its best epoch's weights (the earliest with the highest accuracy).
  * Tuning: 4 trials, the learning rate 1e-4 * 20^(i/3) in trial i and dropout 0 (trials 0, 2) or 0.1
    (trials 1, 3), model seed 0. The chosen trial has the highest dev accuracy at its best epoch; ties go
    to the lower dev loss there, then to the earlier trial. Its run is seed 0; seeds 1 and 2 rerun its
    settings.
  * Precision: training allows TF32 matrix multiplication (a no-op on a CPU or a GPU without it). Every
    evaluation is strict FP32 (TF32 off).
At inference the encoder reads only the question text, never the label: inputs go through `texts_of`.

Choices the fifteenth note leaves open, fixed here before any trial:
  * An epoch is every train question once (329,282, hop counts pooled): one uniform permutation per
    epoch from the run's generator, cut in order into batches of 256 (the last holds the remainder, 66),
    each padded to its longest question with the padding masked. No length sorting.
  * GELU in the feed-forward. Dropout (trials 1, 3) acts only inside the encoder layers (attention
    weights, feed-forward, both residual branches); the embeddings get none.
  * One AdamW parameter group: weight decay 0.01 on every parameter, embeddings and layer norms included.
  * The dev loss (selection's tie-break) is the mean cross-entropy over the dev questions, in FP32.
  * Determinism: torch.use_deterministic_algorithms(True, warn_only=True), with CUBLAS_WORKSPACE_CONFIG
    set before CUDA starts, as in phase3/bakeoff.py.
"""
from __future__ import annotations

import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before CUDA starts (deterministic cuBLAS)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

PLACEHOLDER, PAD, UNK, CLS = "<t>", "<pad>", "<unk>", "<cls>"
SPECIALS = (PAD, UNK, CLS)                       # ids 0, 1, 2
D, HEADS, LAYERS, FF, POSITIONS = 320, 8, 4, 1280, 32
BATCH, WARMUP, BETAS, WEIGHT_DECAY = 256, 1000, (0.9, 0.98), 0.01
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 20, 5, 3
N_TRIALS, MODEL_SEED = 4, 0
TOPIC = re.compile(r"\[[^\]]*\]")


def lr_of(trial: int) -> float:
    return 1e-4 * 20 ** (trial / 3)


TRIALS = [dict(trial=i, lr=lr_of(i), dropout=0.0 if i % 2 == 0 else 0.1) for i in range(N_TRIALS)]


# ---------------------------------------------------------------------------- input

def words(text: str) -> list[str]:
    """The topic replaced by the placeholder, then lowercased and split on spaces."""
    return TOPIC.sub(PLACEHOLDER, text).lower().split()


def texts_of(questions) -> list[str]:
    """The only thing the encoder reads from a question at inference: its text."""
    return [q.text for q in questions]


@dataclass(frozen=True)
class Vocab:
    tokens: tuple[str, ...]        # SPECIALS, then the train words in code-point order
    labels: tuple[str, ...]        # the train labels in code-point order

    @classmethod
    def build(cls, texts: list[str], labels: list[str]) -> "Vocab":
        found = sorted({w for t in texts for w in words(t)} - set(SPECIALS))
        return cls(tuple(SPECIALS) + tuple(found), tuple(sorted(set(labels))))

    def to_json(self) -> dict:
        return dict(tokens=list(self.tokens), labels=list(self.labels))

    @classmethod
    def from_json(cls, obj: dict) -> "Vocab":
        v = cls(tuple(obj["tokens"]), tuple(obj["labels"]))
        if v.tokens[:len(SPECIALS)] != SPECIALS:
            raise ValueError("the vocabulary must start with the special tokens")
        return v

    def encode(self, texts: list[str]) -> torch.Tensor:
        """(n, L) token ids: the classification token, then the words (unknown ones as UNK), cut at the
        32 positions and padded with 0 to the longest."""
        index = {t: i for i, t in enumerate(self.tokens)}
        rows = [[2] + [index.get(w, 1) for w in words(t)] for t in texts]
        rows = [r[:POSITIONS] for r in rows]
        out = torch.zeros(len(rows), max(map(len, rows), default=1), dtype=torch.long)
        for i, r in enumerate(rows):
            out[i, :len(r)] = torch.tensor(r)
        return out

    def label_ids(self, labels: list[str]) -> torch.Tensor:
        """Ids of known labels. The label set is closed (fifteenth note), so an unknown one is an error."""
        index = {lab: i for i, lab in enumerate(self.labels)}
        unknown = sorted({lab for lab in labels if lab not in index})
        if unknown:
            raise ValueError(f"labels outside the train label set: {unknown[:5]}")
        return torch.tensor([index[lab] for lab in labels], dtype=torch.long)


# ---------------------------------------------------------------------------- network

class QuestionEncoder(nn.Module):
    def __init__(self, vocab_size: int, num_labels: int, dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, D, padding_idx=0)
        self.pos = nn.Embedding(POSITIONS, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, FF, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, LAYERS, norm=nn.LayerNorm(D), enable_nested_tensor=False)
        self.head = nn.Linear(D, num_labels)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        h = self.layers(self.tok(ids) + self.pos(positions), src_key_padding_mask=ids == 0)
        return self.head(h[:, 0])


def set_tf32(on: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


@torch.no_grad()
def logits_of(model: QuestionEncoder, vocab: Vocab, texts: list[str], device="cpu", batch: int = 1024) -> torch.Tensor:
    """(n, labels) logits in strict FP32 (TF32 off), in eval mode."""
    set_tf32(False)
    was = model.training
    model.eval()
    out = [model(vocab.encode(texts[i:i + batch]).to(device)).float().cpu() for i in range(0, len(texts), batch)]
    model.train(was)
    return torch.cat(out) if out else torch.zeros(0, len(vocab.labels))


def predict(model: QuestionEncoder, vocab: Vocab, texts: list[str], device="cpu") -> list[str]:
    """The predicted label of each question text."""
    return [vocab.labels[i] for i in logits_of(model, vocab, texts, device).argmax(1).tolist()]


# ---------------------------------------------------------------------------- evaluation

def accuracy_report(pred: list[str], gold: list[str], hops: list[str]) -> dict:
    """Label accuracy pooled, per hop count and per label (the gold label)."""
    hit = np.array([p == g for p, g in zip(pred, gold)], dtype=bool)
    per = lambda keys: {k: float(hit[[x == k for x in keys]].mean()) for k in sorted(set(keys))}
    return dict(pooled=float(hit.mean()) if len(hit) else float("nan"), per_hop=per(hops), per_label=per(gold))


def evaluate(model: QuestionEncoder, vocab: Vocab, texts: list[str], gold: list[str], hops: list[str],
             device="cpu") -> dict:
    logits = logits_of(model, vocab, texts, device)
    loss = float(nn.functional.cross_entropy(logits, vocab.label_ids(gold)))
    pred = [vocab.labels[i] for i in logits.argmax(1).tolist()]
    return dict(accuracy_report(pred, gold, hops), loss=loss)


def template_lookup(train_texts: list[str], train_labels: list[str], texts: list[str]) -> list[str | None]:
    """Each question's label by its template (the words, topic as placeholder) seen in train: the most
    frequent train label of that template (ties to the label first in code-point order), None if unseen."""
    counts: dict[tuple, dict[str, int]] = {}
    for t, lab in zip(train_texts, train_labels):
        c = counts.setdefault(tuple(words(t)), {})
        c[lab] = c.get(lab, 0) + 1
    best = {k: min(c, key=lambda lab: (-c[lab], lab)) for k, c in counts.items()}
    return [best.get(tuple(words(t))) for t in texts]


# ---------------------------------------------------------------------------- training

@dataclass
class EarlyStopping:
    """Strict improvement; the earliest best epoch is kept; patience counted in epochs without one."""
    best: float = float("-inf")
    best_epoch: int = 0
    bad: int = 0
    epoch: int = 0
    max_epochs: int = MAX_EPOCHS
    min_epochs: int = MIN_EPOCHS
    patience: int = PATIENCE

    def update(self, metric: float) -> bool:
        self.epoch += 1
        improved = metric > self.best                  # NaN never improves
        if improved:
            self.best, self.best_epoch, self.bad = metric, self.epoch, 0
        else:
            self.bad += 1
        return improved

    def done(self) -> bool:
        return self.epoch >= self.max_epochs or (self.epoch >= self.min_epochs and self.bad >= self.patience)

    def still_improving(self) -> bool:
        """Stopped by the cap with the best epoch among the last 3 (fifteenth note)."""
        return self.epoch >= self.max_epochs and self.best_epoch > self.max_epochs - 3


def select_trial(records: list[dict]) -> dict:
    """The chosen trial: the highest dev accuracy at its best epoch; ties go to the lower dev loss there
    (a NaN loss counts as the highest), then to the earlier trial. Each record needs trial,
    best_dev_accuracy and best_dev_loss."""
    if len(records) != N_TRIALS or sorted(r["trial"] for r in records) != list(range(N_TRIALS)):
        raise ValueError(f"selection needs the {N_TRIALS} trials, each once")
    ok = [r for r in records if not math.isnan(r["best_dev_accuracy"])]
    if not ok:
        raise ValueError("no trial has a dev accuracy")
    loss = lambda r: math.inf if math.isnan(r["best_dev_loss"]) else r["best_dev_loss"]
    return min(ok, key=lambda r: (-r["best_dev_accuracy"], loss(r), r["trial"]))


def _rng_state(gen: torch.Generator, device: torch.device) -> dict:
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                generator=gen.get_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _set_rng_state(saved: dict, gen: torch.Generator, device: torch.device) -> None:
    torch.set_rng_state(saved["torch"].cpu())
    np.random.set_state(saved["numpy"])
    random.setstate(saved["python"])
    gen.set_state(saved["generator"].cpu())
    if saved["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"].cpu(), device)


def warmup_factor(step: int) -> float:
    """The rate's multiplier at optimizer step `step` (0-based): linear over the first 1,000 steps."""
    return min(1.0, (step + 1) / WARMUP)


def train_run(vocab: Vocab, train: tuple[list[str], list[str]], dev: tuple[list[str], list[str], list[str]],
              lr: float, dropout: float, seed: int, device: str = "cpu", checkpoint: str | Path | None = None,
              deadline: float | None = None, log=print, stopping: EarlyStopping | None = None,
              key_extra: dict | None = None) -> dict:
    """One run: `train` = (texts, labels); `dev` = (texts, labels, hop counts). Resumes from `checkpoint`
    if it exists and was made for the same run (`key_extra`, e.g. the code commit, is part of that key).
    With `deadline` (a time.time() value) passed, it stops after the next epoch's checkpoint and the
    result has complete=False; calling again continues the run."""
    from rtvm.utils import count_parameters, seed_everything
    device = torch.device(device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    tf32_effective = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    session = dict(device=device_name, tf32_effective=tf32_effective, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                   numpy=np.__version__, first_epoch=None, last_epoch=None, seconds=0.0)
    sessions: list[dict] = []
    seed_everything(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = QuestionEncoder(len(vocab.tokens), len(vocab.labels), dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=BETAS, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_factor)
    gen = torch.Generator().manual_seed(seed)
    stop = stopping or EarlyStopping()
    history, best_weights, step = [], None, 0
    key = dict(vocab=vocab.to_json(), lr=lr, dropout=dropout, seed=seed, n_train=len(train[0]), n_dev=len(dev[0]),
               stopping=asdict(stop), **(key_extra or {}))

    ckpt = Path(checkpoint) if checkpoint else None
    if ckpt and ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        if saved["key"] != key:
            old = saved["key"]
            diff = sorted(k for k in old.keys() | key.keys() if old.get(k) != key.get(k))
            what = ", ".join(f"commit {str(old.get(k))[:7]} (now {str(key.get(k))[:7]})" if k == "commit" else k
                             for k in diff)
            raise ValueError(f"the checkpoint was made for a different run ({what}): resume it at its own "
                             "commit, or move it aside to start the run again")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        stop, history, best_weights, step = EarlyStopping(**saved["stopping"]), saved["history"], saved["best"], saved["step"]
        sessions = saved["sessions"]
        _set_rng_state(saved["rng"], gen, device)
        earlier = {s["device"] for s in sessions}
        log(f"resumed after epoch {stop.epoch}" + (f" on {device_name}; earlier epochs ran on {sorted(earlier)}"
                                                    if earlier - {device_name} else ""))

    x_all, y_all = vocab.encode(train[0]), vocab.label_ids(train[1])
    n, first_epoch = len(y_all), stop.epoch
    while not stop.done():
        t0 = time.time()
        set_tf32(True)
        model.train()
        order = torch.randperm(n, generator=gen)
        total, seen = 0.0, 0
        for b in range(0, n, BATCH):
            idx = order[b:b + BATCH]
            x, y = x_all[idx], y_all[idx]
            x = x[:, :int((x != 0).sum(1).max())].to(device)          # pad to the batch's longest
            loss = nn.functional.cross_entropy(model(x), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            total, seen = total + float(loss.detach()) * len(idx), seen + len(idx)
        res = evaluate(model, vocab, dev[0], dev[1], dev[2], device)
        improved = stop.update(res["pooled"])
        if improved:
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=stop.epoch, train_loss=total / max(seen, 1), dev_accuracy=res["pooled"],
                            dev_accuracy_per_hop=res["per_hop"], dev_loss=res["loss"], steps=step,
                            seconds=round(time.time() - t0, 1), device=device_name))
        session.update(first_epoch=session["first_epoch"] or stop.epoch, last_epoch=stop.epoch,
                       seconds=round(session["seconds"] + time.time() - t0, 1))
        log(f"epoch {stop.epoch}: train loss {total / max(seen, 1):.4f}  dev accuracy {res['pooled']:.4f}  "
            f"dev loss {res['loss']:.4f}{'  best' if improved else ''}  [{time.time() - t0:.0f} s]")
        if ckpt:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".tmp")
            torch.save(dict(key=key, model=model.state_dict(), optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(), stopping=asdict(stop), history=history,
                            best=best_weights, step=step, rng=_rng_state(gen, device),
                            sessions=sessions + [session]), tmp)
            tmp.replace(ckpt)
        if deadline is not None and time.time() >= deadline:
            break

    complete = stop.done()
    if best_weights is not None:
        model.load_state_dict(best_weights)
    best = evaluate(model, vocab, dev[0], dev[1], dev[2], device) if best_weights is not None else None
    sessions = sessions + ([session] if session["last_epoch"] is not None else [])
    return dict(lr=lr, dropout=dropout, seed=seed, complete=complete, epochs_run=stop.epoch,
                epochs_this_process=stop.epoch - first_epoch, best_epoch=stop.best_epoch,
                still_improving=stop.still_improving(), steps=step, history=history,
                best_dev_accuracy=best["pooled"] if best else float("nan"),
                best_dev_loss=best["loss"] if best else float("nan"), best_dev=best,
                parameters=count_parameters(model), sessions=sessions,
                train_seconds=round(sum(s["seconds"] for s in sessions), 1),
                devices=list(dict.fromkeys(s["device"] for s in sessions)),
                training_precision="TF32 allowed; in effect only where a session's tf32_effective is true",
                evaluation_precision="strict FP32", deterministic_algorithms="warn_only",
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), model=model)
