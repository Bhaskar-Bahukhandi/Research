"""The question encoder (notes/protocol.md, fifteenth note of 2026-12-01)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import pytest
import torch

from phase3 import encoder as E
from phase3 import records as R
from rtvm.utils import count_parameters

ROOT = Path(__file__).resolve().parents[1]


def test_words_replace_the_topic_lowercase_and_split_on_spaces():
    assert E.words("Who directed [The Green Mile]") == ["who", "directed", "<t>"]
    assert E.words("[Paris, Texas], when was it released") == ["<t>,", "when", "was", "it", "released"]
    assert E.words("the movie [X] Is it good?") == ["the", "movie", "<t>", "is", "it", "good?"]


def test_vocab_starts_with_specials_and_encodes_with_cls_unk_cut_and_pad():
    v = E.Vocab.build(["b a [x]", "a c"], ["l2", "l1", "l2"])
    assert v.tokens == ("<pad>", "<unk>", "<cls>", "<t>", "a", "b", "c")
    assert v.labels == ("l1", "l2")
    ids = v.encode(["a [y] zzz", "c"])
    assert ids.tolist() == [[2, 4, 3, 1], [2, 6, 0, 0]]
    long = v.encode([" ".join(["a"] * 40)])
    assert long.shape == (1, E.POSITIONS) and long[0, 0] == 2
    assert E.Vocab.from_json(v.to_json()) == v
    with pytest.raises(ValueError):
        E.Vocab.from_json(dict(tokens=["a", "b", "c"], labels=[]))


def test_parameter_count_is_the_notes():
    """The fifteenth note: 127 tokens, 49 labels, 4,999,089 trainable parameters."""
    model = E.QuestionEncoder(127, 49)
    assert count_parameters(model) == 4_999_089
    assert model.layers.layers[0].linear1.out_features == E.FF == 1280
    assert model.layers.layers[0].self_attn.num_heads == E.HEADS == 8
    assert len(model.layers.layers) == E.LAYERS == 4
    assert model.layers.layers[0].norm_first and model.layers.norm is not None
    assert model.pos.num_embeddings == E.POSITIONS == 32


def test_padding_does_not_change_a_questions_logits():
    torch.manual_seed(0)
    v = E.Vocab.build(["a b c d e f", "a"], ["x", "y"])
    model = E.QuestionEncoder(len(v.tokens), 2)
    alone = E.logits_of(model, v, ["a"])
    batched = E.logits_of(model, v, ["a", "a b c d e f"])
    assert torch.allclose(alone[0], batched[0], atol=1e-5)


class _NoLabel:
    """A question whose label cannot be read."""
    def __init__(self, text):
        self.text = text

    @property
    def label(self):
        raise AssertionError("the inference path read the label")


def test_inference_reads_only_the_text():
    torch.manual_seed(0)
    v = E.Vocab.build(["who directed [x]", "when was [x] released"], ["movie_to_director", "movie_to_year"])
    model = E.QuestionEncoder(len(v.tokens), len(v.labels))
    qs = [_NoLabel("who directed [Alien]"), _NoLabel("when was [Alien] released")]
    out = E.predict(model, v, E.texts_of(qs))
    assert len(out) == 2 and set(out) <= set(v.labels)


def test_trials_are_the_fixed_grid():
    assert [round(t["lr"], 10) for t in E.TRIALS] == [round(1e-4 * 20 ** (i / 3), 10) for i in range(4)]
    assert [f"{t['lr']:.1e}" for t in E.TRIALS] == ["1.0e-04", "2.7e-04", "7.4e-04", "2.0e-03"]
    assert [t["dropout"] for t in E.TRIALS] == [0.0, 0.1, 0.0, 0.1]
    assert E.MODEL_SEED == 0 and E.BATCH == 256 and E.WARMUP == 1000
    assert E.BETAS == (0.9, 0.98) and E.WEIGHT_DECAY == 0.01


def test_warmup_is_linear_over_1000_steps_then_constant():
    assert E.warmup_factor(0) == pytest.approx(0.001)
    assert E.warmup_factor(499) == pytest.approx(0.5)
    assert E.warmup_factor(999) == 1.0 and E.warmup_factor(5000) == 1.0


def _run(metrics, **kw):
    s = E.EarlyStopping(**kw)
    for m in metrics:
        if s.done():
            break
        s.update(m)
    return s


def test_early_stopping_never_before_epoch_5_then_patience_3():
    s = _run([1.0] * 20)
    assert (s.epoch, s.best_epoch, s.best) == (5, 1, 1.0)     # ties do not improve; earliest best kept
    s = _run([0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.9])
    assert (s.epoch, s.best_epoch) == (8, 5)                  # 3 epochs without a strict improvement
    s = _run([0.1, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3])
    assert (s.epoch, s.best_epoch) == (7, 4)
    s = _run([float("nan")] * 3 + [0.5] * 10)
    assert s.best_epoch == 4                                  # NaN never improves


def test_cap_and_still_improving():
    s = _run([i / 100 for i in range(1, 30)])
    assert (s.epoch, s.best_epoch, s.still_improving()) == (20, 20, True)
    s = _run([i / 100 for i in range(1, 18)] + [0.0] * 10)
    assert (s.epoch, s.best_epoch, s.still_improving()) == (20, 17, False)
    s = _run([i / 100 for i in range(1, 19)] + [0.0] * 10)
    assert (s.epoch, s.best_epoch, s.still_improving()) == (20, 18, True)


def test_selection_ties_go_to_lower_dev_loss_then_earlier_trial():
    rec = lambda i, a, l: dict(trial=i, best_dev_accuracy=a, best_dev_loss=l)
    assert E.select_trial([rec(0, 1.0, 0.3), rec(1, 1.0, 0.1), rec(2, 1.0, 0.1), rec(3, 0.9, 0.0)])["trial"] == 1
    assert E.select_trial([rec(0, 0.5, 0.1), rec(1, float("nan"), 0.0), rec(2, 0.6, 9.0), rec(3, 0.6, 9.0)])["trial"] == 2
    with pytest.raises(ValueError):
        E.select_trial([rec(0, 1.0, 0.1), rec(1, 1.0, 0.1), rec(1, 1.0, 0.1), rec(3, 1.0, 0.1)])
    with pytest.raises(ValueError):
        E.select_trial([rec(i, float("nan"), 0.0) for i in range(4)])


def test_template_lookup_and_accuracy_report():
    tr = ["who directed [a]", "who directed [b]", "who directed [c]", "when [a]"]
    labs = ["d", "d", "w", "y"]
    assert E.template_lookup(tr, labs, ["who directed [z]", "when [q]", "never [q]"]) == ["d", "y", None]
    assert E.template_lookup(["x [a]", "x [b]"], ["m", "k"], ["x [c]"]) == ["k"]     # tie: code-point order
    rep = E.accuracy_report(["a", "b", "b"], ["a", "a", "b"], ["1-hop", "1-hop", "2-hop"])
    assert rep["pooled"] == pytest.approx(2 / 3)
    assert rep["per_hop"] == {"1-hop": 0.5, "2-hop": 1.0}
    assert rep["per_label"] == {"a": 0.5, "b": 1.0}


def _toy():
    texts = [f"who directed [m{i}]" for i in range(40)] + [f"when was [m{i}] released" for i in range(40)]
    labels = ["movie_to_director"] * 40 + ["movie_to_year"] * 40
    vocab = E.Vocab.build(texts, labels)
    dev = (texts[::4], labels[::4], ["1-hop"] * 20)
    return vocab, (texts, labels), dev


QUIET = dict(log=lambda *a: None)


def _toy16(monkeypatch):
    """The toy (80 questions) in batches of 16: 5 optimizer steps per epoch."""
    monkeypatch.setattr(E, "BATCH", 16)
    return _toy()


def _clean(res):
    res = dict(res)
    res.pop("model")
    for k in ("train_seconds", "epochs_this_process", "complete", "sessions"):
        res.pop(k)
    for h in res["history"]:
        h.pop("seconds")
    return res


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_train_run_learns_and_reports_its_best_epoch(monkeypatch):
    monkeypatch.setattr(E, "WARMUP", 1)                                        # full rate at once, so the toy learns
    vocab, train, dev = _toy16(monkeypatch)
    res = E.train_run(vocab, train, dev, 1e-3, 0.1, 0, stopping=E.EarlyStopping(max_epochs=4, min_epochs=4), **QUIET)
    hist = res["history"]
    assert res["complete"] and res["epochs_run"] == 4 and res["parameters"] == count_parameters(res["model"])
    assert res["best_dev_accuracy"] == 1.0 == max(h["dev_accuracy"] for h in hist)
    assert res["best_epoch"] == min(h["epoch"] for h in hist if h["dev_accuracy"] == 1.0)
    assert res["best_dev_loss"] == hist[res["best_epoch"] - 1]["dev_loss"]
    again = E.evaluate(res["model"], vocab, *dev)
    assert (again["pooled"], again["loss"]) == (res["best_dev_accuracy"], res["best_dev_loss"])
    assert [h["device"] for h in hist] == ["cpu"] * 4 and res["devices"] == ["cpu"]
    assert res["sessions"][0]["first_epoch"] == 1 and res["sessions"][0]["last_epoch"] == 4


def test_kept_weights_are_the_earliest_best_epochs_and_the_final_evaluation_uses_them(monkeypatch):
    vocab, train, dev = _toy16(monkeypatch)
    script, states, real = iter([0.5, 0.9, 0.9, 0.7]), [], E.evaluate

    def scripted(model, vocab, texts, gold, hops, device="cpu"):
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        res = real(model, vocab, texts, gold, hops, device)
        if len(states) <= 4:
            res["pooled"] = next(script)
        return res
    monkeypatch.setattr(E, "evaluate", scripted)
    res = E.train_run(vocab, train, dev, 1e-3, 0.0, 0, stopping=E.EarlyStopping(max_epochs=4, min_epochs=4), **QUIET)
    assert res["best_epoch"] == 2 and len(states) == 5                         # 4 epochs, then the final evaluation
    assert _same(states[4], states[1]) and not _same(states[4], states[2]) and not _same(states[4], states[3])
    assert _same(res["model"].state_dict(), states[1])
    assert res["best_dev_loss"] == res["history"][1]["dev_loss"]


def test_resume_is_exact_with_several_batches_per_epoch(monkeypatch, tmp_path):
    vocab, train, dev = _toy16(monkeypatch)
    stop = lambda: E.EarlyStopping(max_epochs=3, min_epochs=3)
    full = E.train_run(vocab, train, dev, 1e-3, 0.1, 0, stopping=stop(), **QUIET)
    ckpt = tmp_path / "run.ckpt"
    part = E.train_run(vocab, train, dev, 1e-3, 0.1, 0, stopping=stop(), checkpoint=ckpt, deadline=0.0, **QUIET)
    assert not part["complete"] and part["epochs_run"] == 1
    rest = E.train_run(vocab, train, dev, 1e-3, 0.1, 0, stopping=stop(), checkpoint=ckpt, **QUIET)
    assert rest["complete"] and rest["epochs_this_process"] == 2 and len(rest["sessions"]) == 2
    assert _clean(rest) == _clean(full)                                         # same order, dropout and weights
    assert _same(rest["model"].state_dict(), full["model"].state_dict())
    with pytest.raises(ValueError, match="lr"):
        E.train_run(vocab, train, dev, 2e-3, 0.1, 0, stopping=stop(), checkpoint=ckpt, **QUIET)


def test_checkpoint_key_holds_the_commit(tmp_path):
    vocab, train, dev = _toy()
    stop = lambda: E.EarlyStopping(max_epochs=2, min_epochs=2)
    ckpt = tmp_path / "run.ckpt"
    E.train_run(vocab, train, dev, 1e-3, 0.0, 0, stopping=stop(), checkpoint=ckpt, deadline=0.0,
                key_extra=dict(commit="a" * 40), **QUIET)
    with pytest.raises(ValueError, match="commit aaaaaaa"):
        E.train_run(vocab, train, dev, 1e-3, 0.0, 0, stopping=stop(), checkpoint=ckpt,
                    key_extra=dict(commit="b" * 40), **QUIET)


def test_optimizer_gets_the_warmup_rate_betas_and_decay_at_every_step(monkeypatch):
    vocab, train, dev = _toy16(monkeypatch)
    seen, orig = [], torch.optim.AdamW.step

    def step(self, *a, **k):
        g = self.param_groups[0]
        seen.append((g["lr"], tuple(g["betas"]), g["weight_decay"]))
        return orig(self, *a, **k)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    res = E.train_run(vocab, train, dev, 1e-3, 0.0, 0, stopping=E.EarlyStopping(max_epochs=2, min_epochs=2), **QUIET)
    assert res["steps"] == 10 and [h["steps"] for h in res["history"]] == [5, 10]
    assert [s[0] for s in seen] == pytest.approx([1e-3 * k / 1000 for k in range(1, 11)], rel=1e-9)
    assert all(s[1] == (0.9, 0.98) and s[2] == 0.01 for s in seen)


def test_batches_follow_one_generator_and_are_padded_to_their_longest(monkeypatch):
    vocab, train, dev = _toy16(monkeypatch)
    seen, orig = [], E.QuestionEncoder.forward

    def forward(self, ids):
        if self.training:
            seen.append(ids.clone())
        return orig(self, ids)
    monkeypatch.setattr(E.QuestionEncoder, "forward", forward)
    E.train_run(vocab, train, dev, 1e-3, 0.0, 3, stopping=E.EarlyStopping(max_epochs=2, min_epochs=2), **QUIET)
    gen, want = torch.Generator().manual_seed(3), []
    for _ in range(2):                                                         # a new order each epoch, one generator
        order = torch.randperm(80, generator=gen)
        want += [vocab.encode([train[0][i] for i in order[b:b + 16]]) for b in range(0, 80, 16)]
    assert len(seen) == len(want) == 10
    assert all(torch.equal(a, b) for a, b in zip(seen, want))


def test_train_run_builds_the_trials_dropout():
    vocab, train, dev = _toy()
    res = E.train_run(vocab, train, dev, 1e-3, 0.1, 0, stopping=E.EarlyStopping(max_epochs=1, min_epochs=1), **QUIET)
    assert all(layer.dropout.p == 0.1 and layer.self_attn.dropout == 0.1 for layer in res["model"].layers.layers)


def test_network_uses_dropout_gelu_and_positions():
    for p in (0.0, 0.1):
        for layer in E.QuestionEncoder(10, 3, dropout=p).layers.layers:
            assert layer.dropout.p == layer.dropout1.p == layer.dropout2.p == layer.self_attn.dropout == p
            assert layer.activation is torch.nn.functional.gelu
    torch.manual_seed(0)
    v = E.Vocab.build(["a b"], ["x"])
    logits = E.logits_of(E.QuestionEncoder(len(v.tokens), 2), v, ["a b", "b a"])
    assert not torch.allclose(logits[0], logits[1])                            # word order matters: positions are added


def test_evaluation_is_strict_fp32_in_eval_mode_and_restores_train_mode():
    m, c = torch.backends.cuda.matmul, torch.backends.cudnn
    before = (m.allow_tf32, c.allow_tf32)
    try:
        m.allow_tf32 = c.allow_tf32 = True
        torch.manual_seed(0)
        v = E.Vocab.build(["a b c"], ["x", "y"])
        model = E.QuestionEncoder(len(v.tokens), 2, dropout=0.5).train()
        one = E.logits_of(model, v, ["a b", "c"])
        assert m.allow_tf32 is False and c.allow_tf32 is False
        assert torch.equal(one, E.logits_of(model, v, ["a b", "c"]))           # eval mode: dropout off
        assert model.training                                                  # train mode restored
    finally:
        m.allow_tf32, c.allow_tf32 = before


def test_the_label_set_is_closed():
    v = E.Vocab.build(["a"], ["l1", "l2"])
    assert v.label_ids(["l2", "l1", "l2"]).tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        v.label_ids(["l1", "l3"])


def test_a_nan_epoch_after_a_real_best_neither_replaces_it_nor_resets_patience():
    s = _run([0.5, float("nan")], max_epochs=2, min_epochs=2)
    assert (s.best_epoch, s.best, s.bad) == (1, 0.5, 1)


def test_selection_counts_a_nan_dev_loss_as_the_highest():
    rec = lambda i, a, l: dict(trial=i, best_dev_accuracy=a, best_dev_loss=l)
    nan = float("nan")
    assert E.select_trial([rec(0, 1.0, nan), rec(1, 1.0, 0.1), rec(2, 0.5, 0.0), rec(3, 0.5, 0.0)])["trial"] == 1
    assert E.select_trial([rec(1, 1.0, 0.1), rec(0, 1.0, nan), rec(2, 0.5, 0.0), rec(3, 0.5, 0.0)])["trial"] == 1
    assert E.select_trial([rec(i, 0.2, nan) for i in range(4)])["trial"] == 0


def test_records_refuse_dry_runs_and_name_them_apart():
    assert R.run_name("trial_0", 0, False) == "trial_0"
    assert R.run_name("trial_0", 300, False) == "trial_0_limit300"
    assert R.run_name("trial_0", 0, True) == "trial_0_dry"
    head = "a" * 40
    R.check_recordable(dict(commit=head, dirty=False, allow_dirty=False), 0, head)
    for code, limit in [(dict(commit=head, dirty=True, allow_dirty=False), 0),
                        (dict(commit=head, dirty=False, allow_dirty=True), 0),
                        (dict(commit=head, dirty=False, allow_dirty=False), 10),
                        (dict(commit="b" * 40, dirty=False, allow_dirty=False), 0)]:
        with pytest.raises(ValueError):
            R.check_recordable(code, limit, head)


def test_code_state_counts_untracked_files_and_refuses_a_dirty_tree(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    real = R.git
    monkeypatch.setattr(R, "git", lambda *a, root=R.ROOT: "0" * 40 if a[0] == "rev-parse" else real(*a, root=root))
    assert R.code_state(False, root=tmp_path) == dict(commit="0" * 40, dirty=False, allow_dirty=False)
    (tmp_path / "new.txt").write_text("x")                                      # an untracked file alone
    with pytest.raises(SystemExit):
        R.code_state(False, root=tmp_path)
    assert R.code_state(True, root=tmp_path)["dirty"] is True


def test_write_once_refuses_an_existing_record(tmp_path):
    R.write_once(tmp_path / "r.json", {"a": 1})
    with pytest.raises(SystemExit):
        R.write_once(tmp_path / "r.json", {"a": 2})
    assert json.loads((tmp_path / "r.json").read_text()) == {"a": 1}


# ---------------------------------------------------------------------------- the CLI (experiments/encoder.py)

def _cli(tmp_path, monkeypatch, head="c" * 40):
    """The CLI with its record folders, ROOT and git moved into tmp_path: nothing reaches the repository."""
    spec = importlib.util.spec_from_file_location("encoder_cli", ROOT / "experiments" / "encoder.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(cli, "git", lambda *a: head)
    monkeypatch.setattr(cli, "provenance", lambda code, limit: dict(code=code, limit=limit))
    return cli


def _args(**kw):
    return argparse.Namespace(**dict(dict(trial=None, seed=None, allow_dirty=False, limit=0, device="cpu",
                                          max_hours=0.0), **kw))


def test_cli_reads_train_and_dev_only(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)

    def never(*a, **k):
        raise AssertionError("load_questions was called")
    monkeypatch.setattr(cli, "load_questions", never)
    for limit in (0, 5):
        with pytest.raises(SystemExit):
            cli.questions("test", limit)


def test_cli_limit_spreads_through_each_file(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    fake = [type("Q", (), dict(text=f"q{i} [x]", label=f"l{i // 10}"))() for i in range(100)]
    monkeypatch.setattr(cli, "load_questions", lambda hop, split: fake)
    texts, labels, hops = cli.questions("train", 5)
    assert texts[:5] == ["q0 [x]", "q20 [x]", "q40 [x]", "q60 [x]", "q80 [x]"] and len(texts) == 15
    assert labels[:5] == ["l0", "l2", "l4", "l6", "l8"] and hops == ["1-hop"] * 5 + ["2-hop"] * 5 + ["3-hop"] * 5


def test_cli_records_only_complete_full_clean_runs_at_head(tmp_path, monkeypatch):
    head = "c" * 40
    cli = _cli(tmp_path, monkeypatch, head)
    clean = dict(commit=head, dirty=False, allow_dirty=False)
    cli.finish("trial_0", {"x": 1}, clean, 0, complete=False)
    assert (tmp_path / "runs/trial_0.json").exists() and not (tmp_path / "results").exists()
    for code, limit, name in [(dict(clean, dirty=True, allow_dirty=True), 0, "trial_0_dry"),
                              (clean, 10, "trial_0_limit10"),
                              (dict(clean, commit="d" * 40), 0, "trial_0")]:
        cli.finish("trial_0", {"x": 1}, code, limit)
        assert (tmp_path / f"runs/{name}.json").exists()
    assert not (tmp_path / "results").exists()
    cli.finish("trial_0", {"x": 1}, clean, 0)
    assert (tmp_path / "results/trial_0.json").exists()
    with pytest.raises(SystemExit):
        cli.finish("trial_0", {"x": 1}, clean, 0)                               # written once


def test_cli_clean_run_needs_the_recorded_vocabulary(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "questions", lambda split, limit: (["who directed [x]"], ["movie_to_director"], ["1-hop"]))
    with pytest.raises(SystemExit):
        cli.load_vocab(_args())
    v, sha = cli.load_vocab(_args(allow_dirty=True))
    assert sha is None and v.labels == ("movie_to_director",)
    R.write_json(tmp_path / "results/vocab.json", v.to_json())
    assert cli.load_vocab(_args()) == (v, R.text_sha256(tmp_path / "results/vocab.json"))


def _train_cli(tmp_path, monkeypatch, vocab, train):
    """train_cmd with a clean tree, toy data and a stub trainer that records what it was given."""
    cli = _cli(tmp_path, monkeypatch)
    seen = {}

    def fake_train_run(*a, **k):
        seen.update(k, called=True)
        return dict(model=torch.nn.Linear(1, 1), complete=True)
    monkeypatch.setattr(cli, "code_state", lambda allow_dirty: dict(commit="c" * 40, dirty=allow_dirty,
                                                                      allow_dirty=allow_dirty))
    monkeypatch.setattr(cli, "questions", lambda split, limit: (train[0], train[1], ["1-hop"] * len(train[0])))
    monkeypatch.setattr(cli.E, "train_run", fake_train_run)
    R.write_json(tmp_path / "results/vocab.json", vocab.to_json())
    return cli, seen


def test_cli_train_passes_the_commit_and_records_once(tmp_path, monkeypatch):
    vocab, train, _ = _toy()
    cli, seen = _train_cli(tmp_path, monkeypatch, vocab, train)
    cli.train_cmd(_args(trial=0))
    assert seen["key_extra"] == {"commit": "c" * 40}
    assert Path(seen["checkpoint"]) == tmp_path / "runs/trial_0.ckpt"
    rec = json.loads((tmp_path / "results/trial_0.json").read_text())
    assert rec["weights"]["sha256"] == R.sha256_file(tmp_path / "runs/trial_0.pt")
    assert rec["vocab_sha256_lf"] == R.text_sha256(tmp_path / "results/vocab.json") and rec["select_record_sha256_lf"] is None
    before = (tmp_path / "runs/trial_0.pt").read_bytes()
    seen.clear()
    monkeypatch.setattr(cli, "load_vocab", lambda args: (_ for _ in ()).throw(AssertionError("work began")))
    with pytest.raises(SystemExit, match="recorded once"):
        cli.train_cmd(_args(trial=0))                                           # refused before any work
    assert "called" not in seen and (tmp_path / "runs/trial_0.pt").read_bytes() == before


def test_cli_refuses_a_recorded_vocabulary_that_train_does_not_build(tmp_path, monkeypatch):
    vocab, train, _ = _toy()
    cli, seen = _train_cli(tmp_path, monkeypatch, vocab, train)
    stale = E.Vocab(tuple(t for t in vocab.tokens if t != "directed"), vocab.labels)
    R.write_json(tmp_path / "results/vocab.json", stale.to_json())
    with pytest.raises(SystemExit, match="vocabulary"):
        cli.train_cmd(_args(trial=0))
    assert "called" not in seen and not (tmp_path / "results/trial_0.json").exists()


def test_cli_seed_runs_need_the_selection_and_record_its_hash(tmp_path, monkeypatch):
    vocab, train, _ = _toy()
    cli, seen = _train_cli(tmp_path, monkeypatch, vocab, train)
    with pytest.raises(SystemExit, match="select"):
        cli.train_cmd(_args(seed=1))
    with pytest.raises(SystemExit):
        cli.train_cmd(_args(seed=0))                                            # seed 0 is the chosen trial's run
    t = E.TRIALS[2]
    R.write_json(tmp_path / "results/select.json", dict(chosen=dict(trial=2, lr=t["lr"], dropout=0.5)))
    with pytest.raises(SystemExit, match="not its trial"):
        cli.train_cmd(_args(seed=1))
    R.write_json(tmp_path / "results/select.json", dict(chosen=dict(trial=2, lr=t["lr"], dropout=t["dropout"])))
    cli.train_cmd(_args(seed=1))
    rec = json.loads((tmp_path / "results/seed_1.json").read_text())
    assert rec["select_record_sha256_lf"] == R.text_sha256(tmp_path / "results/select.json")
    assert (rec["trial"], seen["checkpoint"].name) == (2, "seed_1.ckpt")


def test_cli_select_checks_the_trial_records(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "code_state", lambda allow_dirty: dict(commit="c" * 40, dirty=False, allow_dirty=False))

    def rec(i, **kw):
        t = E.TRIALS[i]
        r = dict(system="encoder", run=f"trial_{i}", trial=i, complete=True, limit=0, lr=t["lr"],
                 dropout=t["dropout"], seed=0, vocab_sha256_lf="v", best_epoch=1, best_dev_accuracy=1.0,
                 best_dev_loss=0.1 * (4 - i), epochs_run=5, still_improving=False,
                 code=dict(commit="c" * 40, dirty=False, allow_dirty=False))
        return dict(r, **kw)
    for i in range(4):
        R.write_json(tmp_path / f"results/trial_{i}.json", rec(i))
    R.write_json(tmp_path / "results/trial_1.json", rec(1, lr=9.9))
    with pytest.raises(SystemExit, match="trial_1"):
        cli.select_cmd(_args())
    R.write_json(tmp_path / "results/trial_1.json", rec(1, vocab_sha256_lf="w"))
    with pytest.raises(SystemExit, match="vocabularies"):
        cli.select_cmd(_args())
    R.write_json(tmp_path / "results/trial_1.json", rec(1))
    cli.select_cmd(_args())
    sel = json.loads((tmp_path / "results/select.json").read_text())
    assert sel["chosen"]["trial"] == 3 and sel["seed_0"] == "trial_3"           # ties at 1.0: the lowest dev loss
    assert sel["trial_records_sha256_lf"]["trial_2"] == R.text_sha256(tmp_path / "results/trial_2.json")


def test_text_hash_reads_crlf_as_lf(tmp_path):
    (tmp_path / "a").write_bytes(b'{\n "x": 1\n}\n')
    (tmp_path / "b").write_bytes(b'{\r\n "x": 1\r\n}\r\n')
    assert R.text_sha256(tmp_path / "a") == R.text_sha256(tmp_path / "b")
    R.write_json(tmp_path / "c.json", {"x": 1})
    assert b"\r" not in (tmp_path / "c.json").read_bytes()


def _have_questions():
    return (ROOT / "saved/metaqa/questions.json").exists() and (ROOT / "data/metaqa/1-hop/vanilla/qa_train.txt").exists()


def test_real_train_vocabulary_is_127_tokens_and_49_labels():
    if not _have_questions():
        pytest.skip("needs the MetaQA train files and saved/metaqa/questions.json")
    from phase3.questions import HOPS, load_questions
    texts, labels = [], []
    for hop in HOPS:
        qs = load_questions(hop, "train")
        texts += E.texts_of(qs)
        labels += [q.label for q in qs]
    v = E.Vocab.build(texts, labels)
    assert len(v.tokens) == 127 and len(v.labels) == 49
    assert "<t>" in v.tokens and "<t>," in v.tokens
    assert count_parameters(E.QuestionEncoder(len(v.tokens), len(v.labels))) == 4_999_089
    assert max(len(E.words(t)) for t in texts) + 1 <= E.POSITIONS
    assert not math.isnan(E.lr_of(0))
