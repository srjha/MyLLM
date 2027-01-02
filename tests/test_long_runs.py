"""Stage 5: what a run of several days needs: accumulation, the warmup-stable-decay schedule, the spike guard, and
train.py's saves, kept copies, logs and recovery."""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

from myllm import GPT, BPETokenizer, GPTConfig
from myllm.trainer import LossSpike, SpikeGuard, lr_at, make_optimizer, train_loop

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train  # noqa: E402


def test_wsd_schedule():
    lr = [lr_at(s, 100, 10, 1.0, "wsd", 20) for s in range(101)]
    assert lr[0] == pytest.approx(0.1) and lr[9] == pytest.approx(1.0)  # warmup
    assert all(v == 1.0 for v in lr[10:80])  # stable
    assert lr[90] == pytest.approx(0.5) and lr[100] == 0.0  # straight down to zero
    # The stable part doesn't depend on the length, so a longer run is the same run until its own decay.
    assert [lr_at(s, 300, 10, 1.0, "wsd", 20) for s in range(80)] == lr[:80]


def test_cosine_schedule_is_unchanged():
    assert lr_at(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert lr_at(100, 100, 10, 1.0) == pytest.approx(0.1)
    assert lr_at(55, 100, 10, 1.0) == pytest.approx(0.55)


def _model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=40, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0))


def test_accumulating_small_batches_equals_one_big_batch():
    data = {"train": np.arange(4000, dtype=np.uint16) % 40, "val": np.arange(400, dtype=np.uint16) % 40}
    weights = []
    for batch_size, accum in ((8, 1), (2, 4)):
        model = _model()
        train_loop(model, make_optimizer(model, 1e-2), data, max_steps=3, batch_size=batch_size, lr=1e-2, warmup=1,
                   eval_interval=100, eval_iters=1, device="cpu", batch_rng=torch.Generator().manual_seed(3),
                   grad_accum=accum)
        weights.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    assert torch.allclose(weights[0], weights[1], atol=1e-5)


def test_metrics_are_reported_every_step():
    data = {"train": np.arange(4000, dtype=np.uint16) % 40, "val": np.arange(400, dtype=np.uint16) % 40}
    seen = []
    model = _model()
    train_loop(model, make_optimizer(model, 1e-2), data, max_steps=4, batch_size=2, lr=1e-2, warmup=1,
               eval_interval=100, eval_iters=1, device="cpu", grad_accum=3, on_metrics=lambda s, m: seen.append(m))
    assert len(seen) == 4 and seen[-1]["tokens"] == 4 * 3 * 2 * 8
    assert all(math.isfinite(m["loss"]) and m["grad_norm"] > 0 and m["step_time"] > 0 for m in seen)


def test_spike_guard():
    g = SpikeGuard(ratio=1.3, patience=5)
    for step in range(5):
        g.check(step, 10.0 - step)  # falling fast early on is fine, and isn't judged yet
    for step in range(5, 500):  # the average forgets the early losses over a few hundred steps
        g.check(step, 3.0)
    g.check(500, 3.5)  # within 30% of the average
    with pytest.raises(LossSpike):
        g.check(501, 5.0)
    with pytest.raises(LossSpike):
        SpikeGuard().check(0, float("nan"))
    again = SpikeGuard(ratio=1.3, patience=5)
    again.load_state_dict(g.state_dict())
    with pytest.raises(LossSpike):
        again.check(502, 5.0)


@pytest.fixture
def data_dir(tmp_path):
    text = "the cat sat on the mat and the dog sat on the log. " * 200
    tok = BPETokenizer()
    tok.train(text, vocab_size=300)
    tok.save(tmp_path / "tokenizer.json")
    ids = np.array(tok.encode(text), dtype=np.uint16)
    ids.tofile(tmp_path / "train.bin")
    ids[:500].tofile(tmp_path / "val.bin")
    return tmp_path


def _args(data_dir, out, *extra):
    return ["--data-dir", str(data_dir), "--out", str(out), "--preset", "tiny", "--context", "16", "--batch-size", "4",
            "--eval-interval", "10", "--eval-iters", "1", "--warmup", "2", "--save-every", "5", *extra]


def _lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_train_writes_states_logs_and_run_file(data_dir, tmp_path):
    out = tmp_path / "run" / "model.pt"
    train.main(_args(data_dir, out, "--max-steps", "20", "--keep-every", "10", "--llama", "--schedule", "wsd",
                     "--decay-steps", "5", "--grad-accum", "2"))
    folder = out.parent
    for name in ("model.pt", "model.final.pt", "model.state.pt", "model.state-10.pt", "model.state-20.pt",
                 "metrics.jsonl", "run.json"):
        assert (folder / name).exists(), name
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == "done" and run["step"] == 20 and run["tokens_per_step"] == 4 * 2 * 16
    assert run["config"]["pos"] == "rope" and run["config"]["mlp"] == "swiglu"
    lines = _lines(folder / "metrics.jsonl")
    steps = [m for m in lines if "lr" in m]
    assert [m["step"] for m in steps] == list(range(20))
    assert steps[-1]["lr"] < steps[10]["lr"]  # decaying at the end
    assert sum(1 for m in lines if m.get("eval")) == 3  # steps 0, 10 and 20
    assert torch.load(folder / "model.state-10.pt", weights_only=False)["step"] == 10


def test_branching_from_a_kept_state_continues_from_its_step(data_dir, tmp_path):
    out = tmp_path / "a" / "model.pt"
    train.main(_args(data_dir, out, "--max-steps", "20", "--keep-every", "10", "--schedule", "wsd",
                     "--decay-steps", "20"))
    branch = tmp_path / "b" / "model.pt"
    train.main(_args(data_dir, branch, "--max-steps", "15", "--schedule", "wsd", "--decay-steps", "5",
                     "--resume-from", str(out.parent / "model.state-10.pt")))
    steps = [m["step"] for m in _lines(branch.parent / "metrics.jsonl") if "lr" in m]
    assert steps == list(range(10, 15))


def test_a_compiled_run_saves_plain_weights_that_resume(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "pick_device", lambda: "cpu")
    out = tmp_path / "run" / "model.pt"
    train.main(_args(data_dir, out, "--max-steps", "6", "--save-every", "3", "--compile"))
    state = torch.load(out.parent / "model.state.pt", weights_only=False)
    assert not any(k.startswith("_orig_mod") for k in state["model"])
    train.main(_args(data_dir, out, "--max-steps", "9", "--resume"))  # plain model picks up the compiled run's save
    assert json.loads((out.parent / "run.json").read_text())["step"] == 9


def test_resuming_from_a_save_at_an_evaluation_gives_the_same_run(data_dir, tmp_path, monkeypatch):
    """A save that falls on an evaluation step is written after the evaluation, so it holds that evaluation's best
    loss and random state, and a run resumed from it ends with exactly the weights of a run that never stopped.
    On the CPU, because a GPU may add up numbers in a different order from one run to the next."""
    monkeypatch.setattr(train, "pick_device", lambda: "cpu")
    straight = tmp_path / "a" / "model.pt"
    train.main(_args(data_dir, straight, "--max-steps", "20", "--keep-every", "10", "--dropout", "0.1"))
    evals = {m["step"]: m["val"] for m in _lines(straight.parent / "metrics.jsonl") if m.get("eval")}
    kept = torch.load(straight.parent / "model.state-10.pt", weights_only=False)
    assert kept["best_val"] == min(evals[0], evals[10])
    resumed = tmp_path / "b" / "model.pt"
    train.main(_args(data_dir, resumed, "--max-steps", "20", "--dropout", "0.1",
                     "--resume-from", str(straight.parent / "model.state-10.pt")))
    a = torch.load(straight.parent / "model.final.pt", weights_only=False)["model"]
    b = torch.load(resumed.parent / "model.final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_spike_goes_back_to_the_last_save_with_new_batches(data_dir, tmp_path, monkeypatch):
    calls = {"n": 0}
    real = SpikeGuard.check

    def flaky(self, step, loss):
        if step == 12 and calls["n"] == 0:
            calls["n"] += 1
            raise LossSpike(step, 99.0, loss)
        real(self, step, loss)

    monkeypatch.setattr(SpikeGuard, "check", flaky)
    out = tmp_path / "s" / "model.pt"
    train.main(_args(data_dir, out, "--max-steps", "20"))
    run = json.loads((out.parent / "run.json").read_text())
    assert run["status"] == "done" and [s["step"] for s in run["spikes"]] == [12]
    steps = [m["step"] for m in _lines(out.parent / "metrics.jsonl") if "lr" in m]
    assert steps == list(range(13)) + list(range(10, 20))  # back to the save at step 10, then on to the end


def test_too_many_spikes_stop_the_run(data_dir, tmp_path, monkeypatch):
    def always(self, step, loss):
        if step >= 6:
            raise LossSpike(step, 99.0, loss)

    monkeypatch.setattr(SpikeGuard, "check", always)
    out = tmp_path / "x" / "model.pt"
    with pytest.raises(SystemExit):
        train.main(_args(data_dir, out, "--max-steps", "20", "--max-spikes", "2"))
    assert json.loads((out.parent / "run.json").read_text())["status"] == "failed"


def test_size_study_parameter_formula_matches_the_model():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import size_study
    for layers, width, heads, _ in size_study.SIZES.values():
        cfg = GPTConfig(vocab_size=size_study.VOCAB, block_size=size_study.CONTEXT, n_layer=layers, n_head=heads,
                        n_embd=width, dropout=0.0, pos="rope", norm="rmsnorm", mlp="swiglu", bias=False)
        with torch.device("meta"):
            model = GPT(cfg)
        assert model.num_params() == size_study.params(layers, width)
