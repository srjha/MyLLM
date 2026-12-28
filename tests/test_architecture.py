"""Stage 4: each architecture change on its own, and all of them together (the Llama layout)."""
import importlib.util
import json
import math
import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

from myllm import GPT, GPTConfig
from myllm.model import RMSNorm, apply_rope, rope_tables, swiglu_hidden
from myllm import trainer
from myllm.trainer import get_batch, make_optimizer, train_loop

VARIANTS = {
    "gpt2": {},
    "rope": dict(pos="rope"),
    "rmsnorm": dict(norm="rmsnorm"),
    "swiglu": dict(mlp="swiglu"),
    "no-bias": dict(bias=False),
    "gqa": dict(n_kv_head=2),
    "mqa": dict(n_kv_head=1),
    "llama": dict(pos="rope", norm="rmsnorm", mlp="swiglu", bias=False),
    "llama-gqa": dict(pos="rope", norm="rmsnorm", mlp="swiglu", bias=False, n_kv_head=2),
}


def small(block_size=16, **kw):
    return GPT(GPTConfig(vocab_size=40, block_size=block_size, n_layer=2, n_head=4, n_embd=32, dropout=0.0, **kw))


def hf_llama_attention(attn, x, theta=10000.0):
    """Attention written from Hugging Face's LlamaAttention formulas (rotate_half, inv_freq, repeat_kv), with the
    fused qkv weight split into q_proj, k_proj and v_proj the way an export would split it."""
    B, T, C = x.shape
    H, KV, D = attn.n_head, attn.n_kv_head, attn.head_dim
    w = attn.qkv.weight
    b = attn.qkv.bias if attn.qkv.bias is not None else torch.zeros(w.size(0))
    q_proj, k_proj, v_proj = (slice(0, C), slice(C, C + KV * D), slice(C + KV * D, C + 2 * KV * D))
    q = (x @ w[q_proj].T + b[q_proj]).view(B, T, H, D).transpose(1, 2)
    k = (x @ w[k_proj].T + b[k_proj]).view(B, T, KV, D).transpose(1, 2)
    v = (x @ w[v_proj].T + b[v_proj]).view(B, T, KV, D).transpose(1, 2)

    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2).float() / D))
    freqs = torch.outer(torch.arange(T).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()

    def rotate_half(t):
        return torch.cat((-t[..., D // 2:], t[..., :D // 2]), dim=-1)

    q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

    def repeat_kv(t, n_rep):
        return t[:, :, None].expand(B, KV, n_rep, T, D).reshape(B, KV * n_rep, T, D)

    k, v = repeat_kv(k, H // KV), repeat_kv(v, H // KV)
    scores = q @ k.transpose(2, 3) / math.sqrt(D)
    scores = scores.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, C)
    return attn.proj(y)


@pytest.mark.parametrize("kv_heads", [4, 2, 1])
@pytest.mark.parametrize("bias", [True, False])
def test_attention_matches_hugging_face_llama(kv_heads, bias):
    """Same rotation layout and the same grouping of query heads per key/value head as HF Llama, so a stage 13
    export only has to split the fused qkv weight."""
    torch.manual_seed(0)
    model = small(pos="rope", n_kv_head=kv_heads, bias=bias).eval()
    attn = model.blocks[0].attn
    x = torch.randn(2, 10, 32)
    ours, _ = attn(x, rope=(model.rope_cos[:10], model.rope_sin[:10]))
    assert torch.allclose(ours, hf_llama_attention(attn, x), atol=1e-5)


def test_rope_scores_depend_only_on_distance():
    torch.manual_seed(0)
    head_dim, length = 16, 64
    cos, sin = rope_tables(head_dim, length)
    q, k = torch.randn(1, 1, 1, head_dim), torch.randn(1, 1, 1, head_dim)

    def score(m, n):
        return (apply_rope(q, cos[m:m + 1], sin[m:m + 1]) * apply_rope(k, cos[n:n + 1], sin[n:n + 1])).sum().item()

    for m, n, shift in [(5, 2, 10), (9, 9, 30), (3, 0, 50)]:
        assert score(m, n) == pytest.approx(score(m + shift, n + shift), abs=1e-4)
    assert score(5, 2) != pytest.approx(score(5, 4), abs=1e-3)  # a different distance does change it


def test_rope_keeps_length_and_leaves_position_zero_alone():
    cos, sin = rope_tables(8, 10)
    x = torch.randn(2, 3, 10, 8)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)  # a rotation
    assert torch.allclose(x[:, :, 0], y[:, :, 0])


def test_rope_attention_is_unchanged_when_the_whole_text_shifts():
    """The same tokens at positions 0..5 and 7..12 give the same outputs: only distances matter."""
    torch.manual_seed(0)
    model = small(pos="rope").eval()
    x = torch.randint(0, 40, (1, 6))
    a, _ = model(x)
    # Run the blocks by hand with the rotations for positions 7..12 instead of 0..5.
    start = 7
    rope = (model.rope_cos[start:start + 6], model.rope_sin[start:start + 6])
    h = model.tok_emb(x)
    for block in model.blocks:
        h, _ = block(h, rope=rope)
    b = model.head(model.ln_f(h))
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_is_causal(name):
    torch.manual_seed(0)
    model = small(**VARIANTS[name]).eval()
    x = torch.randint(0, 40, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 40
    assert torch.allclose(model(x)[0][:, :10], model(y)[0][:, :10], atol=1e-6)


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_kv_cache_matches_full_forward(name):
    torch.manual_seed(0)
    model = small(**VARIANTS[name]).eval()
    x = torch.randint(0, 40, (2, 12))
    full, _ = model(x)
    cache = []
    parts = [model(x[:, :5], kv_cache=cache)[0], model(x[:, 5:9], kv_cache=cache)[0]]
    parts += [model(x[:, i:i + 1], kv_cache=cache)[0] for i in range(9, 12)]
    assert torch.allclose(full, torch.cat(parts, dim=1), atol=1e-5)
    heads = VARIANTS[name].get("n_kv_head") or 4
    assert cache[0][0].shape == (2, heads, 12, 8)  # grouped-query attention keeps fewer heads in the cache


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_generates_past_block_size(name):
    torch.manual_seed(0)
    model = small(block_size=8, **VARIANTS[name]).eval()
    out = model.generate(torch.zeros(1, 3, dtype=torch.long), max_new_tokens=20, top_k=5)
    assert out.shape == (1, 23)


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_learns(name):
    torch.manual_seed(0)
    model = small(block_size=8, **VARIANTS[name])
    x, y = torch.randint(0, 40, (4, 8)), torch.randint(0, 40, (4, 8))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_runs_under_bf16_autocast(name):
    model = small(**VARIANTS[name])
    x = torch.randint(0, 40, (2, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, loss = model(x, x)
    loss.backward()
    assert torch.isfinite(loss)


def test_old_checkpoints_still_load():
    """A config saved before stage 4 has none of the new fields; it must build the same GPT-2 model."""
    model = small()
    old = {k: v for k, v in asdict(model.cfg).items()
           if k in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout")}
    again = GPT(GPTConfig(**old))
    again.load_state_dict(model.state_dict())  # strict: same names and shapes
    assert again.cfg == model.cfg


def test_rope_tables_are_not_saved():
    model = small(pos="rope")
    assert not any("rope" in k or "pos_emb" in k for k in model.state_dict())
    GPT(GPTConfig(**asdict(model.cfg))).load_state_dict(model.state_dict())


def test_swiglu_matches_gelu_parameters():
    assert swiglu_hidden(384) == 1024 and swiglu_hidden(768) == 2048
    def at_96(**kw):
        return GPT(GPTConfig(vocab_size=40, block_size=16, n_layer=2, n_head=2, n_embd=96, bias=False, **kw))
    assert at_96().num_params() == at_96(mlp="swiglu").num_params()


def test_no_bias_means_no_bias():
    names = [n for n, _ in small(bias=False).named_parameters()]
    assert not any(n.endswith("bias") for n in names)


def test_rmsnorm_formula():
    x = torch.randn(3, 5, 8)
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    expected = x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-5)


def test_bad_config_is_refused():
    with pytest.raises(ValueError):
        GPTConfig(pos="alibi")
    with pytest.raises(ValueError):
        GPTConfig(n_head=6, n_kv_head=4)
    with pytest.raises(ValueError):
        GPTConfig(n_head=6, n_kv_head=0)
    with pytest.raises(ValueError):
        GPTConfig(n_head=6, n_kv_head=12)


def _record_batches(monkeypatch):
    seen = []
    real = trainer.get_batch

    def spy(data, block_size, batch_size, device, generator=None):
        x, y = real(data, block_size, batch_size, device, generator)
        if generator is not None:  # training batches only; evaluation batches don't pass one
            seen.append(x.clone())
        return x, y

    monkeypatch.setattr(trainer, "get_batch", spy)
    return seen


def _train(model, data, rng, start_step=0, max_steps=6):
    train_loop(model, make_optimizer(model, 1e-3), data, max_steps=max_steps, batch_size=2, lr=1e-3, warmup=1,
               eval_interval=100, eval_iters=1, device="cpu", start_step=start_step, batch_rng=rng)


def test_every_architecture_trains_on_the_same_batches(monkeypatch):
    seen = _record_batches(monkeypatch)
    data = {"train": np.arange(5_000, dtype=np.uint16) % 40, "val": np.arange(500, dtype=np.uint16) % 40}
    torch.manual_seed(1)
    _train(small(), data, torch.Generator().manual_seed(1))
    gpt2 = list(seen)
    seen.clear()
    torch.manual_seed(1)  # building this model draws a different amount from the global RNG
    _train(small(**VARIANTS["llama"]), data, torch.Generator().manual_seed(1))
    assert len(gpt2) == 6 and all(torch.equal(a, b) for a, b in zip(gpt2, seen, strict=True))


def test_a_resumed_run_continues_the_same_batches(monkeypatch):
    seen = _record_batches(monkeypatch)
    data = {"train": np.arange(5_000, dtype=np.uint16) % 40, "val": np.arange(500, dtype=np.uint16) % 40}
    _train(small(), data, torch.Generator().manual_seed(1))
    whole = list(seen)
    seen.clear()
    rng = torch.Generator().manual_seed(1)
    _train(small(), data, rng, max_steps=3)
    saved = rng.get_state()  # what train.py keeps in model.state.pt
    resumed = torch.Generator()
    resumed.set_state(saved)
    _train(small(), data, resumed, start_step=3)
    assert all(torch.equal(a, b) for a, b in zip(whole, seen, strict=True))


# The sweep's bookkeeping, on made-up scores.

def _sweep(tmp_path, monkeypatch):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "arch_sweep.py")
    spec = importlib.util.spec_from_file_location("arch_sweep", path)
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    monkeypatch.setattr(sweep, "OUT", str(tmp_path))
    monkeypatch.setattr(sweep, "CKPT", str(tmp_path / "ckpt"))
    return sweep


def _scored(tmp_path, **runs):
    for name, value in runs.items():
        e = {"bits_per_byte": {"fineweb-edu": value, "tinystories": 1.0, "shakespeare": 3.0},
             "parameters": 1, "next_word_accuracy": 0.5}
        (tmp_path / f"eval-{name.replace('_', '-')}.json").write_text(json.dumps(e))


def test_sweep_has_no_verdicts_until_every_baseline_is_scored(tmp_path, monkeypatch):
    sweep = _sweep(tmp_path, monkeypatch)
    _scored(tmp_path, baseline_s2=2.00, rope=1.90, rmsnorm=2.0, swiglu=2.0, no_bias=2.0, gqa=2.0)
    s = sweep.summary()
    assert "threshold" not in s and s["winners"] == []
    assert "change" not in s["runs"]["rope"]  # seed 1 runs are never compared with seed 2's baseline
    assert isinstance(sweep.plan("winners", s), str)


def test_sweep_verdicts_and_rules(tmp_path, monkeypatch):
    sweep = _sweep(tmp_path, monkeypatch)
    _scored(tmp_path, baseline_s1=2.00, baseline_s2=2.01, baseline_s3=2.02,  # spread 0.02, threshold 0.04
            rope=1.95, swiglu=1.955, rmsnorm=2.03, no_bias=2.05, gqa=2.01, llama_s2=1.90)
    s = sweep.summary("strict")
    assert s["threshold"] == 0.04
    verdicts = {n: s["runs"][n]["verdict"] for n in sweep.CHANGES}
    assert verdicts == {"rope": "better", "swiglu": "better", "rmsnorm": "same", "no-bias": "worse", "gqa": "same"}
    assert s["winners"] == ["rope", "swiglu"]
    assert s["runs"]["llama-s2"]["change"] == -0.11  # against baseline-s2
    assert sweep.plan("winners", s) == (1, ["--pos", "rope", "--mlp", "swiglu"])
    assert sweep.summary("simpler")["winners"] == ["rope", "rmsnorm", "swiglu", "gqa"]


def test_sweep_does_not_rerun_what_it_already_measured(tmp_path, monkeypatch):
    sweep = _sweep(tmp_path, monkeypatch)
    _scored(tmp_path, baseline_s1=2.00, baseline_s2=2.01, baseline_s3=2.02,
            rope=1.90, swiglu=2.0, rmsnorm=2.0, no_bias=2.0, gqa=2.0)
    assert isinstance(sweep.plan("winners", sweep.summary("strict")), str)  # one winner: the single run is the answer
    _scored(tmp_path, swiglu=1.90, rmsnorm=1.90, no_bias=1.90)
    assert "llama" in sweep.plan("winners", sweep.summary("strict"))  # the winners are exactly the llama run
    # Under "simpler", GQA (no worse) joins them, which is a combination not yet measured.
    assert sweep.plan("winners", sweep.summary("simpler")) == (1, sweep.LLAMA + ["--kv-heads", "2"])
