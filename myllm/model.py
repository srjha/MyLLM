"""A decoder-only transformer (GPT architecture) written from scratch in PyTorch.

The defaults are the GPT-2 layout. Stage 4 added the changes later models made, each behind one config field, so
they can be tried one at a time and old checkpoints (whose config has none of these fields) still load:
  pos="rope"        rotary position embeddings instead of a learned position table
  norm="rmsnorm"    RMSNorm instead of LayerNorm
  mlp="swiglu"      a gated SiLU MLP with the same number of parameters as the GELU one
  bias=False        no bias in any linear or norm layer
  n_kv_head=k       grouped-query attention: k key/value heads shared by the n_head query heads
All of them together are the Llama layout.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 256  # maximum context length in tokens
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    pos: str = "learned"  # "learned" or "rope"
    norm: str = "layernorm"  # "layernorm" or "rmsnorm"
    mlp: str = "gelu"  # "gelu" or "swiglu"
    bias: bool = True
    n_kv_head: int | None = None  # None means one key/value head per query head
    rope_theta: float = 10000.0

    def __post_init__(self):
        for name, allowed in (("pos", ("learned", "rope")), ("norm", ("layernorm", "rmsnorm")),
                              ("mlp", ("gelu", "swiglu"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, not {getattr(self, name)!r}")
        if self.n_kv_head is not None and not (
                1 <= self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0):
            raise ValueError("n_kv_head must be between 1 and n_head and divide n_head")


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight: LayerNorm without subtracting the mean, and without a bias."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


def make_norm(cfg):
    if cfg.norm == "rmsnorm":
        return RMSNorm(cfg.n_embd)
    return nn.LayerNorm(cfg.n_embd, bias=cfg.bias)


def rope_tables(head_dim, length, theta=10000.0):
    """cos and sin, each (length, head_dim), for rotary position embeddings.

    Channel pairs (i, i + head_dim/2) are rotated by angle pos * theta^(-2i/head_dim), the layout Hugging Face's
    Llama uses, so a later export needs no reordering of weights.
    """
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate x (B, heads, T, head_dim) by the angles for its positions; cos and sin are (T, head_dim).

    The dot product of a rotated query and key depends only on how far apart their positions are.
    """
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos.float() + rotated.float() * sin.float()).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head or cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * self.n_kv_head * self.head_dim, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cache=None, rope=None):
        """cache, if given, is this layer's (k, v) from earlier positions; returns the updated one.

        rope, if given, is (cos, sin) for the positions of x. The cache holds keys already rotated, and only
        n_kv_head heads of them, which is what makes grouped-query attention's cache smaller.
        """
        B, T, C = x.shape
        kv = self.n_kv_head * self.head_dim
        q, k, v = self.qkv(x).split([C, kv, kv], dim=2)
        # (B, T, heads * head_dim) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k, v = (t.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2) for t in (k, v))
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        if self.n_kv_head != self.n_head:  # each key/value head serves n_head / n_kv_head query heads
            k, v = (t.repeat_interleave(self.n_head // self.n_kv_head, dim=1) for t in (k, v))

        # Fused softmax(q k^T / sqrt(d)) v. With a cache, the new queries come after every
        # cached key, so the causal mask is only needed among the new positions themselves.
        if cache is None or T == 1:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=cache is None, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            past = k.size(2) - T
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(diagonal=past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), new_cache


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


def swiglu_hidden(n_embd):
    """Hidden width giving SwiGLU's three matrices the parameters of GELU's two: 2/3 of 4 * n_embd, rounded up
    to a multiple of 64 (exact for widths 384 and 768)."""
    return -(-8 * n_embd // 3 // 64) * 64


class SwiGLU(nn.Module):
    """down(silu(gate(x)) * up(x)): one branch decides how much of the other gets through."""

    def __init__(self, cfg):
        super().__init__()
        hidden = swiglu_hidden(cfg.n_embd)
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.down = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(self, x, cache=None, rope=None):
        a, cache = self.attn(self.ln1(x), cache, rope)
        x = x + a
        return x + self.mlp(self.ln2(x)), cache


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        if cfg.pos == "rope":
            # Buffers, not parameters, and left out of the checkpoint: they are rebuilt from the config.
            cos, sin = rope_tables(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = make_norm(cfg)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, kv_cache=None):
        """kv_cache: optional list of per-layer (k, v), updated in place.

        Pass an empty list to start caching; later calls then only need the new tokens.
        """
        B, T = idx.shape
        start = kv_cache[0][0].size(2) if kv_cache else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"sequence length {start + T} exceeds block_size {self.cfg.block_size}")
        x = self.tok_emb(idx)
        rope = None
        if self.cfg.pos == "rope":
            rope = (self.rope_cos[start:start + T], self.rope_sin[start:start + T])
        else:
            x = x + self.pos_emb(torch.arange(start, start + T, device=idx.device))
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            if kv_cache is None:
                x, _ = block(x, rope=rope)
            else:
                x, layer_cache = block(x, kv_cache[i] if i < len(kv_cache) else None, rope)
                if i < len(kv_cache):
                    kv_cache[i] = layer_cache
                else:
                    kv_cache.append(layer_cache)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        cache = []
        logits, _ = self(idx[:, -self.cfg.block_size:], kv_cache=cache)
        for step in range(max_new_tokens):
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits[logits < kth] = float("-inf")
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if step == max_new_tokens - 1:
                break
            if cache[0][0].size(2) < self.cfg.block_size:
                logits, _ = self(next_id, kv_cache=cache)
            else:
                # Context window is full: positions shift, so rebuild the cache on the last block_size tokens.
                cache = []
                logits, _ = self(idx[:, -self.cfg.block_size:], kv_cache=cache)
        return idx
