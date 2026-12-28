"""Write the reference files the C, Rust and JavaScript versions of MyLLM are tested against.

    python scripts/export_for_ports.py OUT_DIR

OUT_DIR/charclass.json   the tokenizer's character classes for every Unicode code point, as ranges, so the split
                         rule behaves exactly like Python's `re` (0 other, 1 letter, 2 digit, 3 space, 4 no match)
OUT_DIR/tokenizer/       a tokenizer trained on a fixed text, how fixed strings split into chunks and encode
OUT_DIR/model-<v>.safetensors   for the gpt2, llama and mixed layouts: weights, a batch, the logits, loss and
                         gradients PyTorch computes, and the weights after one AdamW step with clipping
"""
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from myllm import GPT, BPETokenizer, GPTConfig  # noqa: E402
from myllm.safetensors import save_file  # noqa: E402
from myllm.tokenizer import SPECIAL_TOKENS, SPLIT_PATTERN  # noqa: E402
from myllm.trainer import make_optimizer  # noqa: E402

W, D, S = re.compile(r"\w"), re.compile(r"\d"), re.compile(r"\s")


def char_class(c):
    if S.match(c):
        return 3
    if D.match(c):
        return 2
    if W.match(c):
        return 4 if c == "_" else 1  # [^\W\d_] is every word character but digits and "_"
    return 0


def charclass_ranges():
    ranges = []
    for cp in range(0x110000):
        k = char_class(chr(cp))
        if ranges and ranges[-1][2] == k and ranges[-1][1] == cp - 1:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp, k])
    assert all(r[2] != 4 or r[0] == r[1] == ord("_") for r in ranges), "only '_' is a word character outside L and D"
    return ranges


SAMPLES = [
    "Hello world! It's 2026, isn't it? I'd say we'll see.",
    "  two  spaces\tand a tab\n\nnew lines  \n",
    "snake_case_name and __dunder__ x_1",
    "Ünïcödé café naïve – “quotes” … ½ ² ٣ 中文字符 日本語 😀 emoji 👍🏽",
    "'tis 'Tis 'LL 'll 've 're 'd 's 'm 't 'x",
    "numbers 3.14159 1,000,000 v2 x86_64",
    "trailing space ",
    "",
]


def export_tokenizer(out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, "datasets", "tinyshakespeare.txt"), encoding="utf-8") as f:
        text = f.read()[:200_000] + "\n" + "\n".join(SAMPLES) * 20
    with open(os.path.join(out, "train.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    tok = BPETokenizer()
    tok.train(text, 700, special_tokens=SPECIAL_TOKENS[:4])
    tok.save(os.path.join(out, "tokenizer.json"))
    cases = [{"text": s, "chunks": SPLIT_PATTERN.findall(s), "ids": tok.encode(s)} for s in SAMPLES]
    cases.append({"text": text[:5000], "chunks": SPLIT_PATTERN.findall(text[:5000]), "ids": tok.encode(text[:5000])})
    with open(os.path.join(out, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab_size": 700, "special_tokens": SPECIAL_TOKENS[:4], "cases": cases}, f, ensure_ascii=False)


VARIANTS = {
    "gpt2": {},
    "llama": dict(pos="rope", norm="rmsnorm", mlp="swiglu", bias=False),
    "mixed": dict(pos="rope", norm="layernorm", mlp="gelu", bias=True, n_kv_head=2),
}


def export_model(name, arch, out):
    torch.manual_seed(7)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0, **arch)
    model = GPT(cfg)
    with torch.no_grad():  # make biases and norm weights non-trivial, so mistakes in them show
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.1)
    weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    idx = torch.randint(0, 64, (2, 12))
    targets = torch.randint(0, 64, (2, 12))
    logits, loss = model(idx, targets)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.05)  # small, so clipping really happens
    opt = make_optimizer(model, 1e-2)
    opt.step()
    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    tensors = {}
    for n in weights:
        tensors[n] = weights[n]
        tensors["grad." + n] = grads[n]
        tensors["step1." + n] = after[n]
    tensors["idx"] = idx.to(torch.int32)
    tensors["targets"] = targets.to(torch.int32)
    tensors["logits"] = logits.detach()
    tensors["loss"] = loss.detach().reshape(1)
    tensors["grad_norm"] = norm.reshape(1)
    meta = {"config": json.dumps(vars(cfg)), "lr": "0.01", "weight_decay": "0.1", "betas": "0.9,0.95",
            "eps": "1e-8", "clip": "0.05", "tied": "head.weight=tok_emb.weight"}
    save_file(tensors, os.path.join(out, f"model-{name}.safetensors"), meta)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "charclass.json"), "w") as f:
        json.dump(charclass_ranges(), f, separators=(",", ":"))
    export_tokenizer(os.path.join(out, "tokenizer"))
    for name, arch in VARIANTS.items():
        export_model(name, arch, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
