"""Train a model directory end to end from raw text, and load one back for generation.

A model directory holds tokenizer.json, model.pt and meta.json, and data/: the token shards it was trained on,
in the same format as scripts/prepare_corpus.py writes (see myllm/shards.py).
"""

import json
import os
import shutil
import time
from dataclasses import asdict

import numpy as np
import torch

from .model import GPT, GPTConfig
from .shards import load_splits, write_splits
from .tokenizer import BPETokenizer
from .trainer import PRESETS, make_optimizer, pick_device, save_atomic, train_loop


class TrainingError(Exception):
    pass


def load_model(model_dir, device="cpu"):
    tok = BPETokenizer.load(os.path.join(model_dir, "tokenizer.json"))
    ckpt = torch.load(os.path.join(model_dir, "model.pt"), map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return tok, model


def read_meta(model_dir):
    try:
        with open(os.path.join(model_dir, "meta.json")) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def train_on_text(text, out_dir, *, preset="tiny", max_steps=1500, vocab_size=512, base_dir=None,
                  batch_size=32, lr=1e-3, eval_interval=100, eval_iters=10, source=None,
                  log=print, on_eval=None, should_stop=None):
    """Train a model on text and write it to out_dir.

    With base_dir, continue training that model (its tokenizer and architecture are kept);
    otherwise train a new tokenizer and a new model of the given preset.
    """
    text = text.strip()
    if not text:
        raise TrainingError("no text to train on")
    device = pick_device()
    os.makedirs(out_dir, exist_ok=True)

    if base_dir:
        log(f"continuing from model in {base_dir}")
        tok, model = load_model(base_dir, device)
        if os.path.realpath(base_dir) != os.path.realpath(out_dir):
            shutil.copy(os.path.join(base_dir, "tokenizer.json"), os.path.join(out_dir, "tokenizer.json"))
        lr = lr * 0.3  # gentler updates when fine-tuning an existing model
        warmup = 20
    else:
        log(f"training BPE tokenizer (vocab {vocab_size}) on {len(text):,} characters")
        tok = BPETokenizer()
        tok.train(text, vocab_size)
        tok.save(os.path.join(out_dir, "tokenizer.json"))
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, **PRESETS[preset])).to(device)
        warmup = 100

    ids = np.array(tok.encode(text), dtype=np.uint16)
    block = model.cfg.block_size
    min_tokens = 20 * (block + 2)
    if len(ids) < min_tokens:
        raise TrainingError(
            f"only {len(ids):,} tokens of text; need at least {min_tokens:,} for this model "
            f"(roughly {min_tokens * 2:,} characters)"
        )
    split = int(len(ids) * 0.9)
    write_splits(os.path.join(out_dir, "data"), {"train": ids[:split], "val": ids[split:]}, tok,
                 info={"source": source, "characters": len(text)})
    splits = load_splits(os.path.join(out_dir, "data"))
    log(f"{len(ids):,} tokens, {model.num_params() / 1e6:.2f}M parameters, device {device}")

    opt = make_optimizer(model, lr)
    cfg = asdict(model.cfg)
    best = {"val": float("inf"), "step": 0}
    t0 = time.time()

    def handle_eval(step, losses):
        log(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f} ({time.time() - t0:.0f}s)")
        if losses["val"] < best["val"]:
            best.update(val=losses["val"], step=step)
            save_atomic({"model": model.state_dict(), "config": cfg}, os.path.join(out_dir, "model.pt"))
        if on_eval is not None:
            on_eval(step, losses)

    last = train_loop(
        model, opt, splits, max_steps=max_steps, batch_size=batch_size, lr=lr, warmup=warmup,
        eval_interval=eval_interval, eval_iters=eval_iters, device=device,
        on_eval=handle_eval, should_stop=should_stop,
    )

    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "base_model": os.path.basename(base_dir.rstrip("/")) if base_dir else None,
        "characters": len(text),
        "tokens": int(len(ids)),
        "parameters": model.num_params(),
        "config": cfg,
        "steps": last,
        "best_val_loss": round(best["val"], 4),
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log(f"done: best val loss {best['val']:.4f} at step {best['step']}")
    return meta
