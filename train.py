"""Train the GPT model on token ids produced by prepare_data.py, or on shards from scripts/prepare_corpus.py.

Usage:
    python train.py                    # default ~10M-param model
    python train.py --preset tiny      # small model that trains quickly on a CPU
    python train.py --resume           # continue an interrupted run
    python train.py --data-dir data/shards/tinystories   # a shard directory (it has an index.json)
    python train.py --pos rope --norm rmsnorm --mlp swiglu --no-bias   # stage 4: the Llama layout
"""

import argparse
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from myllm import GPT, BPETokenizer, GPTConfig
from myllm.shards import load_splits
from myllm.trainer import PRESETS, make_optimizer, pick_device, save_atomic, train_loop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="checkpoints/model.pt")
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--bf16", action="store_true", help="run the forward pass in bfloat16 (stage 2: faster, same loss)")
    p.add_argument("--resume", action="store_true", help="continue from the latest state saved next to --out")
    a = p.add_argument_group("architecture (stage 4; the defaults are GPT-2's)")
    a.add_argument("--pos", choices=["learned", "rope"], default="learned")
    a.add_argument("--norm", choices=["layernorm", "rmsnorm"], default="layernorm")
    a.add_argument("--mlp", choices=["gelu", "swiglu"], default="gelu")
    a.add_argument("--no-bias", action="store_true", help="no bias in linear and norm layers")
    a.add_argument("--kv-heads", type=int, default=None, help="grouped-query attention with this many key/value heads")
    a.add_argument("--dropout", type=float, default=None, help="override the preset's dropout")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()

    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    if os.path.exists(os.path.join(args.data_dir, "index.json")):
        splits = load_splits(args.data_dir)  # memory-mapped shards; nothing is read until a batch needs it
    else:
        splits = {s: np.fromfile(os.path.join(args.data_dir, f"{s}.bin"), dtype=np.uint16) for s in ("train", "val")}

    shape = dict(PRESETS[args.preset])
    if args.dropout is not None:
        shape["dropout"] = args.dropout
    cfg = GPTConfig(vocab_size=tok.vocab_size, pos=args.pos, norm=args.norm, mlp=args.mlp, bias=not args.no_bias,
                    n_kv_head=args.kv_heads, **shape)
    model = GPT(cfg).to(device)
    opt = make_optimizer(model, args.lr)
    batch_rng = torch.Generator().manual_seed(args.seed)  # same batches for every architecture with this seed
    print(f"device: {device}, parameters: {model.num_params() / 1e6:.2f}M")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # Full training state (optimizer, step, RNG) lives beside the best-model checkpoint.
    state_path = os.path.splitext(args.out)[0] + ".state.pt"
    best_val = float("inf")
    start_step = 0
    if args.resume:
        state = torch.load(state_path, map_location=device, weights_only=False)
        if GPTConfig(**state["config"]) != cfg:  # older states lack the stage 4 fields, which then take defaults
            raise SystemExit(f"{state_path} was saved with a different model config: {state['config']}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        if "batch_rng" in state:
            batch_rng.set_state(state["batch_rng"].cpu())
        start_step, best_val = state["step"], state["best_val"]
        print(f"resumed from {state_path} at step {start_step} (best val {best_val:.4f})")

    t0 = time.time()

    def on_eval(step, losses):
        nonlocal best_val
        print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f} ({time.time() - t0:.0f}s)")
        if losses["val"] < best_val:
            best_val = losses["val"]
            save_atomic({"model": model.state_dict(), "config": asdict(cfg)}, args.out)
        save_atomic({
            "model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
            "step": step, "best_val": best_val, "rng": torch.get_rng_state(), "batch_rng": batch_rng.get_state(),
        }, state_path)

    train_loop(
        model, opt, splits, max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr,
        warmup=args.warmup, eval_interval=args.eval_interval, eval_iters=args.eval_iters, device=device,
        start_step=start_step, skip_first_eval=args.resume, on_eval=on_eval,
        amp_dtype=torch.bfloat16 if args.bf16 else None, batch_rng=batch_rng,
    )
    print(f"best val loss {best_val:.4f}, checkpoint saved to {args.out}")


if __name__ == "__main__":
    main()
