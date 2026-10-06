"""Train the GPT model on token ids produced by prepare_data.py.

Usage:
    python train.py                    # default ~10M-param model
    python train.py --preset tiny      # small model that trains quickly on a CPU
    python train.py --resume           # continue an interrupted run
"""

import argparse
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from myllm import GPT, BPETokenizer, GPTConfig

PRESETS = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0),
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.1),
}


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, cfg, batch_size, device, iters):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, cfg.block_size, batch_size, device))[1].item() for _ in range(iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def save_atomic(obj, path):
    """Write to a temp file then rename, so an interrupted save never leaves a corrupt checkpoint."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def lr_at(step, max_steps, warmup, max_lr):
    """Linear warmup followed by cosine decay to 10% of max_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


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
    p.add_argument("--resume", action="store_true", help="continue from the latest state saved next to --out")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    splits = {s: np.fromfile(os.path.join(args.data_dir, f"{s}.bin"), dtype=np.uint16) for s in ("train", "val")}

    cfg = GPTConfig(vocab_size=tok.vocab_size, **PRESETS[args.preset])
    model = GPT(cfg).to(device)
    print(f"device: {device}, parameters: {model.num_params() / 1e6:.2f}M")

    # Weight decay on matrices only, not on biases / LayerNorm parameters.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # Full training state (optimizer, step, RNG) lives beside the best-model checkpoint.
    state_path = os.path.splitext(args.out)[0] + ".state.pt"
    best_val = float("inf")
    start_step = 0
    if args.resume:
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["config"] != asdict(cfg):
            raise SystemExit(f"{state_path} was saved with a different model config: {state['config']}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        start_step, best_val = state["step"], state["best_val"]
        print(f"resumed from {state_path} at step {start_step} (best val {best_val:.4f})")

    t0 = time.time()
    for step in range(start_step, args.max_steps + 1):
        resumed_here = args.resume and step == start_step
        if (step % args.eval_interval == 0 or step == args.max_steps) and not resumed_here:
            losses = estimate_loss(model, splits, cfg, args.batch_size, device, args.eval_iters)
            print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f} ({time.time() - t0:.0f}s)")
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_atomic({"model": model.state_dict(), "config": asdict(cfg)}, args.out)
            save_atomic({
                "model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
                "step": step, "best_val": best_val, "rng": torch.get_rng_state(),
            }, state_path)
        if step == args.max_steps:
            break

        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.max_steps, args.warmup, args.lr)
        x, y = get_batch(splits["train"], cfg.block_size, args.batch_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    print(f"best val loss {best_val:.4f}, checkpoint saved to {args.out}")


if __name__ == "__main__":
    main()
