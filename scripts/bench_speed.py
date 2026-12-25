"""Measure training speed on this machine for a given model shape (stage 2, task 4).

Every setting trains a fresh model with the shared training loop on real tokens (the loader stays in the loop)
for a fixed time, and records tokens per second (overall and per minute, to see slowing when hot), peak GPU
memory and the loss curve, so float32 and bfloat16 runs can be compared step by step.

Run: python scripts/bench_speed.py --minutes 3 --batch-sizes 4 8 16 32 --dtypes fp32 bf16 --compile off on
Each result is appended as one JSON line to --out.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from myllm import GPT, GPTConfig  # noqa: E402
from myllm.trainer import make_optimizer, pick_device, train_loop  # noqa: E402

DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
WARMUP_STEPS = 10  # not counted in tokens per second (compilation and first allocations happen here)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def gpu_memory(device):
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    if device == "cuda":
        return torch.cuda.max_memory_allocated()
    return 0


def run(cfg, data, batch, dtype, compiled, minutes, device, seed):
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    opt = make_optimizer(model, 6e-4)
    runner = torch.compile(model) if compiled else model
    tokens_per_step = batch * cfg.block_size
    losses, stamps, peak = [], [], [0]
    start = [None]

    def on_step(step, loss):
        losses.append(loss.item())  # also waits for the GPU, so the time stamps are true
        now = time.time()
        stamps.append(now)
        if step + 1 == WARMUP_STEPS:
            start[0] = now
        peak[0] = max(peak[0], gpu_memory(device))

    def should_stop():
        return start[0] is not None and time.time() - start[0] > minutes * 60

    t0 = time.time()
    steps = train_loop(runner, opt, {"train": data, "val": data}, max_steps=10**9, batch_size=batch, lr=6e-4,
                       warmup=100, eval_interval=10**9, eval_iters=1, device=device, skip_first_eval=True,
                       on_step=on_step, should_stop=should_stop, amp_dtype=DTYPES[dtype])
    sync(device)
    timed = stamps[WARMUP_STEPS - 1:]
    per_minute = []
    for m in range(int(minutes)):
        lo, hi = start[0] + 60 * m, start[0] + 60 * (m + 1)
        n = sum(1 for s in timed[1:] if lo < s <= hi)
        per_minute.append(round(n * tokens_per_step / 60))
    elapsed = timed[-1] - timed[0]
    curve = [round(float(np.mean(losses[i:i + 50])), 4) for i in range(0, len(losses), 50)]
    return {"tokens_per_second": round((len(timed) - 1) * tokens_per_step / elapsed), "per_minute": per_minute,
            "steps": steps, "step_ms": round(1000 * elapsed / max(1, len(timed) - 1), 1),
            "warmup_seconds": round(start[0] - t0, 1), "peak_memory_gb": round(peak[0] / 1e9, 2),
            "loss_every_50_steps": curve, "parameters": model.num_params()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "bf16"], choices=list(DTYPES))
    ap.add_argument("--compile", nargs="+", default=["off"], choices=["off", "on"])
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "shakespeare", "train.bin"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stage-02", "speed.jsonl"))
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    device = pick_device()
    data = np.fromfile(args.data, dtype=np.uint16)
    cfg = GPTConfig(vocab_size=args.vocab, block_size=args.context, n_layer=args.layers, n_head=args.heads,
                    n_embd=args.width, dropout=0.0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for compiled in args.compile:
        for dtype in args.dtypes:
            for batch in args.batch_sizes:
                setting = {"device": device, "torch": torch.__version__, "batch": batch, "dtype": dtype,
                           "compile": compiled, "minutes": args.minutes, "config": vars(cfg),
                           "when": time.strftime("%Y-%m-%d %H:%M")}
                try:
                    result = run(cfg, data, batch, dtype, compiled == "on", args.minutes, device, args.seed)
                except Exception as e:  # out of memory, or an op the backend can't run
                    result = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}
                if device == "mps":
                    torch.mps.empty_cache()
                row = {**setting, **result}
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"batch {batch:3} {dtype} compile {compiled}: "
                      + (f"{result['tokens_per_second']:,} tokens/s, {result['step_ms']} ms/step, "
                         f"{result['peak_memory_gb']} GB, per minute {result['per_minute']}" if "error" not in result
                         else result["error"]), flush=True)


if __name__ == "__main__":
    main()
