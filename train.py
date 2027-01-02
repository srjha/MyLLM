"""Train the GPT model on token ids produced by prepare_data.py, or on shards from scripts/prepare_corpus.py.

Usage:
    python train.py                    # default ~10M-param model
    python train.py --preset tiny      # small model that trains quickly on a CPU
    python train.py --resume           # continue an interrupted run
    python train.py --data-dir data/shards/tinystories   # a shard directory (it has an index.json)
    python train.py --llama            # stage 4's choice: RoPE, RMSNorm, SwiGLU, no biases
    python train.py --llama --layers 12 --width 768 --heads 12 --context 1024 \\
        --batch-size 16 --grad-accum 32 --schedule wsd --decay-steps 1000   # stage 5: long runs

Files written next to --out (say checkpoints/run/model.pt):
    model.pt          the weights with the best validation loss so far
    model.final.pt    the weights after the last step
    model.state.pt    everything needed to resume: weights, optimizer, step, random states, spike guard
    model.state-<step>.pt   kept copies, with --keep-every, to branch from later (for example to decay early)
    metrics.jsonl     one line per step (loss, learning rate, gradient norm, step time, tokens) and per evaluation
    run.json          what the run is and how far it has got, for the back office's Jobs tab
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import asdict

import numpy as np
import torch

from myllm import GPT, BPETokenizer, GPTConfig
from myllm.shards import load_splits
from myllm.trainer import PRESETS, LossSpike, SpikeGuard, make_optimizer, pick_device, save_atomic, train_loop

LLAMA = dict(pos="rope", norm="rmsnorm", mlp="swiglu", bias=False)


def read_thermal(device):
    """A short note on how hot the hardware is, or None.

    NVIDIA GPUs report a temperature. Elsewhere only the operating system's warning level is readable without admin
    rights (macOS: `pmset -g therm`); a slowing step time in metrics.jsonl is the other sign of heat.
    """
    try:
        if device == "cuda":
            out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.split()
            return f"{out[0]} C" if out else None
        if platform.system() == "Darwin":
            out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
            limits = re.findall(r"(\w+_Limit)\s*=\s*(\d+)", out)
            if limits:
                return ", ".join(f"{k} {v}%" for k, v in limits)
            return "no thermal warning" if "No thermal warning" in out else (out.strip()[:80] or None)
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    return None


def device_rng_state(device):
    """The GPU's own random state, which dropout on the GPU draws from (torch.get_rng_state is the CPU's only)."""
    if device == "cuda":
        return torch.cuda.get_rng_state()
    if device == "mps":
        return torch.mps.get_rng_state()
    return None


def set_device_rng_state(device, state):
    if device == "cuda":
        torch.cuda.set_rng_state(state.cpu())
    elif device == "mps":
        torch.mps.set_rng_state(state.cpu())


def build_config(args, vocab_size):
    shape = dict(PRESETS[args.preset])
    for key, value in (("n_layer", args.layers), ("n_embd", args.width), ("n_head", args.heads),
                       ("block_size", args.context), ("dropout", args.dropout)):
        if value is not None:
            shape[key] = value
    arch = dict(LLAMA) if args.llama else dict(pos=args.pos, norm=args.norm, mlp=args.mlp, bias=not args.no_bias)
    return GPTConfig(vocab_size=vocab_size, n_kv_head=args.kv_heads, **arch, **shape)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="checkpoints/model.pt")
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32, help="sequences per forward pass")
    p.add_argument("--grad-accum", type=int, default=1, help="forward passes added up into each optimizer step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    p.add_argument("--decay-steps", type=int, default=0, help="with --schedule wsd: steps of the final decay to 0")
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--save-every", type=int, default=250, help="save the full state every this many steps")
    p.add_argument("--keep-every", type=int, default=0, help="also keep a copy of the state every this many steps")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--compile", action="store_true",
                   help="compile the model with torch.compile before training (stage 6: faster steps; saves are unchanged)")
    p.add_argument("--bf16", action="store_true", help="run the forward pass in bfloat16 (stage 2: faster, same loss)")
    p.add_argument("--resume", action="store_true", help="continue from the latest state saved next to --out")
    p.add_argument("--resume-from", help="continue from this state file instead (for example a kept stable copy)")
    p.add_argument("--spike-ratio", type=float, default=1.3,
                   help="a loss above this many times its recent average counts as a spike (0 turns it off)")
    p.add_argument("--max-spikes", type=int, default=5, help="give up after this many spikes")
    p.add_argument("--name", help="the run's name in the back office (default: the folder of --out)")
    a = p.add_argument_group("shape (overrides the preset)")
    a.add_argument("--layers", type=int)
    a.add_argument("--width", type=int)
    a.add_argument("--heads", type=int)
    a.add_argument("--context", type=int)
    a.add_argument("--dropout", type=float, help="override the preset's dropout")
    a = p.add_argument_group("architecture (stage 4; the defaults are GPT-2's)")
    a.add_argument("--llama", action="store_true", help="RoPE, RMSNorm, SwiGLU and no biases (stage 4's choice)")
    a.add_argument("--pos", choices=["learned", "rope"], default="learned")
    a.add_argument("--norm", choices=["layernorm", "rmsnorm"], default="layernorm")
    a.add_argument("--mlp", choices=["gelu", "swiglu"], default="gelu")
    a.add_argument("--no-bias", action="store_true", help="no bias in linear and norm layers")
    a.add_argument("--kv-heads", type=int, default=None, help="grouped-query attention with this many key/value heads")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = pick_device()

    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    if os.path.exists(os.path.join(args.data_dir, "index.json")):
        splits = load_splits(args.data_dir)  # memory-mapped shards; nothing is read until a batch needs it
    else:
        splits = {s: np.fromfile(os.path.join(args.data_dir, f"{s}.bin"), dtype=np.uint16) for s in ("train", "val")}

    cfg = build_config(args, tok.vocab_size)
    model = GPT(cfg).to(device)
    opt = make_optimizer(model, args.lr)
    batch_rng = torch.Generator().manual_seed(args.seed)  # same batches for every architecture with this seed
    guard = SpikeGuard(args.spike_ratio) if args.spike_ratio > 0 else None
    print(f"device: {device}, parameters: {model.num_params() / 1e6:.2f}M", flush=True)
    # Train through a compiled wrapper, but save and load the plain model, so state files look the same either way.
    runner = torch.compile(model) if args.compile else model

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(args.out)[0]
    state_path = stem + ".state.pt"
    run_path = os.path.join(out_dir, "run.json")
    best_val = float("inf")
    start_step = 0

    def save_state(step):
        save_atomic({
            "model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
            "step": step, "best_val": best_val, "rng": torch.get_rng_state(), "batch_rng": batch_rng.get_state(),
            "spike_guard": guard.state_dict() if guard else None, "device_rng": device_rng_state(device),
        }, state_path)

    def load_state(path, restore_batches=True):
        nonlocal best_val
        state = torch.load(path, map_location=device, weights_only=False)
        if GPTConfig(**state["config"]) != cfg:  # older states lack the stage 4 fields, which then take defaults
            raise SystemExit(f"{path} was saved with a different model config: {state['config']}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        if state.get("device_rng") is not None:
            set_device_rng_state(device, state["device_rng"])
        if restore_batches and "batch_rng" in state:
            batch_rng.set_state(state["batch_rng"].cpu())
        if guard and state.get("spike_guard"):
            guard.load_state_dict(state["spike_guard"])
        best_val = state["best_val"]
        return state["step"]

    if args.resume or args.resume_from:
        start_step = load_state(args.resume_from or state_path)
        print(f"resumed from {args.resume_from or state_path} at step {start_step} (best val {best_val:.4f})")

    run = {"name": args.name or os.path.basename(os.path.abspath(out_dir)), "pid": os.getpid(), "status": "running",
           "host": platform.node(), "started": time.time(), "max_steps": args.max_steps, "start_step": start_step,
           "step": start_step, "device": device, "parameters": model.num_params(), "config": asdict(cfg),
           "tokens_per_step": args.batch_size * args.grad_accum * cfg.block_size, "args": vars(args), "spikes": []}

    def write_run(**fields):
        run.update(fields, updated=time.time())
        save_json(run, run_path)

    metrics = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    t0 = time.time()

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    def on_eval(step, losses):
        nonlocal best_val, pending
        thermal = read_thermal(device)
        print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f} ({time.time() - t0:.0f}s)"
              + (f" [{thermal}]" if thermal else ""), flush=True)
        log({"step": step, "eval": True, "train": losses["train"], "val": losses["val"], "thermal": thermal,
             "time": time.time()})
        if losses["val"] < best_val:
            best_val = losses["val"]
            save_atomic({"model": model.state_dict(), "config": asdict(cfg)}, args.out)
        write_run(step=step, last_eval={"step": step, "train": losses["train"], "val": losses["val"]},
                  best_val=best_val, thermal=thermal)
        if step == pending:
            checkpoint(step)

    pending = None  # a save that waits for the evaluation at the same step

    def checkpoint(done):
        save_state(done)
        write_run(step=done)
        if args.keep_every and done % args.keep_every == 0:
            shutil.copyfile(state_path, f"{stem}.state-{done}.pt")

    def on_metrics(step, m):
        nonlocal pending
        log({"step": step, "time": round(time.time(), 2),
             **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()}})
        done = step + 1  # steps completed; resuming from this state starts at step `done`
        keep = args.keep_every and done % args.keep_every == 0
        if done % args.save_every == 0 or done == args.max_steps or keep:
            # If an evaluation comes next, save after it, so the saved state has that evaluation's best loss and
            # random state, and a resumed run, which skips its first evaluation, carries on exactly.
            if done % args.eval_interval == 0 or done == args.max_steps:
                pending = done
            else:
                checkpoint(done)

    write_run()
    step = start_step
    skip_first = bool(args.resume or args.resume_from)
    try:
        while True:
            try:
                step = train_loop(
                    runner, opt, splits, max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr,
                    warmup=args.warmup, eval_interval=args.eval_interval, eval_iters=args.eval_iters, device=device,
                    start_step=step, skip_first_eval=skip_first, on_eval=on_eval,
                    amp_dtype=torch.bfloat16 if args.bf16 else None, batch_rng=batch_rng,
                    grad_accum=args.grad_accum, schedule=args.schedule, decay_steps=args.decay_steps,
                    on_metrics=on_metrics, spike_guard=guard,
                )
                break
            except LossSpike as spike:
                run["spikes"].append({"step": spike.step, "loss": spike.loss, "average": spike.average})
                log({"step": spike.step, "spike": True, "loss": spike.loss, "average": spike.average})
                if len(run["spikes"]) > args.max_spikes or not os.path.exists(state_path):
                    raise SystemExit(f"{spike}; giving up after {len(run['spikes'])} spikes") from spike
                # Go back to the last saved state, but keep drawing new batches: the ones that led to the spike
                # are skipped rather than replayed.
                step = load_state(state_path, restore_batches=False)
                skip_first = True
                print(f"{spike}; back to step {step} with fresh batches", flush=True)
                write_run(step=step)
    except BaseException as e:
        write_run(status="stopped" if isinstance(e, KeyboardInterrupt) else "failed", error=str(e)[:500])
        raise
    finally:
        metrics.close()
    save_atomic({"model": model.state_dict(), "config": asdict(cfg)}, stem + ".final.pt")
    write_run(status="done", step=step, finished=time.time())
    print(f"best val loss {best_val:.4f}, checkpoint saved to {args.out}")


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
