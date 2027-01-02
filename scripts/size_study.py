"""Stage 5: how big should the stage 6 model be for the time this computer can give it?

A small isoFLOP study. For a fixed amount of compute, a bigger model sees fewer tokens. Four sizes (12M to 70M parameters) of the stage 4
layout (RoPE, RMSNorm, SwiGLU, no biases; context 1024) are each trained on exactly the compute budget, at two
budgets, and scored on the FineWeb-Edu yardstick. At each budget, bits per byte against log(parameters) is fitted with
a parabola, whose lowest point is the best size for that budget. The two best sizes give how the best size grows with
compute, which is then followed out to the stage 6 budget (about two days).

Compute per token is 6 x parameters (forward and backward through every weight; the embedding is tied to the output
layer, so it counts once, as the output layer) plus 6 x layers x context x width for attention.

    python scripts/size_study.py run            # every run not yet scored, smallest budget first
    python scripts/size_study.py run b1-42m     # one run
    python scripts/size_study.py table          # results/stage-05/size-table.md and size-summary.json

Each run trains into checkpoints/stage-05/size/<name>/ and is scored with scripts/evaluate.py, whose JSON goes to
results/stage-05/eval-<name>.json. Run it under `caffeinate -dims`.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data", "shards", "fineweb-edu")
CKPT = os.path.join(ROOT, "checkpoints", "stage-05", "size")
OUT = os.path.join(ROOT, "results", "stage-05")

VOCAB, CONTEXT = 32768, 1024
BATCH, ACCUM = 16, 2  # 32 sequences, 32,768 tokens per optimizer step
TOKENS_PER_STEP = BATCH * ACCUM * CONTEXT

# name -> (layers, width, heads, learning rate). Smaller models take a larger learning rate, as in GPT-3's table.
SIZES = {
    "12m": (4, 256, 4, 1.2e-3),
    "23m": (6, 384, 6, 1e-3),
    "42m": (8, 512, 8, 8e-4),
    "70m": (10, 640, 10, 7e-4),
}


def flops_per_token(layers, width):
    return 6 * params(layers, width) + 6 * layers * CONTEXT * width


def params(layers, width):
    """Parameters of the Llama-layout model with a tied embedding (checked against GPT.num_params in the tests)."""
    hidden = swiglu_hidden(width)
    per_layer = 4 * width * width + 3 * width * hidden + 2 * width
    return VOCAB * width + layers * per_layer + width


def swiglu_hidden(width):
    from myllm.model import swiglu_hidden as hidden
    return hidden(width)


# B1 is what a 110M model (the size of GPT-2 small) trains in about an hour at 13,500 tokens a second, stage 2's
# measurement; B0 is a quarter of it. At budgets this small the best size is well under 110M, so the four sizes
# stop at 70M.
B1 = 48_600_000 * flops_per_token(12, 768)
BUDGETS = {"b0": B1 / 4, "b1": B1}
RUNS = {f"{b}-{s}": (b, s) for b in BUDGETS for s in SIZES}


def steps_for(budget, size):
    layers, width, _, _ = SIZES[size]
    return max(1, round(BUDGETS[budget] / flops_per_token(layers, width) / TOKENS_PER_STEP))


def args_for(name):
    budget, size = RUNS[name]
    layers, width, heads, lr = SIZES[size]
    steps = steps_for(budget, size)
    return ["--llama", "--layers", str(layers), "--width", str(width), "--heads", str(heads), "--context",
            str(CONTEXT), "--dropout", "0", "--batch-size", str(BATCH), "--grad-accum", str(ACCUM), "--max-steps",
            str(steps), "--lr", str(lr), "--warmup", str(max(10, steps // 20)), "--schedule", "wsd",
            "--decay-steps", str(max(1, steps // 5)), "--eval-interval", str(max(50, steps // 10)), "--eval-iters",
            "10", "--save-every", "100", "--seed", "1", "--bf16"]


def score(name):
    path = os.path.join(OUT, f"eval-{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def run(name):
    if score(name) is not None:
        print(f"{name}: already scored, skipping")
        return
    out_dir = os.path.join(CKPT, name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    shutil.copy(os.path.join(DATA, "tokenizer.json"), out_dir)
    cmd = [sys.executable, "-u", os.path.join(ROOT, "train.py"), "--data-dir", DATA,
           "--out", os.path.join(out_dir, "model.pt"), *args_for(name)]
    if os.path.exists(os.path.join(out_dir, "model.state.pt")):
        cmd.append("--resume")
    budget, size = RUNS[name]
    print(f"{name}: {size} at budget {budget}, {steps_for(budget, size)} steps", flush=True)
    t0 = time.time()
    with open(os.path.join(OUT, "logs", f"{name}.log"), "a") as log:
        log.write(f"$ {' '.join(cmd[1:])}\n")
        log.flush()
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    seconds = round(time.time() - t0)
    # Score the weights after the last step, so every run is measured after exactly its budget.
    shutil.copy(os.path.join(out_dir, "model.final.pt"), os.path.join(out_dir, "model.pt"))
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py"), out_dir, "--out", OUT],
                   check=True, cwd=ROOT)
    with open(os.path.join(out_dir, "run.json")) as f:
        started = json.load(f)
    e = score(name)
    e["train_seconds"] = seconds
    e["spikes"] = started.get("spikes", [])
    with open(os.path.join(OUT, f"eval-{name}.json"), "w") as f:
        json.dump(e, f, indent=1)


def fit_parabola(xs, ys):
    """Least-squares y = a x^2 + b x + c; returns (a, b, c)."""
    import numpy as np
    return tuple(float(v) for v in np.polyfit(xs, ys, 2))


def summary():
    out = {"budgets": {b: f"{c:.3g}" for b, c in BUDGETS.items()}, "tokens_per_step": TOKENS_PER_STEP, "runs": {},
           "best": {}}
    for name, (budget, size) in RUNS.items():
        e = score(name)
        if e is None:
            continue
        layers, width, _, _ = SIZES[size]
        steps = steps_for(budget, size)
        out["runs"][name] = {"budget": budget, "size": size, "parameters": e["parameters"], "steps": steps,
                             "tokens": steps * TOKENS_PER_STEP,
                             "tokens_per_parameter": round(steps * TOKENS_PER_STEP / e["parameters"], 1),
                             "bits_per_byte": e["bits_per_byte"]["fineweb-edu"],
                             "train_minutes": round(e.get("train_seconds", 0) / 60, 1), "spikes": len(e.get("spikes", []))}
    for budget in BUDGETS:
        rows = [r for r in out["runs"].values() if r["budget"] == budget]
        if len(rows) < 3:
            continue
        xs = [math.log(r["parameters"]) for r in rows]
        a, b, c = fit_parabola(xs, [r["bits_per_byte"] for r in rows])
        best = {"fit": [a, b, c], "lowest_measured": min(rows, key=lambda r: r["bits_per_byte"])["size"]}
        if a > 0:
            n = math.exp(-b / (2 * a))
            best["parameters"] = round(n)
            best["inside_range"] = min(xs) <= math.log(n) <= max(xs)
            best["tokens_per_parameter"] = round(BUDGETS[budget] / (6 * n) / n, 1)  # ignoring attention
        out["best"][budget] = best
    if all(out["best"].get(b, {}).get("parameters") for b in BUDGETS):
        n0, n1 = out["best"]["b0"]["parameters"], out["best"]["b1"]["parameters"]
        slope = math.log(n1 / n0) / math.log(BUDGETS["b1"] / BUDGETS["b0"])
        out["exponent"] = round(slope, 3)
    return out


def table(s):
    lines = [f"Bits per byte on the FineWeb-Edu yardstick set (lower is better). Llama layout without GQA, context "
             f"{CONTEXT}, {TOKENS_PER_STEP:,} tokens per step, weights after the last step. Budgets: "
             + ", ".join(f"{b} = {c} FLOPs" for b, c in s["budgets"].items()) + ".", "",
             "| Run | Parameters | Tokens | Tokens per parameter | FineWeb-Edu | Minutes |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, r in s["runs"].items():
        lines.append(f"| {name} | {r['parameters'] / 1e6:.1f}M | {r['tokens'] / 1e6:.0f}M | "
                     f"{r['tokens_per_parameter']} | {r['bits_per_byte']:.4f} | {r['train_minutes']} |")
    for budget, best in s["best"].items():
        if "parameters" in best:
            lines += ["", f"{budget}: best size from the fit {best['parameters'] / 1e6:.0f}M "
                          f"({'inside' if best['inside_range'] else 'outside'} the measured range), about "
                          f"{best['tokens_per_parameter']} tokens per parameter; lowest measured: "
                          f"{best['lowest_measured']}."]
        else:
            lines += ["", f"{budget}: the fit has no lowest point; lowest measured: {best['lowest_measured']}."]
    if "exponent" in s:
        lines += ["", f"The best size grows as compute to the power {s['exponent']} between the two budgets."]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("names", nargs="*")
    sub.add_parser("table")
    sub.add_parser("plan")
    args = p.parse_args()
    if args.cmd == "plan":
        for name, (budget, size) in RUNS.items():
            layers, width, _, _ = SIZES[size]
            steps = steps_for(budget, size)
            print(f"{name}: {params(layers, width) / 1e6:.1f}M parameters, {steps} steps, "
                  f"{steps * TOKENS_PER_STEP / 1e6:.0f}M tokens")
        return
    if args.cmd == "run":
        for name in args.names or list(RUNS):
            run(name)
    s = summary()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "size-summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    with open(os.path.join(OUT, "size-table.md"), "w") as f:
        f.write(table(s))
    print(table(s))


if __name__ == "__main__":
    main()
