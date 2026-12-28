"""Stage 4: train the `small` shape once per architecture change, on the same tokens, and compare bits per byte.

Every run: 6 layers, width 384, context 256, 200M tokens of FineWeb-Edu (24,414 steps of 32 x 256), the same
schedule, bf16, no dropout (no text is seen twice). The baseline is run with 3 seeds to measure the noise; each
change is run once with seed 1, so it sees exactly the baseline's seed-1 batches.

A change counts as better (or worse) if it moves FineWeb-Edu bits per byte by more than twice the baseline's seed
spread (max - min), compared with the baseline of the same seed. --rule strict keeps only the better ones (the plan's
rule); --rule simpler also keeps no-bias, RMSNorm and GQA when they are no worse, since they remove or shrink something.

    python scripts/arch_sweep.py run baseline-s1 baseline-s2 baseline-s3 rope rmsnorm swiglu no-bias gqa
    python scripts/arch_sweep.py run winners llama llama-s2 winners-no-gqa   # after the single changes
    python scripts/arch_sweep.py table                 # writes results/stage-04/table.md and summary.json

Each run trains with train.py into checkpoints/stage-04/<name>/, then scores it with scripts/evaluate.py, whose
JSON goes to results/stage-04/eval-<name>.json; the training log goes to results/stage-04/logs/<name>.log.
Run it under `caffeinate -dims` so the Mac doesn't sleep.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "shards", "fineweb-edu")
CKPT = os.path.join(ROOT, "checkpoints", "stage-04")
OUT = os.path.join(ROOT, "results", "stage-04")

TOKENS = 200_000_000
BATCH, CONTEXT = 32, 256
STEPS = TOKENS // (BATCH * CONTEXT)  # 24,414
COMMON = ["--preset", "small", "--dropout", "0", "--batch-size", str(BATCH), "--max-steps", str(STEPS),
          "--lr", "1e-3", "--warmup", "500", "--eval-interval", "1000", "--eval-iters", "20", "--bf16"]

# name -> (seed, architecture flags). Single changes use seed 1, like baseline-s1.
CHANGES = {
    "rope": ["--pos", "rope"],
    "rmsnorm": ["--norm", "rmsnorm"],
    "swiglu": ["--mlp", "swiglu"],
    "no-bias": ["--no-bias"],
    "gqa": ["--kv-heads", "2"],
}
LLAMA = CHANGES["rope"] + CHANGES["rmsnorm"] + CHANGES["swiglu"] + CHANGES["no-bias"]
RUNS = {f"baseline-s{s}": (s, []) for s in (1, 2, 3)}
RUNS.update({name: (1, flags) for name, flags in CHANGES.items()})
RUNS["llama"] = (1, LLAMA)
RUNS["llama-s2"] = (2, LLAMA)
# Added after the winners run (rope, rmsnorm, no-bias, gqa) kept less of RoPE's gain than RoPE alone: the same
# without grouped-query attention, to see whether the fewer key/value heads are what cost it.
RUNS["winners-no-gqa"] = (1, CHANGES["rope"] + CHANGES["rmsnorm"] + CHANGES["no-bias"])


# Which single changes are kept. "strict" is the plan's rule: kept only if it beats the noise. "simpler" also keeps
# changes that remove or shrink something (no bias, RMSNorm, fewer key/value heads) when they are no worse than the
# noise, since then they cost nothing.
SIMPLER = ("rmsnorm", "no-bias", "gqa")
RULE = "simpler"  # the owner's choice, 2026-12-28


def score(name):
    path = os.path.join(OUT, f"eval-{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def bpb(name):
    e = score(name)
    return e["bits_per_byte"]["fineweb-edu"] if e else None


def seed_of(name):
    return RUNS[name][0] if name in RUNS else 1


def summary(rule=None):
    """Numbers for every scored run. Each run is compared with the baseline of its own seed, so it saw the same
    batches. Thresholds and verdicts only appear once all 3 baselines are scored."""
    rule = rule or RULE
    base = {s: bpb(f"baseline-s{s}") for s in (1, 2, 3)}
    base = {s: b for s, b in base.items() if b is not None}
    out = {"tokens": TOKENS, "steps": STEPS, "rule": rule, "baseline": base, "runs": {}}
    complete = len(base) == 3
    if complete:
        out["spread"] = round(max(base.values()) - min(base.values()), 4)
        out["threshold"] = round(2 * out["spread"], 4)
    for name in [*RUNS, "winners"]:
        e = score(name)
        if e is None or name.startswith("baseline"):
            continue
        r = {"seed": seed_of(name), "bits_per_byte": e["bits_per_byte"], "parameters": e["parameters"],
             "next_word_accuracy": e["next_word_accuracy"]}
        ref = base.get(seed_of(name))
        if ref is not None:
            r["change"] = round(e["bits_per_byte"]["fineweb-edu"] - ref, 4)
        if complete and name in CHANGES:
            gain = -r["change"]
            r["verdict"] = "better" if gain > out["threshold"] else "worse" if -gain > out["threshold"] else "same"
            r["kept"] = r["verdict"] == "better" or (rule == "simpler" and name in SIMPLER and r["verdict"] == "same")
        out["runs"][name] = r
    out["all_changes_scored"] = complete and all(n in out["runs"] for n in CHANGES)
    out["winners"] = [n for n in CHANGES if out["runs"].get(n, {}).get("kept")]
    return out


def winners_flags(s):
    return [f for w in s["winners"] for f in CHANGES[w]]


def read_meta(name):
    try:
        with open(os.path.join(CKPT, name, "meta.json")) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def write_meta(name, **fields):
    meta = {**read_meta(name), **fields}
    with open(os.path.join(CKPT, name, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def plan(name, s):
    """(seed, flags) to train, or a reason not to train."""
    if name != "winners":
        return RUNS[name]
    if not s["all_changes_scored"]:
        return "the winners are only known once all 3 baselines and every single change are scored"
    flags = winners_flags(s)
    if len(s["winners"]) < 2:
        return f"{len(s['winners'])} change(s) kept, so there is nothing to combine: the single run is the answer"
    if sorted(flags) == sorted(LLAMA):
        return "the winners are the Llama layout, which the llama run already measures"
    return 1, flags


def final_weights(name):
    """Score the weights after the last step, not the best on the noisy validation estimate, so every run is
    measured after exactly the same number of tokens."""
    import torch
    out_dir = os.path.join(CKPT, name)
    state = torch.load(os.path.join(out_dir, "model.state.pt"), map_location="cpu", weights_only=False)
    if state["step"] != STEPS:
        raise RuntimeError(f"{name}: the saved state is at step {state['step']}, not {STEPS}")
    torch.save({"model": state["model"], "config": state["config"]}, os.path.join(out_dir, "model.pt"))


def run(name):
    s = summary()
    todo = plan(name, s)
    if isinstance(todo, str):
        print(f"{name}: {todo}")
        return
    seed, flags = todo
    if score(name) is not None and read_meta(name).get("flags", flags) == flags:
        print(f"{name}: already scored, skipping")
        return
    out_dir = os.path.join(CKPT, name)
    if read_meta(name).get("flags", flags) != flags:  # a winners run for a set that has since changed
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    shutil.copy(os.path.join(DATA, "tokenizer.json"), out_dir)
    cmd = [sys.executable, "-u", os.path.join(ROOT, "train.py"), "--data-dir", DATA,
           "--out", os.path.join(out_dir, "model.pt"), "--seed", str(seed), *COMMON, *flags]
    if os.path.exists(os.path.join(out_dir, "model.state.pt")):
        cmd.append("--resume")  # an interrupted run continues where it stopped
    print(f"{name}: {' '.join(flags) or '(GPT-2 layout)'}, seed {seed}", flush=True)
    write_meta(name, source="stage 3 FineWeb-Edu shards (data/shards/fineweb-edu)", preset="small", seed=seed,
               flags=flags, steps=STEPS, batch_size=BATCH, context=CONTEXT, tokens=STEPS * BATCH * CONTEXT,
               amp="bf16")
    t0 = time.time()
    try:
        with open(os.path.join(OUT, "logs", f"{name}.log"), "a") as log:
            log.write(f"$ {' '.join(cmd[1:])}\n")
            log.flush()
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    finally:  # an interrupted run's time still counts
        write_meta(name, train_seconds=round(time.time() - t0) + read_meta(name).get("train_seconds", 0))
    final_weights(name)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py"), out_dir, "--out", OUT],
                   check=True, cwd=ROOT)


def table(s):
    lines = [f"Bits per byte on the FineWeb-Edu yardstick set (lower is better), `small` shape, "
             f"{STEPS * BATCH * CONTEXT:,} tokens each, weights after the last step.", ""]
    if "spread" in s:
        lines.append(f"Baseline seeds 1, 2, 3: {', '.join(f'{b:.4f}' for b in s['baseline'].values())}. Spread "
                     f"{s['spread']:.4f}, so a change has to move bits per byte by more than {s['threshold']:.4f} "
                     f"to count. Rule: {s['rule']}.")
        lines.append("")
    lines += ["Each run is compared with the baseline of the same seed, so both saw the same batches.", "",
              "| Run | Seed | Parameters | FineWeb-Edu | Change | Verdict | Kept | TinyStories | Shakespeare | "
              "Next word |",
              "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |"]
    for name in [*RUNS, "winners"]:
        e = score(name)
        if e is None:
            continue
        b = e["bits_per_byte"]
        r = s["runs"].get(name, {})
        change = f"{r['change']:+.4f}" if "change" in r else ""
        kept = {True: "yes", False: "no"}.get(r.get("kept"), "")
        lines.append(f"| {name} | {seed_of(name)} | {e['parameters'] / 1e6:.2f}M | {b['fineweb-edu']:.4f} | "
                     f"{change} | {r.get('verdict', '')} | {kept} | {b['tinystories']:.4f} | "
                     f"{b['shakespeare']:.4f} | {e['next_word_accuracy']:.1%} |")
    return "\n".join(lines) + "\n"


def write_table():
    s = summary()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    with open(os.path.join(OUT, "table.md"), "w") as f:
        f.write(table(s))
    print(table(s))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("names", nargs="+", choices=[*RUNS, "winners"])
    r.add_argument("--smoke", metavar="DIR", help="a quick check: 30 steps, checkpoints and results under DIR")
    t = sub.add_parser("table")
    for p in (r, t):
        p.add_argument("--rule", choices=["strict", "simpler"], default="simpler", help="which changes are kept")
    args = ap.parse_args()
    global RULE, CKPT, OUT, STEPS
    RULE = args.rule
    if getattr(args, "smoke", None):
        CKPT, OUT = os.path.join(args.smoke, "checkpoints"), os.path.join(args.smoke, "results")
        STEPS = 30
        COMMON[COMMON.index("--max-steps") + 1] = "30"
        COMMON[COMMON.index("--eval-interval") + 1] = "10"
        COMMON[COMMON.index("--warmup") + 1] = "5"
    failed = []
    if args.cmd == "run":
        for name in args.names:
            try:
                run(name)
            except (subprocess.CalledProcessError, RuntimeError) as e:  # go on with the queue; report at the end
                print(f"{name}: FAILED ({e}); see results/stage-04/logs/{name}.log", flush=True)
                failed.append(name)
    write_table()
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
