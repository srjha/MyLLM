"""Stage 5: check that a run killed without warning carries on as if nothing had happened.

Runs the same short training three times with the stage 6 shape: twice straight through, and once killed with
SIGKILL (no chance to save or clean up) partway and then resumed with --resume. The two straight runs show how much
the GPU alone makes runs differ (it may add numbers up in a different order each time); the resumed run should differ
from the first straight run by no more than that.

    python scripts/resume_check.py --steps 200 --kill-after 130
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def losses(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "loss" in r and not r.get("spike") and not r.get("eval"):
                out[r["step"]] = r["loss"]  # a resumed run repeats some steps; the later line wins
    return out


def last_step(path):
    if not os.path.exists(path):
        return -1
    with open(path) as f:
        steps = [json.loads(line).get("step", -1) for line in f if line.strip()]
    return max(steps, default=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--kill-after", type=int, default=130, help="kill once this many steps are logged")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--out", default=os.path.join(ROOT, "checkpoints", "stage-05", "resume-check"))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data", "shards", "fineweb-edu"))
    args = p.parse_args()

    common = [sys.executable, "-u", os.path.join(ROOT, "train.py"), "--data-dir", args.data_dir, "--llama",
              "--layers", "12", "--width", "768", "--heads", "12", "--context", "1024", "--dropout", "0",
              "--batch-size", "8", "--grad-accum", "2", "--max-steps", str(args.steps), "--lr", "6e-4",
              "--warmup", "20", "--schedule", "wsd", "--decay-steps", "40", "--eval-interval", "100",
              "--eval-iters", "5", "--save-every", str(args.save_every), "--seed", "1", "--bf16"]
    shutil.rmtree(args.out, ignore_errors=True)
    straight, again, broken = (os.path.join(args.out, n) for n in ("straight", "again", "broken"))

    for folder in (straight, again):
        t0 = time.time()
        subprocess.run(common + ["--out", os.path.join(folder, "model.pt")], check=True)
        print(f"straight run: {time.time() - t0:.0f}s", flush=True)

    metrics = os.path.join(broken, "metrics.jsonl")
    proc = subprocess.Popen(common + ["--out", os.path.join(broken, "model.pt")])
    while proc.poll() is None and last_step(metrics) < args.kill_after:
        time.sleep(0.5)
    if proc.poll() is not None:
        raise SystemExit("the run finished before it could be killed")
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    killed_at = last_step(metrics)
    saved = torch.load(os.path.join(broken, "model.state.pt"), map_location="cpu", weights_only=False)["step"]
    best_at_kill = torch.load(os.path.join(broken, "model.state.pt"), map_location="cpu", weights_only=False)["best_val"]
    print(f"killed after step {killed_at}; last save at step {saved}", flush=True)
    subprocess.run(common + ["--out", os.path.join(broken, "model.pt"), "--resume"], check=True)

    after = list(range(saved, args.steps))

    def compare(x, y):
        a, b = losses(os.path.join(x, "metrics.jsonl")), losses(os.path.join(y, "metrics.jsonl"))
        diffs = [abs(a[s] - b[s]) for s in after]
        wa = torch.load(os.path.join(x, "model.final.pt"), map_location="cpu", weights_only=False)["model"]
        wb = torch.load(os.path.join(y, "model.final.pt"), map_location="cpu", weights_only=False)["model"]
        return {"max_loss_difference": round(max(diffs), 6), "mean_loss_difference": round(sum(diffs) / len(diffs), 6),
                "identical_losses": sum(d == 0 for d in diffs),
                "max_weight_difference": max((wa[k].float() - wb[k].float()).abs().max().item() for k in wa)}

    run = json.load(open(os.path.join(broken, "run.json")))
    result = {
        "steps": args.steps, "killed_after_step": killed_at, "resumed_from_step": saved,
        "steps_repeated": killed_at + 1 - saved, "steps_compared": len(after), "final_status": run["status"],
        "best_val_saved_at_kill": round(best_at_kill, 4),
        "straight_vs_straight": compare(straight, again), "straight_vs_resumed": compare(straight, broken),
    }
    print(json.dumps(result, indent=1))
    os.makedirs(os.path.join(ROOT, "results", "stage-05"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "stage-05", "resume-check.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
