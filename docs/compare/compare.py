"""Run the same job with MyLLM in Python, C, Rust and JavaScript, and collect the numbers for docs/compare.

The three other versions live next to this repository (../MyLLM-c, ../MyLLM-rust, ../MyLLM-js). Run from the root of
this repository with its virtual environment:

    python docs/compare/compare.py                 # everything (about 10 minutes)
    python docs/compare/compare.py --steps 200     # a quicker run

It needs macOS (peak memory comes from /usr/bin/time -l). At the end it runs `make clean` and `cargo clean` and
rebuilds the C and Rust versions, to time their builds. It writes docs/compare/results.json. The job: Tiny Shakespeare, a 512-token vocabulary, the tiny preset (4 layers,
4 heads, width 128, context 128), batch 32, 1,000 steps of the cosine schedule, seed 1337.
"""

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARENT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)

from myllm import BPETokenizer  # noqa: E402
from myllm.model import GPT, GPTConfig  # noqa: E402

PY = sys.executable
BATCH = 32
DOC_QUOTES = ('"' * 3, "'" * 3)
PORTS = {
    "c": {"dir": os.path.join(PARENT, "MyLLM-c"), "bin": ["./myllm"]},
    "rust": {"dir": os.path.join(PARENT, "MyLLM-rust"), "bin": ["./target/release/myllm"]},
    "javascript": {"dir": os.path.join(PARENT, "MyLLM-js"), "bin": ["node", "bin/myllm.js"]},
}
# Python on the CPU: train.py picks the GPU when there is one, so its device choice is replaced first.
PY_CPU = [PY, "-c", "import sys, runpy; sys.path.insert(0, '.'); import myllm.trainer as t; t.pick_device = lambda: 'cpu'; "
          "sys.argv = ['train.py'] + sys.argv[1:]; runpy.run_path('train.py', run_name='__main__')"]


def timed(cmd, cwd):
    """Run under /usr/bin/time -l: returns (stdout + stderr, seconds, peak memory in MB)."""
    t0 = time.time()
    p = subprocess.run(["/usr/bin/time", "-l", *cmd], cwd=cwd, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{p.stdout}\n{p.stderr}")
    m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
    return p.stdout + p.stderr, dt, (int(m.group(1)) / 2**20 if m else None)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    meta = header.pop("__metadata__", {})
    dtypes = {"F32": "<f4", "I32": "<i4", "I64": "<i8", "U16": "<u2"}
    return {k: np.frombuffer(data[v["data_offsets"][0]:v["data_offsets"][1]], dtype=dtypes[v["dtype"]]).reshape(v["shape"])
            for k, v in header.items()}, meta


def lines_of_code(paths, skip=()):
    """Non-blank lines, leaving out comment-only lines and Python docstrings (C's #include and #pragma count)."""
    total = 0
    for base in paths:
        files = [base] if os.path.isfile(base) else [os.path.join(d, f) for d, _, fs in os.walk(base) for f in fs]
        for f in files:
            if any(s in f for s in skip) or not f.endswith((".py", ".c", ".h", ".rs", ".js", ".sh")):
                continue
            hash_comments = f.endswith((".py", ".sh"))
            in_doc = False
            for line in open(f, encoding="utf-8"):
                s = line.strip()
                if f.endswith(".py") and (in_doc or s.startswith(DOC_QUOTES)):
                    quotes = sum(s.count(q) for q in DOC_QUOTES)
                    in_doc = (quotes % 2 == 0) if in_doc else (quotes == 1)
                    continue
                if not s or s.startswith(("//", "/*", "*")) or (hash_comments and s.startswith("#")):
                    continue
                total += 1
    return total


def step_stats(metrics_path):
    times, final_val = [], None
    for line in open(metrics_path):
        r = json.loads(line)
        if "step_time" in r:
            times.append(r["step_time"])
        if r.get("eval"):
            final_val = r["val"]
    if len(times) > 10:
        times = times[5:]  # leave out the first steps (allocation, warm-up of the JIT)
    return statistics.median(times), final_val


def python_eval(path, data_dir, iters=50, batch=32):
    """Score a checkpoint (any version's) on the same 50 validation batches, to show they all load in Python."""
    if path.endswith(".safetensors"):
        tensors, meta = read_safetensors(path)
        cfg = GPTConfig(**json.loads(meta["config"]))
        model = GPT(cfg)
        state = {k: torch.from_numpy(v.copy()) for k, v in tensors.items()}
        state["head.weight"] = state["tok_emb.weight"]
        model.load_state_dict(state)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = GPT(GPTConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
    model.eval()
    val = np.fromfile(os.path.join(data_dir, "val.bin"), dtype=np.uint16)
    g = torch.Generator().manual_seed(0)
    T = model.cfg.block_size
    losses = []
    with torch.no_grad():
        for _ in range(iters):
            ix = torch.randint(len(val) - T - 1, (batch,), generator=g)
            x = torch.stack([torch.from_numpy(val[i:i + T].astype(np.int64)) for i in ix])
            y = torch.stack([torch.from_numpy(val[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
            losses.append(model(x, y)[1].item())
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--gen-tokens", type=int, default=500)
    args = p.parse_args()
    work = tempfile.mkdtemp(prefix="myllm-compare-")
    data = os.path.join(work, "data")
    results = {"steps": args.steps, "machine": f"{platform.machine()}, {os.cpu_count()} cores",
               "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M"), "runs": {}}
    train_args = ["--data-dir", data, "--preset", "tiny", "--max-steps", str(args.steps), "--eval-interval", "250",
                  "--eval-iters", "20", "--seed", "1337"]

    # 1. tokenizer: the same corpus and vocabulary everywhere; every version must produce the same files
    print("tokenizers", flush=True)
    corpus = os.path.join(PORTS["c"]["dir"], "data", "input.txt")
    if not os.path.exists(corpus):
        subprocess.run(PORTS["c"]["bin"] + ["prepare", "--out-dir", "data"], cwd=PORTS["c"]["dir"], check=True)
    text = open(corpus, encoding="utf-8").read()
    t0 = time.time()
    tok = BPETokenizer()
    tok.train(text, 512)
    t1 = time.time()
    ids = tok.encode(text)
    t2 = time.time()
    results["runs"]["python"] = {"tokenizer_train_s": t1 - t0, "encode_s": t2 - t1}
    reference = None
    for name, port in PORTS.items():
        out_dir = os.path.join(work, f"data-{name}")
        log, _, _ = timed(port["bin"] + ["prepare", "--input", corpus, "--out-dir", out_dir, "--vocab-size", "512"], port["dir"])
        m = re.search(r"tokenizer training ([\d.]+) s, encoding ([\d.]+) s", log)
        if not m:
            raise SystemExit(f"{name} prepare printed no timings:\n{log}")
        results["runs"][name] = {"tokenizer_train_s": float(m.group(1)), "encode_s": float(m.group(2))}
        files = [open(os.path.join(out_dir, f), "rb").read() for f in ("tokenizer.json", "train.bin", "val.bin")]
        if reference is None:
            reference = files
            shutil.copytree(out_dir, data)
        results["runs"][name]["same_data_as_c"] = files == reference
    py_ids = np.concatenate([np.fromfile(os.path.join(data, f), dtype=np.uint16) for f in ("train.bin", "val.bin")])
    results["runs"]["python"]["same_data_as_c"] = bool(len(py_ids) == len(ids) and (py_ids == np.array(ids)).all())

    # 2. training
    jobs = [(n, PORTS[n]["bin"] + ["train"], PORTS[n]["dir"]) for n in ("c", "rust", "javascript")] + [
        ("python", PY_CPU, ROOT), ("python-gpu", [PY, "train.py"], ROOT)]
    for name, cmd, cwd in jobs:
        print(f"training: {name}", flush=True)
        is_py = name.startswith("python")
        out = os.path.join(work, name, "model.pt" if is_py else "model.safetensors")
        log, wall, rss = timed(cmd + train_args + ["--batch-size", str(BATCH), "--out", out], cwd)
        r = results["runs"].setdefault(name, {})
        r.update({"train_wall_s": wall, "peak_mb": rss, "checkpoint": out})
        metrics = os.path.join(os.path.dirname(out), "metrics.jsonl")
        if os.path.exists(metrics):
            median, final_val = step_stats(metrics)
        else:  # train.py before stage 5 wrote no metrics: use the whole run, and the last "val" it printed
            median = wall / args.steps
            final_val = float(re.findall(r"val ([\d.]+)", log)[-1])
        r.update({"step_ms": median * 1000, "tokens_per_s": BATCH * 128 / median, "final_val": final_val})
        run_json = os.path.join(os.path.dirname(out), "run.json")
        r["device"] = json.load(open(run_json))["device"] if os.path.exists(run_json) else ("mps" if name == "python-gpu" else "cpu")

    # 3. every checkpoint scored by Python on the same batches
    for name in ("c", "rust", "javascript", "python", "python-gpu"):
        ck = results["runs"][name]["checkpoint"]
        results["runs"][name]["python_scores_checkpoint"] = python_eval(ck, data)

    # 4. sampling speed
    for name, port in PORTS.items():
        print(f"generation: {name}", flush=True)
        cmd = port["bin"] + ["generate", "--model", results["runs"][name]["checkpoint"], "--data-dir", data, "--prompt",
                             "ROMEO:", "--max-new-tokens", str(args.gen_tokens), "--seed", "1", "--quiet"]
        log, _, _ = timed(cmd, port["dir"])
        results["runs"][name]["generate_tokens_per_s"] = float(re.search(r"([\d.]+) tokens/s", log).group(1))
    gpu = results["runs"]["python-gpu"]["device"]
    for name, device in (("python", "cpu"), ("python-gpu", gpu)):
        ck = torch.load(results["runs"][name]["checkpoint"], map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        idx = torch.tensor([tok.encode("ROMEO:")], device=device)
        model.generate(idx, 20, temperature=0.8, top_k=50)  # warm up
        t0 = time.time()
        model.generate(idx, args.gen_tokens, temperature=0.8, top_k=50)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        results["runs"][name]["generate_tokens_per_s"] = args.gen_tokens / (time.time() - t0)

    # 5. code and builds
    c, rs, js = PORTS["c"]["dir"], PORTS["rust"]["dir"], PORTS["javascript"]["dir"]
    py_src = [os.path.join(ROOT, f) for f in ("myllm/tokenizer.py", "myllm/model.py", "myllm/trainer.py", "train.py",
                                              "prepare_data.py", "generate.py")]
    results["runs"]["python"]["source_lines"] = lines_of_code(py_src)
    results["runs"]["c"]["source_lines"] = lines_of_code([os.path.join(c, "src")], skip=("charclass",))
    results["runs"]["rust"]["source_lines"] = lines_of_code([os.path.join(rs, "src")], skip=("charclass",))
    results["runs"]["javascript"]["source_lines"] = lines_of_code([os.path.join(js, "src"), os.path.join(js, "bin")], skip=("charclass",))
    for name, d in (("c", os.path.join(c, "tests")), ("rust", os.path.join(rs, "tests")), ("javascript", os.path.join(js, "tests"))):
        results["runs"][name]["test_lines"] = lines_of_code([d])
    print("builds", flush=True)
    subprocess.run(["make", "clean"], cwd=c, capture_output=True, check=True)
    _, results["runs"]["c"]["build_s"], _ = timed(["make", "myllm"], c)
    results["runs"]["c"]["binary_kb"] = os.path.getsize(os.path.join(c, "myllm")) / 1024
    subprocess.run(["cargo", "clean"], cwd=rs, capture_output=True, check=True)
    _, results["runs"]["rust"]["build_s"], _ = timed(["cargo", "build", "--release"], rs)
    results["runs"]["rust"]["binary_kb"] = os.path.getsize(os.path.join(rs, "target/release/myllm")) / 1024
    results["runs"]["javascript"]["source_kb"] = sum(
        os.path.getsize(os.path.join(dp, f)) for d in ("src", "bin") for dp, _, fs in os.walk(os.path.join(js, d)) for f in fs) / 1024
    torch_dir = os.path.dirname(torch.__file__)
    results["runs"]["python"]["torch_mb"] = sum(
        os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(torch_dir) for f in fs) / 2**20
    for r in results["runs"].values():
        r.pop("checkpoint", None)
    out = os.path.join(ROOT, "docs", "compare", "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    shutil.rmtree(work)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
