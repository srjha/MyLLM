"""The yardstick: score one or more trained models on the frozen evaluation sets in data/eval/.

Reports, for each model:
  bits per byte on each set   the main number. Loss is summed over every predicted token and divided by the bytes
                              those tokens cover, so models with different tokenizers can be compared.
  next-word accuracy          1,500 four-choice questions on the unseen end of Tiny Shakespeare (as in the blog's
                              next-word game), next to a word-pair baseline: the option that most often follows the
                              previous word in the training text.
  samples                     10 fixed prompts with a fixed seed, saved so they can be compared over time.

Run: python scripts/evaluate.py checkpoints/stage-01-tiny [more model dirs] [--out results/stage-02]
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from myllm.pipeline import load_model  # noqa: E402
from myllm.trainer import pick_device  # noqa: E402

EVAL_DIR = os.path.join(ROOT, "data", "eval")
SETS = ("fineweb-edu", "tinystories", "shakespeare")
QUESTIONS = 1500
PROMPTS = [
    "ROMEO:\n", "First Citizen:\nBefore we proceed", "Once upon a time, there was a little",
    "The cat sat on the", "The history of science shows that", "In this lesson, students will learn",
    "Water boils at", "The best way to learn a new language is", "KING HENRY:\nNow, lords,", "She opened the door and",
]


def check_sums():
    """Stop if an evaluation set differs from the one recorded when it was made."""
    with open(os.path.join(EVAL_DIR, "SHA256SUMS.json")) as f:
        sums = json.load(f)
    for name in SETS:
        with open(os.path.join(EVAL_DIR, name + ".jsonl"), "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != sums[name]:
                raise SystemExit(f"data/eval/{name}.jsonl has changed; rebuild it with scripts/make_eval_sets.py")
    return sums


def read_set(name):
    with open(os.path.join(EVAL_DIR, name + ".jsonl"), encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def make_windows(ids, block, stride):
    """(inputs, targets, n): the last n targets of each window are scored, so every token after the first is
    scored exactly once."""
    out, scored_to = [], 1
    for start in range(0, max(1, len(ids) - 1), stride):
        end = min(start + block, len(ids) - 1)
        new = end + 1 - scored_to
        if new > 0:
            out.append((ids[start:end], ids[start + 1:end + 1], new))
            scored_to = end + 1
        if end == len(ids) - 1:
            break
    return out


@torch.no_grad()
def bits_per_byte(model, tok, texts, device, batch_size=32):
    """Sliding windows of block_size with half-window overlap; each token is scored once, with as much context as
    the window allows. The first token of each document has no context and is not scored."""
    block = model.cfg.block_size
    stride = max(1, block // 2)
    token_bytes = torch.tensor([len(tok.vocab.get(i, b"")) for i in range(model.cfg.vocab_size)], dtype=torch.float64)
    windows = [w for text in texts for w in make_windows(tok.encode(text), block, stride)]
    nll, nbytes = 0.0, 0.0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        width = max(len(x) for x, _, _ in chunk)
        x = torch.zeros(len(chunk), width, dtype=torch.long)
        y = torch.zeros(len(chunk), width, dtype=torch.long)
        mask = torch.zeros(len(chunk), width, dtype=torch.bool)
        for r, (xi, yi, new) in enumerate(chunk):
            x[r, :len(xi)] = torch.tensor(xi)
            y[r, :len(yi)] = torch.tensor(yi)
            mask[r, len(yi) - new:len(yi)] = True
        logits, _ = model(x.to(device))
        logp = F.log_softmax(logits.float(), -1).cpu()
        picked = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        nll += picked[mask].double().sum().item()
        nbytes += token_bytes[y[mask]].sum().item()
    return nll / math.log(2) / nbytes


@torch.no_grad()
def next_word(model, tok, device):
    """Four-choice next-word questions on the unseen last 8% of Tiny Shakespeare, with a fixed seed."""
    with open(os.path.join(ROOT, "datasets", "tinyshakespeare.txt"), encoding="utf-8") as f:
        text = f.read()
    end = r"(?=[ ,.;:!?\n])"
    unseen, trained = text[int(len(text) * 0.92):], text[:int(len(text) * 0.89)]
    freq = collections.Counter(re.findall(r"(?<= )[a-z]+" + end, trained))
    words, weights = zip(*[(w, n) for w, n in freq.most_common(700) if len(w) >= 3])
    follows = collections.Counter(re.findall(r"(?=\b([a-z']+)\s+([a-z]+)\b)", trained.lower()))
    vocab = model.cfg.vocab_size
    goes_on = torch.tensor([tok.vocab.get(i, b"")[:1].isalpha() or tok.vocab.get(i, b"")[:1] == b"'" for i in range(vocab)])
    block = model.cfg.block_size

    def score(before, word):
        context, piece = tok.encode(before), tok.encode(" " + word)
        ids = (context + piece)[-block:]
        logits, _ = model(torch.tensor([ids], device=device))
        logp = F.log_softmax(logits[0].float(), -1).cpu()
        at = len(ids) - len(piece)
        s = sum(logp[at + k - 1, piece[k]].item() for k in range(len(piece)))
        stops = 1 - logp[-1].exp()[goes_on].sum().item()  # the word also has to end there
        return s + math.log(max(1e-9, stops))

    rnd = random.Random(2026)
    spots = [(unseen[max(0, m.start() - 700):m.start()], m.group(1))
             for m in re.finditer(r" ([a-z]+)" + end, unseen)
             if len(m.group(1)) >= 3 and freq[m.group(1)] >= 30]
    rnd.shuffle(spots)
    right = pairs = 0
    for before, word in spots[:QUESTIONS]:
        options = {word}
        while len(options) < 4:
            options.add(rnd.choices(words, weights)[0])
        options = sorted(options)
        rnd.shuffle(options)
        right += max(options, key=lambda w: score(before, w)) == word
        last = re.findall(r"[a-z']+", before.lower())[-1]
        pairs += max(options, key=lambda w: (follows[last, w], freq[w])) == word
    n = min(QUESTIONS, len(spots))
    return right / n, pairs / n


@torch.no_grad()
def samples(model, tok, device):
    out = []
    for i, prompt in enumerate(PROMPTS):
        torch.manual_seed(1000 + i)
        idx = torch.tensor([tok.encode(prompt)], device=device)
        ids = model.generate(idx, max_new_tokens=120, temperature=0.8, top_k=50)[0].tolist()
        out.append({"prompt": prompt, "text": tok.decode(ids)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="model directories (tokenizer.json, model.pt, meta.json)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stage-02"))
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: the fastest available)")
    args = ap.parse_args()
    device = args.device or pick_device()
    sums = check_sums()
    texts = {name: read_set(name) for name in SETS}
    os.makedirs(args.out, exist_ok=True)
    print(f"{'model':28} " + " ".join(f"{s:>12}" for s in SETS) + f" {'next word':>10} {'pairs':>6}   (bits per byte; lower is better)")
    for model_dir in args.models:
        t0 = time.time()
        tok, model = load_model(model_dir, device)
        name = os.path.basename(model_dir.rstrip("/"))
        bpb = {s: round(bits_per_byte(model, tok, texts[s], device), 4) for s in SETS}
        acc, pairs = next_word(model, tok, device)
        result = {"model": name, "device": device, "parameters": model.num_params(), "config": vars(model.cfg),
                  "bits_per_byte": bpb, "next_word_accuracy": round(acc, 4), "word_pair_baseline": round(pairs, 4),
                  "questions": QUESTIONS, "eval_sets_sha256": sums, "seconds": round(time.time() - t0, 1),
                  "samples": samples(model, tok, device)}
        with open(os.path.join(args.out, f"eval-{name}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
        print(f"{name:28} " + " ".join(f"{bpb[s]:12.4f}" for s in SETS) + f" {acc:10.1%} {pairs:6.1%}   ({result['seconds']} s)")


if __name__ == "__main__":
    main()
