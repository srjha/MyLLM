"""Build the frozen evaluation sets ("the yardstick") in data/eval/.

Three held-out sets, never trained on:
  fineweb-edu.jsonl   about 5 MB of FineWeb-Edu documents from one Common Crawl dump (CC-MAIN-2025-26)
  tinystories.jsonl   about 5 MB from the start of the TinyStories validation file
  shakespeare.jsonl   the last 10% of datasets/tinyshakespeare.txt, the same text the models validate on

Each line is {"id": ..., "text": ...}. The script prints SHA-256 sums; record them, and later runs check them so
the yardstick can't change silently. Stage 3 removes these documents (by id and by 13-word overlap) from training.

Run: python scripts/make_eval_sets.py [--out data/eval]
"""
import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_BYTES = 5_000_000
ROWS_API = "https://datasets-server.huggingface.co/rows"
FINEWEB = {"dataset": "HuggingFaceFW/fineweb-edu", "config": "CC-MAIN-2025-26", "split": "train"}
TINYSTORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
USER_AGENT = "MyLLM-eval-builder"


def get(url, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def fineweb_docs():
    """Documents from the start of one dump, in order, until about TARGET_BYTES of text."""
    docs, size, offset = [], 0, 0
    while size < TARGET_BYTES:
        query = urllib.parse.urlencode({**FINEWEB, "offset": offset, "length": 100})
        page = json.loads(get(f"{ROWS_API}?{query}"))
        for r in page["rows"]:
            if r.get("truncated_cells"):
                raise SystemExit(f"row {offset} came back truncated; the slice would not be exact")
            row = r["row"]
            docs.append({"id": row["id"], "text": row["text"]})
            size += len(row["text"].encode("utf-8"))
            if size >= TARGET_BYTES:
                break
        offset += 100
    return docs


def tinystories_docs():
    """Whole stories from the start of the validation file, until about TARGET_BYTES."""
    req = urllib.request.Request(TINYSTORIES_URL, headers={"User-Agent": USER_AGENT, "Range": f"bytes=0-{2 * TARGET_BYTES}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read().decode("utf-8", errors="ignore")
    stories = [s.strip() for s in raw.split("<|endoftext|>")][:-1]  # the last piece may be cut off
    docs, size = [], 0
    for i, s in enumerate(stories):
        if not s:
            continue
        docs.append({"id": f"tinystories-valid-{i}", "text": s})
        size += len(s.encode("utf-8"))
        if size >= TARGET_BYTES:
            break
    return docs


def shakespeare_docs():
    with open(os.path.join(ROOT, "datasets", "tinyshakespeare.txt"), encoding="utf-8") as f:
        text = f.read()
    return [{"id": "tinyshakespeare-last-10pct", "text": text[int(len(text) * 0.9):]}]


def write(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    size = sum(len(d["text"].encode("utf-8")) for d in docs)
    print(f"{os.path.basename(path):18} {len(docs):6} docs {size:10,} bytes  sha256 {digest}")
    return digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "eval"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sums = {}
    for name, make in (("fineweb-edu", fineweb_docs), ("tinystories", tinystories_docs), ("shakespeare", shakespeare_docs)):
        sums[name] = write(os.path.join(args.out, name + ".jsonl"), make())
    with open(os.path.join(args.out, "SHA256SUMS.json"), "w") as f:
        json.dump(sums, f, indent=1)


if __name__ == "__main__":
    main()
