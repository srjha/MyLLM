"""Download the raw training corpus into data/raw/.

FineWeb-Edu: the first --files parquet files of its sample/10BT subset (about 0.7B GPT-2 tokens each), pinned to one
revision of the dataset so a rebuild gets the same bytes. Each file is checked against the SHA-256 the Hub records.
TinyStories: the training text file, for the stage 3 demo only.

Downloads resume where they stopped, and a finished file that matches its checksum is skipped.

Run: python scripts/download_corpus.py [--files 5] [--out data/raw]
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_AGENT = "MyLLM-data-builder"
FINEWEB = "HuggingFaceFW/fineweb-edu"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_DIR = "sample/10BT"
TINYSTORIES = "roneneldan/TinyStories"
TINYSTORIES_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TINYSTORIES_FILE = "TinyStories-train.txt"
CHUNK = 8 << 20


def request(url, headers=None):
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})


def list_files(repo, revision, path):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{path}"
    with urllib.request.urlopen(request(url), timeout=60) as r:
        return {e["path"]: e for e in json.load(r) if e["type"] == "file"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def download(repo, revision, path, entry, out_dir, tries=20):
    dest = os.path.join(out_dir, os.path.basename(path))
    want = entry.get("lfs", {}).get("oid")
    size = entry.get("lfs", {}).get("size", entry["size"])
    if os.path.exists(dest) and os.path.getsize(dest) == size and (want is None or sha256(dest) == want):
        print(f"have {dest}", flush=True)
        return dest
    part = dest + ".part"
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    for attempt in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= size:
            break
        try:
            req = request(url, {"Range": f"bytes={have}-"} if have else None)
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # the server ignored the range: start again
                    f.truncate(0)
                t0, done = time.time(), 0
                while block := r.read(CHUNK):
                    f.write(block)
                    done += len(block)
                    if done % (256 << 20) < CHUNK:
                        mb_s = done / 1e6 / max(1e-6, time.time() - t0)
                        print(f"  {os.path.basename(path)}: {(have + done) / 1e9:.2f} of {size / 1e9:.2f} GB, "
                              f"{mb_s:.0f} MB/s", flush=True)
        except Exception as e:
            print(f"  retry {attempt + 1} after {type(e).__name__}: {e}", flush=True)
            time.sleep(min(60, 2 ** attempt))
    if os.path.getsize(part) != size:
        raise SystemExit(f"{path}: got {os.path.getsize(part)} bytes, expected {size}")
    if want is not None and sha256(part) != want:
        os.remove(part)
        raise SystemExit(f"{path}: checksum mismatch; removed the partial file, run again")
    os.replace(part, dest)
    print(f"done {dest}", flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=5, help="FineWeb-Edu parquet files to fetch (of 14)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "raw"))
    args = ap.parse_args()
    fw_dir = os.path.join(args.out, "fineweb-edu")
    ts_dir = os.path.join(args.out, "tinystories")
    os.makedirs(fw_dir, exist_ok=True)
    os.makedirs(ts_dir, exist_ok=True)

    ts = list_files(TINYSTORIES, TINYSTORIES_REVISION, "")
    download(TINYSTORIES, TINYSTORIES_REVISION, TINYSTORIES_FILE, ts[TINYSTORIES_FILE], ts_dir)

    files = list_files(FINEWEB, FINEWEB_REVISION, FINEWEB_DIR)
    for path in sorted(p for p in files if p.endswith(".parquet"))[:args.files]:
        download(FINEWEB, FINEWEB_REVISION, path, files[path], fw_dir)


if __name__ == "__main__":
    main()
