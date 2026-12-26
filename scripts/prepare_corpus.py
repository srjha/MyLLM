"""Download, clean, tokenize and shard the training corpus: one command for stage 3.

    python scripts/prepare_corpus.py                       # FineWeb-Edu and TinyStories
    python scripts/prepare_corpus.py --sources tinystories # one source only

Steps, for each source:
  1. Download the raw files if needed (scripts/download_corpus.py; finished files are only checked).
  2. Clean every document. A document is dropped, and counted under its reason, if it
     - comes from the Common Crawl dump the FineWeb-Edu yardstick was taken from, or has a yardstick id;
     - has broken encoding (a U+FFFD replacement character, or 3+ mojibake sequences such as "â€");
     - is very short (under 50 words; 20 for TinyStories);
     - shares any 13-word run with the yardstick sets (lower-cased words, compared by 64-bit hashes). A run found in
       more than 10 documents of the source is a common phrase ("once upon a time, there was a little girl named
       ..."), not leaked yardstick text, so a first pass counts them and leaves them out of the check;
     - is an exact duplicate of a document already kept.
  3. The tokenizer is frozen: tokenizers/fineweb-edu-32k.json, 32,768 ids including the 16 special tokens. If the
     file is missing it is trained once on a sample of about --sample-gb of cleaned FineWeb-Edu training text.
  4. Tokenize in worker processes and write uint16 shards to data/shards/<source>/: each document starts with
     <|endoftext|>; about 0.5% of documents (chosen by a hash of their id) go to val_000000.bin, the rest to
     train_NNNNNN.bin files of about --shard-tokens each. index.json records everything about the build.
  5. Write results/stage-03/data-card.md from the index files.
"""
import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
import zlib
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from myllm.shards import ShardWriter  # noqa: E402
from myllm.tokenizer import SPECIAL_TOKENS, BPETokenizer  # noqa: E402

VOCAB_SIZE = 32_768
TOKENIZER = os.path.join(ROOT, "tokenizers", "fineweb-edu-32k.json")
EVAL_DIR = os.path.join(ROOT, "data", "eval")
EVAL_DUMP = "CC-MAIN-2025-26"  # the dump scripts/make_eval_sets.py took the FineWeb-Edu yardstick from
NGRAM = 13
WORD = re.compile(r"\w+")
MOJIBAKE = re.compile("â€|Ã[\u0080-\u00bf]")
MIN_WORDS = {"fineweb-edu": 50, "tinystories": 20}
COMMON_DOCS = 10  # a yardstick run found in more documents than this is a common phrase


# ---------- Cleaning ----------

def ngram_hashes(text, n=NGRAM):
    """A 64-bit hash for every run of n lower-cased words."""
    words = WORD.findall(text.lower())
    if len(words) < n:
        return np.empty(0, dtype=np.uint64)
    h = np.fromiter((zlib.crc32(w.encode()) for w in words), dtype=np.uint64, count=len(words))
    out = np.zeros(len(words) - n + 1, dtype=np.uint64)
    p = np.uint64(1_000_003)
    for k in range(n):
        out = out * p + h[k:k + len(out)]  # wraps around at 2**64, which is what we want
    return out


def eval_docs():
    for path in sorted(glob.glob(os.path.join(EVAL_DIR, "*.jsonl"))):
        with open(path) as f:
            for line in f:
                yield json.loads(line)


def build_contamination(path):
    """Sorted 13-gram hashes of every yardstick document, and the yardstick ids."""
    docs = list(eval_docs())
    if not docs:
        raise SystemExit(f"no yardstick sets in {EVAL_DIR}; run scripts/make_eval_sets.py first")
    hashes = np.unique(np.concatenate([ngram_hashes(d["text"]) for d in docs]))
    np.save(path, hashes)
    return len(docs), len(hashes), sorted({d["id"] for d in docs})


_W = {}  # per-worker state, set by _init


def _init(source, contam_path, eval_ids, tokenizer_path, val_per_mille):
    _W.update(source=source, contam=np.load(contam_path), eval_ids=set(eval_ids), val=val_per_mille,
              tok=BPETokenizer.load(tokenizer_path) if tokenizer_path else None)
    if _W["tok"]:
        _W["eot"] = _W["tok"].special["<|endoftext|>"]


def is_val(doc_id, per_mille):
    return int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "big") % 1000 < per_mille


def check(doc_id, dump, text):
    """The reason to drop a document, or None to keep it."""
    if dump == EVAL_DUMP:
        return "yardstick dump"
    if doc_id in _W["eval_ids"]:
        return "yardstick id"
    if "\ufffd" in text or len(MOJIBAKE.findall(text)) >= 3:
        return "broken encoding"
    if len(WORD.findall(text)) < MIN_WORDS[_W["source"]]:
        return "too short"
    hs = ngram_hashes(text)
    c = _W["contam"]
    if len(hs) and len(c):
        i = np.minimum(np.searchsorted(c, hs), len(c) - 1)
        if np.any(c[i] == hs):
            return "13-word overlap with the yardstick"
    return None


def matched(batch):
    """For the counting pass: the yardstick runs each document contains, each counted once per document."""
    c, out = _W["contam"], []
    for _, _, text in batch:
        hs = np.unique(ngram_hashes(text.strip()))
        if len(hs) and len(c):
            i = np.minimum(np.searchsorted(c, hs), len(c) - 1)
            out.append(hs[c[i] == hs])
    return np.concatenate(out) if out else np.empty(0, dtype=np.uint64)


def process(batch):
    """Clean a batch; tokenize what is kept if this worker has a tokenizer, else return the text."""
    out = []
    for doc_id, dump, text in batch:
        text = text.strip()
        reason = check(doc_id, dump, text)
        if reason:
            out.append((reason,))
            continue
        digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
        val = is_val(doc_id, _W["val"])
        if _W["tok"] is None:
            out.append(("keep", digest, val, text))
        else:
            ids = [_W["eot"]] + _W["tok"].encode(text)
            out.append(("keep", digest, val, np.asarray(ids, dtype=np.uint16), len(text.encode())))
    return out


# ---------- Sources ----------

def fineweb_batches(raw, keep=None, size=1000):
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(os.path.join(raw, "fineweb-edu", "*.parquet"))):
        for b in pq.ParquetFile(path).iter_batches(batch_size=size, columns=["id", "dump", "text"]):
            rows = zip(*(b.column(c).to_pylist() for c in ("id", "dump", "text")))
            batch = [r for r in rows if keep is None or keep(r[0])]
            if batch:
                yield batch


def tinystories_batches(raw, keep=None, size=1000):
    path = os.path.join(raw, "tinystories", "TinyStories-train.txt")
    batch, lines, n = [], [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() != "<|endoftext|>":
                lines.append(line)
                continue
            doc_id = f"tinystories-train-{n}"
            n += 1
            if keep is None or keep(doc_id):
                batch.append((doc_id, None, "".join(lines)))
            lines = []
            if len(batch) >= size:
                yield batch
                batch = []
    if lines and "".join(lines).strip():
        batch.append((f"tinystories-train-{n}", None, "".join(lines)))
    if batch:
        yield batch


SOURCES = {"fineweb-edu": fineweb_batches, "tinystories": tinystories_batches}


def fineweb_text_bytes(raw):
    import pyarrow.parquet as pq
    total = 0
    for path in sorted(glob.glob(os.path.join(raw, "fineweb-edu", "*.parquet"))):
        m = pq.ParquetFile(path).metadata
        col = [i for i in range(m.num_columns) if m.schema.column(i).name == "text"][0]
        total += sum(m.row_group(r).column(col).total_uncompressed_size for r in range(m.num_row_groups))
    return total


# ---------- Tokenizer ----------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frozen_tokenizer(args, contam_path, eval_ids):
    """Load the frozen tokenizer, or train it once on a cleaned sample of FineWeb-Edu training text.

    How it was trained is kept beside it in <name>.meta.json."""
    meta_path = os.path.splitext(args.tokenizer)[0] + ".meta.json"
    if os.path.exists(args.tokenizer):
        tok = BPETokenizer.load(args.tokenizer)
        if tok.vocab_size != VOCAB_SIZE or list(tok.special) != SPECIAL_TOKENS:
            raise SystemExit(f"{args.tokenizer} is not the frozen {VOCAB_SIZE}-id vocabulary; it must not change")
        return json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    rate = min(1.0, args.sample_gb * 1e9 / fineweb_text_bytes(args.raw))
    per_million = int(rate * 1_000_000)

    def in_sample(doc_id):
        return int.from_bytes(hashlib.blake2b(b"sample" + doc_id.encode(), digest_size=8).digest(),
                              "big") % 1_000_000 < per_million

    t0 = time.time()
    texts, seen, size = [], set(), 0
    with mp.Pool(args.workers, _init, ("fineweb-edu", contam_path, eval_ids, None, args.val_per_mille)) as pool:
        for results in pool.imap(process, fineweb_batches(args.raw, keep=in_sample)):
            for r in results:
                if r[0] == "keep" and not r[2] and r[1] not in seen:
                    seen.add(r[1])
                    texts.append(r[3])
                    size += len(r[3].encode())
    print(f"tokenizer sample: {len(texts):,} documents, {size / 1e9:.2f} GB ({time.time() - t0:.0f} s)", flush=True)
    t1 = time.time()
    tok = BPETokenizer()
    tok.train(texts, VOCAB_SIZE, verbose=True, special_tokens=SPECIAL_TOKENS)
    os.makedirs(os.path.dirname(args.tokenizer), exist_ok=True)
    tok.save(args.tokenizer)
    info = {"trained_on": time.strftime("%Y-%m-%d"), "sample_documents": len(texts), "sample_bytes": size,
            "sample_seconds": round(t1 - t0), "train_seconds": round(time.time() - t1), "merges": len(tok.merges)}
    with open(meta_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"tokenizer trained in {info['train_seconds']} s, saved to {args.tokenizer}", flush=True)
    return info


# ---------- Shards ----------

def common_runs(source, args, contam_path, eval_ids):
    """Yardstick runs found in more than COMMON_DOCS documents of this source, which the check then ignores."""
    t0, counts = time.time(), Counter()
    with mp.Pool(args.workers, _init, (source, contam_path, eval_ids, None, args.val_per_mille)) as pool:
        for hs in pool.imap(matched, SOURCES[source](args.raw)):
            counts.update(hs.tolist())
    common = np.array(sorted(h for h, n in counts.items() if n > COMMON_DOCS), dtype=np.uint64)
    print(f"{source}: {len(counts):,} yardstick runs occur in the source, {len(common):,} of them in more than "
          f"{COMMON_DOCS} documents ({time.time() - t0:.0f} s)", flush=True)
    return common


def build_source(source, args, contam_path, eval_ids, tok_info, contam_info):
    out = os.path.join(args.out, source)
    os.makedirs(out, exist_ok=True)
    common = common_runs(source, args, contam_path, eval_ids)
    check_path = os.path.join(out, "yardstick-13grams-checked.npy")
    all_runs = np.load(contam_path)
    np.save(check_path, np.setdiff1d(all_runs, common, assume_unique=True))
    contam_info = {**contam_info, "common_phrase_documents": COMMON_DOCS, "common_runs_ignored": len(common)}
    contam_path = check_path
    for old in glob.glob(os.path.join(out, "*.bin")) + glob.glob(os.path.join(out, "*.part")):
        os.remove(old)
    writers = {"train": ShardWriter(out, "train", args.shard_tokens), "val": ShardWriter(out, "val", 10 ** 12)}
    reasons, seen = Counter(), set()
    kept = {s: {"documents": 0, "tokens": 0, "bytes": 0} for s in writers}
    t0, docs_in = time.time(), 0
    with mp.Pool(args.workers, _init, (source, contam_path, eval_ids, args.tokenizer, args.val_per_mille)) as pool:
        for results in pool.imap(process, SOURCES[source](args.raw)):
            for r in results:
                docs_in += 1
                if r[0] != "keep":
                    reasons[r[0]] += 1
                    continue
                if r[1] in seen:
                    reasons["exact duplicate"] += 1
                    continue
                seen.add(r[1])
                split = "val" if r[2] else "train"
                writers[split].write(r[3])
                k = kept[split]
                k["documents"] += 1
                k["tokens"] += len(r[3])
                k["bytes"] += r[4]
            if docs_in % 200_000 < len(results):
                rate = sum(k["tokens"] for k in kept.values()) / (time.time() - t0)
                print(f"{source}: {docs_in:,} documents, {rate / 1e6:.1f}M tokens/s", flush=True)
    shards = writers["val"].close() + writers["train"].close()
    tok = BPETokenizer.load(args.tokenizer)
    tok.save(os.path.join(out, "tokenizer.json"))
    for k in kept.values():  # bytes per token, not counting the <|endoftext|> at the start of each document
        k["bytes_per_token"] = round(k["bytes"] / max(1, k["tokens"] - k["documents"]), 3)
    index = {
        "source": source,
        "built": time.strftime("%Y-%m-%d"),
        "seconds": round(time.time() - t0),
        "tokenizer": {"file": "tokenizer.json", "frozen_copy_of": os.path.relpath(args.tokenizer, ROOT),
                      "sha256": sha256(args.tokenizer), "vocab_size": tok.vocab_size,
                      "eot": tok.special["<|endoftext|>"], **tok_info},
        "documents_in": docs_in,
        "removed": dict(reasons.most_common()),
        "kept": kept,
        "filters": {"min_words": MIN_WORDS[source], "ngram": NGRAM, "yardstick_dump": EVAL_DUMP,
                    "val_per_mille": args.val_per_mille, **contam_info},
        "shards": shards,
    }
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, indent=2)
    print(f"{source}: done in {index['seconds']} s: {kept['train']['tokens'] / 1e6:,.0f}M train tokens, "
          f"{kept['val']['tokens'] / 1e6:,.1f}M val tokens, removed {sum(reasons.values()):,} of {docs_in:,}", flush=True)
    return index


def data_card(shard_root, path):
    lines = ["# Stage 3 data card", "",
             "Built by `scripts/prepare_corpus.py`. Token counts include one `<|endoftext|>` per document.", ""]
    for index_path in sorted(glob.glob(os.path.join(shard_root, "*", "index.json"))):
        ix = json.load(open(index_path))
        t, v = ix["kept"]["train"], ix["kept"]["val"]
        lines += [f"## {ix['source']}", "",
                  f"- Built {ix['built']} in {ix['seconds'] / 60:.0f} minutes.",
                  f"- Tokenizer: `{ix['tokenizer']['frozen_copy_of']}`, {ix['tokenizer']['vocab_size']:,} ids, "
                  f"SHA-256 `{ix['tokenizer']['sha256'][:16]}…`.",
                  f"- Documents read: {ix['documents_in']:,}. Kept: {t['documents'] + v['documents']:,}.",
                  f"- Training: {t['tokens']:,} tokens in {sum(s['split'] == 'train' for s in ix['shards'])} shards, "
                  f"{t['bytes'] / 1e9:.2f} GB of text, {t['bytes_per_token']} bytes per token.",
                  f"- Validation: {v['tokens']:,} tokens, {v['bytes_per_token']} bytes per token.", "",
                  "| Removed because | Documents |", "| --- | --- |"]
        lines += [f"| {r} | {n:,} |" for r, n in ix["removed"].items()] + [""]
        f = ix["filters"]
        lines += [f"Filters: under {f['min_words']} words is too short; {f['ngram']}-word runs are compared with "
                  f"{f['yardstick_documents']:,} yardstick documents ({f['yardstick_ngrams']:,} distinct runs, of "
                  f"which {f['common_runs_ignored']:,} common phrases found in more than "
                  f"{f['common_phrase_documents']} documents here are ignored); "
                  f"FineWeb-Edu documents from {f['yardstick_dump']} are dropped; {f['val_per_mille'] / 10}% of "
                  "documents go to validation.", ""]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "shards"))
    ap.add_argument("--files", type=int, default=5, help="FineWeb-Edu parquet files to download")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--tokenizer", default=TOKENIZER, help="the frozen tokenizer (trained here once if missing)")
    ap.add_argument("--sample-gb", type=float, default=2.0, help="tokenizer sample, if it has to be trained")
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--val-per-mille", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--card", default=os.path.join(ROOT, "results", "stage-03", "data-card.md"))
    args = ap.parse_args()

    if not args.no_download:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "download_corpus.py"),
                        "--files", str(args.files), "--out", args.raw], check=True)
    os.makedirs(args.out, exist_ok=True)
    contam_path = os.path.join(args.out, "yardstick-13grams.npy")
    n_docs, n_hashes, eval_ids = build_contamination(contam_path)
    contam_info = {"yardstick_documents": n_docs, "yardstick_ngrams": n_hashes}
    print(f"yardstick: {n_docs:,} documents, {n_hashes:,} distinct {NGRAM}-word runs", flush=True)
    tok_info = frozen_tokenizer(args, contam_path, eval_ids)
    for source in args.sources:
        build_source(source, args, contam_path, eval_ids, tok_info, contam_info)
    data_card(args.out, args.card)
    print(f"data card: {args.card}")


if __name__ == "__main__":
    main()
