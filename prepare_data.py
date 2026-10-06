"""Download a text corpus, train the BPE tokenizer on it, and encode it to token ids.

Usage:
    python prepare_data.py                         # Tiny Shakespeare
    python prepare_data.py --input my_corpus.txt   # your own text file
"""

import argparse
import os
import urllib.request

import numpy as np

from myllm import BPETokenizer

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="path to a UTF-8 text file (default: download Tiny Shakespeare)")
    p.add_argument("--out-dir", default="data")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--val-fraction", type=float, default=0.1)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            text = f.read()
    else:
        raw_path = os.path.join(args.out_dir, "input.txt")
        if not os.path.exists(raw_path):
            print(f"downloading {SHAKESPEARE_URL}")
            urllib.request.urlretrieve(SHAKESPEARE_URL, raw_path)
        with open(raw_path, encoding="utf-8") as f:
            text = f.read()
    print(f"corpus: {len(text):,} characters")

    tok = BPETokenizer()
    print(f"training BPE tokenizer to vocab size {args.vocab_size}...")
    tok.train(text, args.vocab_size, verbose=True)
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))

    ids = np.array(tok.encode(text), dtype=np.uint16)
    split = int(len(ids) * (1 - args.val_fraction))
    ids[:split].tofile(os.path.join(args.out_dir, "train.bin"))
    ids[split:].tofile(os.path.join(args.out_dir, "val.bin"))
    print(f"tokens: {len(ids):,} ({len(text) / len(ids):.2f} chars/token), train {split:,} / val {len(ids) - split:,}")


if __name__ == "__main__":
    main()
