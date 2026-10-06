"""Byte-level BPE tokenizer written from scratch.

Training starts from the 256 raw byte values and repeatedly merges the most
frequent adjacent pair of tokens into a new token, until the vocabulary
reaches the requested size. Text is first split into word-like chunks so
merges never cross word/whitespace boundaries (the same idea GPT-2 uses).
"""

import json
import re
from collections import Counter

# Splits text into contractions, words, numbers, punctuation runs and whitespace.
SPLIT_PATTERN = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges = {}  # (id, id) -> new id, in the order they were learned
        self.vocab = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text, vocab_size, verbose=False):
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        # Count identical chunks once instead of storing every occurrence.
        chunk_counts = Counter(SPLIT_PATTERN.findall(text))
        chunks = [(list(c.encode("utf-8")), n) for c, n in chunk_counts.items()]

        for new_id in range(256, vocab_size):
            stats = Counter()
            for ids, n in chunks:
                for pair in zip(ids, ids[1:]):
                    stats[pair] += n
            if not stats:
                break
            pair = max(stats, key=stats.get)
            chunks = [(_merge(ids, pair, new_id), n) for ids, n in chunks]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (new_id - 255) % 50 == 0:
                print(f"merge {new_id - 255}/{vocab_size - 256}: {pair} -> {self.vocab[new_id]!r}")

    def _encode_chunk(self, ids):
        while len(ids) >= 2:
            # Apply the earliest-learned merge available in this chunk.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        ids = []
        for chunk in SPLIT_PATTERN.findall(text):
            ids.extend(self._encode_chunk(list(chunk.encode("utf-8"))))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": [[a, b, i] for (a, b), i in self.merges.items()]}, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path) as f:
            for a, b, i in json.load(f)["merges"]:
                tok.merges[(a, b)] = i
                tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
        return tok
