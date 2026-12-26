"""Byte-level BPE tokenizer written from scratch.

Training starts from the 256 raw byte values and repeatedly merges the most
frequent adjacent pair of tokens into a new token, until the vocabulary
reaches the requested size. Text is first split into word-like chunks so
merges never cross word/whitespace boundaries (the same idea GPT-2 uses).

Training keeps a running count of every pair and, for each pair, the chunks
that contain it, so a merge only revisits the chunks it changes. Ties go to
the smaller pair, so a training run always gives the same merges.

Special tokens (such as <|endoftext|>) take the last ids of the vocabulary.
`encode` never produces them from text, so a document that happens to contain
"<|endoftext|>" can't end itself early; callers add them by id.
"""

import heapq
import json
import re
from collections import Counter, defaultdict

# Splits text into contractions, words, numbers, punctuation runs and whitespace.
SPLIT_PATTERN = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")

# The frozen special tokens of stage 3 onwards: 16 ids, the last of a 32,768 vocabulary.
SPECIAL_TOKENS = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end_of_turn|>",
                  "<|tool_call|>", "<|tool_result|>"] + [f"<|reserved_{i}|>" for i in range(7, 16)]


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


def count_chunks(texts):
    """Count each distinct chunk once. `texts` is a string or an iterable of strings (documents)."""
    if isinstance(texts, str):
        texts = [texts]
    counts = Counter()
    for text in texts:
        counts.update(SPLIT_PATTERN.findall(text))
    return counts


class BPETokenizer:
    def __init__(self):
        self.merges = {}  # (id, id) -> new id, in the order they were learned
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special = {}  # name -> id
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special)

    def train(self, text, vocab_size, verbose=False, special_tokens=(), chunk_counts=None):
        """Learn merges until there are `vocab_size` ids, including `special_tokens` at the end.

        `text` is a string or an iterable of documents; or pass `chunk_counts` (from `count_chunks`) instead."""
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 256 plus the special tokens")
        counts = chunk_counts if chunk_counts is not None else count_chunks(text)
        words = [list(c.encode("utf-8")) for c in counts]
        freq = list(counts.values())

        pair_count = defaultdict(int)
        where = defaultdict(set)  # pair -> indices of the words that contain it
        for w, (ids, n) in enumerate(zip(words, freq)):
            for pair in zip(ids, ids[1:]):
                pair_count[pair] += n
                where[pair].add(w)
        heap = [(-c, p) for p, c in pair_count.items()]
        heapq.heapify(heap)

        new_id = 256
        while new_id < 256 + n_merges and heap:
            c, pair = heapq.heappop(heap)
            if pair_count.get(pair, 0) != -c:
                continue  # stale entry: the count changed after it was pushed
            changed = set()
            for w in where.pop(pair):
                old, n = words[w], freq[w]
                for p in zip(old, old[1:]):
                    pair_count[p] -= n
                    changed.add(p)
                    if p in where:
                        where[p].discard(w)
                new = _merge(old, pair, new_id)
                words[w] = new
                for p in zip(new, new[1:]):
                    pair_count[p] += n
                    where[p].add(w)
                    changed.add(p)
            pair_count.pop(pair, None)
            for p in changed:
                if p == pair:
                    continue
                if pair_count[p] > 0:
                    heapq.heappush(heap, (-pair_count[p], p))
                else:
                    pair_count.pop(p, None)
                    where.pop(p, None)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (new_id - 255) % 1000 == 0:
                print(f"merge {new_id - 255}/{n_merges}: count {-c}, {self.vocab[new_id]!r}", flush=True)
            new_id += 1
        self._cache = {}
        # Special tokens go at the very end, so their ids are fixed even if fewer merges were found.
        first = vocab_size - len(special_tokens)
        self.special = {name: first + i for i, name in enumerate(special_tokens)}

    def _encode_chunk(self, ids):
        while len(ids) >= 2:
            # Apply the earliest-learned merge available in this chunk.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        ids, cache = [], self._cache
        for chunk in SPLIT_PATTERN.findall(text):
            out = cache.get(chunk)
            if out is None:
                out = self._encode_chunk(list(chunk.encode("utf-8")))
                if len(cache) < 1_000_000:
                    cache[chunk] = out
            ids.extend(out)
        return ids

    def decode(self, ids):
        names = {i: n.encode("utf-8") for n, i in self.special.items()}
        return b"".join(self.vocab[i] if i in self.vocab else names.get(i, b"") for i in ids).decode(
            "utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": [[a, b, i] for (a, b), i in self.merges.items()],
                       "special": [[n, i] for n, i in self.special.items()]}, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path) as f:
            data = json.load(f)
        for a, b, i in data["merges"]:
            tok.merges[(a, b)] = i
            tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
        tok.special = {n: i for n, i in data.get("special", [])}
        return tok
