"""Token shards on disk: uint16 files read through memory mapping, so training never loads a whole dataset.

A shard directory (written by scripts/prepare_corpus.py, or by the back office) holds
    index.json              tokenizer, shard list with token counts, and how the data was built
    tokenizer.json          the tokenizer the ids belong to
    val_000000.bin          validation tokens
    train_000000.bin, ...   training tokens, about 100M each
Each document starts with the <|endoftext|> id, so a window that crosses documents shows the model where one ends.
"""
import json
import os

import numpy as np


class TokenShards:
    """Several shard files that slice like one long uint16 array, which is all trainer.get_batch needs."""

    def __init__(self, paths):
        if not paths:
            raise ValueError("no shard files")
        self.arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self.starts = np.cumsum([0] + [len(a) for a in self.arrays])

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("TokenShards supports plain slices only")
        start, stop, _ = key.indices(len(self))
        out, pos = [], start
        while pos < stop:
            i = int(np.searchsorted(self.starts, pos, side="right")) - 1
            offset = pos - self.starts[i]
            take = min(stop - pos, len(self.arrays[i]) - offset)
            out.append(self.arrays[i][offset:offset + take])
            pos += take
        if not out:
            return np.empty(0, dtype=np.uint16)
        return out[0] if len(out) == 1 else np.concatenate(out)


def read_index(shard_dir):
    with open(os.path.join(shard_dir, "index.json")) as f:
        return json.load(f)


def load_splits(shard_dir):
    """{"train": TokenShards, "val": TokenShards} for a shard directory."""
    index = read_index(shard_dir)
    splits = {}
    for split in ("train", "val"):
        files = [os.path.join(shard_dir, s["file"]) for s in index["shards"] if s["split"] == split]
        splits[split] = TokenShards(files)
    return splits


class ShardWriter:
    """Appends documents to <split>_NNNNNN.bin files, starting a new file after `shard_tokens` tokens."""

    def __init__(self, shard_dir, split, shard_tokens):
        self.dir, self.split, self.limit = shard_dir, split, shard_tokens
        self.shards, self.f, self.n = [], None, 0

    def write(self, ids):
        if self.f is None:
            name = f"{self.split}_{len(self.shards):06d}.bin"
            self.shards.append({"file": name, "split": self.split, "tokens": 0})
            self.f = open(os.path.join(self.dir, name + ".part"), "wb")
            self.n = 0
        ids = np.asarray(ids, dtype=np.uint16)
        self.f.write(ids.tobytes())
        self.n += len(ids)
        if self.n >= self.limit:
            self._close()

    def _close(self):
        if self.f is None:
            return
        self.f.close()
        name = self.shards[-1]["file"]
        os.replace(os.path.join(self.dir, name + ".part"), os.path.join(self.dir, name))
        self.shards[-1]["tokens"] = self.n
        self.f = None

    def close(self):
        self._close()
        return self.shards
