import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import prepare_corpus as pc  # noqa: E402
from myllm.shards import ShardWriter, TokenShards, load_splits  # noqa: E402
from myllm.tokenizer import SPECIAL_TOKENS, BPETokenizer  # noqa: E402

TEXT = ("the quick brown fox jumps over the lazy dog while the cat sleeps on the warm mat "
        "and the bird sings a song about the morning sun rising over the quiet hills")


def test_ngram_hashes_ignore_case_and_punctuation():
    a = pc.ngram_hashes(TEXT)
    b = pc.ngram_hashes(TEXT.upper().replace(" ", ",  "))
    assert len(a) == len(TEXT.split()) - 12
    assert np.array_equal(a, b)
    assert len(pc.ngram_hashes("too few words here")) == 0


def test_overlap_check_finds_a_shared_run(tmp_path):
    contam = tmp_path / "c.npy"
    np.save(contam, np.unique(pc.ngram_hashes(TEXT)))
    pc._init("fineweb-edu", str(contam), ["known-id"], None, 5)
    words = TEXT.split()
    leaked = " ".join(["filler"] * 60 + words[5:18] + ["filler"] * 10)  # exactly one shared 13-word run
    clean = " ".join(["filler"] * 60 + words[5:17] + ["other"] + ["filler"] * 10)  # 12 words: not enough
    assert pc.check("a", None, leaked) == "13-word overlap with the yardstick"
    assert pc.check("b", None, clean) is None
    assert pc.check("known-id", None, clean) == "yardstick id"
    assert pc.check("c", pc.EVAL_DUMP, clean) == "yardstick dump"
    assert pc.check("d", None, "short text") == "too short"
    assert pc.check("e", None, clean + " \ufffd") == "broken encoding"


def test_documents_start_with_endoftext(tmp_path):
    tok = BPETokenizer()
    tok.train(TEXT * 3, 300, special_tokens=SPECIAL_TOKENS)
    tok.save(tmp_path / "tok.json")
    contam = tmp_path / "c.npy"
    np.save(contam, np.empty(0, dtype=np.uint64))
    pc._init("fineweb-edu", str(contam), [], str(tmp_path / "tok.json"), 5)
    doc = " ".join([TEXT] * 2)
    (kind, _, _, ids, nbytes), = pc.process([("x", None, doc)])
    assert kind == "keep" and ids[0] == tok.special["<|endoftext|>"]
    assert tok.decode(ids[1:].tolist()) == doc and nbytes == len(doc.encode())


def test_shards_slice_like_one_array(tmp_path):
    w = ShardWriter(str(tmp_path), "train", shard_tokens=7)
    docs = [list(range(i * 10, i * 10 + n)) for i, n in enumerate([3, 5, 9, 2, 6])]
    for d in docs:
        w.write(d)
    shards = w.close()
    assert len(shards) > 1 and all(s["tokens"] >= 7 for s in shards[:-1])
    flat = np.concatenate([np.array(d, dtype=np.uint16) for d in docs])
    data = TokenShards([str(tmp_path / s["file"]) for s in shards])
    assert len(data) == len(flat)
    for a in range(len(flat)):
        for b in range(a, len(flat) + 1):
            assert np.array_equal(data[a:b], flat[a:b])
    with open(tmp_path / "index.json", "w") as f:
        json.dump({"shards": shards + [{"file": shards[0]["file"], "split": "val", "tokens": 1}]}, f)
    splits = load_splits(str(tmp_path))
    assert len(splits["train"]) == len(flat)
