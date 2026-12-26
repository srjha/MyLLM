import os
from collections import Counter

from myllm import BPETokenizer
from myllm.tokenizer import SPECIAL_TOKENS, SPLIT_PATTERN, _merge, count_chunks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def naive_merges(text, vocab_size):
    """The textbook trainer: recount every pair after every merge. Ties go to the smaller pair."""
    chunks = [(list(c.encode("utf-8")), n) for c, n in Counter(SPLIT_PATTERN.findall(text)).items()]
    merges = []
    for new_id in range(256, vocab_size):
        stats = Counter()
        for ids, n in chunks:
            for pair in zip(ids, ids[1:]):
                stats[pair] += n
        if not stats:
            break
        pair = min(stats, key=lambda p: (-stats[p], p))
        chunks = [(_merge(ids, pair, new_id), n) for ids, n in chunks]
        merges.append(pair)
    return merges


def shakespeare(n):
    with open(os.path.join(ROOT, "datasets", "tinyshakespeare.txt"), encoding="utf-8") as f:
        return f.read(n)


def test_fast_training_matches_naive():
    text = shakespeare(30_000) + " aaaa aaa aaaaa ééé 😀😀"  # repeated pairs and multi-byte characters
    tok = BPETokenizer()
    tok.train(text, 400)
    assert list(tok.merges) == naive_merges(text, 400)


def test_training_stops_when_no_pairs_are_left():
    tok = BPETokenizer()
    tok.train("ab ab", 300)
    assert tok.vocab_size < 300
    assert tok.decode(tok.encode("ab ab")) == "ab ab"


def test_special_tokens_take_the_last_ids(tmp_path):
    tok = BPETokenizer()
    tok.train(shakespeare(20_000), 600, special_tokens=SPECIAL_TOKENS)
    assert len(SPECIAL_TOKENS) == 16
    assert tok.vocab_size == 600
    assert tok.special["<|endoftext|>"] == 584 and max(tok.special.values()) == 599
    assert max(tok.vocab) < 584
    # Text never turns into a special token; only ids added by the caller do.
    ids = tok.encode("To be<|endoftext|>")
    assert 584 not in ids
    assert tok.decode(ids + [584]) == "To be<|endoftext|><|endoftext|>"
    path = tmp_path / "tok.json"
    tok.save(path)
    again = BPETokenizer.load(path)
    assert again.special == tok.special and again.encode("To be or not") == tok.encode("To be or not")


def test_training_accepts_documents_or_counts():
    docs = [shakespeare(5_000), shakespeare(3_000)]
    a, b = BPETokenizer(), BPETokenizer()
    a.train(docs, 300)
    b.train(None, 300, chunk_counts=count_chunks(docs))
    assert a.merges == b.merges and len(a.merges) == 44
