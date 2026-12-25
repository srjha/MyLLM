import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from evaluate import bits_per_byte, make_windows  # noqa: E402
from myllm import GPT, BPETokenizer, GPTConfig  # noqa: E402


def test_every_token_after_the_first_is_scored_once():
    for n in (1, 2, 5, 8, 9, 17, 100):
        for block, stride in ((8, 4), (8, 8), (4, 1)):
            ids = list(range(n))
            scored = []
            for x, y, new in make_windows(ids, block, stride):
                assert len(x) == len(y) <= block and x[1:] == y[:-1]
                scored += y[len(y) - new:]
            assert scored == ids[1:]


def test_bits_per_byte_matches_full_context_loss_for_a_short_text():
    torch.manual_seed(0)
    tok = BPETokenizer()
    tok.train("hello world, hello there " * 20, 300)
    model = GPT(GPTConfig(vocab_size=300, block_size=64, n_layer=1, n_head=2, n_embd=16, dropout=0.0)).eval()
    text = "hello world, hello"
    ids = tok.encode(text)
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids[:-1]]))
    nll = F.cross_entropy(logits[0], torch.tensor(ids[1:]), reduction="sum").item()
    nbytes = sum(len(tok.vocab[i]) for i in ids[1:])
    assert math.isclose(bits_per_byte(model, tok, [text], "cpu"), nll / math.log(2) / nbytes, rel_tol=1e-5)
