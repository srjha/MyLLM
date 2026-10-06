import torch

from myllm import GPT, BPETokenizer, GPTConfig

SAMPLE = "the cat sat on the mat. the cat ate the rat! Ünïcödé 123 and the hat."


def test_tokenizer_roundtrip(tmp_path):
    tok = BPETokenizer()
    tok.train(SAMPLE * 5, vocab_size=300)
    assert tok.vocab_size > 256
    ids = tok.encode(SAMPLE)
    assert len(ids) < len(SAMPLE.encode("utf-8"))  # merges actually compress
    assert tok.decode(ids) == SAMPLE

    path = tmp_path / "tok.json"
    tok.save(path)
    assert BPETokenizer.load(path).encode(SAMPLE) == ids


def test_model_is_causal():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()
    x = torch.randint(0, 50, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 50  # change only future tokens
    a, _ = model(x)
    b, _ = model(y)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)


def test_model_overfits_a_tiny_batch():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=20, block_size=8, n_layer=2, n_head=2, n_embd=32, dropout=0.0))
    x = torch.randint(0, 20, (4, 8))
    y = torch.randint(0, 20, (4, 8))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_generate_shape():
    model = GPT(GPTConfig(vocab_size=30, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    out = model.generate(torch.zeros(1, 3, dtype=torch.long), max_new_tokens=12, top_k=5)
    assert out.shape == (1, 15)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=40, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()
    x = torch.randint(0, 40, (2, 12))
    full, _ = model(x)

    cache = []
    prefill, _ = model(x[:, :5], kv_cache=cache)  # multi-token chunk with empty cache
    chunk, _ = model(x[:, 5:9], kv_cache=cache)  # multi-token chunk on top of a cache
    steps = [model(x[:, i:i + 1], kv_cache=cache)[0] for i in range(9, 12)]  # one token at a time
    cached = torch.cat([prefill, chunk, *steps], dim=1)
    assert torch.allclose(full, cached, atol=1e-5)


def test_generate_matches_uncached_sampling_past_block_size():
    model = GPT(GPTConfig(vocab_size=30, block_size=8, n_layer=2, n_head=2, n_embd=16, dropout=0.0)).eval()
    prompt = torch.randint(0, 30, (1, 3))

    torch.manual_seed(1)
    fast = model.generate(prompt, max_new_tokens=20, top_k=5)

    # Reference: recompute the whole (cropped) context for every token.
    torch.manual_seed(1)
    idx = prompt
    for _ in range(20):
        logits, _ = model(idx[:, -8:])
        logits = logits[:, -1, :]
        kth = torch.topk(logits, 5).values[:, [-1]]
        logits[logits < kth] = float("-inf")
        idx = torch.cat([idx, torch.multinomial(torch.softmax(logits, -1), 1)], dim=1)
    assert torch.equal(fast, idx)
