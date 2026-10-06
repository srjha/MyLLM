# MyLLM

A small GPT-style language model built from scratch in PyTorch. Every part of the pipeline is written by hand:

| File | What it does |
| --- | --- |
| `myllm/tokenizer.py` | Byte-level BPE tokenizer: learns merges from raw bytes, encodes and decodes text |
| `myllm/model.py` | Decoder-only transformer: token and position embeddings, causal multi-head self-attention, MLP, pre-norm residual blocks, weight tying, sampling |
| `prepare_data.py` | Downloads a corpus (Tiny Shakespeare by default), trains the tokenizer, writes `train.bin` and `val.bin` |
| `train.py` | Training loop: AdamW, warmup plus cosine learning-rate schedule, gradient clipping, periodic eval, checkpointing |
| `generate.py` | Loads a checkpoint and samples text with temperature and top-k |

## Quick start

```bash
pip install -r requirements.txt

python prepare_data.py                      # or: --input your_text.txt
python train.py --preset tiny --max-steps 1500
python generate.py --prompt "ROMEO:" --max-new-tokens 200
```

Training saves its full state (optimizer, step, RNG) to `checkpoints/model.state.pt` at every eval. If a run is interrupted, rerun the same command with `--resume`; it continues exactly where it left off.

```bash
python train.py --preset tiny --max-steps 1500 --resume
```

The `tiny` preset (0.9M parameters) trains in about 5 minutes on a 4-core CPU and reaches a validation loss of about 3.05. It produces text that is clearly Shakespeare-shaped: speaker names, verse lines, mostly real words.

The default `small` preset (about 11M parameters, 6 layers, 384-dim, 256-token context) gives much better text but needs a GPU. It picks up CUDA or Apple MPS automatically.

## Tests

```bash
python -m pytest tests
```

The tests check the tokenizer round-trip, causal masking (future tokens can't affect past outputs), that the model can overfit a tiny batch, and the output shape of generation.
