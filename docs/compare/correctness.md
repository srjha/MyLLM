# How the four versions are checked against each other

Each of the C, Rust and JavaScript versions is checked against PyTorch on fixed inputs, and against the others on
a full training run.

## Fixtures from PyTorch

`scripts/export_for_ports.py` (in this repository) writes a set of fixture files from the Python code. Each port
keeps a copy in its `tests/fixtures/` folder.

| Fixture | What it holds |
| --- | --- |
| `charclass.json` | Python's `re` character classes (letter, digit, space, `_`, other) for every Unicode code point, as 1,541 ranges |
| `tokenizer/train.txt`, `tokenizer.json` | A training text and the 440 merges Python learns from it (vocabulary 700, 4 special tokens) |
| `tokenizer/cases.json` | 9 strings (contractions, tabs and newlines, accents, CJK, emoji, numbers, underscores, an empty string, 5,000 characters of Shakespeare), each with Python's chunks and token ids |
| `model-{gpt2,llama,mixed}.safetensors` | A small model in each layout (vocabulary 64, context 16, 2 layers, 4 heads, width 32), a batch, and PyTorch's logits, loss, every gradient, the gradient norm, and the weights after one clipped AdamW step |

The three layouts cover every stage 4 option: `gpt2` is the default, `llama` has RoPE, RMSNorm, SwiGLU and no
biases, and `mixed` has RoPE with LayerNorm, GELU, biases and grouped-query attention (2 key/value heads for 4 query
heads). Biases and norm weights are given random values in the fixtures, so a version that skipped one would fail.

## What each test checks

| Check | Bound | C | Rust | JavaScript |
| --- | --- | --- | --- | --- |
| Chunks of the split rule, all 9 strings | exact | yes | yes | yes |
| Merges learned from `train.txt` | exact | yes | yes | yes |
| Token ids of all 9 strings | exact | yes | yes | yes |
| Logits, largest error relative to the largest logit | 1e-4 | 1.6e-7 to 5.3e-7 | 1.6e-7 to 5.5e-7 | 1.6e-7 to 4.9e-7 |
| Loss | 1e-4 | yes | yes | yes |
| Every gradient, relative | 1e-4 | 4.5e-7 to 8.9e-7 | 4.4e-7 to 7.4e-7 | 4.4e-7 to 5.8e-7 |
| Gradient norm before clipping | 1e-4 relative | yes | yes | yes |
| Weights after one clipped AdamW step | 1e-5 | 0.9e-7 to 2.9e-7 | 1.1e-7 to 3.0e-7 | 1.7e-7 to 3.4e-7 |
| Dropout: finite differences on about 100 weights per layout | 2e-2 | yes | yes | yes |
| Gradient accumulation: two halves equal the whole batch | 1e-5 | yes | yes | yes |
| A checkpoint saved and loaded gives identical logits | exact | yes | yes | yes |
| Generation past the context window stays in the vocabulary | | yes | yes | yes |

The figures are the range of the largest errors over the three layouts. They are rounding differences in 32-bit
arithmetic.

### The AdamW bound

Adam's first step moves each weight by `lr * g / (|g| + eps)`, which is about `lr` whatever the size of `g`, except
where `|g|` is close to `eps` (1e-8). There, a rounding difference of about 1e-9, tiny next to the larger gradients,
changes the update by a visible fraction of `lr`. The first runs failed on four weights, out of about 30,000 across
the three fixture models, all with gradients between 4e-10 and 7e-9. The test now uses the 1e-5 bound for every weight whose gradient is above 1e-7, and allows 0.5% of the
learning rate for the few below it.

## The same random numbers in C, Rust and JavaScript

PyTorch's random generator can't be reproduced outside PyTorch, so the three ports share their own: splitmix64 to
seed xoshiro256\*\*, Box-Muller for normal values, and rejection sampling for whole numbers below a limit. The C
version writes reference values to `tests/fixtures/rng.json` (`make tests/fixtures/rng.json`). The Rust and
JavaScript tests check that they draw the same 64-bit numbers, the same floats, and the same starting weights for a
small model (all 28,032 of them, compared through the first values and the sum).

As a result, the three ports start from the same weights and see the same batches for a given seed. On the
comparison run they print the same losses to four decimal places for the whole run, which is a stronger check than
any single test. A Python run starts from different weights, so it is compared on its results instead.

JavaScript has no 64-bit integers apart from BigInt, which is too slow for drawing a million numbers. Its generator
keeps each 64-bit word as two 32-bit halves.

## Checkpoints move between versions

The ports write checkpoints in safetensors, with the model config in the metadata and PyTorch's parameter names.
Python saves its own checkpoints with `torch.save` and reads safetensors through `myllm/safetensors.py`. In the
comparison run, Python loaded the checkpoint each run kept (the one with the best validation loss) and scored it on
the same 50 validation batches: the three ports' checkpoints score the same, 3.2495, and Python's own 3.2557 (see
[`results.json`](results.json)). I also checked by hand that the ports read each other's files: a checkpoint written
by C samples text in the Rust and JavaScript versions, and one written by Rust samples in C.

## Resuming

Each port saves its full state (weights, both Adam moments, the step, the best validation loss, the spike guard
and the three generators) in one safetensors file. Each port's end-to-end test trains 40 steps straight, then 20
steps followed by a resume to 40, and checks that the two final checkpoints are identical byte for byte.

## Something the ports found in the Python version

Python's split rule is

    '(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+

`_` is a word character (`\w`) but not a letter, so it matches neither the letter alternative nor the "other"
alternative `[^\s\w]`. `findall` skips text that matches nothing, so underscores never reach the tokenizer:
`snake_case_name` decodes back as `snakecasename`. GPT-2's original rule uses `\p{L}` and `\p{N}` and doesn't have this
gap. The ports reproduce the behaviour so that the token ids stay identical; fixing it would change the tokenizer of
every trained model, so it is left for a later decision.
