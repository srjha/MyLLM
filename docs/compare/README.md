# MyLLM in four languages

MyLLM is written in Python with PyTorch. To see what PyTorch does for it, and what the same model costs without
it, I wrote it again in C, Rust and JavaScript, with no machine learning library and no third-party packages: the
tokenizer, the forward and backward passes, AdamW, the training loop and sampling are all written out by hand.

The three versions live in folders next to this repository (`../MyLLM-c`, `../MyLLM-rust`, `../MyLLM-js`) and are
not published yet. Each follows this repository's code closely: the same tokenizer and `tokenizer.json`, the same
model layouts (GPT-2 by default, and stage 4's RoPE, RMSNorm, SwiGLU, no-bias and grouped-query attention options)
with PyTorch's parameter names, and the same training loop and options as `train.py`. The ports save checkpoints
in safetensors, which Python reads through `myllm/safetensors.py`.

## Results

The same job in all four: Tiny Shakespeare, a 512-token vocabulary, the `tiny` preset (0.88M parameters),
1,000 steps of batch 32, on an Apple M4 Max.

| | Python (GPU) | Python (CPU) | C | Rust | JavaScript |
| --- | --- | --- | --- | --- | --- |
| Time per training step | 7.7 ms | 32.8 ms | 83.5 ms | 82.7 ms | 298 ms |
| Training tokens per second | 532,000 | 125,000 | 49,100 | 49,500 | 13,700 |
| 1,000 steps, start to finish | 9.5 s | 35 s | 88 s | 89 s | 320 s |
| Peak memory | 489 MB | 546 MB | 271 MB | 262 MB | 495 MB |
| Final validation loss | 3.2592 | 3.2592 | 3.2619 | 3.2619 | 3.2619 |
| Tokenizer training | 0.22 s | 0.22 s | 0.05 s | 0.04 s | 0.17 s |
| Sampling, tokens per second | 1,388 | 752 | 669 | 928 | 173 |
| Lines of code (without tests) | 673 | 673 | 2,601 | 2,777 | 1,662 |
| Lines of tests | | | 246 | 220 | 163 |
| Build | none | none | 0.8 s | 3.1 s | none |
| What you ship | PyTorch (555 MB) | PyTorch (555 MB) | 138 KB binary | 763 KB binary | 98 KB of source |
| Dependencies | PyTorch, NumPy | PyTorch, NumPy | a C compiler, OpenMP | none | none (Node) |

Lines of code count non-blank lines of the parts that do the same work (for Python: the tokenizer, model, trainer,
`train.py`, `prepare_data.py` and `generate.py`), leaving out comment-only lines, Python docstrings and the generated
Unicode table. The Python count doesn't include PyTorch, which supplies the backward pass, the optimizer and the
kernels. The 98 KB of JavaScript includes the generated table. The ports have no `--bf16` option, so all runs here
are in 32-bit floats. The two Python columns share the tokenizer, code and dependency figures, which don't
depend on the device.

Most figures come from one run of `compare.py`. The thread counts, single-thread times and the speeds before each
fix were measured separately, by hand; [performance](performance.md) says which.

In short:

- **All four compute the same thing.** Each port matches PyTorch's logits, loss, gradients and AdamW step within
  1e-6 on three model layouts, produces byte-identical token files, and the three ports print the same losses
  throughout a run because they share one random generator. See [correctness](correctness.md).
- **C and Rust are equally fast**, JavaScript is 3.6 times slower, and PyTorch on the same CPU is 2.5 times faster
  than C, mostly because its matrix products go to Apple's tuned Accelerate library. See
  [performance](performance.md).
- **Using fewer threads was faster.** One thread per performance core (12) took 14 to 21% less time than all 16,
  because the 4 efficiency cores held every parallel loop up.
- **The ports found a bug in the Python version**: the tokenizer's split rule drops underscores.
- **The ports are two and a half to four times as long as Python.** The backward pass is the hardest part to write, but most
  of the extra lines are things Python and PyTorch give for free: the tokenizer's scanner, JSON, safetensors, a hash
  map in C, and the command line and training loop bookkeeping. See [the code](code.md).

## Documents

- [correctness.md](correctness.md): the fixtures from PyTorch, what each test checks and to what bound, the shared
  random generator, checkpoints moving between versions, and the underscore bug.
- [performance.md](performance.md): training speed, memory, threads and efficiency cores, the tokenizer, sampling.
- [code.md](code.md): how each version is laid out, where the work went, and what each language was like for this.
- [compare.py](compare.py) and [results.json](results.json): the script that produced every number here, and its
  output.

## Reproducing

On macOS (peak memory is read from `/usr/bin/time -l`), with the three port folders next to this repository and
built (`make` in `MyLLM-c`, `cargo build --release` in `MyLLM-rust`; nothing for `MyLLM-js`), run from this
repository's root:

    python docs/compare/compare.py

It takes about 10 minutes and rewrites `results.json`. To time the builds it runs `make clean` and `cargo clean`
and builds both ports again. The time per step is read from the `metrics.jsonl` that
`train.py` writes from stage 5 on; with an older `train.py` the script falls back to the whole run's time divided by
the steps. The Python numbers come from `train.py` (the CPU run replaces
its device choice) and from timing `GPT.generate` directly.
