# Speed and memory

The tables of training, tokenizer and sampling figures come from one run of [`compare.py`](compare.py) on an Apple
M4 Max (12 performance cores and 4 efficiency cores), with PyTorch 2.16, Apple clang 21, Rust 1.101 and Node 25. The
raw figures are in [`results.json`](results.json). The thread comparison, the single-thread times and the speeds
before each fix were measured separately by hand, on the same machine.

## The job

Tiny Shakespeare (1.1 MB of text), a 512-token vocabulary, the `tiny` preset (4 layers, 4 heads, width 128,
context 128, 0.88M parameters), batch 32 (4,096 tokens a step), 1,000 steps of the cosine schedule, seed 1337,
evaluation every 250 steps on 20 batches. Every version trains on the same token files.

## Training

| | Time per step | Tokens per second | Whole run | Peak memory | Final validation loss |
| --- | --- | --- | --- | --- | --- |
| Python, PyTorch on the GPU (MPS) | 7.7 ms | 532,000 | 9.5 s | 489 MB | 3.2592 |
| Python, PyTorch on the CPU | 32.8 ms | 125,000 | 35 s | 546 MB | 3.2592 |
| C | 83.5 ms | 49,100 | 88 s | 271 MB | 3.2619 |
| Rust | 82.7 ms | 49,500 | 89 s | 262 MB | 3.2619 |
| JavaScript (Node) | 298 ms | 13,700 | 320 s | 495 MB | 3.2619 |

Time per step is the median over the run, leaving out the first 5 steps. The whole run includes start-up and the
five evaluations. Peak memory is the maximum resident size reported by `/usr/bin/time -l`.

The three ports print the same final loss because they start from the same weights and see the same batches (see
[correctness](correctness.md)). PyTorch starts from different random weights, so its loss differs by a few
thousandths; scored by Python on the same 50 validation batches, the ports' checkpoints give 3.2495 and PyTorch's
3.2557. That gap is most likely the luck of the starting weights, not a difference in what is computed.

### What the numbers say

**C and Rust run at the same speed.** Both use the same matrix kernel, a 4×4 block of sums kept in vector
registers, on 12 threads (C splits the work over rows and columns, Rust over rows only). Rust was at half the speed
of C until the bounds checks came out of that one inner loop.

**JavaScript is 3.6 times slower than C.** It stores 32-bit floats but does its arithmetic in 64-bit floats with
no SIMD, so each multiply-add does one number where C does four. 3.6× is close to that, so the rest of its overhead
(the JIT, the worker threads, typed array access) probably costs little, though I haven't measured it apart.

**PyTorch on the same CPU is 2.5 times faster than C.** That is mostly because PyTorch on this machine hands its
matrix products to Apple's Accelerate library, which is tuned for this chip and can use its matrix hardware; its
attention is also one fused operation (`scaled_dot_product_attention`). A hand-written kernel can't reach
that without the same hardware-specific work, and the point of the ports is to keep every operation readable. The
GPU is another 4 times faster still, on a model this small.

**Memory.** C and Rust hold the weights, gradients, both Adam moments and every activation of a batch: about
270 MB for this model, almost all of it activations (the attention weights alone are 4 layers × 32 × 4 heads ×
128 × 128 floats, 33 MB). JavaScript needs about twice that, probably mostly Node itself and the 11 worker
threads, each with its own JavaScript engine; the transposed copies its backward pass keeps are about 26 MB.
PyTorch's figure includes the library.

## Threads: fewer can be faster

The ports first used all 16 cores. On this chip 4 of them are efficiency cores, slower than the other 12, and every
parallel loop splits its work into equal parts. The loop then ends when the slowest part does, so the fast cores
wait for the slow ones.

| 40 steps of the same job | 12 threads | 16 threads |
| --- | --- | --- |
| C | 3.0 s | 3.5 s |
| Rust | 3.3 s | 4.2 s |

All three ports now use one thread per performance core by default (`hw.perflevel0.physicalcpu` on macOS; all
cores elsewhere), and `--threads` overrides it. PyTorch already uses 12 threads here.

On one thread, a step takes 0.71 s in C, 0.83 s in Rust and about 2.9 s in JavaScript. With 12 threads C runs
8.5 times faster than on one.

A Rust thread pool that kept its workers spinning between loops, as OpenMP does, made things slower, not faster:
with every core busy spinning, the main thread, which does the serial work between loops, lost its core. The pool
now spins only briefly before sleeping.

## Tokenizer

| | Training (vocabulary 512) | Encoding 1.1 MB |
| --- | --- | --- |
| Python | 0.22 s | 0.11 s |
| C | 0.05 s | 0.03 s |
| Rust | 0.04 s | 0.02 s |
| JavaScript | 0.17 s | 0.05 s |

The three ports produce byte-identical `tokenizer.json`, `train.bin` and `val.bin`, and their token ids match
Python's. Training is quick everywhere because
all four keep pair counts up to date as merges happen, instead of counting again after each merge.

## Sampling

500 tokens after the prompt `ROMEO:`, temperature 0.8, top-k 50, with a key/value cache.

| | Tokens per second |
| --- | --- |
| Python, GPU | 1,388 |
| Rust | 928 |
| Python, CPU | 752 |
| C | 669 |
| JavaScript | 173 |

The context is 128 tokens, so once the prompt and the new tokens reach 128 the window is full and positions shift; every version
then rebuilds the cache from the last 128 tokens before each new token, as Python's `generate` does. The rebuild is
one batched forward pass. The first port versions rebuilt it with 128 one-token steps instead; the C version then ran at
40 tokens per second.

Small products (one token at a time) run on one thread in the ports, since starting 12 threads for them costs more
than the work. Most of the time goes into the batched rebuilds; I haven't looked into why Rust is faster than C
at them.
