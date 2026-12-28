# The code in each language

The four versions do the same work and are laid out the same way, so they can be read side by side.

| Part | Python | C | Rust | JavaScript |
| --- | --- | --- | --- | --- |
| Tokenizer | `myllm/tokenizer.py` | `src/tokenizer.c` | `src/tokenizer.rs` | `src/tokenizer.js` |
| Unicode classes for the split rule | Python's `re` | `src/charclass.h` (generated) | `src/charclass.rs` (generated) | `src/charclass.js` (generated) |
| Model, forward and backward | `myllm/model.py` (backward by autograd) | `src/model.c` | `src/model.rs` | `src/model.js`, `src/kernels.js` |
| Threads | PyTorch | OpenMP | `src/util.rs` (a small pool on `std::thread`) | `src/pool.js` (`worker_threads`, `SharedArrayBuffer`, `Atomics`) |
| Checkpoints | `torch.save` (and `myllm/safetensors.py`) | `src/safetensors.c` | `src/safetensors.rs` | `src/safetensors.js` |
| JSON | standard library | `src/json.c` | `src/json.rs` | standard library |
| Random numbers | PyTorch | `src/rng.c` | `src/rng.rs` | `src/rng.js` |
| Training loop | `myllm/trainer.py`, `train.py` | `src/main.c` | `src/train.rs` | `src/train.js` |
| Command line | `prepare_data.py`, `train.py`, `generate.py` | `src/main.c` | `src/main.rs` | `bin/myllm.js` |

The ports use no machine learning library and no third-party packages at all: the C version needs only a compiler
and OpenMP (on macOS, Homebrew's `libomp`; without it the build runs on one thread), the Rust version has an empty `[dependencies]`, and the JavaScript version has no `node_modules`.

## Where the work went

**The backward pass.** PyTorch derives it; the ports write it out. It is about as long as the forward pass and the
part the fixtures were most needed for, but not where most of the extra lines are: those go to things Python and
PyTorch provide, such as the tokenizer's scanner, JSON, safetensors, a hash map in C, and the command line and
training loop bookkeeping. The pieces that took the most
care were attention with grouped-query heads (several query heads add into one key/value head's gradient, so the
threads are split by key/value head to keep them from writing to the same memory), the RoPE backward pass (the
inverse rotation), and the tied embedding, whose gradient comes from both the input lookup and the output layer.

**The tokenizer's split rule.** Python uses a regular expression with Unicode classes. The ports have no such
engine (C and Rust have none built in, and JavaScript's differs from Python's on `\w`), so each has a hand-written
scanner that follows the alternatives in order, including the backtracking in `\s+(?!\S)`, over a table of character
classes generated from Python's `re`.

**Speed.** A first direct translation is easy to get right and slow. The changes that mattered:

- C: a matrix kernel that keeps a 4×4 block of sums in vector registers. Clang does not vectorise a plain dot
  product of floats on its own, because that would change the order of the additions.
- Rust: the same kernel, but with bounds checks out of the inner loop (raw pointers in one function). With the
  checks in, the compiler did not vectorise it and the Rust version ran at half the speed of C.
- JavaScript: the backward products rewritten as forward products on transposed copies. Adding a scaled row into
  another element by element was three times slower in V8 than a dot product over contiguous memory.
- All three: one thread per performance core, and small loops kept on one thread (see
  [performance](performance.md)).

## What each language was like for this

**C** reads almost like the equations, and OpenMP
turns a loop into a parallel one with one line. Nothing stops a wrong index; the fixture tests and finite
differences were what caught mistakes.

**Rust** needed the most thought about memory. The model keeps all its buffers in one struct, and handing several
of them to a function, some to read and one to write, is exactly what the borrow checker questions. Splitting the
gradient buffer into separate slices for a weight and its bias, and sharing output buffers between threads, needed
small helpers (`split_at_mut`, and a pointer wrapper with the safety argument written next to it).

**JavaScript** was quick to write and the slowest to run. It stores 32-bit floats like the others but does its arithmetic in
64-bit floats, and there is no SIMD and no way to keep a block of sums in vector registers.
Threads mean separate workers with shared memory and hand-built signalling through `Atomics`; a worker that started
late and missed its first wake-up was the one hang found during the work.

**Python with PyTorch** is the shortest by far and, on this machine's CPU, the fastest: its matrix products go to a
tuned vendor library. The ports show every operation it hides.
