# MyLLM design

This document describes how MyLLM is built: the tokenizer, the transformer, the training loop, how data from files, URLs, Kafka and databases becomes training text, and how the back office trains and serves models. For setup and usage, see the [README](../README.md).

## 1. Goals and non-goals

**Goals**

- A GPT-style language model written from scratch in PyTorch, small enough to read in one sitting (about 800 lines in `myllm/`).
- Train it on your own data from files, URLs, Kafka topics and database tables, without writing code.
- Run everything locally with `docker compose up --build`, CPU friendly by default.

**Non-goals**

- Competing with pretrained LLMs. Models are trained from scratch on one dataset, so they learn its style and vocabulary but don't follow instructions or know facts.
- Multi-user production serving. There is no authentication, the app binds to `127.0.0.1`, jobs run one at a time and job history lives in memory.

## 2. System overview

```mermaid
flowchart LR
    subgraph Sources
        F[File in /datasets]
        U[URL]
        K[Kafka topics]
        D[Database tables]
    end
    F & U & K & D --> S[sources.py<br/>read and render to text]
    S --> P[pipeline.py<br/>train_on_text]
    P --> T[tokenizer.py<br/>BPE training]
    P --> TR[trainer.py<br/>train_loop]
    TR --> M[model.py<br/>GPT]
    P --> DIR[(Model directory<br/>tokenizer.json, model.pt, meta.json)]
    DIR --> API[server/app.py<br/>/api/chat]
    UI[Back office UI] -->|/api/train| J[server/jobs.py<br/>JobManager]
    J --> S
    UI -->|/api/chat| API
```

| Layer | File | Responsibility |
| --- | --- | --- |
| Tokenizer | `myllm/tokenizer.py` | Byte-level BPE: learn merges, encode, decode, save and load |
| Model | `myllm/model.py` | Decoder-only transformer and KV-cached sampling |
| Training | `myllm/trainer.py` | Presets, optimizer, learning-rate schedule, batching, eval and the one training loop |
| Pipeline | `myllm/pipeline.py` | Raw text to a finished model directory, and loading one back |
| Sources | `myllm/sources.py` | Read files, URLs, Kafka and databases and render records as text |
| Back office | `server/app.py`, `server/jobs.py`, `server/static/` | REST API, background training worker, web UI |
| CLI | `prepare_data.py`, `train.py`, `generate.py` | The same library from the command line, with `--resume` |

The training loop lives only in `trainer.train_loop`. `train.py` (CLI) and `pipeline.train_on_text` (used by the back office) both call it.

## 3. Tokenizer

A byte-level byte-pair-encoding (BPE) tokenizer, the same idea GPT-2 uses, written from scratch.

**Vocabulary.** Ids 0 to 255 are the raw bytes, so any UTF-8 text can be encoded and nothing is ever out of vocabulary. Each further id is a learned merge of two existing tokens. The default vocabulary is 512 (256 bytes plus 256 merges); the UI allows 256 to 8192.

**Pre-splitting.** Before training or encoding, text is split by a regex into contractions, words (with their leading space), numbers, punctuation runs and whitespace:

```
'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+
```

Merges never cross these chunk boundaries, so tokens don't straddle a word and the space after it.

**Training.** Identical chunks are counted once (`count_chunks`, a `Counter`, which also accepts a stream of documents). Then, until the vocabulary reaches the requested size, the most frequent adjacent pair, weighted by chunk frequency, gets a new id and is replaced everywhere. Pair counts are kept up to date incrementally rather than recounted after each merge: a heap holds the counts, and each pair remembers which chunks contain it, so a merge only touches those chunks. Ties go to the smaller pair. A test checks that this gives exactly the merges of the plain recount. On 1 GB of FineWeb-Edu, 32,496 merges take 72 seconds and 4.8 GB of memory.

**Special tokens.** `SPECIAL_TOKENS` lists 16: `<|endoftext|>` between documents, then system, user, assistant, end of turn, tool call and tool result for later stages, and 9 reserved. They take the last ids of the vocabulary, so their ids don't depend on how many merges were found. `encode` never produces them from text; code inserts them where they belong.

**Encoding** applies, within each chunk, the earliest-learned merge available, repeatedly, until no merge applies. **Decoding** concatenates each id's bytes and decodes UTF-8 with `errors="replace"`, so a sample cut mid-character can't crash.

**Storage.** `tokenizer.json` holds the ordered merge list `[[a, b, new_id], ...]` and the special tokens `[[name, id], ...]`; the vocabulary is rebuilt from them on load. Files without special tokens still load.

## 4. Model

A decoder-only transformer (GPT architecture) in `myllm/model.py`.

```mermaid
flowchart TB
    IDS[Token ids, B x T] --> TE[Token embedding]
    IDS --> PE[Learned position embedding]
    TE & PE --> ADD((+)) --> DROP[Dropout]
    DROP --> B1[Block 1] --> BN[... Block n_layer]
    BN --> LN[Final LayerNorm] --> HEAD[Linear head<br/>tied to token embedding]
    HEAD --> LOGITS[Logits, B x T x vocab]
```

### Configuration and presets

`GPTConfig` holds `vocab_size`, `block_size` (context length), `n_layer`, `n_head`, `n_embd` and `dropout`. The UI and CLI choose one of two presets from `trainer.PRESETS`:

| Preset | Layers | Heads | Embedding | Context | Dropout | Parameters (vocab 512) |
| --- | --- | --- | --- | --- | --- | --- |
| `tiny` | 4 | 4 | 128 | 128 tokens | 0.0 | 0.88M |
| `small` | 6 | 6 | 384 | 256 tokens | 0.1 | 10.9M |

`tiny` trains in minutes on a CPU. `small` wants a GPU (CUDA or Apple MPS, picked automatically by `pick_device`).

### Transformer block

Each block is **pre-norm**: `x = x + attn(ln1(x))`, then `x = x + mlp(ln2(x))`. Normalizing before each sub-layer keeps the residual path clean and trains stably without careful tuning.

- **Causal self-attention.** One linear layer produces queries, keys and values, which are split into `n_head` heads. Attention uses PyTorch's fused `scaled_dot_product_attention` with `is_causal=True`, so each position sees only itself and earlier positions, and PyTorch picks the fastest kernel available (Flash or memory-efficient attention). An output projection and dropout follow.
- **MLP.** `Linear(n_embd, 4·n_embd)`, GELU, `Linear(4·n_embd, n_embd)`, dropout.

### Other choices

- **Weight tying.** The output head shares its weights with the token embedding. This saves `vocab_size × n_embd` parameters and usually helps small models.
- **Initialization.** Linear and embedding weights are drawn from N(0, 0.02); biases start at zero.
- **Loss.** Cross-entropy between the logits at each position and the next token.

### Generation and the KV cache

`GPT.generate` samples one token at a time:

1. Divide the last position's logits by `temperature` (0.8 by default in chat).
2. If `top_k` is set (50 by default), keep only the k most likely tokens.
3. Sample from the softmax.

Without a cache, every new token would rerun the model over the whole context. Instead, each attention layer returns its keys and values, and `forward(..., kv_cache=list)` keeps them in a per-layer list. After the prompt has been processed once, each step feeds only the newest token, which turns generation from quadratic into roughly linear work.

When the context window (`block_size`) is full, position embeddings would shift, so the cache is dropped and rebuilt on the last `block_size` tokens. When several new tokens are processed against an existing cache, an explicit lower-triangular mask offset by the cache length replaces `is_causal`.

## 5. Training

### From text to batches (`pipeline.train_on_text`)

1. **Tokenizer.** A new model trains a fresh BPE tokenizer on the text. Continuing from a base model reuses its tokenizer, so token ids keep their meaning.
2. **Encode** the whole text to a `uint16` NumPy array.
3. **Minimum size.** At least `20 × (block_size + 2)` tokens are required (2,600 for `tiny`, 5,160 for `small`); otherwise training fails with a clear message instead of overfitting a handful of sentences.
4. **Split** into the first 90% for training and the last 10% for validation. Splitting by position, not randomly, keeps validation text unseen.
5. **Batches** are random windows: `x` is `block_size` tokens starting at a random offset and `y` is the same window shifted by one. Batch size is 32.

### Optimizer and schedule (`trainer.py`)

- **AdamW**, betas (0.9, 0.95), weight decay 0.1 on matrices only, not on biases or LayerNorm parameters.
- **Learning rate**: linear warmup, then cosine decay to 10% of the peak.

  | | Peak learning rate | Warmup steps |
  | --- | --- | --- |
  | New model | 1e-3 | 100 |
  | Continue from a model | 3e-4 (0.3 × 1e-3) | 20 |

  Continued training uses gentler updates so it adapts to the new data without wiping out what the model already learned.
- **Gradient clipping** at a global norm of 1.0.
- **Steps**: 1,500 by default in the UI (10 to 200,000 allowed).

### Evaluation and checkpoints

Every 100 steps (and at the last step), `estimate_loss` averages the loss over 10 batches of each split with the model in eval mode. Whenever validation loss improves, the model is saved to `model.pt` with `save_atomic`, which writes to a temporary file and then renames it, so an interrupted save never leaves a corrupt checkpoint. The saved model is therefore always the best one so far, not the last.

`train_loop` checks `should_stop()` before every step. When a job is cancelled, it evaluates once more and returns, and the best checkpoint is kept.

The CLI `train.py` also saves full training state (optimizer, step, RNG state) beside the checkpoint at every eval, and `--resume` continues exactly where an interrupted run stopped.

### The yardstick (`scripts/evaluate.py`)

Training loss only compares runs that share a tokenizer and a dataset. To compare any two models, `scripts/make_eval_sets.py` freezes three held-out sets in `data/eval/` (about 5 MB of FineWeb-Edu from the CC-MAIN-2025-26 dump, about 5 MB of TinyStories validation, and the last 10% of Tiny Shakespeare), with SHA-256 sums in `SHA256SUMS.json`. `scripts/evaluate.py` refuses to run if a set has changed, and reports:

- **Bits per byte** on each set: the summed loss of every predicted token, in bits, divided by the bytes those tokens cover. Windows of `block_size` tokens overlap by half, and each token is scored once, with up to a full window of context.
- **Next-word accuracy**: 1,500 four-choice questions on the unseen end of Tiny Shakespeare, with a fixed seed, next to a word-pair baseline (the option that most often follows the previous word in the training text).
- **Samples** from 10 fixed prompts with fixed seeds.

Results go to `results/stage-NN/eval-<model>.json`, which is committed. The numbers are equal to four decimals between runs, and between the CPU and the Mac GPU.

### Speed on the Mac GPU (`scripts/bench_speed.py`)

`train_loop` takes `amp_dtype` (run the forward pass under `torch.autocast`, for example in bfloat16) and `on_step`
(called after every step). `scripts/bench_speed.py` uses both to time a GPT-2-sized model (12 layers, width 768,
context 1024, vocabulary 32,768: 111M parameters) over batch sizes, float32 against bfloat16, and `torch.compile` on
and off, and appends a row per setting to `results/stage-NN/speed.jsonl`.

On an M4 Max (48 GB), bfloat16 with `torch.compile` is fastest: about 13,500 tokens per second at batch 16, using
15 GB, against 12,250 for float32 with compile. Speed held steady over 30 minutes, and the bfloat16 loss matched
float32. At that rate 2.5 billion tokens take about two days.

### Model directory

Each trained model is one directory (in the `models` Docker volume in Compose):

| File | Contents |
| --- | --- |
| `tokenizer.json` | BPE merges |
| `model.pt` | `{"model": state_dict, "config": GPTConfig as a dict}`, best validation loss |
| `meta.json` | Created time, source description, base model, characters, tokens, parameters, config, steps, best validation loss, training seconds |

Because the config travels with the weights, `load_model` can rebuild any model without knowing its preset.

## 6. Data sources

`myllm/sources.py` turns each source into one plain-text string.

| Source | How it is read | Safeguards |
| --- | --- | --- |
| File | A path relative to `/datasets` | Path traversal outside the folder is rejected; 50 MB cap |
| URL | `http`/`https` fetch; HTML is reduced to visible text (scripts, styles, `head`, `nav`, `footer` and similar skipped) | Other schemes rejected; 30 s timeout; 50 MB cap |
| Kafka | One or more topics, each read from the earliest offset with no consumer group and no committed offsets, so reading never disturbs other consumers | Missing topics fail with the list of available ones; message cap (100,000) and idle timeout (10 s) per topic |
| Database | A SQLAlchemy URL and a list of tables, or every table when blank | Row cap (1,000,000); unknown tables fail clearly |

### Turning records into text

Database rows and JSON Kafka messages have arbitrary columns, so `records_to_text` decides how to render them without the user picking columns. Columns are classified once per table or topic so every record gets the same shape:

1. **Drop noise.** Identifier and bookkeeping fields (`id`, `uuid`, `*_id`, `*_uuid`, `created_at`, `updated_at`, and so on), empty values and binary data. Nested JSON is flattened to dotted keys (`user.name`), and lists of scalars become comma-separated values.
2. **Find free text.** A column is *body* text if it is always a string and at least one value is longer than 60 characters or spans several lines.
3. **Render.**
   - With a body: the other fields become a heading and the body follows. `{speaker: "ROMEO", line: "But soft..."}` becomes `ROMEO:` then the line.
   - Without a body (structured data): `name: GLOUCESTER, speeches: 211, words: 7023`.

Plain-text Kafka messages are used as they are, and "Only this JSON field" picks one field of each JSON message. Records are joined with blank lines when any is multi-line, otherwise one per line.

## 7. Back office

### Training jobs (`server/jobs.py`)

```mermaid
stateDiagram-v2
    [*] --> queued: POST /api/train
    queued --> cancelled: cancel
    queued --> collecting: worker picks it up
    collecting --> training: text collected
    collecting --> failed: source error
    collecting --> cancelled: cancel
    training --> done
    training --> cancelled: cancel (best checkpoint kept)
    training --> failed: too little text or error
```

- One background worker thread takes jobs from a queue and runs them one at a time, so two training runs never compete for the CPU or GPU.
- A model name can have only one queued or running job (409 otherwise), and a model being trained can't be deleted.
- Each job records its logs and every evaluation's train and validation loss, which the UI polls to draw the live loss chart.
- Any exception marks the job failed and the worker keeps running.
- Job history is in memory and clears on restart; trained models are kept on disk.

### API (`server/app.py`)

| Method and path | Purpose |
| --- | --- |
| `GET /api/config` | Defaults for the UI (datasets folder, Kafka bootstrap and topic, database URL, presets) |
| `GET /api/files` | Files available under `/datasets` |
| `POST /api/db/tables` | List tables for a database URL |
| `POST /api/train` | Queue a training job |
| `GET /api/jobs`, `GET /api/jobs/{id}` | Job list, and one job with logs and loss history |
| `POST /api/jobs/{id}/cancel` | Cancel a job |
| `GET /api/models`, `DELETE /api/models/{name}` | List models with their `meta.json`, delete one |
| `POST /api/chat` | Generate a continuation |

Requests are validated with Pydantic. Model names must match `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`, which also keeps them safe to use as directory names.

### Serving chat

- Loaded models are cached in memory by name together with the `model.pt` modification time, so retraining a model reloads it automatically on the next chat.
- Generation runs under a lock, one request at a time, to keep CPU use predictable.
- The model *continues* the message: the reply is the generated text after the prompt. Temperature (0 to 2), top-k and up to 2,000 new tokens are adjustable.

## 8. Deployment

`docker compose up --build` starts four services:

| Service | Role |
| --- | --- |
| `app` | FastAPI back office and the training worker on `127.0.0.1:8000`. Mounts `./datasets` and the `models` volume |
| `kafka` | Single-node Apache Kafka 3.9 in KRaft mode, also at `localhost:29092` |
| `postgres` | PostgreSQL 16, also at `localhost:5433` |
| `seed` | Runs once: writes Shakespeare speeches and per-speaker stats to the `myllm-demo` and `myllm-speakers` topics and the `shakespeare_lines` and `speakers` tables, then exits |

`app` and `seed` wait for Kafka and Postgres health checks before starting.

## 9. Limitations and possible extensions

**Limitations**

- Small models trained from scratch produce text in the style of their data but rarely make sense, and they have no general language knowledge.
- Numbers are only tokens, so the model can't calculate.
- The whole dataset is read into memory before training; there is no streaming.
- Training is single process and single device, one job at a time.

**Natural extensions**

- Larger presets that use the mixed precision and `torch.compile` options `train_loop` now has.
- Rotary position embeddings to replace learned positions.
- Per-record loss scoring through the API, to flag unusual Kafka messages or table rows (anomaly detection).
- Fine-tuning a pretrained open model instead of training from scratch, reusing the same sources and job system.
