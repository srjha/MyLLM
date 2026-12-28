# MyLLM

A small GPT-style language model built from scratch in PyTorch, with a back-office web UI to train it on your own data and a chat tab to try it.

## Quick start

You need Docker with Compose.

```bash
docker compose up --build
```

Then open **http://localhost:8000**.

![Train tab](docs/train.png)

This starts four services:

| Service | What it is |
| --- | --- |
| `app` | The back office (FastAPI and a plain JS UI) and the training worker |
| `kafka` | Single-node Apache Kafka (KRaft). Reachable from your machine at `localhost:29092` |
| `postgres` | PostgreSQL 16. Reachable from your machine at `localhost:5433` (user, password and database are all `myllm`) |
| `seed` | Runs once: loads demo data (Shakespeare speeches) into Kafka and Postgres, then exits |

Trained models are stored in the `models` Docker volume, so they survive restarts.

## Back office

### Train tab

Pick a data source, name the model and press **Train** (for a file) or **Learn** (for the other sources). The right-hand panel shows live progress: a loss chart, stats and logs. You can stop a job at any time; the best checkpoint so far is kept.

| Source | What to enter | Demo value |
| --- | --- | --- |
| **File** | A path relative to the `datasets/` folder (mounted at `/datasets`) | `tinyshakespeare.txt` |
| **URL** | Any http(s) URL. HTML pages are reduced to their visible text | `https://www.gutenberg.org/cache/epub/1342/pg1342.txt` |
| **Kafka topics** | Bootstrap servers and one or more topics, separated by commas. Each topic is read from the beginning | `kafka:9092`, topics `myllm-demo, myllm-speakers` |
| **Database tables** | A SQLAlchemy URL and one or more tables, separated by commas. Leave Tables blank to read every table. **Load tables** shows the tables as chips you can click | `postgresql+psycopg2://myllm:myllm@postgres:5432/myllm`, tables blank |

**No column picking.** Every column of every table, and every field of JSON Kafka messages, is read and turned into text automatically:

- Identifier and bookkeeping columns (`id`, `*_id`, `created_at`, `updated_at`, and so on), empty values and binary data are dropped.
- Columns holding free text (long or multi-line strings) become the body, and the other fields become its heading. A row `{speaker: "ROMEO", line: "But soft..."}` becomes `ROMEO:` followed by the line.
- Rows with no free text are structured data, written as `name: GLOUCESTER, speeches: 211, words: 7023`.
- Nested JSON is flattened (`user.name: Bo`). Plain-text Kafka messages are used as they are. If you only want one field of each JSON message, fill in "Only this JSON field".

The demo seeds two topics (`myllm-demo` with speeches and `myllm-speakers` with per-character stats) and two matching tables (`shakespeare_lines` and `speakers`), so you can try learning from several at once.

**Start from** lets you continue training an existing model on new data instead of starting fresh.

A model needs at least about 5,000 characters of text (`tiny`) or 10,000 (`small`).

### Jobs and Models tabs

- **Jobs**: all training jobs, with their status and validation loss. Job history is kept in memory and clears when the app restarts; trained models are kept.
- **Models**: every trained model, with its source, size and loss. Each one has a button to chat with it and one to delete it.

### Chat tab

Pick a model and type. The model continues your text.

![Chat tab](docs/chat.png)

These models are trained from scratch on whatever you give them. They learn the style and vocabulary of that text, but they don't follow instructions or know facts the way ChatGPT does. A 0.9M-parameter model trained for a few minutes produces text that looks like its training data but rarely makes sense. Use the `small` preset, more steps and more data (ideally on a GPU) for better results.

## Using it without Docker

```bash
pip install -r requirements.txt -r requirements-server.txt
uvicorn server.app:app --reload        # back office on http://localhost:8000
```

Or use the command-line scripts directly:

```bash
python prepare_data.py                      # or: --input your_text.txt
python train.py --preset tiny --max-steps 1500
python generate.py --prompt "ROMEO:" --max-new-tokens 200
```

To score models on the fixed evaluation sets (bits per byte, next-word accuracy against a word-pair baseline, and samples):

```bash
python scripts/make_eval_sets.py            # once: downloads about 10 MB into data/eval/
python scripts/evaluate.py checkpoints/my-model
```

To build the large corpus (FineWeb-Edu and TinyStories: download, clean, remove overlap with the evaluation sets, tokenize with the frozen 32,768-token vocabulary, and write memory-mapped shards to `data/shards/`), then train on it:

```bash
python scripts/prepare_corpus.py            # about 12 GB of downloads, then about 10 minutes
python train.py --data-dir data/shards/tinystories --preset small --bf16
python scripts/story_samples.py checkpoints/model.pt
```

The model defaults to the GPT-2 layout. Newer choices can be switched on one at a time, or all together for the
Llama layout: `--pos rope`, `--norm rmsnorm`, `--mlp swiglu`, `--no-bias`, `--kv-heads 2` (grouped-query
attention). `scripts/arch_sweep.py` measures each of them on the same 200M tokens.

`train.py` saves full training state at every eval. If a run is interrupted, rerun it with `--resume`; it continues exactly where it left off.

## How it works

For the full design (tokenizer, model, training, data sources and back office), see [docs/DESIGN.md](docs/DESIGN.md).

The same model written again in C, Rust and JavaScript without any machine learning library, and how the four compare
on correctness, speed, memory and code, is in [docs/compare](docs/compare/README.md).

| File | What it does |
| --- | --- |
| `myllm/tokenizer.py` | Byte-level BPE tokenizer: learns merges from raw bytes |
| `myllm/model.py` | Decoder-only transformer: causal self-attention, MLP, pre-norm blocks, weight tying, KV-cached generation; optional RoPE, RMSNorm, SwiGLU, no bias and grouped-query attention |
| `myllm/trainer.py` | Training loop: AdamW, warmup plus cosine learning rate, gradient clipping, evals |
| `myllm/pipeline.py` | Text to tokenizer to model directory (`tokenizer.json`, `model.pt`, `meta.json`) |
| `myllm/sources.py` | Reads text from files, URLs, Kafka topics and database tables |
| `server/` | FastAPI back end, training job queue and the web UI |
| `scripts/seed_demo.py` | Loads the demo data into Kafka and Postgres |
| `scripts/make_eval_sets.py`, `scripts/evaluate.py` | Freeze the evaluation sets, and score models on them |
| `scripts/bench_speed.py` | Time training at the GPT-2 size across batch sizes, precision and `torch.compile` |
| `scripts/prepare_corpus.py`, `myllm/shards.py` | Clean, decontaminate, tokenize and shard the corpus; read shards through memory mapping |
| `scripts/story_samples.py` | Stories from 10 fixed openings, for the TinyStories demo |
| `scripts/arch_sweep.py` | Train the `small` shape once per architecture change on the same tokens, and compare bits per byte against the seed noise |
| `scripts/download_corpus.py` | Download the stage 3 corpus (FineWeb-Edu, TinyStories) at pinned revisions, resumable, checked against the Hub's SHA-256 |

## Tests

```bash
python -m pytest tests
KAFKA_BOOTSTRAP=localhost:29092 python -m pytest tests/test_sources.py   # also test against the Compose Kafka
```
