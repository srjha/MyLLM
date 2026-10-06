"""MyLLM back office: train models from files, URLs, Kafka topics and database tables; chat with them."""

import os
import re
import shutil
import threading
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from myllm import sources
from myllm.pipeline import load_model, read_meta
from myllm.trainer import PRESETS

from .jobs import JobManager

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
DATASETS_DIR = os.environ.get("DATASETS_DIR", "datasets")
DEFAULTS = {
    "datasets_dir": os.path.realpath(DATASETS_DIR),
    "kafka_bootstrap": os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"),
    "kafka_topic": os.environ.get("KAFKA_TOPIC", "myllm-demo"),
    "database_url": os.environ.get("DATABASE_URL", "sqlite:///demo.db"),
    "presets": {name: p for name, p in PRESETS.items()},
}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

os.makedirs(MODELS_DIR, exist_ok=True)
app = FastAPI(title="MyLLM back office")
jobs = JobManager(MODELS_DIR, DATASETS_DIR)


# ---------- request models ----------

class FileSource(BaseModel):
    type: Literal["file"]
    path: str = Field(min_length=1)


class UrlSource(BaseModel):
    type: Literal["url"]
    url: str = Field(min_length=1)


class KafkaSource(BaseModel):
    type: Literal["kafka"]
    bootstrap_servers: str = Field(min_length=1)
    topics: list[str] = Field(min_length=1)  # also accepts "a, b"
    json_field: str | None = None  # optional: use only this field of JSON messages
    max_messages: int = Field(100_000, ge=1)
    timeout_s: float = Field(10, gt=0, le=300)

    @field_validator("topics", mode="before")
    @classmethod
    def split_topics(cls, v):
        return sources.split_names(v)


class DbSource(BaseModel):
    type: Literal["db"]
    db_url: str = Field(min_length=1)
    tables: list[str] = []  # also accepts "a, b"; empty means every table
    max_rows: int = Field(1_000_000, ge=1)  # per table

    @field_validator("tables", mode="before")
    @classmethod
    def split_tables(cls, v):
        return sources.split_names(v)


class TrainRequest(BaseModel):
    source: FileSource | UrlSource | KafkaSource | DbSource = Field(discriminator="type")
    model_name: str
    base_model: str | None = None  # set to continue training an existing model
    preset: Literal["tiny", "small"] = "tiny"
    max_steps: int = Field(1500, ge=10, le=200_000)
    vocab_size: int = Field(512, ge=256, le=8192)

    @field_validator("model_name", "base_model")
    @classmethod
    def valid_name(cls, v):
        if v is not None and not NAME_RE.match(v):
            raise ValueError("use letters, digits, '.', '_' or '-' (max 64 characters)")
        return v


class ChatRequest(BaseModel):
    model: str
    message: str = Field(max_length=10_000)
    max_new_tokens: int = Field(200, ge=1, le=2000)
    temperature: float = Field(0.8, gt=0, le=2)
    top_k: int = Field(50, ge=1, le=1000)


class DbTablesRequest(BaseModel):
    db_url: str


# ---------- helpers ----------

def model_dir(name):
    if not NAME_RE.match(name):
        raise HTTPException(400, "invalid model name")
    path = os.path.join(MODELS_DIR, name)
    if not os.path.isfile(os.path.join(path, "model.pt")):
        raise HTTPException(404, f"model {name!r} not found")
    return path


_model_cache = {}  # name -> (mtime, tokenizer, model)
_generate_lock = threading.Lock()


def cached_model(name):
    path = model_dir(name)
    mtime = os.path.getmtime(os.path.join(path, "model.pt"))
    hit = _model_cache.get(name)
    if hit is None or hit[0] != mtime:  # reload after (re)training
        tok, model = load_model(path)
        hit = _model_cache[name] = (mtime, tok, model)
    return hit[1], hit[2]


# ---------- routes ----------

@app.get("/api/config")
def get_config():
    return DEFAULTS


@app.get("/api/files")
def list_files():
    root = os.path.realpath(DATASETS_DIR)
    out = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            full = os.path.join(dirpath, f)
            out.append({"path": os.path.relpath(full, root), "bytes": os.path.getsize(full)})
    return sorted(out, key=lambda x: x["path"])[:500]


@app.post("/api/db/tables")
def db_tables(req: DbTablesRequest):
    try:
        return sources.list_tables(req.db_url)
    except sources.SourceError as e:
        raise HTTPException(400, str(e))


@app.post("/api/train")
def train(req: TrainRequest):
    if req.base_model:
        model_dir(req.base_model)  # 404 if missing
    if jobs.busy_with(req.model_name):
        raise HTTPException(409, f"model {req.model_name!r} already has a job queued or running")
    return jobs.submit(req.model_dump()).to_dict()


@app.get("/api/jobs")
def list_jobs():
    return [j.to_dict() for j in jobs.list()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):
    job = jobs.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.to_dict(full=True)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: int):
    job = jobs.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    jobs.cancel(job)
    return job.to_dict()


@app.get("/api/models")
def list_models():
    out = []
    if os.path.isdir(MODELS_DIR):
        for name in sorted(os.listdir(MODELS_DIR)):
            path = os.path.join(MODELS_DIR, name)
            if os.path.isfile(os.path.join(path, "model.pt")):
                out.append({"name": name, "training": jobs.busy_with(name), **read_meta(path)})
    return out


@app.delete("/api/models/{name}")
def delete_model(name: str):
    path = model_dir(name)
    if jobs.busy_with(name):
        raise HTTPException(409, "model is being trained")
    shutil.rmtree(path)
    _model_cache.pop(name, None)
    return {"deleted": name}


@app.post("/api/chat")
def chat(req: ChatRequest):
    tok, model = cached_model(req.model)
    ids = tok.encode(req.message) or tok.encode("\n")
    with _generate_lock, torch.no_grad():
        out = model.generate(torch.tensor([ids]), req.max_new_tokens, temperature=req.temperature, top_k=req.top_k)
    return {"reply": tok.decode(out[0, len(ids):].tolist())}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
