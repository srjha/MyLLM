"""In-process job queue: training jobs run one at a time on a background thread."""

import itertools
import os
import queue
import threading
import time
import traceback

from myllm import sources
from myllm.pipeline import TrainingError, train_on_text

MAX_LOG_LINES = 500


class Job:
    _ids = itertools.count(1)

    def __init__(self, request):
        self.id = next(self._ids)
        self.request = request
        self.status = "queued"  # queued -> collecting -> training -> done | failed | cancelled
        self.created = time.time()
        self.finished = None
        self.logs = []
        self.losses = []  # [{"step", "train", "val"}]
        self.error = None
        self.meta = None
        self.cancel_requested = False

    def log(self, line):
        self.logs.append(f"{time.strftime('%H:%M:%S')} {line}")
        del self.logs[:-MAX_LOG_LINES]

    def to_dict(self, full=False):
        d = {
            "id": self.id,
            "status": self.status,
            "model_name": self.request["model_name"],
            "source": describe_source(self.request["source"]),
            "max_steps": self.request["max_steps"],
            "created": self.created,
            "finished": self.finished,
            "error": self.error,
            "last_loss": self.losses[-1] if self.losses else None,
        }
        if full:
            d.update(logs=self.logs, losses=self.losses, meta=self.meta, request=self.request)
        return d


def describe_source(src):
    kind = src["type"]
    if kind == "file":
        return f"file: {src['path']}"
    if kind == "url":
        return f"url: {src['url']}"
    if kind == "kafka":
        return f"kafka: {src['topic']} @ {src['bootstrap_servers']}"
    if kind == "db":
        return f"db: {src['table']} ({', '.join(src['columns'])})"
    return kind


class JobManager:
    def __init__(self, models_dir, datasets_dir):
        self.models_dir = models_dir
        self.datasets_dir = datasets_dir
        self.jobs = {}
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True, name="trainer").start()

    def submit(self, request):
        job = Job(request)
        with self._lock:
            self.jobs[job.id] = job
        job.log(f"queued: {describe_source(request['source'])} -> model {request['model_name']!r}")
        self._queue.put(job)
        return job

    def cancel(self, job):
        job.cancel_requested = True
        if job.status == "queued":
            job.status = "cancelled"
            job.finished = time.time()
            job.log("cancelled before start")

    def list(self):
        with self._lock:
            return sorted(self.jobs.values(), key=lambda j: j.id, reverse=True)

    def busy_with(self, model_name):
        return any(j.request["model_name"] == model_name and j.status in ("queued", "collecting", "training")
                   for j in self.list())

    def collect_text(self, src):
        kind = src["type"]
        if kind == "file":
            return sources.read_file(src["path"], self.datasets_dir)
        if kind == "url":
            return sources.fetch_url(src["url"])
        if kind == "kafka":
            return sources.read_kafka(
                src["bootstrap_servers"], src["topic"], max_messages=src.get("max_messages") or 100_000,
                timeout_s=src.get("timeout_s") or 10, json_field=src.get("json_field") or None,
            )
        if kind == "db":
            return sources.read_table(src["db_url"], src["table"], src["columns"],
                                      max_rows=src.get("max_rows") or 1_000_000)
        raise sources.SourceError(f"unknown source type {kind!r}")

    def _worker(self):
        while True:
            job = self._queue.get()
            if job.status == "cancelled":
                continue
            try:
                self._run(job)
            except (sources.SourceError, TrainingError) as e:
                job.status, job.error = "failed", str(e)
                job.log(f"failed: {e}")
            except Exception as e:  # keep the worker alive whatever happens
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                job.log(traceback.format_exc())
            finally:
                job.finished = time.time()

    def _run(self, job):
        req = job.request
        job.status = "collecting"
        job.log(f"reading {describe_source(req['source'])}")
        text = self.collect_text(req["source"])
        job.log(f"collected {len(text):,} characters")
        if job.cancel_requested:
            job.status = "cancelled"
            return

        job.status = "training"
        base_dir = os.path.join(self.models_dir, req["base_model"]) if req.get("base_model") else None
        job.meta = train_on_text(
            text, os.path.join(self.models_dir, req["model_name"]),
            preset=req["preset"], max_steps=req["max_steps"], vocab_size=req["vocab_size"],
            base_dir=base_dir, source=describe_source(req["source"]), log=job.log,
            on_eval=lambda step, l: job.losses.append(
                {"step": step, "train": round(l["train"], 4), "val": round(l["val"], 4)}),
            should_stop=lambda: job.cancel_requested,
        )
        if job.cancel_requested:
            job.status = "cancelled"
            job.log("stopped early; best checkpoint so far was kept")
        else:
            job.status = "done"
