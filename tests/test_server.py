"""Back-office API tests: file, URL and database sources end to end, plus chat. Kafka reading is covered by test_sources."""

import importlib
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

CORPUS = ("First Citizen:\nWe are accounted poor citizens, the patricians good.\n\n"
          "MENENIUS:\nWhat work's, my countrymen, in hand? where go you?\n\n") * 120
FAST = {"preset": "tiny", "max_steps": 20, "vocab_size": 260}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "plays.txt").write_text(CORPUS)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATASETS_DIR", str(tmp_path / "datasets"))
    import server.app
    app_module = importlib.reload(server.app)
    with TestClient(app_module.app) as c:
        yield c


def wait_for(client, job_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def test_train_from_file_then_chat_and_continue(client):
    r = client.post("/api/train", json={"source": {"type": "file", "path": "plays.txt"}, "model_name": "m1", **FAST})
    assert r.status_code == 200, r.text
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "done", job["logs"]
    assert job["losses"] and job["losses"][-1]["step"] == 20

    models = client.get("/api/models").json()
    assert [m["name"] for m in models] == ["m1"]
    assert models[0]["source"] == "file: plays.txt"
    # The job's tokens are kept as shards, in the same format as the stage 3 corpus.
    from myllm.shards import load_splits, read_index
    data = os.path.join(os.environ["MODELS_DIR"], "m1", "data")
    assert read_index(data)["source"] == "file: plays.txt"
    splits = load_splits(data)
    assert len(splits["train"]) > 9 * len(splits["val"]) - 10

    reply = client.post("/api/chat", json={"model": "m1", "message": "MENENIUS:", "max_new_tokens": 15})
    assert reply.status_code == 200 and isinstance(reply.json()["reply"], str)

    # Continue training the same model on the same file.
    r = client.post("/api/train", json={"source": {"type": "file", "path": "plays.txt"}, "model_name": "m2",
                                        "base_model": "m1", **FAST})
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "done", job["logs"]
    assert {m["name"]: m["base_model"] for m in client.get("/api/models").json()}["m2"] == "m1"


def test_file_outside_datasets_is_rejected(client):
    r = client.post("/api/train", json={"source": {"type": "file", "path": "../../etc/passwd"}, "model_name": "x", **FAST})
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "failed" and "inside" in job["error"]


def test_too_little_text_fails_cleanly(client, tmp_path):
    (tmp_path / "datasets" / "short.txt").write_text("hello world")
    r = client.post("/api/train", json={"source": {"type": "file", "path": "short.txt"}, "model_name": "x", **FAST})
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "failed" and "need at least" in job["error"]


def test_learn_from_url(client):
    page = f"<html><head><style>p{{}}</style></head><body><p>{CORPUS}</p><script>x()</script></body></html>"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_port}/page"
        r = client.post("/api/train", json={"source": {"type": "url", "url": url}, "model_name": "web", **FAST})
        job = wait_for(client, r.json()["id"])
    finally:
        httpd.shutdown()
    assert job["status"] == "done", job["logs"]


def test_learn_from_database_tables(client, tmp_path):
    db_url = f"sqlite:///{tmp_path / 'demo.db'}"
    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE lines (id INTEGER PRIMARY KEY, speaker TEXT, line TEXT)"))
        conn.execute(text("CREATE TABLE speakers (id INTEGER PRIMARY KEY, name TEXT, speeches INTEGER)"))
        for block in CORPUS.strip().split("\n\n"):
            speaker, line = block.split("\n", 1)
            conn.execute(text("INSERT INTO lines (speaker, line) VALUES (:s, :l)"), {"s": speaker[:-1], "l": line})
        conn.execute(text("INSERT INTO speakers (name, speeches) VALUES ('MENENIUS', 120), ('First Citizen', 120)"))

    tables = client.post("/api/db/tables", json={"db_url": db_url}).json()
    assert tables == {"lines": ["id", "speaker", "line"], "speakers": ["id", "name", "speeches"]}

    # Comma-separated string and blank (= all tables) are both accepted.
    for name, tables_value in (("db", "lines, speakers"), ("db-all", "")):
        src = {"type": "db", "db_url": db_url, "tables": tables_value}
        job = wait_for(client, client.post("/api/train", json={"source": src, "model_name": name, **FAST}).json()["id"])
        assert job["status"] == "done", job["logs"]
    sources_by_name = {m["name"]: m["source"] for m in client.get("/api/models").json()}
    assert sources_by_name == {"db": "db: lines, speakers", "db-all": "db: all tables"}

    bad = {"type": "db", "db_url": db_url, "tables": ["lines", "nope"]}
    job = wait_for(client, client.post("/api/train", json={"source": bad, "model_name": "db2", **FAST}).json()["id"])
    assert job["status"] == "failed" and "not found: nope" in job["error"]


def test_kafka_topics_are_required(client):
    src = {"type": "kafka", "bootstrap_servers": "localhost:1", "topics": " , "}
    assert client.post("/api/train", json={"source": src, "model_name": "k", **FAST}).status_code == 422


def test_cancel_keeps_best_checkpoint(client):
    r = client.post("/api/train", json={"source": {"type": "file", "path": "plays.txt"}, "model_name": "c",
                                        "preset": "tiny", "max_steps": 100_000, "vocab_size": 260})
    job_id = r.json()["id"]
    deadline = time.time() + 60
    while not client.get(f"/api/jobs/{job_id}").json()["losses"]:
        assert time.time() < deadline
        time.sleep(0.2)
    client.post(f"/api/jobs/{job_id}/cancel")
    job = wait_for(client, job_id)
    assert job["status"] == "cancelled"
    assert [m["name"] for m in client.get("/api/models").json()] == ["c"]


def test_validation_errors(client):
    r = client.post("/api/train", json={"source": {"type": "file", "path": "plays.txt"}, "model_name": "../evil"})
    assert r.status_code == 422
    assert client.post("/api/chat", json={"model": "missing", "message": "hi"}).status_code == 404
