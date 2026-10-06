import json
import os

import pytest

from myllm import sources


def test_html_to_text_keeps_visible_text_only():
    html = ("<html><head><title>t</title><style>.a{}</style></head><body><nav>menu</nav>"
            "<h1>Title</h1><p>Hello <b>world</b>.</p><script>alert(1)</script><p>Bye</p></body></html>")
    assert sources.html_to_text(html) == "Title\n\nHello world.\n\nBye"


def test_read_file_stays_inside_root(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    assert sources.read_file("a.txt", tmp_path) == "hi"
    for bad in ("../a.txt", "/etc/passwd"):
        with pytest.raises(sources.SourceError):
            sources.read_file(bad, tmp_path / "sub")


def test_extract_json_field():
    msg = json.dumps({"payload": {"text": "hello"}, "n": 1})
    assert sources._extract_field(msg, "payload.text") == "hello"
    assert sources._extract_field(msg, "missing") == ""
    assert sources._extract_field("not json", "payload.text") == "not json"


@pytest.mark.skipif(not os.environ.get("KAFKA_BOOTSTRAP"), reason="set KAFKA_BOOTSTRAP to run against a real broker")
def test_read_kafka_roundtrip():
    from kafka import KafkaProducer

    topic = f"myllm-test-{os.getpid()}"
    producer = KafkaProducer(bootstrap_servers=os.environ["KAFKA_BOOTSTRAP"])
    for i in range(5):
        producer.send(topic, json.dumps({"text": f"line {i}"}).encode())
    producer.flush()
    text = sources.read_kafka(os.environ["KAFKA_BOOTSTRAP"], topic, timeout_s=5, json_field="text")
    assert text == "\n".join(f"line {i}" for i in range(5))
