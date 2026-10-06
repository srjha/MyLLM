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


def test_record_to_text_prose_gets_a_heading():
    row = {"id": 3, "speaker": "ROMEO", "line": "But soft, what light through yonder window breaks?\nIt is the east."}
    assert sources.record_to_text(row) == "ROMEO:\nBut soft, what light through yonder window breaks?\nIt is the east."


def test_record_to_text_structured_rows_and_noise():
    row = {"order_id": 7, "customer": "Ana", "amount": 12.5, "note": None, "blob": b"\x00", "updated_at": "2024-01-01"}
    assert sources.record_to_text(row) == "customer: Ana, amount: 12.5"
    assert sources.record_to_text({"id": 1, "note": None}) == ""


def test_record_to_text_flattens_nested_json():
    msg = {"user": {"name": "Bo", "tags": ["a", "b"]}, "body": "x" * 80, "stars": 5}
    assert sources.record_to_text(msg) == "Bo, a, b, stars: 5:\n" + "x" * 80


def test_records_share_one_shape():
    # A short speech must look like a long one: the column is free text across the whole set.
    rows = [{"speaker": "All", "line": "Speak, speak."},
            {"speaker": "ROMEO", "line": "He jests at scars that never felt a wound.\nBut soft!"}]
    assert sources.records_to_text(rows) == ["All:\nSpeak, speak.",
                                             "ROMEO:\nHe jests at scars that never felt a wound.\nBut soft!"]
    # A column with any non-string value is never treated as body text.
    assert sources.records_to_text([{"a": "x" * 70}, {"a": 5}]) == ["a: " + "x" * 70, "a: 5"]


def test_decode_message():
    msg = json.dumps({"payload": {"text": "hello"}, "n": 1}).encode()
    assert sources.decode_message(msg) == {"payload": {"text": "hello"}, "n": 1}
    assert sources.decode_message(msg, "payload.text") == "hello"
    assert sources.decode_message(msg, "missing") == ""
    assert sources.decode_message(b"plain words ") == "plain words"
    assert sources.decode_message(b"[1, 2]") == {"items": [1, 2]}


def test_split_names():
    assert sources.split_names(" a, b,,c ") == ["a", "b", "c"]
    assert sources.split_names(["a ", ""]) == ["a"]
    assert sources.split_names(None) == []


def test_read_tables_all_columns_many_tables(tmp_path):
    from sqlalchemy import create_engine, text

    url = f"sqlite:///{tmp_path / 'x.db'}"
    with create_engine(url).begin() as conn:
        conn.execute(text("CREATE TABLE lines (id INTEGER PRIMARY KEY, speaker TEXT, line TEXT)"))
        conn.execute(text("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)"))
        conn.execute(text("INSERT INTO lines (speaker, line) VALUES ('ROMEO', 'He jests at scars that never felt a wound.\nBut soft!')"))
        conn.execute(text("INSERT INTO people (name, age) VALUES ('Ana', 31), ('Bo', 40)"))

    both = "ROMEO:\nHe jests at scars that never felt a wound.\nBut soft!\n\nname: Ana, age: 31\nname: Bo, age: 40"
    assert sources.read_tables(url, "lines, people") == both
    assert sources.read_tables(url, "") == both  # blank = every table
    assert sources.read_tables(url, ["people"], max_rows=1) == "name: Ana, age: 31"
    with pytest.raises(sources.SourceError, match="not found: nope"):
        sources.read_tables(url, "people, nope")


@pytest.mark.skipif(not os.environ.get("KAFKA_BOOTSTRAP"), reason="set KAFKA_BOOTSTRAP to run against a real broker")
def test_read_kafka_multiple_topics():
    from kafka import KafkaProducer
    from kafka.admin import KafkaAdminClient

    bootstrap = os.environ["KAFKA_BOOTSTRAP"]
    t1, t2 = f"myllm-test-a-{os.getpid()}", f"myllm-test-b-{os.getpid()}"
    producer = KafkaProducer(bootstrap_servers=bootstrap)
    for i in range(3):
        producer.send(t1, json.dumps({"id": i, "text": f"line {i}"}).encode())
        producer.send(t2, f"plain {i}".encode())
    producer.flush()
    producer.close()
    try:
        text = sources.read_kafka(bootstrap, f"{t1}, {t2}", timeout_s=5)
        assert text == "text: line 0\ntext: line 1\ntext: line 2\n\nplain 0\nplain 1\nplain 2"
        assert sources.read_kafka(bootstrap, [t1], timeout_s=5, json_field="text") == "line 0\nline 1\nline 2"
        with pytest.raises(sources.SourceError, match="not found"):
            sources.read_kafka(bootstrap, f"{t1}, does-not-exist-{os.getpid()}", timeout_s=2)
    finally:
        admin = KafkaAdminClient(bootstrap_servers=bootstrap)
        admin.delete_topics([t1, t2])
        admin.close()
