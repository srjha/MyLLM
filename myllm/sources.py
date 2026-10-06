"""Collect training text from a file, a URL, a Kafka topic or a database table."""

import json
import os
import re
import urllib.request
from html.parser import HTMLParser

MAX_BYTES = 50 * 1024 * 1024  # refuse to load more than this much text from any one source


class SourceError(Exception):
    """A user-facing problem with a data source (bad path, unreachable host, empty result...)."""


def read_file(path, allowed_root):
    """Read a UTF-8 text file. Only paths inside allowed_root are permitted."""
    root = os.path.realpath(allowed_root)
    full = os.path.realpath(os.path.join(root, path))
    if full != root and not full.startswith(root + os.sep):
        raise SourceError(f"path must be inside {root}")
    if not os.path.isfile(full):
        raise SourceError(f"file not found: {full}")
    if os.path.getsize(full) > MAX_BYTES:
        raise SourceError(f"file is larger than {MAX_BYTES // 2**20} MB")
    with open(full, encoding="utf-8", errors="replace") as f:
        return f.read()


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "head", "svg", "nav", "footer"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "pre"}

    def __init__(self):
        super().__init__()
        self.parts, self._skip_depth = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html):
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n\s*", "\n\n", text).strip()


def fetch_url(url, timeout=30):
    """Download a page or text file. HTML is reduced to its visible text."""
    if not url.startswith(("http://", "https://")):
        raise SourceError("URL must start with http:// or https://")
    req = urllib.request.Request(url, headers={"User-Agent": "MyLLM/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(MAX_BYTES + 1)
            content_type = resp.headers.get("Content-Type", "")
            charset = resp.headers.get_content_charset() or "utf-8"
    except Exception as e:  # urllib raises many different types
        raise SourceError(f"could not fetch {url}: {e}") from e
    if len(body) > MAX_BYTES:
        raise SourceError(f"response is larger than {MAX_BYTES // 2**20} MB")
    text = body.decode(charset, errors="replace")
    if "html" in content_type or text.lstrip()[:15].lower().startswith(("<!doctype html", "<html")):
        text = html_to_text(text)
    return text


def _extract_field(value, field):
    if not field:
        return value
    try:
        obj = json.loads(value)
    except json.JSONDecodeError:
        return value
    for key in field.split("."):
        obj = obj.get(key) if isinstance(obj, dict) else None
    return obj if isinstance(obj, str) else (json.dumps(obj) if obj is not None else "")


def read_kafka(bootstrap_servers, topic, max_messages=100_000, timeout_s=10, json_field=None):
    """Read a topic from the beginning. Stops at max_messages or after timeout_s with no new messages.

    json_field: for JSON messages, the (dot-separated) field holding the text, e.g. "body" or "payload.text".
    """
    from kafka import KafkaConsumer
    from kafka.errors import KafkaError

    try:
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=[s.strip() for s in bootstrap_servers.split(",")],
            auto_offset_reset="earliest",
            enable_auto_commit=False,
            group_id=None,
            consumer_timeout_ms=int(timeout_s * 1000),
        )
    except KafkaError as e:
        raise SourceError(f"could not connect to Kafka at {bootstrap_servers}: {e}") from e

    texts, size = [], 0
    try:
        for msg in consumer:
            if msg.value is None:
                continue
            text = _extract_field(msg.value.decode("utf-8", errors="replace"), json_field)
            texts.append(text)
            size += len(text)
            if len(texts) >= max_messages or size > MAX_BYTES:
                break
    finally:
        consumer.close()
    if not texts:
        raise SourceError(f"no messages read from topic {topic!r} within {timeout_s}s")
    return "\n".join(texts)


def _engine(db_url):
    from sqlalchemy import create_engine

    try:
        return create_engine(db_url)
    except Exception as e:
        raise SourceError(f"invalid database URL: {e}") from e


def list_tables(db_url):
    """Return {table_name: [text-like column names]} for the UI pickers."""
    from sqlalchemy import inspect

    try:
        insp = inspect(_engine(db_url))
        return {t: [c["name"] for c in insp.get_columns(t)] for t in insp.get_table_names()}
    except SourceError:
        raise
    except Exception as e:
        raise SourceError(f"could not read database: {e}") from e


def read_table(db_url, table, columns, max_rows=1_000_000):
    """Read the given columns of a table; each row becomes one line, columns joined by ': '."""
    from sqlalchemy import MetaData, Table, select

    engine = _engine(db_url)
    try:
        tbl = Table(table, MetaData(), autoload_with=engine)
    except Exception as e:
        raise SourceError(f"could not load table {table!r}: {e}") from e
    unknown = [c for c in columns if c not in tbl.c]
    if unknown or not columns:
        raise SourceError(f"unknown columns {unknown}; table has {list(tbl.c.keys())}")

    lines, size = [], 0
    try:
        with engine.connect() as conn:
            for row in conn.execute(select(*(tbl.c[c] for c in columns)).limit(max_rows)):
                line = ": ".join(str(v) for v in row if v is not None)
                lines.append(line)
                size += len(line)
                if size > MAX_BYTES:
                    break
    except Exception as e:
        raise SourceError(f"query failed: {e}") from e
    if not lines:
        raise SourceError(f"table {table!r} has no rows")
    return "\n".join(lines)
