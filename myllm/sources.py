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


# ---------- turning records into text ----------

# Columns/keys that identify a record rather than describe it; they only add noise to training text.
_SKIP_KEYS = {"id", "uuid", "guid", "created_at", "updated_at", "modified_at", "deleted_at"}
LONG_TEXT = 60  # strings longer than this (or multi-line) are treated as the record's body


def _skip_key(key):
    k = key.lower()
    return k in _SKIP_KEYS or k.endswith("_id") or k.endswith("_uuid")


def _flatten(obj, prefix=""):
    """Flatten nested dicts to dotted keys; lists become comma-separated values."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            yield prefix, ", ".join(str(x) for x in obj if x is not None)
        else:
            for i, x in enumerate(obj):
                yield from _flatten(x, f"{prefix}.{i}")
    else:
        yield prefix, obj


def _fields(record):
    """(key, text, is_string) for the fields worth keeping: no identifiers, empty values or binary data."""
    out = []
    for key, value in _flatten(record):
        if value is None or isinstance(value, (bytes, bytearray, memoryview)) or _skip_key(key.split(".")[-1]):
            continue
        text = value.strip() if isinstance(value, str) else str(value)
        if text:
            out.append((key, text, isinstance(value, str)))
    return out


def _body_keys(rows):
    """Keys holding free text: always strings, and at least one value is long or multi-line."""
    seen, non_str, long_ = set(), set(), set()
    for fields in rows:
        for key, text, is_str in fields:
            seen.add(key)
            if not is_str:
                non_str.add(key)
            elif len(text) > LONG_TEXT or "\n" in text:
                long_.add(key)
    return long_ - non_str


def _render(fields, body_keys):
    bodies = [t for k, t, _ in fields if k in body_keys]
    if not bodies:
        return ", ".join(f"{k}: {t}" for k, t, _ in fields)
    heading = [t if is_str else f"{k}: {t}" for k, t, is_str in fields if k not in body_keys]
    body = "\n".join(bodies)
    return f"{', '.join(heading)}:\n{body}" if heading else body


def records_to_text(records):
    """Render rows / JSON objects from one table or topic as training text, whatever their columns.

    Columns are classified once for the whole set, so every record gets the same shape:
    - Identifier columns (id, *_id, bookkeeping timestamps), empty values and binary data are dropped.
    - Free-text columns (strings that are long or multi-line somewhere in the set) form the body,
      and the other fields become its heading: {"speaker": "ROMEO", "line": "..."} -> "ROMEO:\n...".
    - Records with no free text are structured data, written as "key: value, key: value".
    """
    rows = [_fields(r) for r in records]
    keys = _body_keys(rows)
    return [_render(f, keys) for f in rows if f]


def record_to_text(record):
    """records_to_text for a single record."""
    texts = records_to_text([record])
    return texts[0] if texts else ""


def _join_records(texts):
    # Blank lines between multi-line records keep them apart; one-liners stay one per line.
    sep = "\n\n" if any("\n" in t for t in texts) else "\n"
    return sep.join(texts)


def decode_message(raw, json_field=None):
    """Decode a Kafka message into a str (plain text or the chosen JSON field) or a dict (JSON object)."""
    value = raw.decode("utf-8", errors="replace")
    try:
        obj = json.loads(value)
    except json.JSONDecodeError:
        return value.strip()
    if json_field:
        for key in json_field.split("."):
            obj = obj.get(key) if isinstance(obj, dict) else None
        return obj.strip() if isinstance(obj, str) else (json.dumps(obj) if obj is not None else "")
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list):
        return {"items": obj}
    return str(obj)


def _render_mixed(items):
    """Render decoded messages in order; JSON objects are rendered together so they share one shape."""
    objects = [i for i in items if isinstance(i, dict)]
    rendered = iter(records_to_text(objects))
    keep = [bool(_fields(i)) if isinstance(i, dict) else bool(i) for i in items]
    return [next(rendered) if isinstance(i, dict) else i for i, k in zip(items, keep) if k]


def split_names(value):
    """'a, b,,c ' -> ['a', 'b', 'c'] (also accepts a list)."""
    items = value if isinstance(value, list) else str(value or "").split(",")
    return [s.strip() for s in items if s and s.strip()]


# ---------- Kafka ----------

def read_kafka(bootstrap_servers, topics, max_messages=100_000, timeout_s=10, json_field=None):
    """Read one or more topics from the beginning, one topic after another.

    Each topic stops at max_messages or after timeout_s with no new messages. JSON messages are
    rendered with record_to_text; json_field (dotted path) uses only that field instead.
    """
    from kafka import KafkaConsumer
    from kafka.errors import KafkaError

    topics = split_names(topics)
    if not topics:
        raise SourceError("give at least one topic")
    servers = split_names(bootstrap_servers)
    try:
        probe = KafkaConsumer(bootstrap_servers=servers, request_timeout_ms=15000)
        existing = probe.topics()
        probe.close()
    except KafkaError as e:
        raise SourceError(f"could not connect to Kafka at {bootstrap_servers}: {e}") from e
    missing = [t for t in topics if t not in existing]
    if missing:
        available = ", ".join(sorted(t for t in existing if not t.startswith("__"))) or "none"
        raise SourceError(f"topic(s) not found: {', '.join(missing)}. Available: {available}")

    parts, size = [], 0
    for topic in topics:
        consumer = KafkaConsumer(
            topic, bootstrap_servers=servers, auto_offset_reset="earliest", enable_auto_commit=False,
            group_id=None, consumer_timeout_ms=int(timeout_s * 1000),
        )
        items, count = [], 0
        try:
            for msg in consumer:
                if msg.value is None:
                    continue
                items.append(decode_message(msg.value, json_field))
                count += 1
                size += len(msg.value)
                if count >= max_messages or size > MAX_BYTES:
                    break
        finally:
            consumer.close()
        texts = _render_mixed(items)
        if texts:
            parts.append(_join_records(texts))
        if size > MAX_BYTES:
            break
    if not parts:
        raise SourceError(f"no messages read from {', '.join(topics)} within {timeout_s}s")
    return "\n\n".join(parts)


# ---------- databases ----------

def _engine(db_url):
    from sqlalchemy import create_engine

    try:
        return create_engine(db_url)
    except Exception as e:
        raise SourceError(f"invalid database URL: {e}") from e


def list_tables(db_url):
    """Return {table_name: [column names]} for the default schema."""
    from sqlalchemy import inspect

    try:
        insp = inspect(_engine(db_url))
        return {t: [c["name"] for c in insp.get_columns(t)] for t in insp.get_table_names()}
    except SourceError:
        raise
    except Exception as e:
        raise SourceError(f"could not read database: {e}") from e


def read_tables(db_url, tables=None, max_rows=1_000_000):
    """Read every column of one or more tables (all tables in the default schema if none given).

    Names may be schema-qualified ("sales.orders"). Each row is rendered with record_to_text.
    """
    from sqlalchemy import MetaData, Table, inspect, select

    engine = _engine(db_url)
    names = split_names(tables)
    try:
        insp = inspect(engine)
        if not names:
            names = insp.get_table_names()
            if not names:
                raise SourceError("the database has no tables")
        missing = []
        for name in names:
            schema, _, table = name.rpartition(".")
            if table not in insp.get_table_names(schema=schema or None):
                missing.append(name)
    except SourceError:
        raise
    except Exception as e:
        raise SourceError(f"could not read database: {e}") from e
    if missing:
        raise SourceError(f"table(s) not found: {', '.join(missing)}. Available: {', '.join(insp.get_table_names()) or 'none'}")

    parts, size = [], 0
    try:
        with engine.connect() as conn:
            for name in names:
                schema, _, table = name.rpartition(".")
                tbl = Table(table, MetaData(), schema=schema or None, autoload_with=engine)
                records = []
                for row in conn.execute(select(tbl).limit(max_rows)).mappings():
                    records.append(dict(row))
                    size += sum(len(str(v)) for v in row.values() if v is not None)
                    if size > MAX_BYTES:
                        break
                texts = records_to_text(records)
                if texts:
                    parts.append(_join_records(texts))
                if size > MAX_BYTES:
                    break
    except Exception as e:
        raise SourceError(f"query failed: {e}") from e
    if not parts:
        raise SourceError(f"no rows found in {', '.join(names)}")
    return "\n\n".join(parts)
