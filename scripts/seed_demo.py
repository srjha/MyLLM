"""Load demo data so every source in the back office has something to learn from.

- Kafka topic myllm-demo: one message per speech from datasets/tinyshakespeare.txt, as JSON {"speaker", "text"}.
- Kafka topic myllm-speakers: one structured message per character {"name", "speeches", "words"}.
- Database: tables shakespeare_lines(id, speaker, line), one row per speech, and
  speakers(id, name, speeches, words), one row per character.

Each topic/table is skipped when it already has data, so it is safe to run repeatedly.
"""

import json
import os
import sys
import time

TEXT_PATH = os.environ.get("SEED_TEXT", "datasets/tinyshakespeare.txt")
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
KAFKA_TOPIC = os.environ.get("KAFKA_TOPIC", "myllm-demo")
SPEAKERS_TOPIC = os.environ.get("KAFKA_SPEAKERS_TOPIC", "myllm-speakers")
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///demo.db")


def speeches(path):
    """Split the play text into (speaker, text) pairs; speeches are separated by blank lines."""
    with open(path, encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) >= 2 and lines[0].endswith(":"):
            yield lines[0][:-1], "\n".join(lines[1:])


def retry(what, fn, attempts=30, delay=2):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1:
                raise
            print(f"waiting for {what}: {e}", flush=True)
            time.sleep(delay)


def speaker_stats(rows):
    stats = {}
    for speaker, text in rows:
        s = stats.setdefault(speaker, {"name": speaker, "speeches": 0, "words": 0})
        s["speeches"] += 1
        s["words"] += len(text.split())
    return sorted(stats.values(), key=lambda s: -s["words"])


def seed_kafka(rows):
    from kafka import KafkaConsumer, KafkaProducer, TopicPartition
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import TopicAlreadyExistsError

    topics = {
        KAFKA_TOPIC: [{"speaker": s, "text": t} for s, t in rows],
        SPEAKERS_TOPIC: speaker_stats(rows),
    }
    admin = retry("kafka", lambda: KafkaAdminClient(bootstrap_servers=KAFKA_BOOTSTRAP))
    for topic in topics:
        try:
            admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        except TopicAlreadyExistsError:
            pass
    admin.close()

    consumer = KafkaConsumer(bootstrap_servers=KAFKA_BOOTSTRAP)
    producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP)
    for topic, messages in topics.items():
        tp = TopicPartition(topic, 0)
        existing = consumer.end_offsets([tp])[tp]
        if existing:
            print(f"kafka: topic {topic!r} already has {existing} messages, skipping")
            continue
        for m in messages:
            producer.send(topic, json.dumps(m).encode("utf-8"))
        producer.flush()
        print(f"kafka: wrote {len(messages)} messages to {topic!r}")
    consumer.close()
    producer.close()


def seed_db(rows):
    from sqlalchemy import Column, Integer, MetaData, Table, Text, create_engine, func, insert, select

    engine = create_engine(DATABASE_URL)
    meta = MetaData()
    lines = Table("shakespeare_lines", meta,
                  Column("id", Integer, primary_key=True),
                  Column("speaker", Text, nullable=False),
                  Column("line", Text, nullable=False))
    speakers = Table("speakers", meta,
                     Column("id", Integer, primary_key=True),
                     Column("name", Text, nullable=False),
                     Column("speeches", Integer, nullable=False),
                     Column("words", Integer, nullable=False))
    retry("database", lambda: meta.create_all(engine))
    data = {
        lines: [{"speaker": s, "line": t} for s, t in rows],
        speakers: speaker_stats(rows),
    }
    with engine.begin() as conn:
        for table, values in data.items():
            count = conn.execute(select(func.count()).select_from(table)).scalar()
            if count:
                print(f"db: {table.name} already has {count} rows, skipping")
                continue
            conn.execute(insert(table), values)
            print(f"db: inserted {len(values)} rows into {table.name}")


def main():
    rows = list(speeches(TEXT_PATH))
    targets = sys.argv[1:] or ["kafka", "db"]
    if "kafka" in targets:
        seed_kafka(rows)
    if "db" in targets:
        seed_db(rows)


if __name__ == "__main__":
    main()
