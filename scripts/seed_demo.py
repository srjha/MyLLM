"""Load demo data so every source in the back office has something to learn from.

- Kafka: one message per speech from datasets/tinyshakespeare.txt, as JSON {"speaker", "text"}.
- Database: table shakespeare_lines(id, speaker, line), one row per speech.

Both steps are skipped when the data is already there, so it is safe to run repeatedly.
"""

import json
import os
import sys
import time

TEXT_PATH = os.environ.get("SEED_TEXT", "datasets/tinyshakespeare.txt")
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
KAFKA_TOPIC = os.environ.get("KAFKA_TOPIC", "myllm-demo")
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


def seed_kafka(rows):
    from kafka import KafkaConsumer, KafkaProducer, TopicPartition
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import TopicAlreadyExistsError

    admin = retry("kafka", lambda: KafkaAdminClient(bootstrap_servers=KAFKA_BOOTSTRAP))
    try:
        admin.create_topics([NewTopic(KAFKA_TOPIC, num_partitions=1, replication_factor=1)])
    except TopicAlreadyExistsError:
        pass
    finally:
        admin.close()

    consumer = KafkaConsumer(bootstrap_servers=KAFKA_BOOTSTRAP)
    tp = TopicPartition(KAFKA_TOPIC, 0)
    existing = consumer.end_offsets([tp])[tp]
    consumer.close()
    if existing:
        print(f"kafka: topic {KAFKA_TOPIC!r} already has {existing} messages, skipping")
        return

    producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP)
    for speaker, text in rows:
        producer.send(KAFKA_TOPIC, json.dumps({"speaker": speaker, "text": text}).encode("utf-8"))
    producer.flush()
    producer.close()
    print(f"kafka: wrote {len(rows)} messages to {KAFKA_TOPIC!r}")


def seed_db(rows):
    from sqlalchemy import Column, Integer, MetaData, Table, Text, create_engine, func, insert, select

    engine = create_engine(DATABASE_URL)
    meta = MetaData()
    table = Table("shakespeare_lines", meta,
                  Column("id", Integer, primary_key=True),
                  Column("speaker", Text, nullable=False),
                  Column("line", Text, nullable=False))
    retry("database", lambda: meta.create_all(engine))
    with engine.begin() as conn:
        count = conn.execute(select(func.count()).select_from(table)).scalar()
        if count:
            print(f"db: shakespeare_lines already has {count} rows, skipping")
            return
        conn.execute(insert(table), [{"speaker": s, "line": t} for s, t in rows])
    print(f"db: inserted {len(rows)} rows into shakespeare_lines")


def main():
    rows = list(speeches(TEXT_PATH))
    targets = sys.argv[1:] or ["kafka", "db"]
    if "kafka" in targets:
        seed_kafka(rows)
    if "db" in targets:
        seed_db(rows)


if __name__ == "__main__":
    main()
