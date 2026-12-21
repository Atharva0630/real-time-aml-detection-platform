"""
Send past payments to Kafka in time order, as if they were happening now.

By default it replays the test period (9-10 September), which the model never trained on.
The true labels are not sent.

Usage (from the project root, Kafka running):
    python -m src.producers.replay_producer --limit 1000        # first 1,000, at full speed
    python -m src.producers.replay_producer --speed 600         # 10 minutes of payments per second
    python -m src.producers.replay_producer                     # the whole period, at full speed

Running it again sends the same payments again. To start clean, delete and recreate the topic
(commands in the README).
"""

import argparse
import socket
import sys
import time

from src.config import load_config
from src.schema.transaction import to_message
from src.streaming.source import iter_transactions, load_metadata, load_payments


def replay(transactions, send, speed=0.0, clock=time.monotonic, sleep=time.sleep, report_every=50_000):
    """
    Call send(key, value) for every transaction. speed = seconds of payment time per real
    second; 0 = no waiting. Returns the number sent.
    """
    started, first, n = clock(), None, 0
    for txn in transactions:
        if speed > 0:
            first = first or txn.timestamp
            due = started + (txn.timestamp - first).total_seconds() / speed
            wait = due - clock()
            if wait > 0:
                sleep(wait)
        send(txn.txn_id.encode("utf-8"), to_message(txn))
        n += 1
        if report_every and n % report_every == 0:
            print(f"  {n:,} sent, payment time {txn.timestamp:%d %b %H:%M}")
    return n


def broker_reachable(servers, timeout=3):
    """A quick check, so a stopped broker gives a clear message instead of a long wait."""
    host, port = servers.split(",")[0].rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description="Replay past payments into Kafka.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--limit", type=int, default=None, help="Send only the first N payments.")
    parser.add_argument("--speed", type=float, default=0.0,
                        help="Seconds of payment time per real second (0 = as fast as possible).")
    args = parser.parse_args()

    kafka_config = load_config()["kafka"]
    servers, topic = kafka_config["bootstrap_servers"], kafka_config["topics"]["transactions"]
    if not broker_reachable(servers):
        sys.exit(f"Kafka is not reachable at {servers}. Start it with: docker compose up -d")

    start, end = load_metadata(args.dataset)["splits"]["test"]
    payments = load_payments(args.dataset, start, end)
    if args.limit:
        payments = payments.head(args.limit)
    print(f"Sending {len(payments):,} payments ({payments['timestamp'].min():%d %b %H:%M} to "
          f"{payments['timestamp'].max():%d %b %H:%M}) to {topic}")

    from kafka import KafkaProducer
    producer = KafkaProducer(bootstrap_servers=servers, acks="all", linger_ms=20)
    failures = []

    def send(key, value):
        # The message time is left to Kafka (now). With the 2022 payment time, Kafka would
        # treat the messages as older than its 7-day limit and delete them.
        producer.send(topic, key=key, value=value).add_errback(failures.append)

    began = time.time()
    try:
        sent = replay(iter_transactions(payments), send, args.speed)
        producer.flush()
    finally:
        producer.close()
    took = time.time() - began
    if failures:
        sys.exit(f"{len(failures):,} of {sent:,} payments were NOT delivered. First error: {failures[0]!r}")
    print(f"Delivered {sent:,} payments in {took:.1f}s ({sent / max(took, 0.001):,.0f} per second)")


if __name__ == "__main__":
    main()
