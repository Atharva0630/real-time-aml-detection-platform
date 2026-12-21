"""
Read payments from Kafka, score each one with the trained model and save the alerts.

    Kafka topic -> check the message -> 28 live features -> XGBoost -> risk score and tier
                -> SHAP reasons for alerts -> outputs/live/<dataset>_live.sqlite

It uses the same model, risk scorer, feature preparation and reason codes as the batch
pipeline. Only the feature calculation differs, and check_features proves that it matches.

Starting up: the account history before the test period is loaded from the processed files
(about half a minute), then the topic is read from its first message. Stopping and starting
again is therefore always safe: the same messages give the same alerts.

Usage (from the project root, Kafka running):
    python -m src.streaming.stream_scorer                       # runs until Ctrl+C
    python -m src.streaming.stream_scorer --stop-when-idle 15   # stops after 15 quiet seconds
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.producers.replay_producer import broker_reachable
from src.schema.transaction import InvalidTransaction, parse_message
from src.streaming.live_store import LiveStore, live_alert_id, live_path
from src.streaming.online_features import LatePayment, OnlineFeatures

ALERT_TIERS = ("High", "Medium")


class StreamScorer:
    """Everything except Kafka and the database, so it can be tested without either."""

    def __init__(self, engine, model, risk_scorer, feature_columns, reasons_factory, prepare):
        self.engine, self.model, self.risk_scorer = engine, model, risk_scorer
        self.feature_columns, self.prepare = feature_columns, prepare
        self.reasons_factory = reasons_factory
        self.seen = set()
        self.stats = {"scored": 0, "duplicates": 0, "rejected": 0, "high": 0, "medium": 0,
                      "payment_time": None}

    def handle(self, messages):
        """
        messages: list of (offset, value). Returns (alerts, rejected), where alerts are
        dictionaries and rejected is a list of (offset, reason, message text).
        """
        transactions, features, rejected = [], [], []
        for offset, value in messages:
            try:
                txn = parse_message(value)
                if txn.txn_id in self.seen:          # sent twice: the first one counted
                    self.stats["duplicates"] += 1
                    continue
                row = self.engine.process(txn)
            except (InvalidTransaction, LatePayment) as exc:
                kind = "late" if isinstance(exc, LatePayment) else "invalid"
                rejected.append((offset, f"{kind}: {exc}", (value or b"").decode("utf-8", "replace")[:2000]))
                continue
            self.seen.add(txn.txn_id)
            transactions.append(txn)
            features.append(row)

        self.stats["rejected"] += len(rejected)
        if not transactions:
            return [], rejected
        alerts = self._score(transactions, pd.DataFrame(features, columns=self.feature_columns))
        self.stats["scored"] += len(transactions)
        self.stats["payment_time"] = transactions[-1].timestamp.isoformat()
        for tier in ALERT_TIERS:
            self.stats[tier.lower()] += sum(a["risk_tier"] == tier for a in alerts)
        return alerts, rejected

    def _score(self, transactions, raw):
        X = self.prepare(raw, self.feature_columns, True)
        scores = np.asarray(self.model.predict_proba(X)[:, 1], dtype="float64")
        tiers = self.risk_scorer.tier(scores)
        flagged = np.flatnonzero(np.isin(tiers, ALERT_TIERS))
        if len(flagged) == 0:
            return []
        risk = self.risk_scorer.risk_score(scores)
        probability = self.risk_scorer.probability(scores)
        raw = raw.assign(amount_usd=[t.amount_paid * self.engine.usd_per_unit[t.payment_currency]
                                     for t in transactions])
        reasons = self.reasons_factory(self.model, X, raw)(flagged)
        now = datetime.now().isoformat(timespec="seconds")
        alerts = []
        for i, why in zip(flagged, reasons):
            t = transactions[i]
            alerts.append({
                "alert_id": live_alert_id(t.txn_id), "txn_id": t.txn_id,
                "timestamp": t.timestamp.isoformat(sep=" "),
                "from_account_id": t.from_account_id, "to_account_id": t.to_account_id,
                "payment_format": t.payment_format,
                "amount_usd": round(float(raw["amount_usd"].iloc[i]), 2),
                "risk_score": float(risk[i]), "risk_tier": str(tiers[i]),
                "est_probability": round(float(probability[i]), 4),
                "model_score": round(float(scores[i]), 6), "status": "New",
                "detected_at": now, **why})
        return alerts


def build_scorer(dataset="HI-Small"):
    """The trained model with the account history before the test period already loaded."""
    import joblib

    from src.models.supervised.train_baselines import prepare_features
    from src.scoring.risk_scoring import load_scorer, shap_reasons_fn
    from src.streaming.check_features import HISTORY_COLUMNS, load_history
    from src.streaming.source import load_metadata, load_payments

    folder, models = dataset.lower().replace("-", "_"), Path("outputs/models")
    meta = load_metadata(dataset)
    model = joblib.load(models / f"{folder}_xgboost_all_features.joblib")
    risk_scorer = load_scorer(models / f"{folder}_risk_scorer.joblib")
    engine = OnlineFeatures(meta["usd_per_unit"])
    history = load_payments(dataset, meta["splits"]["train"][0], meta["splits"]["test"][0], HISTORY_COLUMNS)
    print(f"Loading {len(history):,} past payments into memory...")
    load_history(engine, history)
    return StreamScorer(engine, model, risk_scorer, meta["feature_columns"], shap_reasons_fn, prepare_features)


def consume(consumer, partition, scorer, store, stop_when_idle=None, clock=time.time, report_every=5.0):
    """Read, score and save until stopped. Returns the final statistics."""
    began = clock()
    last_message = last_report = last_compact = last_save = began
    rate_from, rate_count = began, scorer.stats["scored"]
    delays = []
    try:
        while True:
            records = consumer.poll(timeout_ms=500, max_records=2000).get(partition, [])
            now = clock()
            if records:
                last_message = now
                alerts, rejected = scorer.handle([(r.offset, r.value) for r in records])
                now = clock()
                # how long each payment waited, from Kafka receiving it to its alert being ready
                delays = (delays + [now * 1000 - r.timestamp for r in records])[-5000:]
                newest = consumer.highwater(partition)              # the offset after the last message
                scorer.stats.update(
                    offset=records[-1].offset,
                    waiting=max(0, newest - records[-1].offset - 1) if newest else 0,
                    delay_ms_median=round(float(np.median(delays)), 1),
                    delay_ms_p95=round(float(np.percentile(delays, 95)), 1), running=True)
                store.save(alerts, rejected, scorer.stats)
                last_save = now
            elif now - last_save > 5:
                scorer.stats.update(running=True, waiting=0, per_second=0)
                store.save([], [], scorer.stats)                    # shows that it is still alive
                last_save = now
            if now - rate_from >= 2:
                scorer.stats["per_second"] = round((scorer.stats["scored"] - rate_count) / (now - rate_from))
                rate_from, rate_count = now, scorer.stats["scored"]
            if now - last_compact > 60:
                scorer.engine.compact()
                last_compact = now
            if now - last_report >= report_every and records:
                s, last_report = scorer.stats, now
                print(f"  {s['scored']:,} scored | {s['high']:,} High, {s['medium']:,} Medium | "
                      f"payment time {s['payment_time']}")
            if stop_when_idle and now - last_message > stop_when_idle:
                break
    except KeyboardInterrupt:
        print("\nStopping...")
    scorer.stats.update(running=False, per_second=0)
    store.save([], [], scorer.stats)
    return scorer.stats


def main():
    parser = argparse.ArgumentParser(description="Score payments from Kafka as they arrive.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--stop-when-idle", type=float, default=None, metavar="SECONDS",
                        help="Stop after this many seconds without a message (default: run until Ctrl+C).")
    args = parser.parse_args()

    kafka_config = load_config()["kafka"]
    servers, topic = kafka_config["bootstrap_servers"], kafka_config["topics"]["transactions"]
    if not broker_reachable(servers):
        sys.exit(f"Kafka is not reachable at {servers}. Start it with: docker compose up -d --wait")

    from kafka import KafkaConsumer, TopicPartition
    scorer = build_scorer(args.dataset)
    consumer = KafkaConsumer(bootstrap_servers=servers, enable_auto_commit=False,
                             auto_offset_reset="earliest")
    store = LiveStore(live_path(args.dataset))
    try:
        if not consumer.partitions_for_topic(topic):
            sys.exit(f"The topic {topic} does not exist yet. The README has the command that creates it.")
        partition = TopicPartition(topic, 0)
        consumer.assign([partition])
        consumer.seek_to_beginning(partition)
        store.clear()
        store.save([], [], {**scorer.stats, "running": True})
        waiting = consumer.end_offsets([partition])[partition]
        print(f"Ready. {waiting:,} payments are waiting on {topic}. Press Ctrl+C to stop.")
        began = time.time()
        stats = consume(consumer, partition, scorer, store, args.stop_when_idle)
    finally:
        consumer.close()
        store.close()

    print("\n========== LIVE SCORING ==========")
    print(f"Payments scored   : {stats['scored']:,}")
    print(f"Alerts            : {stats['high']:,} High, {stats['medium']:,} Medium")
    print(f"Duplicates ignored: {stats['duplicates']:,}")
    print(f"Rejected          : {stats['rejected']:,}")
    print(f"Running time      : {time.time() - began:.0f}s")
    print(f"Saved to          : {live_path(args.dataset)}")


if __name__ == "__main__":
    main()
