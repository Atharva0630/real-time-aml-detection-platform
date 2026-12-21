"""
Where the live scorer writes its results: one small SQLite file.

The dashboard reads it while the scorer writes to it. SQLite's WAL mode allows that.

The Kafka topic is the source of truth. The scorer re-reads it from the start every time
it is started and rebuilds this file, so the two can never disagree.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

ALERT_COLUMNS = [
    "alert_id", "txn_id", "timestamp", "from_account_id", "to_account_id", "payment_format",
    "amount_usd", "risk_score", "risk_tier", "est_probability", "model_score", "status",
    "payment_format_impact",
    "reason_1", "reason_1_feature", "reason_1_impact",
    "reason_2", "reason_2_feature", "reason_2_impact",
    "reason_3", "reason_3_feature", "reason_3_impact",
    "detected_at",
]


def live_path(dataset="HI-Small", root="."):
    folder = dataset.lower().replace("-", "_")
    return Path(root) / "outputs" / "live" / f"{folder}_live.sqlite"


def live_alert_id(txn_id):
    """
    An ID that can be known as soon as the payment arrives. The batch IDs (ALERT-000001 is
    the riskiest) need every payment to be scored first.
    """
    return "LIVE-" + str(txn_id).rsplit("-", 1)[-1]


class LiveStore:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        with self.conn:
            columns = ", ".join(c + (" TEXT PRIMARY KEY" if c == "alert_id" else "") for c in ALERT_COLUMNS)
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS alerts ({columns})")
            self.conn.execute("CREATE TABLE IF NOT EXISTS rejected "
                              "(kafka_offset INTEGER PRIMARY KEY, reason TEXT, message TEXT)")
            self.conn.execute("CREATE TABLE IF NOT EXISTS stats (name TEXT PRIMARY KEY, value TEXT)")

    def clear(self):
        with self.conn:
            for table in ("alerts", "rejected", "stats"):
                self.conn.execute(f"DELETE FROM {table}")

    def save(self, alerts, rejected, stats):
        """One batch, saved as a whole or not at all."""
        marks = ", ".join("?" * len(ALERT_COLUMNS))
        with self.conn:
            self.conn.executemany(f"INSERT OR REPLACE INTO alerts VALUES ({marks})",
                                  [[a.get(c) for c in ALERT_COLUMNS] for a in alerts])
            self.conn.executemany("INSERT OR REPLACE INTO rejected VALUES (?, ?, ?)", rejected)
            now = datetime.now().isoformat(timespec="seconds")
            self.conn.executemany("INSERT OR REPLACE INTO stats VALUES (?, ?)",
                                  [(k, json.dumps(v)) for k, v in {**stats, "updated_at": now}.items()])

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------- reading
def _read(path, query):
    # read-only, so looking at the results can never change or lock them
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
        return pd.read_sql_query(query, conn)


def read_alerts(path):
    """Live alerts, highest risk first. None if the scorer has never run."""
    if not Path(path).exists():
        return None
    alerts = _read(path, "SELECT * FROM alerts ORDER BY model_score DESC, alert_id")
    alerts["timestamp"] = pd.to_datetime(alerts["timestamp"])
    return alerts


def read_stats(path):
    if not Path(path).exists():
        return {}
    table = _read(path, "SELECT name, value FROM stats")
    return {name: json.loads(value) for name, value in zip(table["name"], table["value"])}


def read_rejected(path):
    return _read(path, "SELECT * FROM rejected ORDER BY kafka_offset")
