"""
Do the live features match the ones the model was trained and tested on?

Loads the history before the test period, then feeds the test period through
OnlineFeatures one payment at a time and compares every value with
data/features/<dataset>/test.parquet. Kafka is not needed.

Usage (from the project root):
    python -m src.streaming.check_features                  # the whole test period
    python -m src.streaming.check_features --limit 50000    # a quicker look
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.streaming.online_features import OnlineFeatures
from src.streaming.source import iter_transactions, load_metadata, load_payments

TOLERANCE = 1e-5
HISTORY_COLUMNS = ["txn_id", "timestamp", "from_account_id", "to_account_id",
                   "amount_paid", "payment_currency"]


def load_history(engine, history, compact_every=500_000):
    """Feed past payments into the memory without calculating features."""
    seconds = history["timestamp"].to_numpy(dtype="datetime64[s]").astype("int64").tolist()  # as to_seconds()
    usd = (history["amount_paid"].to_numpy(dtype="float64")
           * history["payment_currency"].map(engine.usd_per_unit).to_numpy(dtype="float64"))
    rows = zip(seconds, history["from_account_id"].tolist(), history["to_account_id"].tolist(), usd.tolist())
    for n, (when, sender, receiver, amount) in enumerate(rows, start=1):
        engine.observe(when, sender, receiver, amount)
        if n % compact_every == 0:
            engine.compact()
    engine.compact()


def compare(live, batch, columns, tolerance=TOLERANCE):
    """One row per feature: the largest difference and how many values differ."""
    rows = []
    for name in columns:
        if name == "payment_format":
            wrong = live[name].astype(str).to_numpy() != batch[name].astype(str).to_numpy()
            rows.append({"feature": name, "largest_difference": float(wrong.any()), "different": int(wrong.sum())})
            continue
        gap = np.abs(live[name].to_numpy(dtype="float64") - batch[name].to_numpy(dtype="float64"))
        rows.append({"feature": name, "largest_difference": float(np.max(gap, initial=0)),
                     "different": int((~(gap <= tolerance)).sum())})          # NaN counts as different
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare live and batch features.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--limit", type=int, default=None, help="Check only the first N test payments.")
    args = parser.parse_args()

    meta = load_metadata(args.dataset)
    columns, splits = meta["feature_columns"], meta["splits"]
    engine = OnlineFeatures(meta["usd_per_unit"])

    began = time.time()
    history = load_payments(args.dataset, splits["train"][0], splits["test"][0], HISTORY_COLUMNS)
    print(f"Loading {len(history):,} past payments into memory...")
    load_history(engine, history)
    del history
    print(f"  done ({time.time() - began:.0f}s)")

    payments = load_payments(args.dataset, *splits["test"])
    if args.limit:
        payments = payments.head(args.limit)
    print(f"Calculating live features for {len(payments):,} test payments...")
    began = time.time()
    live = pd.DataFrame([engine.process(txn) for txn in iter_transactions(payments)])
    took = time.time() - began
    print(f"  done ({took:.0f}s, {took / max(len(live), 1) * 1e6:.0f} microseconds per payment)")

    folder = args.dataset.lower().replace("-", "_")
    batch = pd.read_parquet(Path("data/features") / folder / "test.parquet", columns=["txn_id", *columns])
    batch = batch.set_index("txn_id").loc[payments["txn_id"].tolist()]
    table = compare(live, batch, columns)

    print("\n========== LIVE vs BATCH FEATURES ==========")
    print(table.to_string(index=False, formatters={"largest_difference": "{:.1e}".format}))
    different = int(table["different"].sum())
    print(f"\n{len(live) * len(columns):,} values compared, {different:,} different (tolerance {TOLERANCE:g})")
    print("PASSED: the live features match the batch features." if different == 0
          else "FAILED: do not use the live features with the model.")
    sys.exit(0 if different == 0 else 1)


if __name__ == "__main__":
    main()
