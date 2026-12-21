"""
Did live scoring raise the same alerts as the batch pipeline?

Compares outputs/live/<dataset>_live.sqlite with outputs/alerts/<dataset>_alerts.csv for the
part of the test period that has been streamed so far.

Usage (from the project root, after stream_scorer has run):
    python -m src.streaming.check_alerts
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.streaming.live_store import live_path, read_alerts, read_stats

SCORE_TOLERANCE = 1e-4


def compare_alerts(live, batch, streamed_until):
    """
    Only minutes that were streamed completely are compared: payments of the last minute
    may still be on their way.
    """
    end = pd.Timestamp(streamed_until)
    batch = batch[pd.to_datetime(batch["timestamp"]) < end].set_index("txn_id")
    live = live[pd.to_datetime(live["timestamp"]) < end].set_index("txn_id")
    both = live.index.intersection(batch.index)
    a, b = live.loc[both], batch.loc[both]
    gap = np.abs(a["model_score"].to_numpy(dtype="float64") - b["model_score"].to_numpy(dtype="float64"))
    return {
        "batch_alerts": len(batch), "live_alerts": len(live),
        "only_in_batch": sorted(batch.index.difference(live.index)),
        "only_in_live": sorted(live.index.difference(batch.index)),
        "different_score": int((gap > SCORE_TOLERANCE).sum()),
        "largest_score_difference": float(np.max(gap, initial=0)),
        "different_tier": int((a["risk_tier"].to_numpy() != b["risk_tier"].to_numpy()).sum()),
        "different_top_reason": int((a["reason_1"].fillna("").to_numpy()
                                     != b["reason_1"].fillna("").to_numpy()).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare live alerts with batch alerts.")
    parser.add_argument("--dataset", default="HI-Small")
    args = parser.parse_args()
    path = live_path(args.dataset)
    live, stats = read_alerts(path), read_stats(path)
    if live is None or not stats.get("payment_time"):
        sys.exit("No live results yet. Run: python -m src.streaming.stream_scorer --stop-when-idle 15")

    folder = args.dataset.lower().replace("-", "_")
    batch = pd.read_csv(Path("outputs/alerts") / f"{folder}_alerts.csv")
    # Once the whole test period has arrived, include its last minute as well
    end = pd.Timestamp(stats["payment_time"])
    if end >= pd.to_datetime(batch["timestamp"]).max().normalize() + pd.Timedelta(hours=23, minutes=59):
        end += pd.Timedelta(minutes=1)
    r = compare_alerts(live, batch, end)

    print("\n========== LIVE vs BATCH ALERTS ==========")
    print(f"Payments scored live     : {stats['scored']:,} (up to {end:%d %b %H:%M})")
    print(f"Batch alerts             : {r['batch_alerts']:,}")
    print(f"Live alerts              : {r['live_alerts']:,}")
    print(f"Missed by live scoring   : {len(r['only_in_batch'])} {r['only_in_batch'][:5] or ''}")
    print(f"Only in live scoring     : {len(r['only_in_live'])} {r['only_in_live'][:5] or ''}")
    print(f"Different tier           : {r['different_tier']}")
    print(f"Different score          : {r['different_score']} (largest gap {r['largest_score_difference']:.1e})")
    print(f"Different top reason     : {r['different_top_reason']}")
    same = not (r["only_in_batch"] or r["only_in_live"] or r["different_tier"] or r["different_score"])
    print("\nPASSED: live scoring raised the same alerts." if same else "\nDIFFERENT: see above.")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
