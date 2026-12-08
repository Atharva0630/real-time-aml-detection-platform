"""
Build model-ready features and a chronological train/validation/test split.

Every feature for a transaction uses only transactions with a STRICTLY EARLIER
timestamp (never the same minute, never the future) and never uses the label.
Exchange rates are estimated from the training period only.

Usage (from the project root):
    python -m src.features.build_features --dataset HI-Small
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

# Main simulation period and split (decided in notebooks/03_data_validation.ipynb).
# Days after the main period only hold tail continuations of laundering patterns.
SPLITS = {
    "HI-Small": {
        "train": ("2022-09-01", "2022-09-07"),   # Sep 1-6   [start, end)
        "val":   ("2022-09-07", "2022-09-09"),   # Sep 7-8
        "test":  ("2022-09-09", "2022-09-11"),   # Sep 9-10
    },
}

WINDOW = "24h"

FEATURE_COLUMNS = [
    # transaction-level
    "log_amount_usd", "is_cross_currency", "is_self_transfer", "is_same_bank",
    "hour", "day_of_week", "is_weekend", "payment_format",
    # sender history (strictly earlier transactions only)
    "sender_out_count_24h", "sender_out_log_usd_24h",
    "sender_minutes_since_prev_out", "sender_distinct_receivers_before",
    "is_new_counterparty",
    # receiver history (strictly earlier transactions only)
    "receiver_in_count_24h", "receiver_in_log_usd_24h",
    "receiver_minutes_since_prev_in", "receiver_distinct_senders_before",
    # laundering-pattern features (strictly earlier transactions only)
    "sender_out_count_6h", "sender_new_receivers_6h",          # fan-out
    "receiver_in_count_6h", "receiver_new_senders_6h",         # fan-in
    "sender_in_count_24h", "sender_in_log_usd_24h",            # money received by the sender
    "sender_minutes_since_last_in", "amount_vs_recent_in",     # pass-through / layering
    "receiver_out_count_24h", "receiver_minutes_since_last_out",  # receiver passes money on
    "is_reverse_pair_seen",                                     # receiver paid sender before (cycle)
]

PATTERN_WINDOW = "6h"


# ---------------------------------------------------------------- exchange rates
def estimate_usd_rates(df):
    """
    Estimate USD value of one unit of each currency from cross-currency rows
    (amount_received / amount_paid), using the median per currency pair and
    walking outwards from US Dollar so currencies never paired with USD
    directly are still covered.
    """
    cross = df[df["receiving_currency"] != df["payment_currency"]]
    pair_rates = (
        (cross["amount_received"] / cross["amount_paid"])
        .groupby([cross["payment_currency"], cross["receiving_currency"]])
        .median()
    )
    # rate[(a, b)] = units of b per 1 unit of a
    rates = {}
    for (a, b), r in pair_rates.items():
        if r > 0 and np.isfinite(r):
            rates[(a, b)] = r
            rates.setdefault((b, a), 1 / r)

    usd_per = {"US Dollar": 1.0}
    queue = deque(["US Dollar"])
    while queue:
        known = queue.popleft()
        for (a, b), r in rates.items():
            # 1 unit of a = r units of b; if b is known, a = r * usd_per[b]
            if b == known and a not in usd_per:
                usd_per[a] = r * usd_per[known]
                queue.append(a)

    all_currencies = set(df["payment_currency"]) | set(df["receiving_currency"])
    missing = all_currencies - set(usd_per)
    if missing:
        raise ValueError(f"No exchange-rate path to US Dollar for: {sorted(missing)}")
    return usd_per


# ---------------------------------------------------------------- helpers
def _strict_previous_time(sorted_df, key):
    """For each row: the latest timestamp of the same key that is strictly earlier."""
    k, ts = sorted_df[key], sorted_df["timestamp"]
    same_key = k.eq(k.shift())
    new_run = ~(same_key & ts.eq(ts.shift()))          # start of a (key, minute) run
    run_id = new_run.cumsum()
    prev = ts.shift().where(same_key & new_run)          # previous distinct minute
    return prev.groupby(run_id).transform("first")


def _rolling_past(sorted_df, key, value_col):
    """Count and sum of value_col for the same key in [t - 24h, t), i.e. same minute excluded."""
    indexed = sorted_df.set_index("timestamp")
    rolled = (
        indexed.groupby(key, sort=False)[value_col]
        .rolling(WINDOW, closed="left")
        .agg(["count", "sum"])
    )
    # rolled is ordered by group then time, exactly like sorted_df
    count = rolled["count"].to_numpy()
    total = rolled["sum"].to_numpy()
    return np.nan_to_num(count), np.nan_to_num(total)


def _side_features(df, key, other, prefix, direction):
    """History features for one side (sender = 'out', receiver = 'in')."""
    s = df[[key, other, "timestamp", "_txn_order", "amount_usd"]].sort_values(
        [key, "timestamp", "_txn_order"], kind="mergesort")
    count, total = _rolling_past(s, key, "amount_usd")

    prev_time = _strict_previous_time(s, key)
    minutes_since = (s["timestamp"] - prev_time).dt.total_seconds() / 60

    # distinct counterparties strictly before this minute
    first_seen = s.groupby([key, other])["timestamp"].transform("min")
    pair_first = ~s.duplicated([key, other])
    k, ts = s[key], s["timestamp"]
    run_start = ~(k.eq(k.shift()) & ts.eq(ts.shift()))
    run_id = run_start.cumsum()
    cum_pairs = pair_first.astype("int64").groupby(k).cumsum()
    pairs_up_to_run_end = cum_pairs.groupby(run_id).transform("last")
    new_pairs_in_run = (pair_first & first_seen.eq(ts)).astype("int64").groupby(run_id).transform("sum")
    distinct_before = pairs_up_to_run_end - new_pairs_in_run

    out = pd.DataFrame(index=s.index)
    out[f"{prefix}_{direction}_count_24h"] = count
    out[f"{prefix}_{direction}_log_usd_24h"] = np.log10(1 + total)
    out[f"{prefix}_minutes_since_prev_{direction}"] = minutes_since.fillna(-1)  # -1 = no history
    out[f"{prefix}_distinct_{'receivers' if prefix == 'sender' else 'senders'}_before"] = distinct_before
    if prefix == "sender":
        out["is_new_counterparty"] = first_seen.eq(ts)  # pair never seen before this minute
    return out.reindex(df.index)


# ---------------------------------------------------------------- pattern features
def _past_window_sums(df, key, cols, window):
    """Per-key sums of `cols` over [t - window, t) (same minute excluded)."""
    s = df[[key, "timestamp", "_txn_order", *cols]].sort_values(
        [key, "timestamp", "_txn_order"], kind="mergesort")
    rolled = (
        s.set_index("timestamp").groupby(key, sort=False)[cols]
        .rolling(window, closed="left").sum()
    )
    out = pd.DataFrame(np.nan_to_num(rolled.to_numpy()), index=s.index, columns=cols)
    return out.reindex(df.index)


def _cross_window_sums(df, event_key, query_key, cols, window):
    """
    For each row, sums of `cols` over events where the row's `query_key` account
    appears as `event_key`, in [t - window, t). Example: event_key='_to_key',
    query_key='_from_key' gives money RECEIVED by the sender before this payment.
    """
    events = df[[event_key, "timestamp", *cols]].rename(columns={event_key: "_acct"})
    events["_qidx"] = -1
    queries = df[[query_key, "timestamp"]].rename(columns={query_key: "_acct"})
    for c in cols:
        queries[c] = 0.0
    queries["_qidx"] = np.arange(len(df))
    both = pd.concat([events, queries], ignore_index=True).sort_values(
        ["_acct", "timestamp", "_qidx"], kind="mergesort")
    rolled = (
        both.set_index("timestamp").groupby("_acct", sort=False)[cols]
        .rolling(window, closed="left").sum()
    )
    values = np.nan_to_num(rolled.to_numpy())
    is_query = both["_qidx"].to_numpy() >= 0
    result = np.zeros((len(df), len(cols)))
    result[both["_qidx"].to_numpy()[is_query]] = values[is_query]
    return pd.DataFrame(result, index=df.index, columns=cols)


def _cross_minutes_since(df, event_key, query_key):
    """Minutes since the query account last appeared as `event_key` (strictly earlier)."""
    events = (df[[event_key, "timestamp"]].rename(columns={event_key: "_acct"})
              .drop_duplicates().sort_values("timestamp"))
    events["_event_time"] = events["timestamp"]
    queries = df[[query_key, "timestamp"]].rename(columns={query_key: "_acct"})
    queries["_qidx"] = np.arange(len(df))
    queries = queries.sort_values("timestamp", kind="mergesort")
    merged = pd.merge_asof(queries, events, on="timestamp", by="_acct",
                           direction="backward", allow_exact_matches=False)
    minutes = (merged["timestamp"] - merged["_event_time"]).dt.total_seconds() / 60
    result = np.full(len(df), -1.0)                      # -1 = never before
    result[merged["_qidx"].to_numpy()] = minutes.fillna(-1).to_numpy()
    return pd.Series(result, index=df.index)


def _pattern_features(df):
    """Fan-out, fan-in, pass-through and cycle features."""
    out = pd.DataFrame(index=df.index)
    df = df.copy()
    df["_one"] = 1.0

    # Is this (sender, receiver) pair appearing for the first time at this minute?
    first_seen = df.groupby(["_from_key", "_to_key"])["timestamp"].transform("min")
    df["_new_pair"] = (first_seen == df["timestamp"]).astype("float64")

    # Fan-out: how many payments / payments to brand-new receivers in the last 6h
    fo = _past_window_sums(df, "_from_key", ["_one", "_new_pair"], PATTERN_WINDOW)
    out["sender_out_count_6h"] = fo["_one"]
    out["sender_new_receivers_6h"] = fo["_new_pair"]

    # Fan-in: how many payments / payments from brand-new senders in the last 6h
    fi = _past_window_sums(df, "_to_key", ["_one", "_new_pair"], PATTERN_WINDOW)
    out["receiver_in_count_6h"] = fi["_one"]
    out["receiver_new_senders_6h"] = fi["_new_pair"]

    # Pass-through: money the SENDER received in the last 24h before paying out
    sin = _cross_window_sums(df, "_to_key", "_from_key", ["_one", "amount_usd"], WINDOW)
    out["sender_in_count_24h"] = sin["_one"]
    out["sender_in_log_usd_24h"] = np.log10(1 + sin["amount_usd"])
    out["sender_minutes_since_last_in"] = _cross_minutes_since(df, "_to_key", "_from_key")
    out["amount_vs_recent_in"] = np.log10(1 + df["amount_usd"]) - out["sender_in_log_usd_24h"]

    # Chain: the RECEIVER has itself been paying money out in the last 24h
    rout = _cross_window_sums(df, "_from_key", "_to_key", ["_one"], WINDOW)
    out["receiver_out_count_24h"] = rout["_one"]
    out["receiver_minutes_since_last_out"] = _cross_minutes_since(df, "_from_key", "_to_key")

    # Cycle: the receiver paid this sender at some strictly earlier time
    pair_first = (df.groupby(["_from_key", "_to_key"])["timestamp"].min()
                  .rename("_rev_first").reset_index()
                  .rename(columns={"_from_key": "_to_key", "_to_key": "_from_key"}))
    rev = df[["_from_key", "_to_key", "timestamp"]].merge(
        pair_first, on=["_from_key", "_to_key"], how="left")
    out["is_reverse_pair_seen"] = (rev["_rev_first"] < rev["timestamp"]).to_numpy()
    return out


# ---------------------------------------------------------------- main build
def build_features(df, usd_per):
    df = df.copy()
    df["amount_usd"] = df["amount_paid"] * df["payment_currency"].map(usd_per)
    df["log_amount_usd"] = np.log10(df["amount_usd"])
    df["is_cross_currency"] = df["receiving_currency"] != df["payment_currency"]
    df["is_same_bank"] = df["from_bank"] == df["to_bank"]
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = df["day_of_week"] >= 5

    # Integer keys for the history calculations: plain NumPy integers work the
    # same whatever string type pandas used to load the account IDs (e.g. Arrow).
    codes, _ = pd.factorize(pd.concat([df["from_account_id"], df["to_account_id"]]))
    df["_from_key"] = codes[: len(df)].astype("int64")
    df["_to_key"] = codes[len(df):].astype("int64")
    df["_txn_order"] = np.arange(len(df))  # stable tie-break; features are tie-invariant

    sender = _side_features(df, "_from_key", "_to_key", "sender", "out")
    receiver = _side_features(df, "_to_key", "_from_key", "receiver", "in")
    pattern = _pattern_features(df)
    df = df.drop(columns=["_from_key", "_to_key", "_txn_order"])
    return pd.concat([df, sender, receiver, pattern], axis=1)


def assign_split(timestamps, dataset):
    split = pd.Series(pd.NA, index=timestamps.index, dtype="string")
    for name, (start, end) in SPLITS[dataset].items():
        mask = (timestamps >= pd.Timestamp(start)) & (timestamps < pd.Timestamp(end))
        split[mask] = name
    return split


def run(dataset):
    folder = dataset.lower().replace("-", "_")
    in_dir = Path("data/processed") / folder / "transactions"
    out_dir = Path("data/features") / folder
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    df = pd.read_parquet(in_dir)
    print(f"Loaded {len(df):,} rows ({time.time() - started:.0f}s)")

    df["split"] = assign_split(df["timestamp"], dataset)
    excluded = df["split"].isna()
    print(f"Excluded outside main period: {excluded.sum():,} rows "
          f"({int(df.loc[excluded, 'is_laundering'].sum())} laundering)")
    df = df[~excluded].copy()

    usd_per = estimate_usd_rates(df[df["split"] == "train"])
    print("USD per unit (from training period):")
    for c, v in sorted(usd_per.items()):
        print(f"  {c:<18} {v:.6g}")

    df = build_features(df, usd_per)
    print(f"Features built ({time.time() - started:.0f}s)")

    keep = ["txn_id", "timestamp", "from_account_id", "to_account_id",
            "amount_usd"] + FEATURE_COLUMNS + ["is_laundering"]
    print("\n========== SPLIT SUMMARY ==========")
    for name in ["train", "val", "test"]:
        part = df.loc[df["split"] == name, keep]
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        pos = int(part["is_laundering"].sum())
        print(f"{name:<6}: {len(part):>10,} rows, {pos:>5,} laundering "
              f"({pos / len(part) * 100:.3f}%)  "
              f"{part['timestamp'].min():%b %d} to {part['timestamp'].max():%b %d}")

    (out_dir / "metadata.json").write_text(json.dumps({
        "dataset": dataset,
        "splits": SPLITS[dataset],
        "window": WINDOW,
        "feature_columns": FEATURE_COLUMNS,
        "usd_per_unit": usd_per,
    }, indent=2))
    print(f"\nSaved to {out_dir}  ({time.time() - started:.0f}s total)")


def main():
    parser = argparse.ArgumentParser(description="Build features and split.")
    parser.add_argument("--dataset", default="HI-Small", choices=list(SPLITS))
    run(parser.parse_args().dataset)


if __name__ == "__main__":
    main()