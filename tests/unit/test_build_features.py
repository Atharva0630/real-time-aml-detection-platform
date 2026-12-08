import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    assign_split, build_features, estimate_usd_rates,
)


def random_transactions(n=400, n_accounts=12, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-09-01")
    # minute resolution with many ties, spread over ~3 days
    minutes = rng.integers(0, 3 * 24 * 60, n) // 7 * 7
    accounts = [f"{b}_{a}" for b, a in zip(rng.integers(1, 3, n_accounts), range(n_accounts))]
    df = pd.DataFrame({
        "txn_id": [f"T-{i:05d}" for i in range(n)],
        "timestamp": start + pd.to_timedelta(minutes, unit="min"),
        "from_account_id": rng.choice(accounts, n),
        "to_account_id": rng.choice(accounts, n),
        "from_bank": 1, "to_bank": 1,
        "amount_paid": rng.uniform(1, 1000, n).round(2),
        "payment_currency": "US Dollar",
        "receiving_currency": "US Dollar",
        "payment_format": "ACH",
        "is_self_transfer": False,
        "is_laundering": 0,
    })
    df["amount_received"] = df["amount_paid"]
    # Same kind of string columns pandas uses when reading Parquet
    for col in ["txn_id", "from_account_id", "to_account_id", "payment_currency",
                "receiving_currency", "payment_format"]:
        df[col] = df[col].astype("string")
    return df


def brute_force(df, i):
    """Compute the history features for row i by scanning all strictly earlier rows."""
    row = df.loc[i]
    t = row["timestamp"]
    earlier = df[df["timestamp"] < t]
    win = earlier[earlier["timestamp"] >= t - pd.Timedelta("24h")]
    s_out = win[win["from_account_id"] == row["from_account_id"]]
    r_in = win[win["to_account_id"] == row["to_account_id"]]
    s_all = earlier[earlier["from_account_id"] == row["from_account_id"]]
    r_all = earlier[earlier["to_account_id"] == row["to_account_id"]]
    return {
        "sender_out_count_24h": len(s_out),
        "sender_out_log_usd_24h": np.log10(1 + s_out["amount_paid"].sum()),
        "sender_minutes_since_prev_out":
            (t - s_all["timestamp"].max()).total_seconds() / 60 if len(s_all) else -1,
        "sender_distinct_receivers_before": s_all["to_account_id"].nunique(),
        "is_new_counterparty": row["to_account_id"] not in set(s_all["to_account_id"]),
        "receiver_in_count_24h": len(r_in),
        "receiver_in_log_usd_24h": np.log10(1 + r_in["amount_paid"].sum()),
        "receiver_minutes_since_prev_in":
            (t - r_all["timestamp"].max()).total_seconds() / 60 if len(r_all) else -1,
        "receiver_distinct_senders_before": r_all["from_account_id"].nunique(),
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_history_features_match_brute_force(seed):
    df = random_transactions(seed=seed)
    out = build_features(df, {"US Dollar": 1.0})
    for i in df.index:
        expected = brute_force(df, i)
        for col, value in expected.items():
            assert out.loc[i, col] == pytest.approx(value), (i, col)


def test_features_ignore_future_rows():
    df = random_transactions(seed=3)
    cutoff = df["timestamp"].quantile(0.5)
    full = build_features(df, {"US Dollar": 1.0})
    past = build_features(df[df["timestamp"] <= cutoff], {"US Dollar": 1.0})
    cols = [c for c in past.columns if c.startswith(("sender_", "receiver_"))] + ["is_new_counterparty"]
    pd.testing.assert_frame_equal(past[cols], full.loc[past.index, cols], check_dtype=False)


def test_features_do_not_depend_on_label():
    df = random_transactions(seed=4)
    a = build_features(df, {"US Dollar": 1.0})
    df["is_laundering"] = 1
    b = build_features(df, {"US Dollar": 1.0}).drop(columns="is_laundering")
    pd.testing.assert_frame_equal(a.drop(columns="is_laundering"), b)


def test_usd_rates_include_indirect_currency():
    df = pd.DataFrame({
        "payment_currency":   ["Euro", "Yen", "US Dollar"],
        "receiving_currency": ["US Dollar", "Euro", "US Dollar"],
        "amount_paid":        [100.0, 1000.0, 5.0],
        "amount_received":    [110.0, 7.0, 5.0],
    })
    usd = estimate_usd_rates(df)
    assert usd["Euro"] == pytest.approx(1.1)
    assert usd["Yen"] == pytest.approx(0.007 * 1.1)  # Yen only pairs with Euro


def test_split_boundaries():
    ts = pd.Series(pd.to_datetime([
        "2022-09-06 23:59", "2022-09-07 00:00", "2022-09-10 23:59", "2022-09-11 00:00"]))
    assert list(assign_split(ts, "HI-Small").fillna("excluded")) == [
        "train", "val", "test", "excluded"]