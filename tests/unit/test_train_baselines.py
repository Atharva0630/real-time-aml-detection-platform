import json

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS
from src.models.supervised import train_baselines as tb


def fake_feature_table(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "txn_id": [f"T-{i}" for i in range(n)],
        "timestamp": pd.Timestamp("2022-09-01") + pd.to_timedelta(rng.integers(0, 1440, n), "min"),
        "from_account_id": "1_A", "to_account_id": "1_B",
        "amount_usd": rng.uniform(1, 1e4, n),
        "log_amount_usd": rng.normal(3, 1, n),
        "is_cross_currency": rng.random(n) < 0.02,
        "is_self_transfer": rng.random(n) < 0.1,
        "is_same_bank": rng.random(n) < 0.3,
        "hour": rng.integers(0, 24, n),
        "day_of_week": rng.integers(0, 7, n),
        "is_weekend": rng.random(n) < 0.3,
        "payment_format": pd.array(rng.choice(tb.PAYMENT_FORMATS, n), dtype="string"),
        "sender_out_count_24h": rng.poisson(3, n),
        "sender_out_log_usd_24h": rng.normal(3, 1, n),
        "sender_minutes_since_prev_out": np.where(rng.random(n) < 0.2, -1, rng.uniform(0, 500, n)),
        "sender_distinct_receivers_before": rng.poisson(2, n),
        "is_new_counterparty": rng.random(n) < 0.5,
        "receiver_in_count_24h": rng.poisson(3, n),
        "receiver_in_log_usd_24h": rng.normal(3, 1, n),
        "receiver_minutes_since_prev_in": np.where(rng.random(n) < 0.2, -1, rng.uniform(0, 500, n)),
        "receiver_distinct_senders_before": rng.poisson(2, n),
        "sender_out_count_6h": rng.poisson(2, n),
        "sender_new_receivers_6h": rng.poisson(1, n),
        "receiver_in_count_6h": rng.poisson(2, n),
        "receiver_new_senders_6h": rng.poisson(1, n),
        "sender_in_count_24h": rng.poisson(2, n),
        "sender_in_log_usd_24h": rng.normal(3, 1, n),
        "sender_minutes_since_last_in": np.where(rng.random(n) < 0.3, -1, rng.uniform(0, 900, n)),
        "amount_vs_recent_in": rng.normal(0, 1, n),
        "receiver_out_count_24h": rng.poisson(2, n),
        "receiver_minutes_since_last_out": np.where(rng.random(n) < 0.3, -1, rng.uniform(0, 900, n)),
        "is_reverse_pair_seen": rng.random(n) < 0.05,
    })
    # a learnable signal: ACH + many receivers
    is_ach = (df["payment_format"] == "ACH").to_numpy(dtype="float64", na_value=0.0)
    logit = -6 + 2.5 * is_ach + 0.6 * df["sender_distinct_receivers_before"].to_numpy()
    df["is_laundering"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    # Nullable boolean columns, like the Arrow-backed ones pandas reads from Parquet
    for col in ["is_cross_currency", "is_self_transfer", "is_same_bank",
                "is_weekend", "is_new_counterparty", "is_reverse_pair_seen"]:
        df[col] = df[col].astype("boolean")
    return df


def test_prepare_features_is_numeric_and_handles_format_flag():
    df = fake_feature_table(200)
    with_fmt = tb.prepare_features(df, FEATURE_COLUMNS, use_payment_format=True)
    without = tb.prepare_features(df, FEATURE_COLUMNS, use_payment_format=False)
    assert all(dt == np.float32 for dt in with_fmt.dtypes)
    assert not with_fmt.isna().any().any()
    assert "payment_format_ACH" in with_fmt.columns
    assert not any(c.startswith("payment_format") for c in without.columns)
    assert with_fmt[[f"payment_format_{f}" for f in tb.PAYMENT_FORMATS]].sum(axis=1).eq(1).all()


def test_no_history_becomes_flag():
    df = fake_feature_table(200)
    X = tb.prepare_features(df, FEATURE_COLUMNS)
    no_hist = df["sender_minutes_since_prev_out"] < 0
    assert (X.loc[no_hist, "sender_minutes_since_prev_out_has_prev"] == 0).all()
    assert (X.loc[no_hist, "sender_minutes_since_prev_out"] == 0).all()


def test_best_f1_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = tb.best_f1_threshold(y, s)
    assert 0.3 < t <= 0.8


def test_budget_view_counts():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    s = np.linspace(1, 0, 10)          # first row scored highest
    rows = tb.budget_view(y, s, budgets=[0.1, 1.0])
    assert rows[0]["alerts"] == 1 and rows[0]["laundering_caught"] == 1
    assert rows[1]["recall"] == 1.0


def test_logistic_regression_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data" / "features" / "hi_small"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"feature_columns": FEATURE_COLUMNS}))
    tables = {"train": fake_feature_table(4000, 1), "val": fake_feature_table(2000, 2),
              "test": fake_feature_table(2000, 3)}
    monkeypatch.setattr(tb, "load_split", lambda f, name: tables[name])

    summary = tb.run("HI-Small", models=("logistic_regression",))

    assert len(summary) == 2                        # with and without payment_format
    assert (tmp_path / "outputs/metrics/hi_small_baseline_summary.csv").exists()
    assert (tmp_path / "outputs/metrics/hi_small_per_payment_format.csv").exists()
    with_fmt = summary[summary["features"] == "all_features"].iloc[0]
    assert with_fmt["pr_auc"] > tables["test"]["is_laundering"].mean()  # better than random