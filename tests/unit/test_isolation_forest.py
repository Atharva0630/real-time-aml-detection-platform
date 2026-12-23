import inspect
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.supervised.train_baselines import PAYMENT_FORMATS, make_logistic_regression, prepare_features
from src.models.unsupervised import isolation_forest as iso

FEATURES = ["log_amount_usd", "hour", "day_of_week", "is_weekend", "payment_format",
            "sender_out_count_24h", "sender_minutes_since_prev_out"]


def fake_table(n=2000, seed=0):
    """Laundering payments are unusually large, so an anomaly detector can find them."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.02).astype("int8")
    return pd.DataFrame({
        "log_amount_usd": rng.normal(3, 1, n) + 6 * y,
        "hour": rng.integers(0, 24, n), "day_of_week": rng.integers(0, 7, n),
        "is_weekend": pd.array(rng.random(n) < 0.3, dtype="boolean"),
        "payment_format": pd.array(rng.choice(PAYMENT_FORMATS, n), dtype="string"),
        "sender_out_count_24h": rng.poisson(3, n),
        "sender_minutes_since_prev_out": np.where(rng.random(n) < 0.2, -1, rng.uniform(0, 500, n)),
        "is_laundering": y,
    })


def test_features_leave_out_the_calendar_and_optionally_the_format():
    df = fake_table(100)
    with_fmt = iso.anomaly_features(df, FEATURES)
    without = iso.anomaly_features(df, FEATURES, use_payment_format=False)
    assert not set(iso.CALENDAR) & set(with_fmt.columns)
    assert "payment_format_ACH" in with_fmt.columns
    assert not any(c.startswith("payment_format") for c in without.columns)


def test_forest_takes_no_labels():
    assert not {"y", "y_train", "labels"} & set(inspect.signature(iso.fit_forest).parameters)


def test_unusual_payment_scores_higher_and_the_seed_repeats():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(1000, 3)), columns=list("abc"))
    new = pd.DataFrame([[0, 0, 0], [9, 9, 9]], columns=list("abc"), dtype="float64")
    ordinary, unusual = iso.anomaly_score(iso.fit_forest(X, 256, 1, 50), new)
    assert 0 <= ordinary < unusual <= 1
    assert iso.anomaly_score(iso.fit_forest(X, 256, 1, 50), new) == pytest.approx([ordinary, unusual])


def test_overlap_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    forest = np.array([.9, .1, .8, 0, 0, 0, 0, 0, 0, 0])      # top 2: rows 0 and 2
    xgb = np.array([.9, .8, .1, 0, 0, 0, 0, 0, 0, 0])         # top 2: rows 0 and 1
    is_ach = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1, 1])
    row = iso.overlap_view(y, forest, xgb, is_ach, budgets=[0.2]).iloc[0]
    assert (row["caught_by_both"], row["only_xgboost"], row["only_isolation_forest"]) == (1, 1, 1)
    assert (row["non_ach_laundering"], row["non_ach_xgboost"], row["non_ach_isolation_forest"]) == (1, 0, 1)


def test_blend_keeps_weight_zero_when_the_forest_is_noise():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    good, noise = y + rng.normal(0, 0.3, 4000), rng.random(4000)
    table, chosen = iso.blend_view(y, y, good, good, noise, noise)
    assert chosen == 0
    assert table["test_pr_auc"].notna().sum() == 1            # test results for weight 0 only


def test_blend_uses_the_forest_when_it_helps():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    a, b = y + rng.normal(0, 0.6, 4000), y + rng.normal(0, 0.6, 4000)
    table, chosen = iso.blend_view(y, y, a, a, b, b)
    assert chosen > 0
    assert table["test_pr_auc"].notna().sum() == 2            # weight 0 and the chosen one


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data" / "features" / "hi_small"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"feature_columns": FEATURES}))
    tables = {"train": fake_table(3000, 1), "val": fake_table(2000, 2), "test": fake_table(2000, 3)}
    requested = {}

    def load(_, name, columns):
        requested[name] = columns
        return tables[name][columns]

    monkeypatch.setattr(iso, "load_split", load)

    with pytest.raises(SystemExit):                           # XGBoost must be trained first
        iso.run("HI-Small")

    supervised = make_logistic_regression().fit(
        prepare_features(tables["train"], FEATURES), tables["train"]["is_laundering"])
    models = tmp_path / "outputs" / "models"
    joblib.dump(supervised, models / "hi_small_xgboost_all_features.joblib")
    summary, budgets, overlap, blend = iso.run("HI-Small", max_samples=[64, 256], seeds=[1, 2], n_trees=30)

    assert "is_laundering" not in requested["train"]
    assert len(summary) == 4 and len(budgets) == 12 and len(overlap) == 6      # 2 variants, 2 seeds
    assert blend.groupby("forest_features")["chosen"].sum().eq(1).all()
    assert (summary["pr_auc"] > 5 * tables["test"]["is_laundering"].mean()).all()
    for name in ["summary", "budgets", "vs_xgboost", "blend"]:
        assert (tmp_path / f"outputs/metrics/hi_small_isolation_forest_{name}.csv").exists()