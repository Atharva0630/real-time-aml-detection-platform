import numpy as np
import pandas as pd
import pytest

from src.explain.reason_codes import (
    describe, feature_group, group_contributions, top_reasons,
)


def test_feature_group():
    assert feature_group("payment_format_ACH") == "payment_format"
    assert feature_group("sender_minutes_since_prev_out_has_prev") == "sender_minutes_since_prev_out"
    assert feature_group("log_amount_usd") == "log_amount_usd"


def test_group_contributions_adds_related_columns():
    cols = ["log_amount_usd", "payment_format_ACH", "payment_format_Wire",
            "sender_minutes_since_prev_out", "sender_minutes_since_prev_out_has_prev"]
    contribs = np.array([[0.5, 1.0, 0.2, 0.3, -0.1]])
    g = group_contributions(contribs, cols)
    assert g.loc[0, "payment_format"] == pytest.approx(1.2)
    assert g.loc[0, "sender_minutes_since_prev_out"] == pytest.approx(0.2)
    assert g.loc[0, "log_amount_usd"] == pytest.approx(0.5)
    # grouping never changes the total (SHAP values are additive)
    assert g.to_numpy().sum() == pytest.approx(contribs.sum())


def test_top_reasons_only_positive_and_sorted():
    grouped = pd.Series({"payment_format": 2.0, "is_self_transfer": -1.5,
                         "sender_out_count_6h": 0.8, "is_new_counterparty": 0.3,
                         "hour": 0.1})
    raw = {"payment_format": "ACH", "sender_out_count_6h": 7, "is_new_counterparty": True,
           "hour": 3, "is_self_transfer": False}
    reasons = top_reasons(grouped, raw, k=3)
    assert [r[0] for r in reasons] == ["payment_format", "sender_out_count_6h", "is_new_counterparty"]
    assert reasons[0][1] == "Paid by ACH"
    assert reasons[1][1] == "Sender made 7 payments in the previous 6 hours"
    assert reasons[2][1] == "First payment between these two accounts"


def test_top_reasons_can_exclude_payment_format():
    grouped = pd.Series({"payment_format": 3.0, "is_new_counterparty": 0.7,
                         "log_amount_usd": 0.5, "hour": 0.1})
    raw = {"payment_format": "ACH", "is_new_counterparty": True,
           "log_amount_usd": 4.0, "amount_usd": 10000.0, "hour": 3}
    reasons = top_reasons(grouped, raw, k=3, exclude=("payment_format",))
    assert [r[0] for r in reasons] == ["is_new_counterparty", "log_amount_usd", "hour"]


@pytest.mark.parametrize("group, row, expected", [
    ("is_reverse_pair_seen", {"is_reverse_pair_seen": True},
     "Receiver has paid this sender before (money moving in a loop)"),
    ("sender_minutes_since_last_in", {"sender_minutes_since_last_in": 30.0},
     "Sender received money 30 min before paying out"),
    ("sender_minutes_since_last_in", {"sender_minutes_since_last_in": -1.0},
     "Sender had never received money before"),
    ("receiver_minutes_since_prev_in", {"receiver_minutes_since_prev_in": 180.0},
     "3.0 hours since the receiver was last paid"),
    ("log_amount_usd", {"log_amount_usd": 4.0, "amount_usd": 10000.0}, "Amount of $10,000"),
    ("day_of_week", {"day_of_week": 5}, "Made on a Saturday"),
    ("amount_vs_recent_in", {"amount_vs_recent_in": 2.0, "sender_in_count_24h": 0},
     "Sender paid out without receiving money in the previous 24 hours"),
    ("unknown_feature_x", {}, "Unknown feature x"),
])
def test_describe(group, row, expected):
    assert describe(group, row) == expected


def test_shap_values_add_up_with_real_xgboost():
    xgb = pytest.importorskip("xgboost")
    from src.explain.reason_codes import shap_values

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 4)), columns=["a", "b", "c", "payment_format_ACH"]).astype("float32")
    y = (X["a"] + X["payment_format_ACH"] > 0.5).astype(int)
    model = xgb.XGBClassifier(n_estimators=30, max_depth=3, eval_metric="aucpr",
                              early_stopping_rounds=5)
    model.fit(X, y, eval_set=[(X, y)], verbose=False)

    contribs, bias = shap_values(model, X)   # raises if they do not add up
    assert contribs.shape == (500, 4)
    margin = contribs.sum(axis=1) + bias
    assert np.allclose(1 / (1 + np.exp(-margin)), model.predict_proba(X)[:, 1], atol=1e-4)