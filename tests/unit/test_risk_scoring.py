import json

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS
from src.scoring import risk_scoring as rs


def fitted_scorer(n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    scores = rng.random(n)
    labels = (rng.random(n) < scores ** 8).astype(int)     # higher score, more laundering
    return rs.RiskScorer().fit(scores, labels), scores, labels


def test_risk_score_is_percentile_of_validation():
    scorer, scores, _ = fitted_scorer()
    assert scorer.risk_score([scores.min() - 1])[0] == 0
    assert scorer.risk_score([scores.max() + 1])[0] == 100
    assert scorer.risk_score([np.median(scores)])[0] == pytest.approx(50, abs=0.1)


def test_risk_score_is_monotonic():
    scorer, _, _ = fitted_scorer()
    grid = np.linspace(0, 1, 500)
    assert np.all(np.diff(scorer.risk_score(grid)) >= 0)
    assert np.all(np.diff(scorer.probability(grid)) >= 0)


def test_tiers_follow_budgets_on_validation():
    scorer, scores, _ = fitted_scorer(n=100_000)
    tiers = scorer.tier(scores)
    assert (tiers == "High").mean() == pytest.approx(0.001, abs=0.0002)
    assert np.isin(tiers, ["High", "Medium"]).mean() == pytest.approx(0.01, abs=0.0005)


def test_probability_is_between_0_and_1_and_tracks_reality():
    scorer, scores, labels = fitted_scorer(n=50_000)
    p = scorer.probability(scores)
    assert p.min() >= 0 and p.max() <= 1
    assert p.mean() == pytest.approx(labels.mean(), abs=0.002)   # isotonic keeps the average


def test_combine_components_weighted_average():
    out = rs.combine_components({"supervised": [0.2, 0.8], "anomaly": [0.6, 0.0]},
                                weights={"supervised": 3, "anomaly": 1})
    assert out == pytest.approx([0.3, 0.6])


def test_tier_report_counts():
    tiers = np.array(["High", "High", "Medium", "Low", "Low", "Low"])
    labels = np.array([1, 0, 1, 1, 0, 0])
    r = rs.tier_report(tiers, labels).set_index("tier")
    assert r.loc["High", "precision_%"] == 50
    assert r.loc["High", "share_of_all_laundering_%"] == pytest.approx(33.3, abs=0.1)
    assert r.loc["Low", "cumulative_recall_%"] == pytest.approx(100, abs=0.1)


def test_cumulative_recall_comes_from_counts_not_rounded_shares():
    # the real test-period counts: 42.4 + 33.4 + 24.3 adds up to 100.1
    tiers = ["High"] * 405 + ["Medium"] * 319 + ["Low"] * 232
    r = rs.tier_report(tiers, [1] * 956).set_index("tier")["cumulative_recall_%"]
    assert r.tolist() == [42.4, 75.7, 100.0]


class FakeModel:
    """Stand-in for XGBoost: a smooth score from two features (no ties)."""
    def predict_proba(self, X):
        z = X["sender_out_count_6h"].to_numpy() + X["sender_out_log_usd_24h"].to_numpy() - 4.0
        s = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - s, s])


def fake_reasons_factory(model, X, raw):
    return lambda positions: [{"reason_1": "Fake reason", "reason_1_feature": "x",
                               "reason_1_impact": 1.0} for _ in positions]


def test_end_to_end_with_fake_model(tmp_path, monkeypatch):
    from tests.unit.test_train_baselines import fake_feature_table

    monkeypatch.chdir(tmp_path)
    feat = tmp_path / "data" / "features" / "hi_small"
    feat.mkdir(parents=True)
    (feat / "metadata.json").write_text(json.dumps({"feature_columns": FEATURE_COLUMNS}))
    tables = {"val": fake_feature_table(20_000, 2), "test": fake_feature_table(20_000, 3)}
    written = {}
    monkeypatch.setattr(pd.DataFrame, "to_parquet",
                        lambda self, path, index=False: written.setdefault(str(path), self))

    scorer, alerts, report = rs.run("HI-Small", model=FakeModel(),
                                    load_split=lambda name: tables[name],
                                    reasons_factory=fake_reasons_factory)

    assert set(alerts["risk_tier"]) <= {"High", "Medium"}
    assert len(alerts) == pytest.approx(0.01 * 20_000, rel=0.5)
    assert alerts["risk_score"].is_monotonic_decreasing
    assert alerts["alert_id"].iloc[0] == "ALERT-000001"
    assert (tmp_path / "outputs/alerts/hi_small_alerts.csv").exists()
    assert (tmp_path / "outputs/metrics/hi_small_risk_tiers.csv").exists()
    assert report["transactions"].sum() == 20_000