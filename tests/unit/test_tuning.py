import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.features.build_features import FEATURE_COLUMNS
from src.models.supervised import train_baselines as tb
from src.models.supervised import tune_xgboost as tune
from tests.unit.test_train_baselines import fake_feature_table

ROOT = Path(__file__).resolve().parents[2]


def quick_fit(params, X_train, y_train, X_eval, y_eval, seed):
    """A fast model instead of XGBoost. The settings and the seed change its result a little."""
    rows = np.random.default_rng(seed).random(len(y_train)) < params["subsample"]
    columns = ["payment_format_ACH", "sender_distinct_receivers_before"]
    model = LogisticRegression(C=params["learning_rate"]).fit(X_train.loc[rows, columns], y_train[rows])
    return ColumnModel(model, columns)


class ColumnModel:
    def __init__(self, model, columns):
        self.model, self.columns = model, columns

    def predict_proba(self, X):
        return self.model.predict_proba(X[self.columns])


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small project folder. `opened` lists the splits that were read."""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data/features/hi_small"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({
        "feature_columns": FEATURE_COLUMNS, "splits": {"train": ["2022-09-01", "2022-09-07"]}}))
    tables = {"train": fake_feature_table(6000, 1), "val": fake_feature_table(2000, 2),
              "test": fake_feature_table(2000, 3)}
    days = np.random.default_rng(0).integers(0, 6, 6000)
    tables["train"]["timestamp"] += pd.to_timedelta(days, unit="D")
    opened = []
    monkeypatch.setattr(tb, "load_split", lambda f, name: opened.append(name) or tables[name].copy())
    return tmp_path, opened


def write_trials(tmp_path, **changes):
    path = tmp_path / "outputs/metrics/hi_small_tuning_trials.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"trial": 1, "pr_auc": 0.5, **tune.PUBLISHED, **changes}]).to_csv(path, index=False)


def test_class_weight():
    y = np.array([0] * 90 + [1] * 10)
    settings = tune.model_settings(tune.PUBLISHED, y)
    assert settings["scale_pos_weight"] == 9.0 and "pos_weight_power" not in settings
    assert tune.model_settings({**tune.PUBLISHED, "pos_weight_power": 0.0}, y)["scale_pos_weight"] == 1.0


def test_the_model_uses_the_settings_that_won():
    decision = json.loads((ROOT / "outputs/metrics/hi_small_tuning_decision.json").read_text())
    assert decision["adopt_tuned"] is True
    assert {**tb.XGBOOST_SETTINGS, "pos_weight_power": tb.POS_WEIGHT_POWER} == decision["tuned_settings"]


def test_training_gives_the_model_that_was_compared():
    pytest.importorskip("xgboost")
    df = fake_feature_table(3000)
    X, y = tb.prepare_features(df, FEATURE_COLUMNS), df["is_laundering"].astype(int).to_numpy()
    parts = X[:2000], y[:2000], X[2000:], y[2000:]
    trained = tb.fit_model("xgboost", *parts).predict_proba(parts[2])
    tuned = {**tb.XGBOOST_SETTINGS, "pos_weight_power": tb.POS_WEIGHT_POWER}
    np.testing.assert_array_equal(tune.fit_xgboost(tuned, *parts, seed=42).predict_proba(parts[2]), trained)


def test_trials_are_scored_on_the_last_training_days():
    times = pd.Series(pd.to_datetime(["2022-09-01 00:00", "2022-09-04 23:59", "2022-09-05 00:00", "2022-09-06 23:59"]))
    assert tune.inner_split(times, "2022-09-07").tolist() == [False, False, True, True]


def test_tuned_settings_must_win_on_every_run():
    def table(tuned):
        return pd.DataFrame({"settings": ["published"] * 2 + ["tuned"] * 2, "pr_auc": [0.40, 0.42, *tuned]})
    assert tune.decide(table([0.43, 0.45]))["adopt_tuned"] is True
    assert tune.decide(table([0.41, 0.60]))["adopt_tuned"] is False      # a better average is not enough


def test_compare_then_test(project):
    tmp_path, opened = project
    write_trials(tmp_path, learning_rate=0.1, max_depth=4)
    runs = []
    log = lambda name, params, metrics, **tags: runs.append((name, tags["step"]))

    with pytest.raises(SystemExit, match="compare step first"):
        tune.test("HI-Small", log=log)
    decision = tune.compare("HI-Small", seeds=[42, 1], fit=quick_fit, log=log)
    assert opened == ["train", "val"]                                     # the test days stay closed
    assert decision["tuned_settings"]["max_depth"] == 4 and isinstance(decision["tuned_settings"]["max_depth"], int)

    table = tune.test("HI-Small", log=log)
    assert opened[-1] == "test" and len(table) == 4
    assert table["pr_auc"].between(0, 1).all() and (table["non_ach_caught_top_1_pct"] >= 0).all()
    assert [step for _, step in runs] == ["compare"] * 4 + ["test"] * 4
    with pytest.raises(SystemExit, match="once only"):
        tune.test("HI-Small", log=log)
    with pytest.raises(SystemExit, match="choice is final"):
        tune.compare("HI-Small", seeds=[42], fit=quick_fit, log=log)


def test_nothing_to_compare_when_the_published_settings_won(project):
    write_trials(project[0])
    with pytest.raises(SystemExit, match="nothing to compare"):
        tune.compare("HI-Small", fit=quick_fit, log=print)


def test_search_starts_with_the_published_settings_and_can_continue(project):
    pytest.importorskip("optuna")
    tmp_path, opened = project
    runs = []
    log = lambda name, params, metrics, **tags: runs.append(params)
    first = tune.search("HI-Small", 3, fit=quick_fit, log=log)
    assert len(first) == 3 and runs[0] == tune.PUBLISHED
    second = tune.search("HI-Small", 5, fit=quick_fit, log=log)           # 5 in total, so 2 more
    assert len(second) == len(runs) == 5
    assert len({json.dumps(r, sort_keys=True) for r in runs}) == 5        # no settings tried twice
    assert set(opened) == {"train"}
    saved = pd.read_csv(tmp_path / "outputs/metrics/hi_small_tuning_trials.csv")
    assert saved["pr_auc"].is_monotonic_decreasing and set(tune.PUBLISHED) <= set(saved.columns)


def test_runs_are_recorded_in_mlflow(project):
    pytest.importorskip("mlflow")
    import mlflow
    files = tune.Files("HI-Small")
    before = mlflow.get_tracking_uri()
    try:
        tune.mlflow_logger(files)("trial-0", tune.PUBLISHED, {"pr_auc": 0.4}, step="search")
        runs = mlflow.search_runs(experiment_names=["hi_small_xgboost_tuning"])
        assert runs["metrics.pr_auc"].tolist() == [0.4] and runs["params.max_depth"].tolist() == ["6"]
        assert runs["tags.step"].tolist() == ["search"]
    finally:
        mlflow.set_tracking_uri(before)