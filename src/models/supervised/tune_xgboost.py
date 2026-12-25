"""
Look for better XGBoost settings with Optuna and record every run in MLflow.

Three steps, so that no result can leak into a choice that was made before it:

1. search   Optuna tries settings using the TRAINING days only: fit on 1-4 September,
            score on 5-6 September. The published settings are the first trial.
2. compare  The best settings and the published ones are each trained on all training days
            with five random seeds and compared on VALIDATION. The tuned settings win only if
            their worst run beats the best run of the published settings. Otherwise the
            difference could be luck, because the seed alone changes the result.
3. test     Scores the same ten models on the TEST days. Runs once, after the decision.

Nothing here changes the published model, scores or alerts.

Usage (from the project root, after: pip install -r requirements.txt -r requirements-tuning.txt):
    python -m src.models.supervised.tune_xgboost search --trials 40
    python -m src.models.supervised.tune_xgboost compare
    python -m src.models.supervised.tune_xgboost test

    mlflow ui --backend-store-uri sqlite:///outputs/models/tuning/mlflow.db

--trials is the total. A stopped search continues where it was when started again.
"""

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models.supervised import train_baselines as tb

SEEDS = [42, 1, 2, 3, 4]        # 42 is the published model's seed
INNER_DAYS = 2                  # the last training days, used to score the trials

# The settings of make_xgboost(), written in the terms of the search below
PUBLISHED = {
    "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5.0, "subsample": 0.8,
    "colsample_bytree": 0.8, "gamma": 0.0, "reg_alpha": 0.0, "reg_lambda": 1.0,
    "pos_weight_power": 1.0,
}


def suggest(trial):
    """The search space. Every published value lies inside it."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
        # weight of a laundering payment = (normal / laundering) ** power:
        # 1 = fully balanced (about 1,300), 0 = no extra weight
        "pos_weight_power": trial.suggest_float("pos_weight_power", 0.0, 1.0),
    }


# ---------------------------------------------------------------- model
def model_settings(params, y_train):
    """Search settings -> XGBoost settings."""
    settings = dict(params)
    power = settings.pop("pos_weight_power")
    ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    settings["scale_pos_weight"] = ratio ** power
    return settings


def fit_xgboost(params, X_train, y_train, X_eval, y_eval, seed):
    """The published model with some settings replaced. Early stopping uses the eval days."""
    settings = model_settings(params, y_train)
    model = tb.make_xgboost(settings["scale_pos_weight"]).set_params(**settings, random_state=seed)
    model.fit(X_train, y_train, eval_set=[(X_eval, y_eval)], verbose=False)
    return model


def measure(y, scores):
    budgets = {b["alert_budget"]: b for b in tb.budget_view(y, scores)}
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "recall_top_0_1_pct": float(budgets["top 0.1%"]["recall"]),
        "recall_top_1_pct": float(budgets["top 1.0%"]["recall"]),
    }


# ---------------------------------------------------------------- files and data
class Files:
    def __init__(self, dataset):
        self.folder = dataset.lower().replace("-", "_")
        self.work = Path("outputs/models/tuning")            # git-ignored: databases and models
        metrics = Path("outputs/metrics")                    # in git: the results
        self.trials = metrics / f"{self.folder}_tuning_trials.csv"
        self.comparison = metrics / f"{self.folder}_tuning_comparison.csv"
        self.decision = metrics / f"{self.folder}_tuning_decision.json"
        self.test = metrics / f"{self.folder}_tuning_test.csv"
        self.work.mkdir(parents=True, exist_ok=True)
        metrics.mkdir(parents=True, exist_ok=True)

    def model(self, settings, seed):
        return self.work / f"{self.folder}_{settings}_seed{seed}.joblib"


def load_metadata(folder):
    return json.loads((Path("data/features") / folder / "metadata.json").read_text())


def load_xy(folder, name, meta):
    df = tb.load_split(folder, name)
    y = df["is_laundering"].astype(int).to_numpy()
    return tb.prepare_features(df, meta["feature_columns"]), y, df


def inner_split(timestamps, train_end, days=INNER_DAYS):
    """True for the training rows that score the trials: the last `days` training days."""
    return (pd.to_datetime(timestamps) >= pd.Timestamp(train_end) - pd.Timedelta(days=days)).to_numpy(dtype=bool)


# ---------------------------------------------------------------- MLflow
def mlflow_logger(files):
    """Returns log(name, params, metrics, **tags), which records one run."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(files.work / 'mlflow.db').as_posix()}")
    experiment = f"{files.folder}_xgboost_tuning"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(files.work / "artifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)

    def log(name, params, metrics, **tags):
        with mlflow.start_run(run_name=name, tags=tags):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
    return log


# ---------------------------------------------------------------- 1. search
def finished(study):
    return [t for t in study.trials if t.state.name == "COMPLETE"]


def trials_table(study):
    rows = [{"trial": t.number, "pr_auc": t.value, **t.user_attrs, **t.params} for t in finished(study)]
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


@contextmanager
def quiet_optuna(optuna):
    before = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        yield
    finally:
        optuna.logging.set_verbosity(before)


def search(dataset, trials, fit=fit_xgboost, log=None):
    import optuna

    files = Files(dataset)
    if files.decision.exists():
        sys.exit(f"{files.decision} already exists: the settings were chosen. Delete the tuning files to start over.")
    meta = load_metadata(files.folder)
    X, y, df = load_xy(files.folder, "train", meta)
    late = inner_split(df["timestamp"], meta["splits"]["train"][1])
    del df
    X_fit, y_fit, X_eval, y_eval = X[~late], y[~late], X[late], y[late]
    del X
    print(f"Fit on {len(y_fit):,} payments ({y_fit.sum():,} laundering), "
          f"score on the {INNER_DAYS} days after them: {len(y_eval):,} ({y_eval.sum():,} laundering)")
    log = log or mlflow_logger(files)

    with quiet_optuna(optuna):
        storage = f"sqlite:///{(files.work / 'optuna.db').as_posix()}"
        study = optuna.create_study(study_name=files.folder, storage=storage, direction="maximize",
                                    load_if_exists=True)
        done = len(finished(study))
        # another seed after a restart, or the first random trials would be repeated
        study.sampler = optuna.samplers.TPESampler(seed=42 + len(study.trials))
        if not done:
            study.enqueue_trial(PUBLISHED, skip_if_exists=True)
        else:
            print(f"Continuing: {done} trials are finished")

        def objective(trial):
            began = time.time()
            params = suggest(trial)
            model = fit(params, X_fit, y_fit, X_eval, y_eval, 42)
            result = measure(y_eval, model.predict_proba(X_eval)[:, 1])
            seconds = time.time() - began
            trial.set_user_attr("recall_top_1_pct", result["recall_top_1_pct"])
            trial.set_user_attr("trees", int(getattr(model, "best_iteration", 0) or 0) + 1)
            trial.set_user_attr("seconds", round(seconds, 1))
            log(f"trial-{trial.number}", params, {**result, "seconds": seconds}, step="search")
            note = "  <- published settings" if params == PUBLISHED else ""
            print(f"  trial {trial.number:>3}: PR-AUC {result['pr_auc']:.4f}  ({seconds:.0f}s){note}", flush=True)
            return result["pr_auc"]

        try:
            study.optimize(objective, n_trials=max(0, trials - done))
        except KeyboardInterrupt:
            print("\nStopped. Run the same command again to continue.")
    if not finished(study):
        return None

    table = trials_table(study)
    table.to_csv(files.trials, index=False)
    print(f"\n========== SEARCH: {len(table)} trials (training days only) ==========")
    print(table.head(5).round(4).to_string(index=False))
    print(f"\nSaved {files.trials}")
    return table


# ---------------------------------------------------------------- 2. compare
def decide(comparison):
    """Tuned settings win only if their worst run beats the published settings' best run."""
    runs = comparison.groupby("settings")["pr_auc"]
    published, tuned = runs.get_group("published"), runs.get_group("tuned")
    return {
        "rule": "adopt only if the worst tuned run beats the best published run on validation",
        "published_mean": round(float(published.mean()), 4), "published_min": round(float(published.min()), 4),
        "published_max": round(float(published.max()), 4),
        "tuned_mean": round(float(tuned.mean()), 4), "tuned_min": round(float(tuned.min()), 4),
        "tuned_max": round(float(tuned.max()), 4),
        "adopt_tuned": bool(tuned.min() > published.max()),
    }


def seed_summary(table):
    return (table.groupby("settings")[["pr_auc", "recall_top_0_1_pct", "recall_top_1_pct"]]
            .agg(["mean", "min", "max"]).round(4))


def compare(dataset, seeds=SEEDS, fit=fit_xgboost, log=None):
    files = Files(dataset)
    if not files.trials.exists():
        sys.exit("Run the search step first.")
    if files.test.exists():
        sys.exit(f"{files.test} exists: the test days were already used, so the choice is final.")
    best = pd.read_csv(files.trials).iloc[0]
    tuned = {name: type(value)(best[name]) for name, value in PUBLISHED.items()}
    if tuned == PUBLISHED:
        sys.exit("No trial beat the published settings, so there is nothing to compare.")

    meta = load_metadata(files.folder)
    X_train, y_train, df = load_xy(files.folder, "train", meta)
    del df
    X_val, y_val, _ = load_xy(files.folder, "val", meta)
    log = log or mlflow_logger(files)

    rows = []
    for name, params in [("published", PUBLISHED), ("tuned", tuned)]:
        for seed in seeds:
            began = time.time()
            model = fit(params, X_train, y_train, X_val, y_val, seed)
            result = measure(y_val, model.predict_proba(X_val)[:, 1])
            joblib.dump(model, files.model(name, seed))
            rows.append({"settings": name, "seed": seed, **result})
            log(f"{name}-seed{seed}", {**params, "seed": seed}, result, step="compare")
            print(f"  {name:<9} seed {seed:>2}: validation PR-AUC {result['pr_auc']:.4f}  "
                  f"({time.time() - began:.0f}s)", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(files.comparison, index=False)
    decision = {**decide(table), "tuned_settings": tuned, "published_settings": PUBLISHED, "seeds": list(seeds)}
    files.decision.write_text(json.dumps(decision, indent=2) + "\n")

    print("\n========== COMPARE (validation) ==========")
    print(seed_summary(table).to_string())
    published_file = Path("outputs/metrics") / f"{files.folder}_baseline_summary.csv"
    if published_file.exists() and 42 in seeds:
        summary = pd.read_csv(published_file)
        value = summary[(summary["model"] == "xgboost") & (summary["features"] == "all_features")]["val_pr_auc"].iloc[0]
        print(f"\nCheck: published settings with seed 42 = {table['pr_auc'].iloc[list(seeds).index(42)]:.4f}, "
              f"published result = {value:.4f}")
    print(f"\nTuned settings: {json.dumps({k: round(v, 4) for k, v in tuned.items()})}")
    print("DECISION: " + ("the tuned settings are better on every run." if decision["adopt_tuned"]
                          else "keep the published settings, the runs overlap."))
    print(f"Saved {files.comparison}\nSaved {files.decision}")
    return decision


# ---------------------------------------------------------------- 3. test
def test(dataset, log=None):
    files = Files(dataset)
    if files.test.exists():
        sys.exit(f"{files.test} exists: the test days are used once only.")
    if not files.decision.exists():
        sys.exit("Run the compare step first: the choice must be made before looking at the test days.")
    decision = json.loads(files.decision.read_text())
    X, y, df = load_xy(files.folder, "test", load_metadata(files.folder))
    other = (df["payment_format"].astype(str) != "ACH").to_numpy()
    top = max(1, int(round(0.01 * len(y))))
    log = log or mlflow_logger(files)

    rows = []
    for name in ("published", "tuned"):
        for seed in decision["seeds"]:
            scores = joblib.load(files.model(name, seed)).predict_proba(X)[:, 1]
            flagged = np.zeros(len(y), dtype=bool)
            flagged[np.argsort(-scores, kind="stable")[:top]] = True
            result = {**measure(y, scores), "non_ach_caught_top_1_pct": int((flagged & other & (y == 1)).sum())}
            rows.append({"settings": name, "seed": seed, **result})
            log(f"test-{name}-seed{seed}", {**decision[f"{name}_settings"], "seed": seed}, result, step="test")

    table = pd.DataFrame(rows)
    table.to_csv(files.test, index=False)
    print("========== TEST DAYS ==========")
    print(table.round(4).to_string(index=False))
    print()
    print(seed_summary(table).to_string())
    print(f"\nLaundering payments that are not ACH: {int((other & (y == 1)).sum())}")
    print("Decision made on validation: "
          + ("adopt the tuned settings" if decision["adopt_tuned"] else "keep the published settings"))
    print(f"Saved {files.test}")
    return table


def main():
    parser = argparse.ArgumentParser(description="Tune XGBoost with Optuna, tracked in MLflow.")
    parser.add_argument("step", choices=["search", "compare", "test"])
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--trials", type=int, default=40, help="Total number of trials (search only).")
    args = parser.parse_args()
    if args.step == "search":
        search(args.dataset, args.trials)
    elif args.step == "compare":
        compare(args.dataset)
    else:
        test(args.dataset)


if __name__ == "__main__":
    main()