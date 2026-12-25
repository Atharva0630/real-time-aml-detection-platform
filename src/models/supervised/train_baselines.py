"""
Train and compare the first supervised AML models on the Phase 3 features.

- Logistic Regression (scaled features, class_weight="balanced")
- XGBoost (settings found by tune_xgboost.py, early stopping on the validation set)

Each model is trained twice: with all features, and without payment_format
(to measure how much the models rely on the ACH shortcut in the synthetic data).

Early stopping and the decision threshold (best F1) use the VALIDATION set.
The TEST set is only used to report results, never to choose a setting.

Usage (from the project root):
    python -m src.models.supervised.train_baselines --dataset HI-Small
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import evaluate_model

PAYMENT_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]

HEAVY_TAILED = [
    "sender_out_count_24h", "receiver_in_count_24h",
    "sender_distinct_receivers_before", "receiver_distinct_senders_before",
    "sender_out_count_6h", "sender_new_receivers_6h",
    "receiver_in_count_6h", "receiver_new_senders_6h",
    "sender_in_count_24h", "receiver_out_count_24h",
]
MINUTES = [
    "sender_minutes_since_prev_out", "receiver_minutes_since_prev_in",
    "sender_minutes_since_last_in", "receiver_minutes_since_last_out",
]

# Share of transactions an investigation team could review (for the workload view)
ALERT_BUDGETS = [0.001, 0.005, 0.01]   # top 0.1%, 0.5%, 1% of transactions


# XGBoost settings chosen by tune_xgboost.py: 40 Optuna trials on the training days, then
# five seeds against the earlier settings on validation. The same values, to the last digit,
# are in outputs/metrics/hi_small_tuning_decision.json.
XGBOOST_SETTINGS = {
    "learning_rate": 0.023455263305252473,
    "max_depth": 7,
    "min_child_weight": 28.258071475335555,
    "subsample": 0.8346890546064449,
    "colsample_bytree": 0.7788125215395109,
    "gamma": 0.18748876104562728,
    "reg_alpha": 3.5226262022323547,
    "reg_lambda": 0.43664398567249096,
}
# weight of a laundering payment = (normal / laundering) ** power, about 3 for HI-Small.
# The settings before the tuning balanced the classes fully (power 1, about 1,283).
POS_WEIGHT_POWER = 0.15434096222234386


# ---------------------------------------------------------------- data
def prepare_features(df, feature_columns, use_payment_format=True):
    """Turn the saved feature table into an all-numeric matrix."""
    X = pd.DataFrame(index=df.index)
    for col in feature_columns:
        if col == "payment_format":
            continue
        # to_numpy works for both NumPy and Arrow-backed columns (as read from Parquet)
        X[col] = df[col].to_numpy(dtype="float64", na_value=np.nan)

    # Compress long-tailed counts; turn "minutes since previous" (-1 = none) into
    # a has-history flag plus a log value
    for col in [c for c in HEAVY_TAILED if c in X]:
        X[col] = np.log1p(X[col])
    for col in [c for c in MINUTES if c in X]:
        X[f"{col}_has_prev"] = (X[col] >= 0).astype("float64")
        X[col] = np.log1p(X[col].clip(lower=0))

    if use_payment_format:
        fmt = df["payment_format"].astype("string")
        for value in PAYMENT_FORMATS:
            X[f"payment_format_{value}"] = (fmt == value).to_numpy(dtype="float64", na_value=0.0)

    return X.astype("float32")


def load_split(folder, name):
    return pd.read_parquet(Path("data/features") / folder / f"{name}.parquet")


# ---------------------------------------------------------------- thresholds
def best_f1_threshold(y_true, y_scores):
    """Threshold with the highest F1 on the given data (used on validation only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.nanargmax(f1[:-1]))      # last point has no threshold
    return float(thresholds[best])


def budget_view(y_true, y_scores, budgets=ALERT_BUDGETS):
    """Precision and recall if only the top-scored share of transactions is reviewed."""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_scores), kind="stable")
    total_pos = max(int(y_true.sum()), 1)
    rows = []
    for share in budgets:
        k = max(1, int(round(share * len(y_true))))
        caught = int(y_true[order[:k]].sum())
        rows.append({
            "alert_budget": f"top {share:.1%}",
            "alerts": k,
            "laundering_caught": caught,
            "precision": caught / k,
            "recall": caught / total_pos,
        })
    return rows


def per_format_view(df, y_scores, threshold):
    out = df[["payment_format", "is_laundering"]].copy()
    out["is_laundering"] = out["is_laundering"].to_numpy(dtype="int64")
    out["flagged"] = np.asarray(y_scores) >= threshold
    rows = []
    for fmt, g in out.groupby("payment_format", observed=True):
        pos = int(g["is_laundering"].sum())
        tp = int((g["flagged"] & (g["is_laundering"] == 1)).sum())
        flagged = int(g["flagged"].sum())
        rows.append({
            "payment_format": fmt, "transactions": len(g), "laundering": pos,
            "flagged": flagged, "caught": tp,
            "recall": tp / pos if pos else np.nan,
            "precision": tp / flagged if flagged else np.nan,
        })
    return pd.DataFrame(rows).sort_values("laundering", ascending=False)


# ---------------------------------------------------------------- models
def make_logistic_regression():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )


def make_xgboost(scale_pos_weight):
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=1000,
        tree_method="hist",
        **XGBOOST_SETTINGS,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        n_jobs=-1,
        random_state=42,
    )


def fit_model(name, X_train, y_train, X_val, y_val):
    if name == "logistic_regression":
        model = make_logistic_regression()
        model.fit(X_train, y_train)
    elif name == "xgboost":
        ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        model = make_xgboost(ratio ** POS_WEIGHT_POWER)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        raise ValueError(name)
    return model


# ---------------------------------------------------------------- main
def run(dataset, models=("logistic_regression", "xgboost")):
    folder = dataset.lower().replace("-", "_")
    meta = json.loads((Path("data/features") / folder / "metadata.json").read_text())
    feature_columns = meta["feature_columns"]

    metrics_dir = Path("outputs/metrics")
    models_dir = Path("outputs/models")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    train, val, test = (load_split(folder, n) for n in ["train", "val", "test"])
    y_train = train["is_laundering"].astype(int).to_numpy()
    y_val = val["is_laundering"].astype(int).to_numpy()
    y_test = test["is_laundering"].astype(int).to_numpy()
    print(f"Loaded train {len(train):,} / val {len(val):,} / test {len(test):,} "
          f"({time.time() - started:.0f}s)")

    summary, budgets, formats, importances = [], [], [], {}

    for variant, use_fmt in [("all_features", True), ("no_payment_format", False)]:
        X_train = prepare_features(train, feature_columns, use_fmt)
        X_val = prepare_features(val, feature_columns, use_fmt)
        X_test = prepare_features(test, feature_columns, use_fmt)

        for name in models:
            label = f"{name} | {variant}"
            print(f"\n################ {label} ################")
            t0 = time.time()
            model = fit_model(name, X_train, y_train, X_val, y_val)
            print(f"Trained in {time.time() - t0:.0f}s")

            val_scores = model.predict_proba(X_val)[:, 1]
            threshold = best_f1_threshold(y_val, val_scores)
            print(f"Threshold chosen on validation (best F1): {threshold:.4f}")

            test_scores = model.predict_proba(X_test)[:, 1]
            result = evaluate_model(y_test, test_scores, threshold=threshold,
                                    print_report=True)
            summary.append({
                "model": name, "features": variant,
                "val_pr_auc": average_precision_score(y_val, val_scores),
                **{k: v for k, v in result.items()},
            })
            for row in budget_view(y_test, test_scores):
                budgets.append({"model": name, "features": variant, **row})
            fmt = per_format_view(test, test_scores, threshold)
            fmt.insert(0, "features", variant)
            fmt.insert(0, "model", name)
            formats.append(fmt)

            if name == "xgboost":
                imp = pd.Series(model.feature_importances_, index=X_train.columns)
                importances[variant] = imp.sort_values(ascending=False)
                print("\nTop 10 features (XGBoost importance):")
                print(importances[variant].head(10).round(4).to_string())

            joblib.dump(model, models_dir / f"{folder}_{name}_{variant}.joblib")

    summary_df = pd.DataFrame(summary)
    budget_df = pd.DataFrame(budgets)
    format_df = pd.concat(formats, ignore_index=True)

    summary_df.to_csv(metrics_dir / f"{folder}_baseline_summary.csv", index=False)
    budget_df.to_csv(metrics_dir / f"{folder}_alert_budgets.csv", index=False)
    format_df.to_csv(metrics_dir / f"{folder}_per_payment_format.csv", index=False)
    if importances:
        pd.DataFrame(importances).to_csv(metrics_dir / f"{folder}_xgb_feature_importance.csv")

    pd.set_option("display.width", 200)
    print("\n\n================ TEST SET SUMMARY (threshold from validation) ================")
    cols = ["model", "features", "threshold", "precision", "recall", "f1_score",
            "pr_auc", "roc_auc", "false_positives", "false_negatives", "flagged_transactions"]
    print(summary_df[cols].round(4).to_string(index=False))

    print("\n================ ALERT BUDGET VIEW (test set) ================")
    print(budget_df.round(4).to_string(index=False))

    print("\n================ RECALL BY PAYMENT FORMAT (test set) ================")
    print(format_df[["model", "features", "payment_format", "laundering", "caught",
                     "recall", "precision"]].round(4).to_string(index=False))

    print(f"\nSaved results to {metrics_dir} and models to {models_dir} "
          f"({time.time() - started:.0f}s total)")
    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Train baseline AML models.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--models", nargs="+", default=["logistic_regression", "xgboost"],
                        choices=["logistic_regression", "xgboost"])
    args = parser.parse_args()
    run(args.dataset, tuple(args.models))


if __name__ == "__main__":
    main()