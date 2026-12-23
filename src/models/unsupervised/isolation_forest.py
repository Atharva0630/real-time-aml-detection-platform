"""
Isolation Forest: does an anomaly detector find laundering that XGBoost misses?

An Isolation Forest learns what ordinary payments look like and scores how unusual
each new payment is. It is trained on the training period WITHOUT the labels.

What uses labels, and which ones
- Fitting the forest: no labels.
- Choosing max_samples, the threshold and the blend weight: VALIDATION labels.
- TEST labels only report results, never choose a setting.

Questions answered
1. How good is it alone, with and without payment_format?
2. In the same alert budget, what does it catch that XGBoost does not (non-ACH included)?
3. Does blending it into the XGBoost score help? The weight is chosen on validation, and
   0 (XGBoost alone) is one of the options, so "do not use it" is a possible answer.

This script changes no alert, tier or risk score.

Outputs (outputs/metrics/)
- <dataset>_isolation_forest_summary.csv       every seed: validation and test results
- <dataset>_isolation_forest_budgets.csv       laundering caught per alert budget
- <dataset>_isolation_forest_vs_xgboost.csv    caught by both / only one of the models
- <dataset>_isolation_forest_blend.csv         blend weights on validation, chosen one on test

Usage (from the project root, after train_baselines):
    python -m src.models.unsupervised.isolation_forest --dataset HI-Small
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from src.evaluation.metrics import evaluate_model
from src.models.supervised.train_baselines import (
    ALERT_BUDGETS, best_f1_threshold, budget_view, prepare_features)

VARIANTS = [("all_features", True), ("no_payment_format", False)]
MAX_SAMPLES = [256, 2048, 16384]     # payments each tree sees; 256 is the usual default
SEEDS = [42, 43, 44]                 # the first is used for the comparison with XGBoost
N_TREES = 200
BLEND_WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
# The day of the week is not suspicious behaviour, and the validation period has a
# Wednesday, which the training period does not: a forest could call the day itself unusual.
CALENDAR = ["day_of_week", "is_weekend"]


# ---------------------------------------------------------------- model
def anomaly_features(df, feature_columns, use_payment_format=True):
    columns = [c for c in feature_columns if c not in CALENDAR]
    return prepare_features(df, columns, use_payment_format)


def fit_forest(X_train, max_samples, seed, n_trees=N_TREES):
    """Fit on features only. There is deliberately no label argument."""
    forest = IsolationForest(n_estimators=n_trees, max_samples=min(max_samples, len(X_train)),
                             random_state=seed, n_jobs=-1)
    return forest.fit(X_train)


def anomaly_score(forest, X):
    """0-1, higher = more unusual (scikit-learn returns the negative)."""
    with joblib.parallel_config(backend="threading", n_jobs=-1):
        return -forest.score_samples(X)


# ---------------------------------------------------------------- comparison
def top_mask(scores, share):
    """True for the top-scored share of payments (same rule as budget_view)."""
    scores = np.asarray(scores)
    k = max(1, int(round(share * len(scores))))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def overlap_view(y_true, forest_scores, xgb_scores, is_ach, budgets=ALERT_BUDGETS):
    """Laundering caught by each model when both may raise the same number of alerts."""
    pos = np.asarray(y_true) == 1
    non_ach = pos & ~np.asarray(is_ach, dtype=bool)
    rows = []
    for share in budgets:
        f, x = top_mask(forest_scores, share), top_mask(xgb_scores, share)
        rows.append({
            "alert_budget": f"top {share:.1%}", "alerts_per_model": int(f.sum()),
            "laundering": int(pos.sum()),
            "caught_by_both": int((pos & f & x).sum()),
            "only_xgboost": int((pos & x & ~f).sum()),
            "only_isolation_forest": int((pos & f & ~x).sum()),
            "non_ach_laundering": int(non_ach.sum()),
            "non_ach_xgboost": int((non_ach & x).sum()),
            "non_ach_isolation_forest": int((non_ach & f).sum()),
        })
    return pd.DataFrame(rows)


def percentile(reference, scores):
    """Share of the reference (validation) scores at or below each score, 0-1."""
    reference = np.sort(np.asarray(reference))
    return np.searchsorted(reference, scores, side="right") / len(reference)


def blend(xgb_pct, forest_pct, weight):
    return (1 - weight) * np.asarray(xgb_pct) + weight * np.asarray(forest_pct)


def blend_view(y_val, y_test, xgb_val, xgb_test, forest_val, forest_test, weights=BLEND_WEIGHTS):
    """
    Try each weight on validation; report test results only for weight 0 and the chosen one.
    Both scores become percentiles of the validation period first, so they share a scale.
    """
    xv, xt = percentile(xgb_val, xgb_val), percentile(xgb_val, xgb_test)
    fv, ft = percentile(forest_val, forest_val), percentile(forest_val, forest_test)
    rows = []
    for w in weights:
        s = blend(xv, fv, w)
        rows.append({"forest_weight": w, "val_pr_auc": average_precision_score(y_val, s),
                     "val_recall_top_1%": budget_view(y_val, s, [0.01])[0]["recall"]})
    table = pd.DataFrame(rows)
    chosen = float(table.loc[table["val_pr_auc"].idxmax(), "forest_weight"])   # tie: lowest weight
    table["chosen"] = table["forest_weight"] == chosen
    for w in {0.0, chosen}:
        s = blend(xt, ft, w)
        row = table["forest_weight"] == w
        table.loc[row, "test_pr_auc"] = average_precision_score(y_test, s)
        table.loc[row, "test_recall_top_1%"] = budget_view(y_test, s, [0.01])[0]["recall"]
    return table, chosen


# ---------------------------------------------------------------- main
def load_split(folder, name, columns):
    return pd.read_parquet(Path("data/features") / folder / f"{name}.parquet", columns=columns)


def run(dataset, max_samples=MAX_SAMPLES, seeds=SEEDS, n_trees=N_TREES):
    folder = dataset.lower().replace("-", "_")
    meta = json.loads((Path("data/features") / folder / "metadata.json").read_text())
    features = meta["feature_columns"]
    metrics_dir, models_dir = Path("outputs/metrics"), Path("outputs/models")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Stop now, not after ten minutes of training
    xgb_path = models_dir / f"{folder}_xgboost_all_features.joblib"
    if not xgb_path.exists():
        raise SystemExit(f"{xgb_path} not found. Run src.models.supervised.train_baselines first.")
    xgb = joblib.load(xgb_path)

    started = time.time()
    columns = features + ["is_laundering"]
    train = load_split(folder, "train", features)            # labels are not even loaded
    val, test = load_split(folder, "val", columns), load_split(folder, "test", columns)
    y_val = val["is_laundering"].to_numpy(dtype="int64")
    y_test = test["is_laundering"].to_numpy(dtype="int64")
    print(f"Loaded train {len(train):,} / val {len(val):,} / test {len(test):,} "
          f"({time.time() - started:.0f}s)")

    summary, budgets, best = [], [], {}
    for variant, use_fmt in VARIANTS:
        X_train, X_val, X_test = (anomaly_features(d, features, use_fmt) for d in (train, val, test))

        print(f"\n######## isolation_forest | {variant}: choosing max_samples on validation ########")
        tried = {}
        for size in max_samples:
            t0 = time.time()
            forest = fit_forest(X_train, size, seeds[0], n_trees)
            scores = anomaly_score(forest, X_val)
            tried[size] = (average_precision_score(y_val, scores), forest, scores)
            print(f"max_samples {size:>6,}: validation PR-AUC {tried[size][0]:.4f} "
                  f"({time.time() - t0:.0f}s)")
        size = max(tried, key=lambda s: tried[s][0])
        print(f"Chosen: {size:,}")

        for seed in seeds:
            if seed == seeds[0]:
                _, forest, val_scores = tried[size]
            else:
                forest = fit_forest(X_train, size, seed, n_trees)
                val_scores = anomaly_score(forest, X_val)
            test_scores = anomaly_score(forest, X_test)
            result = evaluate_model(y_test, test_scores, print_report=False,
                                    threshold=best_f1_threshold(y_val, val_scores))
            summary.append({"model": "isolation_forest", "features": variant, "max_samples": size,
                            "seed": seed, "val_pr_auc": average_precision_score(y_val, val_scores),
                            **result})
            for row in budget_view(y_test, test_scores):
                budgets.append({"model": "isolation_forest", "features": variant, "seed": seed, **row})
            if seed == seeds[0]:
                best[variant] = (val_scores, test_scores)
                joblib.dump(forest, models_dir / f"{folder}_isolation_forest_{variant}.joblib")
        del tried, X_train, X_val, X_test

    # ---- against XGBoost
    xgb_val = xgb.predict_proba(prepare_features(val, features))[:, 1]
    xgb_test = xgb.predict_proba(prepare_features(test, features))[:, 1]
    is_ach = (test["payment_format"].astype("string") == "ACH").to_numpy(dtype=bool, na_value=False)
    overlaps, blends = [], []
    for variant, (val_scores, test_scores) in best.items():
        overlap = overlap_view(y_test, test_scores, xgb_test, is_ach)
        overlap.insert(0, "forest_features", variant)
        overlaps.append(overlap)
        table, chosen = blend_view(y_val, y_test, xgb_val, xgb_test, val_scores, test_scores)
        table.insert(0, "forest_features", variant)
        blends.append((table, chosen))

    summary_df, budget_df = pd.DataFrame(summary), pd.DataFrame(budgets)
    overlap_df = pd.concat(overlaps, ignore_index=True)
    blend_df = pd.concat([t for t, _ in blends], ignore_index=True)
    for name, df in [("summary", summary_df), ("budgets", budget_df),
                     ("vs_xgboost", overlap_df), ("blend", blend_df)]:
        df.to_csv(metrics_dir / f"{folder}_isolation_forest_{name}.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n\n================ ISOLATION FOREST ALONE (test set) ================")
    print(f"A random score would get PR-AUC {y_test.mean():.4f}; "
          f"XGBoost gets {average_precision_score(y_test, xgb_test):.4f}")
    print(summary_df[["features", "max_samples", "seed", "val_pr_auc", "pr_auc", "roc_auc",
                      "precision", "recall", "flagged_transactions"]].round(4).to_string(index=False))
    print("\n================ ALERT BUDGETS (test set) ================")
    print(budget_df.drop(columns="model").round(4).to_string(index=False))
    print(f"\n================ SAME BUDGET, FOREST AGAINST XGBOOST (test set, seed {seeds[0]}) ================")
    print(overlap_df.to_string(index=False))
    print("\n================ BLEND (weight chosen on validation) ================")
    print(blend_df.round(4).to_string(index=False))
    for (variant, _), (_, chosen) in zip(VARIANTS, blends):
        print(f"{variant}: " + ("weight 0 is best on validation, so the forest adds nothing to the "
                                "XGBoost score" if chosen == 0 else
                                f"validation prefers a forest weight of {chosen}; compare the two "
                                "test rows before using it"))
    print(f"\nSaved 4 tables to {metrics_dir} ({time.time() - started:.0f}s total)")
    return summary_df, budget_df, overlap_df, blend_df


def main():
    parser = argparse.ArgumentParser(description="Isolation Forest compared with XGBoost.")
    parser.add_argument("--dataset", default="HI-Small")
    args = parser.parse_args()
    run(args.dataset)


if __name__ == "__main__":
    main()