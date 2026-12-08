"""
Explain XGBoost alerts with SHAP values and turn them into plain-English reason codes.

SHAP values come from XGBoost's built-in TreeSHAP (pred_contribs=True), which gives
exact SHAP values for tree models without the separate `shap` package.

For every alert (test transaction scored above the validation-chosen threshold):
- the features pushing the score UP the most are listed as reasons,
- related columns are grouped (e.g. all payment_format_* columns -> "payment_format",
  "x_has_prev" -> "x"), which is valid because SHAP values add up.

Outputs:
- outputs/reports/<dataset>_alerts_explained.csv   one row per alert with top reasons
- outputs/metrics/<dataset>_shap_global.csv        average |SHAP| per feature group
- outputs/figures/<dataset>_shap_global.png        bar chart of the above

Usage (from the project root):
    python -m src.explain.reason_codes --dataset HI-Small
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.supervised.train_baselines import prepare_features

TOP_REASONS = 3
GLOBAL_SAMPLE = 50_000
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- grouping
def feature_group(column):
    """Map a model column to the feature it came from."""
    if column.startswith("payment_format_"):
        return "payment_format"
    if column.endswith("_has_prev"):
        return column[: -len("_has_prev")]
    return column


def group_contributions(contribs, columns):
    """Sum SHAP columns that belong to the same feature group."""
    frame = pd.DataFrame(contribs, columns=columns)
    return frame.T.groupby([feature_group(c) for c in columns], sort=False).sum().T


# ---------------------------------------------------------------- wording
def _minutes(m):
    if m < 60:
        return f"{m:.0f} min"
    if m < 1440:
        return f"{m / 60:.1f} hours"
    return f"{m / 1440:.1f} days"


def _usd(log_value):
    return f"${10 ** log_value - 1:,.0f}"


def describe(group, row):
    """Plain-English description of one feature for one transaction."""
    v = row.get(group)
    texts = {
        "log_amount_usd": lambda: f"Amount of ${row['amount_usd']:,.0f}",
        "is_cross_currency": lambda: "Currency changes in the payment" if v else "Same-currency payment",
        "is_self_transfer": lambda: "Transfer to the sender's own account" if v else "Payment to a different account",
        "is_same_bank": lambda: "Sender and receiver use the same bank" if v else "Sender and receiver use different banks",
        "hour": lambda: f"Made at {int(v):02d}:00",
        "day_of_week": lambda: f"Made on a {DAYS[int(v)]}",
        "is_weekend": lambda: "Made at the weekend" if v else "Made on a weekday",
        "payment_format": lambda: f"Paid by {row['payment_format']}",
        "sender_out_count_24h": lambda: f"Sender made {int(v)} payments in the previous 24 hours",
        "sender_out_log_usd_24h": lambda: f"Sender paid out {_usd(v)} in the previous 24 hours",
        "sender_minutes_since_prev_out": lambda: "Sender's first recorded payment" if v < 0
            else f"{_minutes(v)} since the sender's previous payment",
        "sender_distinct_receivers_before": lambda: f"Sender had paid {int(v)} different accounts before",
        "is_new_counterparty": lambda: "First payment between these two accounts" if v
            else "These two accounts have transacted before",
        "receiver_in_count_24h": lambda: f"Receiver got {int(v)} payments in the previous 24 hours",
        "receiver_in_log_usd_24h": lambda: f"Receiver was paid {_usd(v)} in the previous 24 hours",
        "receiver_minutes_since_prev_in": lambda: "Receiver's first recorded incoming payment" if v < 0
            else f"{_minutes(v)} since the receiver was last paid",
        "receiver_distinct_senders_before": lambda: f"Receiver had been paid by {int(v)} different accounts before",
        "sender_out_count_6h": lambda: f"Sender made {int(v)} payments in the previous 6 hours",
        "sender_new_receivers_6h": lambda: f"Sender paid {int(v)} new accounts in the previous 6 hours",
        "receiver_in_count_6h": lambda: f"Receiver got {int(v)} payments in the previous 6 hours",
        "receiver_new_senders_6h": lambda: f"Receiver was paid by {int(v)} new accounts in the previous 6 hours",
        "sender_in_count_24h": lambda: f"Sender received {int(v)} payments in the 24 hours before paying out",
        "sender_in_log_usd_24h": lambda: f"Sender received {_usd(v)} in the previous 24 hours",
        "sender_minutes_since_last_in": lambda: "Sender had never received money before" if v < 0
            else f"Sender received money {_minutes(v)} before paying out",
        "amount_vs_recent_in": lambda: (
            "Sender paid out without receiving money in the previous 24 hours"
            if row.get("sender_in_count_24h", 1) == 0
            else f"Payment is {10 ** v:,.1f}x the money the sender received in the previous 24 hours"),
        "receiver_out_count_24h": lambda: f"Receiver made {int(v)} payments of its own in the previous 24 hours",
        "receiver_minutes_since_last_out": lambda: "Receiver had never paid money out before" if v < 0
            else f"Receiver last paid money out {_minutes(v)} earlier",
        "is_reverse_pair_seen": lambda: "Receiver has paid this sender before (money moving in a loop)" if v
            else "Receiver has never paid this sender",
    }
    try:
        return texts[group]()
    except (KeyError, TypeError, ValueError, IndexError):
        return group.replace("_", " ").capitalize()


def top_reasons(grouped_row, raw_row, k=TOP_REASONS, exclude=()):
    """The k groups pushing this transaction's score up the most (positive SHAP only)."""
    candidates = grouped_row.drop(labels=[g for g in exclude if g in grouped_row.index])
    positive = candidates[candidates > 0].sort_values(ascending=False).head(k)
    return [(group, describe(group, raw_row), float(impact)) for group, impact in positive.items()]


# ---------------------------------------------------------------- SHAP
def shap_values(model, X):
    """Exact TreeSHAP values from XGBoost. Returns (contributions, bias)."""
    import xgboost as xgb

    booster = model.get_booster()
    best = getattr(model, "best_iteration", None)
    iteration_range = (0, best + 1) if best is not None else (0, 0)
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True,
                               iteration_range=iteration_range)

    # Sanity check: SHAP values + bias must reproduce the model's own probabilities
    margin = contribs.sum(axis=1)
    expected = model.predict_proba(X)[:, 1]
    if not np.allclose(1 / (1 + np.exp(-margin)), expected, atol=1e-4):
        raise RuntimeError("SHAP values do not add up to the model's predictions.")
    return contribs[:, :-1], contribs[:, -1]


# ---------------------------------------------------------------- main
def load_threshold(metrics_dir, folder, model_name, variant):
    summary = pd.read_csv(metrics_dir / f"{folder}_baseline_summary.csv")
    row = summary[(summary["model"] == model_name) & (summary["features"] == variant)]
    if row.empty:
        raise ValueError(f"No threshold for {model_name} / {variant}. Run train_baselines first.")
    return float(row["threshold"].iloc[0])


def run(dataset, variant="all_features", include_payment_format=False):
    folder = dataset.lower().replace("-", "_")
    metrics_dir, reports_dir, figures_dir = (Path("outputs") / d for d in ["metrics", "reports", "figures"])
    for d in (metrics_dir, reports_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    started = time.time()
    meta = json.loads((Path("data/features") / folder / "metadata.json").read_text())
    model = joblib.load(Path("outputs/models") / f"{folder}_xgboost_{variant}.joblib")
    threshold = load_threshold(metrics_dir, folder, "xgboost", variant)

    test = pd.read_parquet(Path("data/features") / folder / "test.parquet")
    X = prepare_features(test, meta["feature_columns"], use_payment_format=(variant == "all_features"))
    scores = model.predict_proba(X)[:, 1]
    alerts = np.flatnonzero(scores >= threshold)
    print(f"Test rows: {len(test):,} | threshold {threshold:.4f} | alerts: {len(alerts):,} "
          f"({int(test['is_laundering'].iloc[alerts].sum())} are laundering)")

    # ---- reason codes for every alert
    contribs, bias = shap_values(model, X.iloc[alerts])
    grouped = group_contributions(contribs, list(X.columns))
    raw = test.iloc[alerts].reset_index(drop=True)

    # Payment format drives almost every alert (the ACH shortcut), so by default it is
    # reported in its own column and the reason slots go to behavioural features.
    has_fmt = "payment_format" in grouped.columns
    exclude = () if include_payment_format or not has_fmt else ("payment_format",)

    rows = []
    for i in range(len(alerts)):
        r = raw.iloc[i]
        record = {
            "txn_id": r["txn_id"], "timestamp": r["timestamp"],
            "from_account_id": r["from_account_id"], "to_account_id": r["to_account_id"],
            "payment_format": r["payment_format"], "amount_usd": round(float(r["amount_usd"]), 2),
            "score": round(float(scores[alerts[i]]), 4),
            "is_laundering": int(r["is_laundering"]),   # for evaluation only, not used by the model
        }
        if has_fmt:
            record["payment_format_impact"] = round(float(grouped["payment_format"].iloc[i]), 3)
        reasons = top_reasons(grouped.iloc[i], r.to_dict(), exclude=exclude)
        for n, (group, text, impact) in enumerate(reasons, start=1):
            record[f"reason_{n}"] = text
            record[f"reason_{n}_feature"] = group
            record[f"reason_{n}_impact"] = round(impact, 3)
        rows.append(record)
    explained = pd.DataFrame(rows).sort_values("score", ascending=False)
    explained.to_csv(reports_dir / f"{folder}_alerts_explained.csv", index=False)

    # ---- global importance: all alerts + a random sample of the test set
    rng = np.random.default_rng(42)
    sample = np.union1d(alerts, rng.choice(len(test), size=min(GLOBAL_SAMPLE, len(test)), replace=False))
    sample_contribs, _ = shap_values(model, X.iloc[sample])
    global_imp = (group_contributions(sample_contribs, list(X.columns)).abs().mean()
                  .sort_values(ascending=False).rename("mean_abs_shap"))
    global_imp.to_csv(metrics_dir / f"{folder}_shap_global.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = global_imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds)")
    ax.set_title(f"{dataset}: what drives the XGBoost risk score")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{folder}_shap_global.png", dpi=150)
    plt.close(fig)

    # ---- printed summary
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    print("\n========== GLOBAL IMPORTANCE (mean |SHAP|, top 10) ==========")
    print(global_imp.head(10).round(4).to_string())

    print("\n========== MOST COMMON TOP REASON AMONG ALERTS ==========")
    print(explained["reason_1_feature"].value_counts().head(8).to_string())

    for label, subset in [("TRUE POSITIVES (laundering)", explained[explained["is_laundering"] == 1]),
                          ("FALSE POSITIVES (not laundering)", explained[explained["is_laundering"] == 0])]:
        print(f"\n========== EXAMPLE ALERTS: {label} ==========")
        for _, a in subset.head(3).iterrows():
            fmt_note = (f"  [payment format impact {a['payment_format_impact']:+.2f}]"
                        if "payment_format_impact" in a and exclude else "")
            print(f"\n{a['txn_id']}  score {a['score']:.3f}  {a['payment_format']}  "
                  f"${a['amount_usd']:,.0f}{fmt_note}")
            for n in range(1, TOP_REASONS + 1):
                if isinstance(a.get(f"reason_{n}"), str):
                    print(f"  {n}. {a[f'reason_{n}']}  (+{a[f'reason_{n}_impact']:.2f})")

    print(f"\nSaved {reports_dir / f'{folder}_alerts_explained.csv'}")
    print(f"Saved {metrics_dir / f'{folder}_shap_global.csv'}")
    print(f"Saved {figures_dir / f'{folder}_shap_global.png'}  ({time.time() - started:.0f}s total)")
    return explained


def main():
    parser = argparse.ArgumentParser(description="SHAP reason codes for XGBoost alerts.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--variant", default="all_features", choices=["all_features", "no_payment_format"])
    parser.add_argument("--include-payment-format", action="store_true",
                        help="Allow payment format to take a reason slot (off by default).")
    args = parser.parse_args()
    run(args.dataset, args.variant, args.include_payment_format)


if __name__ == "__main__":
    main()