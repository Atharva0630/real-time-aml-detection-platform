"""
Turn model scores into a 0-100 risk score, Low/Medium/High risk tiers and an
alerts table with plain-English reasons (ready for the dashboard).

How the risk score works
- risk_score = percentile of the model score among VALIDATION transactions (0-100).
  A risk score of 99.5 means "riskier than 99.5% of transactions in the validation period".
- Tiers are set by review capacity (alert budget), also on validation:
      High   = top 0.1% of transactions
      Medium = next 0.9% (top 1% overall)
      Low    = everything else
- est_probability = model score calibrated on validation (isotonic regression),
  i.e. "of past transactions with a score like this, what share were laundering?"
- Only the supervised model (XGBoost) feeds the score. An Isolation Forest was tested and
  added nothing (src/models/unsupervised/isolation_forest.py), so it has no weight here.

The TEST set is scored with these validation-fitted settings, so the tier
results below are an honest estimate of how the tiers would behave on new days.

Outputs
- outputs/alerts/<dataset>_alerts.csv           Medium + High alerts with reasons
- outputs/alerts/<dataset>_alerts.parquet       same, for the dashboard
- outputs/scored/<dataset>_test_scored.parquet  every test transaction with its score (git-ignored)
- outputs/metrics/<dataset>_risk_tiers.csv      tier evaluation on the test set
- outputs/models/<dataset>_risk_scorer.joblib   fitted scorer (git-ignored)

Usage (from the project root):
    python -m src.scoring.risk_scoring --dataset HI-Small
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.models.supervised.train_baselines import prepare_features

TIER_BUDGETS = {"High": 0.001, "Medium": 0.01}   # share of transactions, cumulative
COMPONENT_WEIGHTS = {"supervised": 1.0}         # XGBoost only, see the note above
TIERS = ["Low", "Medium", "High"]


# ---------------------------------------------------------------- scorer
class RiskScorer:
    """Validation-fitted mapping from model score to risk score, tier and probability."""

    def __init__(self, tier_budgets=TIER_BUDGETS):
        self.tier_budgets = dict(tier_budgets)

    def fit(self, val_scores, val_labels):
        val_scores = np.asarray(val_scores, dtype="float64")
        self.reference_ = np.sort(val_scores)
        # model-score cut-offs that put the budgeted share of validation above them
        self.cutoffs_ = {
            tier: float(np.quantile(val_scores, 1 - share, method="higher"))
            for tier, share in self.tier_budgets.items()
        }
        self.calibrator_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.calibrator_.fit(val_scores, np.asarray(val_labels, dtype="float64"))
        return self

    def risk_score(self, scores):
        """Percentile (0-100) of each score among validation scores."""
        scores = np.asarray(scores, dtype="float64")
        below = np.searchsorted(self.reference_, scores, side="right")
        return np.round(100 * below / len(self.reference_), 2)

    def tier(self, scores):
        scores = np.asarray(scores, dtype="float64")
        out = np.full(len(scores), "Low", dtype=object)
        out[scores >= self.cutoffs_["Medium"]] = "Medium"
        out[scores >= self.cutoffs_["High"]] = "High"
        return out

    def probability(self, scores):
        return self.calibrator_.predict(np.asarray(scores, dtype="float64"))


def load_scorer(path):
    """
    Load a saved RiskScorer from any program.

    Python files the class under the module it was created in. Scorers saved by running
    this file directly were filed under "__main__", where other programs cannot find it.
    """
    main_module = sys.modules["__main__"]
    missing = not hasattr(main_module, "RiskScorer")
    if missing:
        main_module.RiskScorer = RiskScorer
    try:
        return joblib.load(path)
    finally:
        if missing:
            del main_module.RiskScorer


def combine_components(components, weights=COMPONENT_WEIGHTS):
    """Weighted average of 0-1 risk components (only 'supervised' is used)."""
    total = sum(weights[name] for name in components)
    return sum(weights[name] * np.asarray(values, dtype="float64")
               for name, values in components.items()) / total


# ---------------------------------------------------------------- evaluation
def tier_report(tiers, labels):
    """Per-tier volume, precision and the share of all laundering each tier catches."""
    df = pd.DataFrame({"tier": tiers, "is_laundering": np.asarray(labels, dtype="int64")})
    total_pos = max(int(df["is_laundering"].sum()), 1)
    rows = []
    for t in ["High", "Medium", "Low"]:
        g = df[df["tier"] == t]
        pos = int(g["is_laundering"].sum())
        rows.append({
            "tier": t,
            "transactions": len(g),
            "share_of_transactions_%": round(len(g) / len(df) * 100, 3),
            "laundering": pos,
            "precision_%": round(pos / len(g) * 100, 2) if len(g) else np.nan,
            "share_of_all_laundering_%": round(pos / total_pos * 100, 1),
        })
    report = pd.DataFrame(rows)
    # from the counts, not from the rounded shares (those can add up to 100.1)
    report["cumulative_recall_%"] = (report["laundering"].cumsum() / total_pos * 100).round(1)
    return report


# ---------------------------------------------------------------- alerts
def build_alerts(raw, scores, risk, tiers, probs, reasons_fn):
    """Alert records for Medium + High transactions, highest risk first."""
    idx = np.flatnonzero(np.isin(tiers, ["Medium", "High"]))
    order = idx[np.argsort(-np.asarray(scores)[idx], kind="stable")]
    reasons = reasons_fn(order)                      # list of dicts, one per alert
    base = raw.iloc[order].reset_index(drop=True)
    alerts = pd.DataFrame({
        "alert_id": [f"ALERT-{i + 1:06d}" for i in range(len(order))],
        "txn_id": base["txn_id"].astype(str),
        "timestamp": base["timestamp"],
        "from_account_id": base["from_account_id"].astype(str),
        "to_account_id": base["to_account_id"].astype(str),
        "payment_format": base["payment_format"].astype(str),
        "amount_usd": np.round(base["amount_usd"].to_numpy(dtype="float64"), 2),
        "risk_score": risk[order],
        "risk_tier": tiers[order],
        "est_probability": np.round(probs[order], 4),
        "model_score": np.round(np.asarray(scores)[order], 6),
        "status": "New",
        "is_laundering": base["is_laundering"].to_numpy(dtype="int64"),  # evaluation only
    })
    return pd.concat([alerts, pd.DataFrame(reasons)], axis=1)


def shap_reasons_fn(model, X, raw, exclude=("payment_format",)):
    """Return a function that explains given row positions with SHAP reason codes."""
    from src.explain.reason_codes import group_contributions, shap_values, top_reasons

    def explain(positions):
        if len(positions) == 0:
            return []
        contribs, _ = shap_values(model, X.iloc[positions])
        grouped = group_contributions(contribs, list(X.columns))
        out = []
        for i, pos in enumerate(positions):
            r = raw.iloc[pos].to_dict()
            rec = {}
            if "payment_format" in grouped.columns:
                rec["payment_format_impact"] = round(float(grouped["payment_format"].iloc[i]), 3)
            for n, (group, text, impact) in enumerate(
                    top_reasons(grouped.iloc[i], r, exclude=exclude), start=1):
                rec[f"reason_{n}"] = text
                rec[f"reason_{n}_feature"] = group
                rec[f"reason_{n}_impact"] = round(impact, 3)
            out.append(rec)
        return out
    return explain


# ---------------------------------------------------------------- main
def run(dataset, variant="all_features", model=None, load_split=None, reasons_factory=None):
    folder = dataset.lower().replace("-", "_")
    feat_dir = Path("data/features") / folder
    out = {name: Path("outputs") / name for name in ["alerts", "scored", "metrics", "models"]}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)

    started = time.time()
    meta = json.loads((feat_dir / "metadata.json").read_text())
    load_split = load_split or (lambda name: pd.read_parquet(feat_dir / f"{name}.parquet"))
    model = model or joblib.load(out["models"] / f"{folder}_xgboost_{variant}.joblib")
    reasons_factory = reasons_factory or shap_reasons_fn
    use_fmt = variant == "all_features"

    val, test = load_split("val"), load_split("test")
    X_val = prepare_features(val, meta["feature_columns"], use_fmt)
    X_test = prepare_features(test, meta["feature_columns"], use_fmt)

    val_scores = combine_components({"supervised": model.predict_proba(X_val)[:, 1]})
    test_scores = combine_components({"supervised": model.predict_proba(X_test)[:, 1]})

    scorer = RiskScorer().fit(val_scores, val["is_laundering"].to_numpy(dtype="int64"))
    joblib.dump(scorer, out["models"] / f"{folder}_risk_scorer.joblib")
    print(f"Scorer fitted on validation ({len(val):,} rows). Model-score cut-offs: "
          + ", ".join(f"{t} >= {c:.4f}" for t, c in scorer.cutoffs_.items()))

    risk = scorer.risk_score(test_scores)
    tiers = scorer.tier(test_scores)
    probs = scorer.probability(test_scores)
    labels = test["is_laundering"].to_numpy(dtype="int64")

    scored = pd.DataFrame({
        "txn_id": test["txn_id"].astype(str), "timestamp": test["timestamp"],
        "payment_format": test["payment_format"].astype(str),
        "amount_usd": test["amount_usd"].to_numpy(dtype="float64"),
        "model_score": test_scores, "risk_score": risk, "risk_tier": tiers,
        "est_probability": probs, "is_laundering": labels,
    })
    scored.to_parquet(out["scored"] / f"{folder}_test_scored.parquet", index=False)

    report = tier_report(tiers, labels)
    report.to_csv(out["metrics"] / f"{folder}_risk_tiers.csv", index=False)

    alerts = build_alerts(test, test_scores, risk, tiers, probs,
                          reasons_factory(model, X_test, test))
    alerts.to_csv(out["alerts"] / f"{folder}_alerts.csv", index=False)
    alerts.to_parquet(out["alerts"] / f"{folder}_alerts.parquet", index=False)

    # ---- printed summary
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    print("\n========== RISK TIERS ON THE TEST SET (settings from validation) ==========")
    print(report.to_string(index=False))

    print("\n========== CALIBRATION CHECK (est_probability vs reality, test set) ==========")
    bins = pd.cut(probs, [0, 0.01, 0.1, 0.3, 0.6, 1.0], include_lowest=True)
    calib = (pd.DataFrame({"bin": bins, "p": probs, "y": labels})
             .groupby("bin", observed=True)
             .agg(transactions=("y", "size"), avg_est_probability=("p", "mean"),
                  actual_laundering_rate=("y", "mean")))
    print(calib.round(4).to_string())

    print(f"\n========== ALERTS: {len(alerts):,} (High {int((alerts['risk_tier'] == 'High').sum()):,}, "
          f"Medium {int((alerts['risk_tier'] == 'Medium').sum()):,}) ==========")
    cols = ["alert_id", "risk_score", "risk_tier", "est_probability", "payment_format",
            "amount_usd", "reason_1"]
    print(alerts[[c for c in cols if c in alerts]].head(8).to_string(index=False))

    print(f"\nSaved {out['alerts'] / f'{folder}_alerts.csv'}")
    print(f"Saved {out['metrics'] / f'{folder}_risk_tiers.csv'}  ({time.time() - started:.0f}s total)")
    return scorer, alerts, report


def main():
    parser = argparse.ArgumentParser(description="Risk scores, tiers and alerts.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--variant", default="all_features", choices=["all_features", "no_payment_format"])
    args = parser.parse_args()
    run(args.dataset, args.variant)


if __name__ == "__main__":
    # run the imported copy, so the scorer is saved as src.scoring.risk_scoring.RiskScorer
    from src.scoring.risk_scoring import main as run_main
    run_main()
