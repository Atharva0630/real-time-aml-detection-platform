"""
Checks for a rebuild of the batch pipeline (run by Airflow, see src/pipeline/batch_run.py).

Each check compares what the rebuild produced with a reference:
- data: the row counts the pipeline gave when the project was built (EXPECTED below)
  and the feature files already in the project folder, if there are any (data/features);
- models, tiers, alerts and reasons: a Docker run saved in outputs/docker_reference.

Why a separate Docker reference: XGBoost picks random rows and columns for each
tree (subsample, colsample_bytree), and with the same seed those picks differ
between Windows and Linux. Training is repeatable on each system, so a rebuild in
Docker is compared with an earlier Docker run, and the published results (trained
on Windows: outputs/metrics, outputs/alerts, outputs/reports) are compared for
information only.

Every comparison gets one status:
    same       identical (numbers equal to within one part in a billion)
    close      small differences, within the tolerances below
    different  outside the tolerances: the check fails
    skipped    nothing to compare with, for example no data/features folder

The functions here only compare tables and numbers; reading the files is done
in batch_run.py. That keeps them testable without Parquet files or Airflow.
"""

import re

import numpy as np
import pandas as pd

SAME, CLOSE, DIFFERENT, SKIPPED = "same", "close", "different", "skipped"

EXACT = 1e-9            # relative; anything smaller counts as the same number
LOOSE = 1e-6            # relative; feature values this close count as "close"
METRIC_TOLERANCE = 0.01  # absolute, for AUCs, precision and recall
COUNT_TOLERANCE = 0.02   # relative, for tier sizes and laundering per tier
MIN_ALERT_OVERLAP = 0.98
MIN_REASON_MATCH = 0.90

# What the pipeline produced from the raw CSV when the project was built (README, Results).
EXPECTED = {
    "HI-Small": {
        "rows": 5_078_345, "laundering": 5_177, "quarantined": 0,
        "excluded": {"rows": 1_108, "laundering": 655},
        "splits": {
            "train": {"rows": 3_248_921, "laundering": 2_530},
            "val": {"rows": 965_524, "laundering": 1_036},
            "test": {"rows": 862_792, "laundering": 956},
        },
    },
}

MODEL_KEYS = ["model", "features"]
MODEL_METRICS = ["val_pr_auc", "pr_auc", "roc_auc", "precision", "recall", "f1_score", "threshold"]
MODEL_COUNTS = ["true_positives", "false_positives", "false_negatives", "flagged_transactions"]
TOLERANCE_METRICS = ["val_pr_auc", "pr_auc", "roc_auc", "precision", "recall"]


# ---------------------------------------------------------------- helpers
def result(check, status, reference="", rebuilt="", note=""):
    return {"check": check, "status": status, "reference": reference,
            "rebuilt": rebuilt, "note": note}


def passed(results):
    return all(r["status"] != DIFFERENT for r in results)


def overall(results):
    """different if anything is different, close if anything is close, else same."""
    statuses = {r["status"] for r in results}
    for status in (DIFFERENT, CLOSE):
        if status in statuses:
            return status
    return SAME


def is_same(a, b):
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(a - b) <= EXACT * max(1.0, abs(a))


def within(a, b, relative, minimum=1):
    """Counts that differ by at most `relative` of the reference (and at least `minimum`)."""
    return abs(int(b) - int(a)) <= max(minimum, relative * abs(int(a)))


def pct(x):
    return f"{x * 100:.1f}%"


def counts_text(rows, laundering):
    return f"{int(rows):,} rows, {int(laundering):,} laundering"


# ---------------------------------------------------------------- data checks
def check_ingest(counts, expected):
    """counts: rows, laundering and quarantined rows of the rebuilt Parquet files."""
    same = all(int(counts[k]) == int(expected[k]) for k in ["rows", "laundering", "quarantined"])
    return [result(
        "Ingestion", SAME if same else DIFFERENT,
        reference=counts_text(expected["rows"], expected["laundering"])
                  + f", {expected['quarantined']:,} quarantined",
        rebuilt=counts_text(counts["rows"], counts["laundering"])
                + f", {int(counts['quarantined']):,} quarantined",
        note="" if same else "row counts must match exactly",
    )]


def check_splits(split_counts, processed, expected):
    """split_counts: {split: {rows, laundering}}; processed: rows and laundering after ingestion."""
    results = []
    for name, want in expected["splits"].items():
        got = split_counts.get(name, {"rows": 0, "laundering": 0})
        same = int(got["rows"]) == want["rows"] and int(got["laundering"]) == want["laundering"]
        results.append(result(f"Split {name}", SAME if same else DIFFERENT,
                              counts_text(want["rows"], want["laundering"]),
                              counts_text(got["rows"], got["laundering"])))
    excluded_rows = int(processed["rows"]) - sum(int(c["rows"]) for c in split_counts.values())
    excluded_laundering = (int(processed["laundering"])
                           - sum(int(c["laundering"]) for c in split_counts.values()))
    want = expected["excluded"]
    same = excluded_rows == want["rows"] and excluded_laundering == want["laundering"]
    results.append(result("Excluded (after Sep 10)", SAME if same else DIFFERENT,
                          counts_text(want["rows"], want["laundering"]),
                          counts_text(excluded_rows, excluded_laundering)))
    return results


def check_metadata(reference, rebuilt):
    """Compare two features/metadata.json files (feature list and currency rates)."""
    if reference is None:
        return [result("Feature list and currency rates", SKIPPED,
                       note="no data/features folder in the project to compare with")]
    if reference["feature_columns"] != rebuilt["feature_columns"]:
        return [result("Feature list and currency rates", DIFFERENT,
                       f"{len(reference['feature_columns'])} features",
                       f"{len(rebuilt['feature_columns'])} features",
                       "the feature lists differ")]
    ref_rates, new_rates = reference["usd_per_unit"], rebuilt["usd_per_unit"]
    if set(ref_rates) != set(new_rates):
        return [result("Feature list and currency rates", DIFFERENT,
                       f"{len(ref_rates)} currencies", f"{len(new_rates)} currencies",
                       "the currency lists differ")]
    worst = max(abs(new_rates[c] - ref_rates[c]) / abs(ref_rates[c]) for c in ref_rates)
    status = SAME if worst <= EXACT else CLOSE if worst <= LOOSE else DIFFERENT
    return [result("Feature list and currency rates", status,
                   f"{len(reference['feature_columns'])} features, {len(ref_rates)} currencies",
                   f"{len(rebuilt['feature_columns'])} features, {len(new_rates)} currencies",
                   "" if status == SAME else f"largest relative difference in a rate {worst:.2g}")]


def compare_values(reference, rebuilt):
    """Compare two columns value by value. Returns counts of values that differ.

    `exact` counts differences larger than EXACT, `loose` larger than LOOSE (relative);
    for text, dates and categories both count every mismatch.
    """
    if len(reference) != len(rebuilt):
        n = max(len(reference), len(rebuilt))
        return {"n": n, "exact": n, "loose": n, "max_abs_diff": None, "note": "lengths differ"}
    ref = reference.reset_index(drop=True)
    new = rebuilt.reset_index(drop=True)
    numeric = all(pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)
                  for s in (ref, new))
    if numeric:
        x = ref.to_numpy(dtype="float64", na_value=np.nan)
        y = new.to_numpy(dtype="float64", na_value=np.nan)
        both_missing = np.isnan(x) & np.isnan(y)
        with np.errstate(invalid="ignore"):
            diff = np.abs(x - y)
        scale = np.maximum(1.0, np.abs(np.nan_to_num(x)))
        differs = ~both_missing & ~(diff <= EXACT * scale)
        loose = ~both_missing & ~(diff <= LOOSE * scale)
        finite = diff[~both_missing & ~np.isnan(diff)]
        return {"n": len(x), "exact": int(differs.sum()), "loose": int(loose.sum()),
                "max_abs_diff": float(finite.max()) if len(finite) else 0.0, "note": ""}

    if isinstance(ref.dtype, pd.CategoricalDtype):
        ref = ref.astype(str)
    if isinstance(new.dtype, pd.CategoricalDtype):
        new = new.astype(str)
    if pd.api.types.is_datetime64_any_dtype(ref) and pd.api.types.is_datetime64_any_dtype(new):
        equal = ref.to_numpy(dtype="datetime64[ns]") == new.to_numpy(dtype="datetime64[ns]")
    else:
        equal = (ref == new).to_numpy(dtype=bool, na_value=False)
    equal = equal | (ref.isna() & new.isna()).to_numpy(dtype=bool)
    mismatches = int((~equal).sum())
    return {"n": len(ref), "exact": mismatches, "loose": mismatches, "max_abs_diff": None,
            "note": ""}


def check_feature_values(split, comparisons, missing_columns=()):
    """comparisons: {column: compare_values(...)} for one split."""
    values = sum(c["n"] for c in comparisons.values())
    exact = sum(c["exact"] for c in comparisons.values())
    loose = sum(c["loose"] for c in comparisons.values())
    diffs = [c["max_abs_diff"] for c in comparisons.values() if c["max_abs_diff"] is not None]
    worst = [name for name, c in comparisons.items() if c["exact"]]
    if missing_columns:
        status = DIFFERENT
        note = "columns missing in the rebuild: " + ", ".join(missing_columns)
    elif exact == 0:
        status, note = SAME, ""
    else:
        status = CLOSE if loose == 0 else DIFFERENT
        note = (f"columns with differences: {', '.join(worst[:5])}"
                + (" ..." if len(worst) > 5 else "")
                + (f"; largest difference {max(diffs):.3g}" if diffs else ""))
    return result(f"Feature values, {split}", status,
                  f"{values:,} values", f"{values - exact:,} identical", note)


# ---------------------------------------------------------------- model checks
def check_models(reference, rebuilt):
    """Compare two outputs/metrics/<dataset>_baseline_summary.csv tables."""
    results = []
    new_rows = {tuple(r[k] for k in MODEL_KEYS): r for r in rebuilt.to_dict("records")}
    for ref in reference.to_dict("records"):
        key = tuple(ref[k] for k in MODEL_KEYS)
        label = f"Model {key[0]}, {key[1]}"
        ref_text = f"PR-AUC {ref['pr_auc']:.4f}, recall {ref['recall']:.3f}"
        new = new_rows.pop(key, None)
        if new is None:
            results.append(result(label, DIFFERENT, ref_text, "missing"))
            continue
        new_text = f"PR-AUC {new['pr_auc']:.4f}, recall {new['recall']:.3f}"
        if int(new["total_transactions"]) != int(ref["total_transactions"]):
            results.append(result(label, DIFFERENT, ref_text, new_text,
                                  "the test set has a different number of rows"))
            continue
        diffs = {m: abs(float(new[m]) - float(ref[m])) for m in TOLERANCE_METRICS}
        identical = (all(is_same(ref[m], new[m]) for m in MODEL_METRICS)
                     and all(int(ref[c]) == int(new[c]) for c in MODEL_COUNTS))
        worst = max(diffs, key=diffs.get)
        if identical:
            status, note = SAME, ""
        elif diffs[worst] <= METRIC_TOLERANCE:
            status = CLOSE
            note = (f"largest difference {diffs[worst]:.4f} ({worst}); "
                    f"flagged {int(ref['flagged_transactions']):,} -> {int(new['flagged_transactions']):,}")
        else:
            status = DIFFERENT
            note = f"{worst} differs by {diffs[worst]:.4f} (tolerance {METRIC_TOLERANCE})"
        results.append(result(label, status, ref_text, new_text, note))
    for key in new_rows:
        results.append(result(f"Model {key[0]}, {key[1]}", DIFFERENT, "missing", "extra model"))
    return results


# ---------------------------------------------------------------- result checks
def check_tiers(reference, rebuilt):
    """Compare two outputs/metrics/<dataset>_risk_tiers.csv tables."""
    results = []
    new_rows = {r["tier"]: r for r in rebuilt.to_dict("records")}
    for ref in reference.to_dict("records"):
        tier = ref["tier"]
        ref_text = f"{int(ref['transactions']):,} transactions, {int(ref['laundering']):,} laundering"
        new = new_rows.get(tier)
        if new is None:
            results.append(result(f"Tier {tier}", DIFFERENT, ref_text, "missing"))
            continue
        new_text = f"{int(new['transactions']):,} transactions, {int(new['laundering']):,} laundering"
        if (int(new["transactions"]) == int(ref["transactions"])
                and int(new["laundering"]) == int(ref["laundering"])):
            status = SAME
        elif (within(ref["transactions"], new["transactions"], COUNT_TOLERANCE)
              and within(ref["laundering"], new["laundering"], COUNT_TOLERANCE)):
            status = CLOSE
        else:
            status = DIFFERENT
        results.append(result(f"Tier {tier}", status, ref_text, new_text,
                              "" if status != DIFFERENT
                              else f"more than {pct(COUNT_TOLERANCE)} apart"))
    return results


def check_alerts(reference, rebuilt):
    """Compare two outputs/alerts/<dataset>_alerts.csv tables (the review queue)."""
    ref_ids, new_ids = set(reference["txn_id"]), set(rebuilt["txn_id"])
    both = reference.merge(rebuilt, on="txn_id", suffixes=("_ref", "_new"))
    overlap = len(both) / len(reference) if len(reference) else 1.0
    same_tier = (both["risk_tier_ref"] == both["risk_tier_new"]).mean() if len(both) else 1.0
    score_diff = (both["risk_score_ref"] - both["risk_score_new"]).abs().max() if len(both) else 0.0
    same_queue = (len(reference) == len(rebuilt)
                  and reference["txn_id"].tolist() == rebuilt["txn_id"].tolist()
                  and reference["alert_id"].tolist() == rebuilt["alert_id"].tolist())
    identical = (same_queue and ref_ids == new_ids and same_tier == 1.0
                 and all(is_same(a, b) for a, b in zip(both["risk_score_ref"], both["risk_score_new"]))
                 and all(is_same(a, b) for a, b in zip(both["model_score_ref"], both["model_score_new"])))
    if identical:
        status = SAME
        note = "same alerts, same order, tiers and scores"
    else:
        status = CLOSE if overlap >= MIN_ALERT_OVERLAP else DIFFERENT
        note = (f"{pct(overlap)} of the published alerts were rebuilt "
                f"(needed {pct(MIN_ALERT_OVERLAP)}); {pct(same_tier)} of those have the same tier; "
                f"largest risk-score difference {score_diff:.3g}")
    results = [result("Alert queue", status, f"{len(reference):,} alerts", f"{len(rebuilt):,} alerts",
                      note)]

    reason_cols = [c for c in ["reason_1_feature", "reason_2_feature", "reason_3_feature"]
                   if c in reference.columns and c in rebuilt.columns]
    if reason_cols and len(both):
        matches = sum(int((both[f"{c}_ref"].fillna("") == both[f"{c}_new"].fillna("")).sum())
                      for c in reason_cols)
        total = len(both) * len(reason_cols)
        share = matches / total
        status = SAME if matches == total else CLOSE if share >= MIN_REASON_MATCH else DIFFERENT
        results.append(result("Reasons on alerts", status, f"{total:,} reasons",
                              f"{matches:,} the same", "" if status == SAME
                              else f"{pct(share)} the same (needed {pct(MIN_REASON_MATCH)})"))
    return results


def check_explained(reference, rebuilt):
    """Compare two outputs/reports/<dataset>_alerts_explained.csv tables (alerts at the model threshold)."""
    both = reference.merge(rebuilt, on="txn_id", suffixes=("_ref", "_new"))
    overlap = len(both) / len(reference) if len(reference) else 1.0
    same_reason = ((both["reason_1_feature_ref"] == both["reason_1_feature_new"]).mean()
                   if len(both) else 1.0)
    if len(reference) == len(rebuilt) and overlap == 1.0 and same_reason == 1.0:
        status, note = SAME, ""
    else:
        status = CLOSE if overlap >= MIN_ALERT_OVERLAP and same_reason >= MIN_REASON_MATCH else DIFFERENT
        note = f"{pct(overlap)} rebuilt, {pct(same_reason)} with the same top reason"
    return [result("Explained model alerts", status, f"{len(reference):,} alerts",
                   f"{len(rebuilt):,} alerts", note)]


def check_shap_global(reference, rebuilt):
    """Compare two outputs/metrics/<dataset>_shap_global.csv tables (feature, mean_abs_shap)."""
    ref = reference.set_index(reference.columns[0])["mean_abs_shap"]
    new = rebuilt.set_index(rebuilt.columns[0])["mean_abs_shap"]
    if set(ref.index) != set(new.index):
        return [result("Global SHAP importance", DIFFERENT, f"{len(ref)} features",
                       f"{len(new)} features", "the features differ")]
    worst = float((ref - new.reindex(ref.index)).abs().max())
    same_order = list(ref.index) == list(new.index)
    if same_order and all(is_same(a, b) for a, b in zip(ref, new.reindex(ref.index))):
        status, note = SAME, ""
    else:
        status = CLOSE if worst <= 0.05 * float(ref.abs().max()) else DIFFERENT
        note = (f"largest difference {worst:.3g}"
                + ("" if same_order else "; order of features changed"))
    top = ", ".join(ref.index[:3])
    return [result("Global SHAP importance", status, f"top 3: {top}",
                   f"top 3: {', '.join(new.index[:3])}", note)]


# ---------------------------------------------------------------- report
STEP_LABELS = {
    "ingest": "CSV to Parquet",
    "features": "Features and split",
    "train": "Train models",
    "explain": "SHAP reason codes",
    "score": "Risk scores and alerts",
}
CHECK_LABELS = {
    "ingest": "Ingestion",
    "features": "Features",
    "models": "Models",
    "results": "Tiers, alerts and reasons",
}


def duration(seconds):
    if seconds is None:
        return ""
    seconds = int(round(seconds))
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes} min {seconds:02d} s" if minutes else f"{seconds} s"


def gigabytes(megabytes):
    return "" if megabytes is None else f"{megabytes / 1024:.1f} GB"


def verdict(checks):
    """checks: {stage: {"passed": bool, "results": [...]}} for every stage in CHECK_LABELS.
    Only "results" count; the "windows" comparison is for information."""
    missing = [s for s in CHECK_LABELS if s not in checks]
    if missing or not all(checks[s]["passed"] for s in CHECK_LABELS):
        return "FAILED"
    results = [r for s in CHECK_LABELS for r in checks[s]["results"]]
    if overall(results) == CLOSE:
        return "PASSED (small differences)"
    if any(r["status"] == SKIPPED for r in results):
        return "PASSED (some checks skipped)"
    return "PASSED (same results)"


def info_status(status):
    """How a comparison with the Windows results is shown: it never fails a run."""
    return "differs" if status == DIFFERENT else status


def info_note(note):
    """A note without the pass/fail thresholds, which do not apply to the Windows comparison."""
    note = re.sub(r" \((?:tolerance|needed) [^)]*\)", "", note)
    return note.replace("more than 2.0% apart", "").strip()


def build_report(info, steps, checks):
    """A Markdown summary of one run. info: run_info.json; steps/checks: by name."""
    lines = [f"# Airflow rebuild of the batch pipeline: {verdict(checks)}", ""]
    if info:
        packages = ", ".join(f"{name} {version}" for name, version in info["packages"].items())
        lines += [
            f"Run `{info['run']}`, started {info['started']} (UTC).",
            f"Python {info['python']} on Linux, {info['cpus']} CPUs, "
            f"{info['free_memory_gb']:.1f} GB free memory at the start.",
            f"Packages: {packages}.",
        ]
    else:
        lines.append("The prepare task did not finish, so nothing was rebuilt (see its log).")
    lines += [
        "",
        "## Steps",
        "",
        "| Step | Time | Peak memory |",
        "|---|---:|---:|",
    ]
    for name, label in STEP_LABELS.items():
        step = steps.get(name)
        if step is None:
            lines.append(f"| {label} | not run | |")
        else:
            lines.append(f"| {label} | {duration(step['seconds'])} | "
                         f"{gigabytes(step.get('peak_memory_mb'))} |")
    total = sum(s["seconds"] for s in steps.values())
    lines += [f"| **Total** | **{duration(total)}** | |", "",
              "## Checks", "",
              "Data against the published counts and `data/features`; models, tiers, alerts "
              "and reasons against the Docker reference (`outputs/docker_reference`).", "",
              "| Check | Status | Reference | Rebuilt | Note |",
              "|---|---|---|---|---|"]
    for stage, label in CHECK_LABELS.items():
        if stage not in checks:
            lines.append(f"| {label} | not run | | | |")
            continue
        for r in checks[stage]["results"]:
            lines.append(f"| {r['check']} | {r['status']} | {r['reference']} | {r['rebuilt']} "
                         f"| {r['note']} |")

    windows = [r for s in CHECK_LABELS if s in checks for r in checks[s].get("windows", [])]
    if windows:
        lines += ["", "## Compared with the published results (trained on Windows)", "",
                  "For information only: XGBoost's random row and column sampling gives "
                  "different trees on Windows and Linux, so these are expected to differ.", "",
                  "| Result | Windows vs this run | Windows | This run | Note |",
                  "|---|---|---|---|---|"]
        for r in windows:
            lines.append(f"| {r['check']} | {info_status(r['status'])} | {r['reference']} "
                         f"| {r['rebuilt']} | {info_note(r['note'])} |")
    lines.append("")
    return "\n".join(lines)
