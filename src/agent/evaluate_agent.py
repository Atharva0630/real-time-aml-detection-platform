"""
Evaluate the AI investigation agent on a sample of High-tier test alerts.

The sample is balanced (half laundering, half not) so we can see whether the
agent adds anything beyond the risk score. Labels are used ONLY here, for
scoring the agent; the agent itself never sees them.

Measures
- recommendation vs truth: does it escalate laundering more often than non-laundering?
- fact check: how often reports contain IDs/amounts the tools never returned
- tool use: how often the model gathered evidence by itself (no standard plan needed)
- speed: seconds per investigation

Usage (from the project root, Ollama running):
    python -m src.agent.evaluate_agent --dataset HI-Small --n 20
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agent.investigator import build_default, save_result


def sample_alerts(alerts, n, tier="High", seed=42):
    """Balanced sample: n/2 laundering and n/2 not, from one tier."""
    pool = alerts[alerts["risk_tier"] == tier]
    pos, neg = pool[pool["is_laundering"] == 1], pool[pool["is_laundering"] == 0]
    k = n // 2
    rng = np.random.default_rng(seed)
    picked = pd.concat([pos.iloc[rng.permutation(len(pos))[:k]],
                        neg.iloc[rng.permutation(len(neg))[:n - k]]])
    return picked.sample(frac=1, random_state=seed)          # shuffle the order


def summarise(rows):
    df = pd.DataFrame(rows)
    out = {"alerts_evaluated": len(df)}
    for label, name in [(1, "laundering"), (0, "not_laundering")]:
        g = df[df["is_laundering"] == label]
        if len(g):
            out[f"escalate_rate_{name}_%"] = round((g["recommendation"] == "escalate").mean() * 100, 1)
            out[f"close_rate_{name}_%"] = round((g["recommendation"] == "close").mean() * 100, 1)
    esc = df["recommendation"] == "escalate"
    out["precision_of_escalate_%"] = round(df.loc[esc, "is_laundering"].mean() * 100, 1) if esc.any() else None
    out["base_rate_in_sample_%"] = round(df["is_laundering"].mean() * 100, 1)
    out["fact_check_pass_%"] = round(df["grounded"].mean() * 100, 1)
    out["agent_chose_tools_itself_%"] = round((~df["fallback_used"]).mean() * 100, 1)
    out["avg_seconds"] = round(df["seconds"].mean(), 1)
    return out


def run(dataset="HI-Small", n=20, model=None, tier="High"):
    folder = dataset.lower().replace("-", "_")
    labelled = pd.read_csv(Path("outputs") / "alerts" / f"{folder}_alerts.csv")
    sample = sample_alerts(labelled, n, tier)
    labels = dict(zip(sample["alert_id"], sample["is_laundering"]))

    agent = build_default(dataset, model)                    # this copy has NO labels
    ok, msg = agent.llm.is_available()
    print(msg)
    if not ok:
        return None

    rows, reports = [], []
    for i, alert_id in enumerate(sample["alert_id"], start=1):
        try:
            result = agent.investigate(alert_id)
        except Exception as exc:                             # keep going if one alert fails
            print(f"[{i}/{len(sample)}] {alert_id}: FAILED ({exc})")
            continue
        save_result(result, dataset)
        fc = result["fact_check"]
        rows.append({"alert_id": alert_id, "is_laundering": int(labels[alert_id]),
                     "recommendation": result["report"]["recommendation"],
                     "confidence": result["report"]["confidence"],
                     "grounded": fc["grounded"], "fallback_used": result["fallback_used"],
                     "tools_used": len(result["tools_used"]), "seconds": result["seconds"]})
        reports.append(result)
        print(f"[{i}/{len(sample)}] {alert_id}: {rows[-1]['recommendation']:<8} "
              f"truth={'laundering' if labels[alert_id] else 'not':<10} "
              f"fact-check={'ok' if fc['grounded'] else 'ISSUES'}  {result['seconds']}s")

    if not rows:
        print("No investigations completed.")
        return None
    metrics_dir, reports_dir = Path("outputs/metrics"), Path("outputs/reports")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics_dir / f"{folder}_agent_eval_details.csv", index=False)
    summary = summarise(rows)
    pd.Series(summary).to_csv(metrics_dir / f"{folder}_agent_eval_summary.csv", header=["value"])
    with open(reports_dir / f"{folder}_agent_reports.jsonl", "w") as f:
        for r in reports:
            f.write(json.dumps(r, default=str) + "\n")

    print("\n========== AGENT EVALUATION ==========")
    for k, v in summary.items():
        print(f"{k:<36} {v}")
    print(f"\nSaved {metrics_dir / f'{folder}_agent_eval_summary.csv'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate the AI investigation agent.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--model", default=None)
    parser.add_argument("--tier", default="High", choices=["High", "Medium"])
    args = parser.parse_args()
    run(args.dataset, args.n, args.model, args.tier)


if __name__ == "__main__":
    main()