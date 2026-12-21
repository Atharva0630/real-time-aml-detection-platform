"""
Evaluate the AI investigation agent on a sample of High-tier test alerts.

The sample is balanced (half laundering, half not). Labels are used ONLY here, for
scoring the agent; the agent itself never sees them.

The first evaluation (seed 42) showed that the agent's recommendations added nothing, so
reports no longer have one. The recommendation measures below are only calculated for
reports saved before that change.

Measures
- recommendation vs truth: does it escalate laundering more often than non-laundering?
- fact check: how often reports contain IDs/amounts the tools never returned
- consistency check: how often reports contradict the check tools' verdicts
- tool use: how often the model gathered evidence by itself (no standard plan needed)
- code rule: how often the recommendation is just "escalate if the check tools found a money
  loop or a strong pass-through", which needs no language model
- speed: seconds per investigation

Usage (from the project root, Ollama running):
    python -m src.agent.evaluate_agent --dataset HI-Small --n 20
    python -m src.agent.evaluate_agent --dataset HI-Small --n 20 --num-gpu 99 --num-ctx 8192
    python -m src.agent.evaluate_agent --n 20 --seed 7 --num-gpu 99    # a different 20 alerts
    python -m src.agent.evaluate_agent --recheck       # re-score the saved reports, no model needed
    python -m src.agent.evaluate_agent --rule-check    # test the rule on every alert in the tier
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agent.investigator import build_default, consistency_check, fact_check, save_result
from src.agent.tools import InvestigationTools, parquet_edge_loader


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
    recommends = "recommendation" in df and df["recommendation"].notna().any()
    if recommends:
        for label, name in [(1, "laundering"), (0, "not_laundering")]:
            g = df[df["is_laundering"] == label]
            if len(g):
                out[f"escalate_rate_{name}_%"] = round((g["recommendation"] == "escalate").mean() * 100, 1)
                out[f"close_rate_{name}_%"] = round((g["recommendation"] == "close").mean() * 100, 1)
        esc = df["recommendation"] == "escalate"
        out["precision_of_escalate_%"] = round(df.loc[esc, "is_laundering"].mean() * 100, 1) if esc.any() else None
    out["base_rate_in_sample_%"] = round(df["is_laundering"].mean() * 100, 1)
    out["fact_check_pass_%"] = round(df["grounded"].mean() * 100, 1)
    if "consistent" in df:
        out["consistency_pass_%"] = round(df["consistent"].mean() * 100, 1)
    out["agent_chose_tools_itself_%"] = round((~df["fallback_used"]).mean() * 100, 1)
    if "agent_tool_calls" in df and df["agent_tool_calls"].sum():
        out["agent_tool_call_failure_%"] = round(df["agent_tool_errors"].sum()
                                                 / df["agent_tool_calls"].sum() * 100, 1)
    if recommends and "matches_code_rule" in df:
        out["matches_code_rule_%"] = round(df["matches_code_rule"].mean() * 100, 1)
    out["avg_seconds"] = round(df["seconds"].mean(), 1)
    return out


def code_rule(result):
    """The recommendation a plain if-statement would give from the check tools' verdicts."""
    found = any(line.startswith(("LOOP FOUND", "STRONG PASS-THROUGH"))
                for line in result.get("evidence_summary", []))
    return "escalate" if found else "monitor"


def eval_row(result, label):
    fc = result["fact_check"]
    cc = result.get("consistency_check", {"consistent": True, "issues": []})
    return {"alert_id": result["alert_id"], "is_laundering": int(label),
            "recommendation": result["report"].get("recommendation"),
            "confidence": result["report"].get("confidence"),
            "grounded": fc["grounded"], "consistent": cc["consistent"],
            "contradictions": len(cc["issues"]),
            "matches_code_rule": (result["report"]["recommendation"] == code_rule(result)
                                  if result["report"].get("recommendation") else None),
            "fallback_used": result["fallback_used"],
            "agent_tool_calls": result.get("agent_tool_calls", 0),
            "agent_tool_errors": result.get("agent_tool_errors", 0),
            "tools_used": len(result["tools_used"]), "seconds": result["seconds"]}


def print_row(i, total, row):
    print(f"[{i}/{total}] {row['alert_id']}: {row['recommendation'] or '':<8} "
          f"truth={'laundering' if row['is_laundering'] else 'not':<10} "
          f"fact-check={'ok' if row['grounded'] else 'ISSUES'}  "
          f"consistency={'ok' if row['consistent'] else 'ISSUES'}  {row['seconds']}s")


def file_prefix(dataset, seed):
    """Each sample gets its own files, so a new sample never overwrites an earlier one."""
    return dataset.lower().replace("-", "_") + ("" if seed == 42 else f"_seed{seed}")


def save_evaluation(rows, reports, folder):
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


def run(dataset="HI-Small", n=20, model=None, tier="High", num_gpu=None, num_ctx=None, seed=42):
    folder = dataset.lower().replace("-", "_")
    labelled = pd.read_csv(Path("outputs") / "alerts" / f"{folder}_alerts.csv")
    sample = sample_alerts(labelled, n, tier, seed)
    labels = dict(zip(sample["alert_id"], sample["is_laundering"]))

    agent = build_default(dataset, model, num_gpu=num_gpu, num_ctx=num_ctx)   # NO labels here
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
        rows.append(eval_row(result, labels[alert_id]))
        reports.append(result)
        print_row(i, len(sample), rows[-1])

    if not rows:
        print("No investigations completed.")
        return None
    return save_evaluation(rows, reports, file_prefix(dataset, seed))


# ---------------------------------------------------------------- no language model needed below
def recheck(dataset="HI-Small", seed=42):
    """
    Score the saved reports again with the current fact and consistency checks.

    The tool calls recorded in each report are replayed to rebuild what the agent saw.
    The model's text and recommendations are not changed.
    """
    folder = dataset.lower().replace("-", "_")
    labelled = pd.read_csv(Path("outputs") / "alerts" / f"{folder}_alerts.csv")
    labels = dict(zip(labelled["alert_id"], labelled["is_laundering"]))
    tools = build_default(dataset).tools                     # NO labels here
    with open(Path("outputs/reports") / f"{file_prefix(dataset, seed)}_agent_reports.jsonl") as f:
        reports = [json.loads(line) for line in f if line.strip()]

    rows = []
    for i, result in enumerate(reports, start=1):
        tools.set_alert(result["alert_id"])
        for step in result["trace"]:
            tools.call(step["tool"], step["arguments"])
        result["fact_check"] = fact_check(result["report"], tools)
        result["consistency_check"] = consistency_check(result["report"], tools)
        save_result(result, dataset)
        rows.append(eval_row(result, labels[result["alert_id"]]))
        print_row(i, len(reports), rows[-1])
    return save_evaluation(rows, reports, file_prefix(dataset, seed))


def rule_signals(alerts, edge_loader):
    """Run the money-loop and pass-through checks on every alert, for sender and receiver."""
    tools = InvestigationTools(alerts.drop(columns=["is_laundering"], errors="ignore"), edge_loader)
    rows = []
    for a in alerts.itertuples():
        sender, receiver = str(a.from_account_id), str(a.to_account_id)
        tools.set_alert(a.alert_id)
        if sender != receiver:
            tools.call("check_money_loop", {"account_a": sender, "account_b": receiver})
        for account in {sender, receiver}:
            tools.call("check_pass_through", {"account_id": account})
        loop = any(f["loop"] for f in tools.findings["money_loop"].values())
        strong = any(f["strength"] == "strong" for f in tools.findings["pass_through"].values())
        rows.append({"alert_id": a.alert_id, "money_loop": loop, "strong_pass_through": strong,
                     "either (the agent's rule)": loop or strong})
    return pd.DataFrame(rows)


def compare_signals(alerts, signals):
    """Laundering rate with and without each signal, against picking the same number by risk score."""
    y = alerts["is_laundering"].to_numpy()
    by_score = alerts.sort_values("model_score", ascending=False)["is_laundering"].to_numpy()
    out = []
    for name in signals.columns.drop("alert_id"):
        flag = signals[name].to_numpy(dtype=bool)
        n = int(flag.sum())
        pct = lambda values: round(float(values.mean()) * 100, 1) if len(values) else None
        out.append({"signal": name, "alerts_flagged": n,
                    "laundering_if_flagged_%": pct(y[flag]),
                    "laundering_if_not_flagged_%": pct(y[~flag]),
                    "same_number_by_risk_score_%": pct(by_score[:n])})
    return pd.DataFrame(out)


def rule_check(dataset="HI-Small", tier="High"):
    folder = dataset.lower().replace("-", "_")
    alerts = pd.read_csv(Path("outputs") / "alerts" / f"{folder}_alerts.csv")
    alerts = alerts[alerts["risk_tier"] == tier].reset_index(drop=True)
    print(f"Loading transactions for {len(alerts)} {tier}-tier alerts...")
    accounts = set(alerts["from_account_id"]) | set(alerts["to_account_id"])
    edges = parquet_edge_loader(Path("data") / "features" / folder)(accounts).reset_index(drop=True)
    for col in ["from_account_id", "to_account_id"]:
        edges[col] = edges[col].astype(str)
    by_sender = edges.groupby("from_account_id").indices     # read once, then look up in memory
    by_receiver = edges.groupby("to_account_id").indices

    def load(wanted):
        rows = [index[a] for a in wanted for index in (by_sender, by_receiver) if a in index]
        return edges.iloc[np.unique(np.concatenate(rows))] if rows else edges.iloc[:0]

    table = compare_signals(alerts, rule_signals(alerts, load))
    path = Path("outputs/metrics") / f"{folder}_agent_rule_check_{tier.lower()}.csv"
    table.to_csv(path, index=False)
    print(f"\n========== AGENT RULE ON ALL {len(alerts)} {tier.upper()}-TIER ALERTS ==========")
    print(f"Laundering rate in this tier: {alerts['is_laundering'].mean():.1%}\n")
    print(table.to_string(index=False))
    print(f"\nSaved {path}")
    return table


def main():
    parser = argparse.ArgumentParser(description="Evaluate the AI investigation agent.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--model", default=None)
    parser.add_argument("--tier", default="High", choices=["High", "Medium"])
    parser.add_argument("--seed", type=int, default=42,
                        help="Which random sample of alerts to use (42 = the first evaluation).")
    parser.add_argument("--num-gpu", type=int, default=None,
                        help="Model layers to put on the GPU (99 = all). Default: let Ollama decide.")
    parser.add_argument("--num-ctx", type=int, default=None,
                        help="Context size in tokens (default 8192, or AGENT_NUM_CTX if set).")
    parser.add_argument("--recheck", action="store_true",
                        help="Re-score the saved reports with the current checks (no model needed).")
    parser.add_argument("--rule-check", action="store_true",
                        help="Test the agent's escalation rule on every alert in the tier (no model needed).")
    args = parser.parse_args()
    if args.recheck:
        recheck(args.dataset, args.seed)
    if args.rule_check:
        rule_check(args.dataset, args.tier)
    if args.recheck or args.rule_check:
        return
    run(args.dataset, args.n, args.model, args.tier, args.num_gpu, args.num_ctx, args.seed)


if __name__ == "__main__":
    main()
