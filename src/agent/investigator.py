"""
The AML investigation agent.

1. The language model decides which tools to call (up to MAX_STEPS rounds).
2. If it gathers too little evidence on its own, a standard evidence plan is
   run for it (recorded as `fallback_used`, so this is never hidden).
3. It writes a structured case report (JSON schema enforced by Ollama).
4. Every transaction ID, account ID and dollar amount in the report is
   fact-checked against what the tools actually returned.

The agent never sees ground-truth labels, and a human makes the final decision.

Usage (from the project root, Ollama running):
    python -m src.agent.investigator --alert ALERT-000001
"""

import argparse
import json
import re
import time
from pathlib import Path

from src.agent.tools import TOOL_NAMES, TOOL_SCHEMAS

MAX_STEPS = 6
MIN_TOOLS = 3                     # fewer distinct tools than this -> run the standard plan
RECOMMENDATIONS = ["escalate", "monitor", "close"]

SYSTEM_PROMPT = """You are an anti-money-laundering (AML) investigation assistant helping a human analyst.
You investigate ONE alert using the tools provided, then write a case report.

How to investigate:
- First call get_alert_details.
- Then look at the sender and the receiver: their recent activity, counterparties, whether money
  flows back between them (check_money_loop), whether the sender received money shortly before
  paying out (check_pass_through), and earlier alerts.
- Typical laundering signs: money moving in a loop, pass-through (money in then quickly out),
  fan-out to many new accounts, fan-in from many accounts, round or repeated amounts,
  first-time counterparties, dormant accounts suddenly active.
- Use ONLY facts returned by the tools. Never invent transactions, accounts or amounts.
- Cite transaction IDs exactly as the tools give them.
- A high risk score means "worth reviewing", never proof. Do not state that laundering is proven.

Judging the evidence:
- Pass-through is only strong if the sender received at least about half of the alert amount
  shortly (within hours) before paying out. A small or old inflow is weak evidence.
- A money loop (receiver paid the sender before, or via one intermediary) is strong evidence.
- Mitigating factors are facts that make laundering LESS likely, for example: many regular
  ONE-WAY payments from the sender to the receiver over a long period (like a salary or rent),
  check_money_loop found no loop, check_pass_through found no meaningful inflow, no earlier alerts.
- Money flowing BOTH ways between the two accounts is a loop. It is suspicious, never mitigating,
  even if it happened over a long period.
- Only list a mitigating factor if a tool result shows it. Do not claim amounts are "normal"
  or "in line with activity" unless you compared them with the account's activity numbers.
- If you found a strong pattern (a loop, or strong pass-through), do not let neutral facts
  weaken your recommendation.
- Weigh both sides before recommending: escalate (strong patterns), monitor (some signals, unclear),
  close (no meaningful signals beyond the score).

Investigate properly: use at least 4 different tools before you stop, and check BOTH the
sender and the receiver."""

FINAL_PROMPT = """Now write the case report as JSON with these fields:
- "summary": 2-4 sentences in plain English for the analyst.
- "patterns": list of patterns found, each {"pattern", "explanation", "evidence_txn_ids"}.
   Use an empty list if no suspicious pattern was found.
- "mitigating_factors": list of short strings (facts that make laundering LESS likely).
- "recommendation": one of "escalate", "monitor", "close".
- "confidence": one of "low", "medium", "high".
- "key_facts": list of {"fact", "txn_id"} with the most important facts.
Use only facts from the tool results above."""

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "patterns": {"type": "array", "items": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "explanation": {"type": "string"},
            "evidence_txn_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["pattern", "explanation", "evidence_txn_ids"]}},
        "mitigating_factors": {"type": "array", "items": {"type": "string"}},
        "recommendation": {"type": "string", "enum": RECOMMENDATIONS},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "key_facts": {"type": "array", "items": {"type": "object", "properties": {
            "fact": {"type": "string"}, "txn_id": {"type": "string"}},
            "required": ["fact", "txn_id"]}},
    },
    "required": ["summary", "patterns", "mitigating_factors", "recommendation",
                 "confidence", "key_facts"],
}

TXN_ID = re.compile(r"\b[A-Z]{2}-[A-Za-z]+-\d{9}\b")
ACCOUNT_ID = re.compile(r"\b\d{1,6}_[0-9A-F]{6,12}\b")
MONEY = re.compile(r"\$\s?([0-9][0-9,]*(?:\.\d+)?)")


# ---------------------------------------------------------------- fact check
def fact_check(report, tools, tolerance=0.01):
    """Check every ID and dollar amount in the report against what the tools returned."""
    text = json.dumps(report)
    cited_ids = set(TXN_ID.findall(text))
    for p in report.get("patterns", []):
        cited_ids.update(map(str, p.get("evidence_txn_ids", [])))
    cited_ids.update(str(k.get("txn_id", "")) for k in report.get("key_facts", []) if k.get("txn_id"))
    cited_ids.discard("")

    accounts = set(ACCOUNT_ID.findall(text))
    amounts = [float(m.replace(",", "")) for m in MONEY.findall(text)]
    seen = tools.seen_amounts

    def amount_ok(x):
        return any(abs(x - s) <= max(1.0, tolerance * abs(s)) for s in seen)

    unknown_ids = sorted(cited_ids - tools.seen_txn_ids)
    unknown_accounts = sorted(accounts - tools.seen_accounts)
    unsupported_amounts = sorted({x for x in amounts if not amount_ok(x)})
    return {
        "cited_txn_ids": len(cited_ids),
        "unknown_txn_ids": unknown_ids,
        "unknown_accounts": unknown_accounts,
        "amounts_checked": len(amounts),
        "unsupported_amounts": unsupported_amounts,
        "grounded": not (unknown_ids or unknown_accounts or unsupported_amounts),
    }


# ---------------------------------------------------------------- agent
class Investigator:
    def __init__(self, llm, tools, max_steps=MAX_STEPS):
        self.llm, self.tools, self.max_steps = llm, tools, max_steps

    def _run_tool(self, name, args, trace, source):
        result = self.tools.call(name, args)
        trace.append({"step": len(trace) + 1, "tool": name, "arguments": args or {},
                      "source": source, "error": result.get("error")})
        return result

    def standard_plan(self):
        a = self.tools.alert
        s, r = str(a["from_account_id"]), str(a["to_account_id"])
        plan = [("get_alert_details", {}),
                ("get_account_activity", {"account_id": s}),
                ("check_pass_through", {"account_id": s}),
                ("check_money_loop", {"account_a": s, "account_b": r})]
        if r != s:
            plan += [("get_account_activity", {"account_id": r}),
                     ("get_counterparties", {"account_id": r})]
        plan.append(("get_related_alerts", {"account_id": s}))
        return plan

    def investigate(self, alert_id):
        started = time.time()
        self.tools.set_alert(alert_id)
        trace = []
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Investigate alert {alert_id}. "
                                                "Start by calling get_alert_details."}]
        if hasattr(self.llm, "call_seconds"):
            self.llm.call_seconds = []

        # ---- 1. the model chooses tools
        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            calls = reply.get("tool_calls") or []
            if not calls:
                break
            messages.append({"role": "assistant", "content": reply.get("content", ""),
                             "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments", {})
                result = self._run_tool(name, args, trace, "agent")
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(result, default=str, separators=(",", ":"))})

        # ---- 2. top up with the standard plan if the model gathered too little
        used = {t["tool"] for t in trace if not t["error"]}
        fallback_used = len(used) < MIN_TOOLS
        if fallback_used:
            done = {(t["tool"], json.dumps(t["arguments"], sort_keys=True)) for t in trace}
            evidence = []
            for name, args in self.standard_plan():
                if (name, json.dumps(args, sort_keys=True)) in done:
                    continue
                evidence.append({"tool": name, "arguments": args,
                                 "result": self._run_tool(name, args, trace, "standard_plan")})
            messages.append({"role": "user", "content":
                             "Additional evidence gathered for you:\n"
                             + json.dumps(evidence, default=str, separators=(",", ":"))})

        # ---- 3. structured report
        messages.append({"role": "user", "content": FINAL_PROMPT})
        report, parse_error = None, None
        for _ in range(2):
            reply = self.llm.chat(messages, format=REPORT_SCHEMA)
            try:
                report = json.loads(reply.get("content", ""))
                break
            except json.JSONDecodeError as exc:
                parse_error = str(exc)
                messages.append({"role": "user", "content": "That was not valid JSON. "
                                                            "Reply with the JSON object only."})
        if report is None:
            report = {"summary": "The model did not return a valid report.", "patterns": [],
                      "mitigating_factors": [], "recommendation": "monitor",
                      "confidence": "low", "key_facts": [], "error": parse_error}
        if report.get("recommendation") not in RECOMMENDATIONS:
            report["recommendation"] = "monitor"

        return {
            "alert_id": alert_id,
            "model": getattr(self.llm, "model", "unknown"),
            "report": report,
            "fact_check": fact_check(report, self.tools),
            "trace": trace,
            "tools_used": sorted({t["tool"] for t in trace}),
            "fallback_used": fallback_used,
            "seconds": round(time.time() - started, 1),
            "model_call_seconds": list(getattr(self.llm, "call_seconds", [])),
        }


# ---------------------------------------------------------------- helpers
def build_default(dataset="HI-Small", model=None, root="."):
    """Create an Investigator wired to the project's alerts and feature files."""
    import pandas as pd

    from src.agent.llm import DEFAULT_MODEL, OllamaClient
    from src.agent.tools import InvestigationTools, parquet_edge_loader

    folder = dataset.lower().replace("-", "_")
    root = Path(root)
    alerts_path = root / "outputs" / "alerts" / f"{folder}_alerts.parquet"
    alerts = (pd.read_parquet(alerts_path) if alerts_path.exists()
              else pd.read_csv(root / "outputs" / "alerts" / f"{folder}_alerts.csv"))
    alerts = alerts.drop(columns=["is_laundering"], errors="ignore")   # agent never sees labels
    tools = InvestigationTools(alerts, parquet_edge_loader(root / "data" / "features" / folder))
    return Investigator(OllamaClient(model or DEFAULT_MODEL), tools)


def save_result(result, dataset="HI-Small", root="."):
    folder = dataset.lower().replace("-", "_")
    out_dir = Path(root) / "outputs" / "agent" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['alert_id']}.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    return path


def print_result(result):
    r, fc = result["report"], result["fact_check"]
    print(f"\n========== AI INVESTIGATION: {result['alert_id']} ({result['model']}, "
          f"{result['seconds']}s) ==========")
    print(f"Recommendation: {r['recommendation'].upper()}  (confidence: {r['confidence']})")
    print(f"\nSummary: {r['summary']}")
    if r.get("patterns"):
        print("\nPatterns found:")
        for p in r["patterns"]:
            print(f"  - {p['pattern']}: {p['explanation']}  [{', '.join(p['evidence_txn_ids'])}]")
    if r.get("mitigating_factors"):
        print("\nMitigating factors:")
        for m in r["mitigating_factors"]:
            print(f"  - {m}")
    print(f"\nTools used: {', '.join(result['tools_used'])}"
          + ("  (standard plan added)" if result["fallback_used"] else ""))
    if result.get("model_call_seconds"):
        print(f"Model calls: {len(result['model_call_seconds'])}, seconds each: "
              f"{result['model_call_seconds']}")
    print(f"Fact check: {'PASSED' if fc['grounded'] else 'ISSUES FOUND'} - "
          f"{fc['cited_txn_ids']} transaction IDs and {fc['amounts_checked']} amounts checked")
    for key in ["unknown_txn_ids", "unknown_accounts", "unsupported_amounts"]:
        if fc[key]:
            print(f"  {key}: {fc[key]}")


def main():
    parser = argparse.ArgumentParser(description="Run the AI investigation agent on one alert.")
    parser.add_argument("--alert", default="ALERT-000001")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    agent = build_default(args.dataset, args.model)
    ok, msg = agent.llm.is_available()
    print(msg)
    if not ok:
        return
    result = agent.investigate(args.alert)
    print_result(result)
    print(f"\nSaved {save_result(result, args.dataset)}")


if __name__ == "__main__":
    main()