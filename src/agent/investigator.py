"""
The AML investigation agent.

1. Code fetches the alert details; the language model then decides which tools
   to call (up to MAX_STEPS rounds; garbled calls are repaired where possible).
2. If it gathers too little evidence on its own, a standard evidence plan is
   run for it (recorded as `fallback_used`, so this is never hidden). If it
   skipped the money-loop or pass-through check, code runs them (`auto_checks`).
3. It writes a structured case report (JSON schema enforced by Ollama), after
   being reminded of the verdicts the check tools worked out in code.
4. Every transaction ID, account ID and dollar amount in the report is
   fact-checked against what the tools actually returned.
5. A consistency check flags claims that contradict the tools' verdicts
   (for example "no loop" when check_money_loop found one).

The report has no recommendation. In a 20-alert evaluation the model's recommendations only
repeated the check tools' verdicts and did not separate laundering from non-laundering, so the
risk score ranks alerts, this agent summarises the evidence, and a human decides.

The agent never sees ground-truth labels.

Usage (from the project root, Ollama running):
    python -m src.agent.investigator --alert ALERT-000001
    python -m src.agent.investigator --alert ALERT-000001 --num-gpu 99   # all layers on the GPU
    python -m src.agent.investigator --alert ALERT-000001 --num-gpu 99 --num-ctx 8192
"""

import argparse
import json
import re
import time
from itertools import combinations
from pathlib import Path

from src.agent.tools import TOOL_NAMES, TOOL_SCHEMAS, normalize_tool_call

MAX_STEPS = 6
MIN_TOOLS = 3                     # fewer distinct tools than this -> run the standard plan
MAX_FAILED_ROUNDS = 2             # stop after this many rounds in a row where every call failed

SYSTEM_PROMPT = """You are an anti-money-laundering (AML) investigation assistant helping a human analyst.
You gather the evidence on ONE alert using the tools provided, then summarise it in a case report.
The analyst decides what to do with the alert, so you never recommend an action.

How to investigate:
- You are given the alert details at the start (get_alert_details has already been run).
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
- check_money_loop and check_pass_through return a "verdict" line worked out by code.
  Trust the verdict: never contradict it or redo its arithmetic.
- "Strong" pass-through describes size and speed: at least half of the alert amount came in and
  money started going out within 6 hours. It is a lead to check, because many ordinary payments
  also look like this. A small or slow inflow is weak.
- A money loop means the receiver paid the sender before, directly or via one intermediary. The
  risk score already counts payments back to the sender, so do not present it as new proof.
- Mitigating factors are facts that make laundering LESS likely, for example: many regular
  ONE-WAY payments from the sender to the receiver over a long period (like a salary or rent),
  check_money_loop found no loop, check_pass_through found no meaningful inflow, no earlier alerts.
- Money flowing BOTH ways between the two accounts is a loop. List it under patterns, never as a
  mitigating factor, even if it happened over a long period.
- Only list a mitigating factor if a tool result shows it. No tool measures what is usual for an
  account, so never call activity "normal", "typical" or "regular business", and never use the
  day of the week as a factor.

How to call tools:
- Pass the arguments directly, for example check_money_loop with
  {"account_a": "<sender ID>", "account_b": "<receiver ID>"}. Never wrap them in
  "function" or "arguments".
- Use the real account IDs you were given. Never use placeholders like "...".
- If a tool returns an error, read it and call the tool again the way it says.
- While investigating, ONLY call tools. Do not write explanations, summaries or a report
  yet. When you have enough evidence, reply with just the word DONE. You will be asked
  for the report afterwards.

Investigate properly: use at least 4 different tools before you stop, and check BOTH the
sender and the receiver."""

FINAL_PROMPT = """Now write the case report as JSON with these fields:
- "summary": 2-4 sentences in plain English for the analyst.
- "patterns": list of patterns found, each {"pattern", "explanation", "evidence_txn_ids"}.
   List only patterns that WERE found. Use an empty list if there were none.
- "mitigating_factors": list of short strings (facts that make laundering LESS likely).
   Use an empty list if the tools showed none.
- "key_facts": list of {"fact", "txn_id"} with the most important facts.
Use only facts from the tool results above. Do not call anything normal, typical or usual, do not
mention the day of the week, and do not say what should be done with the alert."""

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "patterns": {"type": "array", "items": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "explanation": {"type": "string"},
            "evidence_txn_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["pattern", "explanation", "evidence_txn_ids"]}},
        "mitigating_factors": {"type": "array", "items": {"type": "string"}},
        "key_facts": {"type": "array", "items": {"type": "object", "properties": {
            "fact": {"type": "string"}, "txn_id": {"type": "string"}},
            "required": ["fact", "txn_id"]}},
    },
    "required": ["summary", "patterns", "mitigating_factors", "key_facts"],
}

TXN_ID = re.compile(r"\b[A-Z]{2}-[A-Za-z]+-\d{9}\b")
ACCOUNT_ID = re.compile(r"\b\d{1,6}_[0-9A-F]{6,12}\b")
# Money written as "$1,120.98", "US$1,120.98", "USD 1,120.98", "1,120.98 USD" or "$1.2 million"
_NUM = r"(\d[\d,]*(?:\.\d+)?)(?:\s?(thousand|million|billion|[kmb])\b)?"
MONEY = re.compile(rf"(?:(?:US)?\$|\bUSD)\s?{_NUM}|{_NUM}\s?(?:USD|US dollars|dollars)\b", re.I)
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
TOTAL_WORDS = re.compile(r"\b(?:total|sum|combined|altogether|together)", re.I)
# What the model writes in an ID field when a fact has no single transaction behind it
NO_ID = {"", "-", "none", "n/a", "na", "null", "not applicable"}

# Phrases the consistency check looks for in the report
LOOP_WORDS = re.compile(r"\b(loop|cycle|round[- ]trip|circular|back and forth|both ways)", re.I)
NO_LOOP = re.compile(r"\bno (?:money |direct )?loop|\bloop (?:was |is )?not found|\bno evidence of (?:a )?"
                     r"(?:money )?loop|direct_loop\W+(?:is\W+)?false|\bwithout (?:a |any )?loop", re.I)
# A pattern titled "No money loop" says the pattern is absent; it does not claim one
ABSENT_PATTERN = re.compile(r"^\W*(?:no|not|without|absence of|lack of)\b", re.I)
STRONG_PT = re.compile(r"\bstrong (?:evidence of )?pass[- ]through", re.I)
# "longer than the 6-hour threshold for strong pass-through" does not claim a strong one
NOT_STRONG = re.compile(r"\b(?:no|not|without|insufficient|lacks?|outside|longer than|more than|below|"
                        r"rather than|short of|too (?:small|slow|late|long|low|weak))\b", re.I)
WEAK_PT = re.compile(r"\b(?:weak|small|minor) (?:evidence of )?pass[- ]through"
                     r"|pass[- ]through (?:is|was) (?:only )?weak", re.I)
MORE_THAN_HOURS = re.compile(r"\b(?:more|longer|over) than (\d+(?:\.\d+)?) hours", re.I)
WITHIN_HOURS = re.compile(r"\b(?:within|less than|under) (\d+(?:\.\d+)?) hours", re.I)
INFLOW_WORDS = re.compile(r"inflow|received|receiv|money in|pass[- ]through", re.I)
NORMAL_CLAIM = re.compile(r"\bnormal\b|\bnot unusual|\btypical\b(?! (?:money )?laundering)|\bin line with|\bnothing unusual", re.I)
ADVICE = re.compile(r"\b(?:recommend|escalat)", re.I)
ALERT_AMOUNT = re.compile(r"\balert(?:ed)? (?:payment |transaction )?amount\W{0,3}(?:of |is |was )?"
                          r"(?:US)?\$?\s?(\d[\d,]*(?:\.\d+)?)", re.I)


def _to_float(text):
    return float(text.replace(",", ""))


def _amounts(text):
    """Dollar amounts in a text, with "$1.2 million" read as 1,200,000."""
    out = []
    for m in MONEY.finditer(text):
        number, scale = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.append(_to_float(number) * SCALE.get((scale or "").lower(), 1))
    return out


def _ids_in(value):
    """Transaction IDs in one ID field. The model sometimes writes several, or "none"."""
    value = str(value or "").strip()
    return TXN_ID.findall(value) or ([] if value.lower() in NO_ID else [value])


# ---------------------------------------------------------------- fact check
def fact_check(report, tools, tolerance=0.01):
    """Check every ID and dollar amount in the report against what the tools returned."""
    text = json.dumps(report)
    cited_ids = set(TXN_ID.findall(text))
    for p in report.get("patterns", []):
        cited_ids.update(i for v in p.get("evidence_txn_ids", []) for i in _ids_in(v))
    cited_ids.update(i for k in report.get("key_facts", []) for i in _ids_in(k.get("txn_id")))

    accounts = set(ACCOUNT_ID.findall(text))
    seen = tools.seen_amounts

    def amount_ok(x):
        return any(abs(x - s) <= max(1.0, tolerance * abs(s)) for s in seen)

    amounts, unsupported_amounts = [], set()
    for sentence, _ in _report_sentences(report):
        found = _amounts(sentence)
        amounts += found
        supported = [x for x in found if amount_ok(x)]
        for x in found:
            # a total is fine when the amounts it adds up are in the same sentence
            is_sum = TOTAL_WORDS.search(sentence) and any(
                abs(sum(c) - x) <= 1.0 for n in range(2, min(len(supported), 6) + 1)
                for c in combinations(supported, n))
            if not (amount_ok(x) or is_sum):
                unsupported_amounts.add(x)

    unknown_ids = sorted(cited_ids - tools.seen_txn_ids)
    unknown_accounts = sorted(accounts - tools.seen_accounts)
    return {
        "cited_txn_ids": len(cited_ids),
        "unknown_txn_ids": unknown_ids,
        "unknown_accounts": unknown_accounts,
        "amounts_checked": len(amounts),
        "unsupported_amounts": sorted(unsupported_amounts),
        "grounded": not (unknown_ids or unknown_accounts or unsupported_amounts),
    }


# ---------------------------------------------------------------- consistency check
def _report_sentences(report):
    """Every sentence the model wrote, each with the passage it came from."""
    parts = [str(report.get("summary", ""))]
    parts += [f"{p.get('pattern', '')}. {p.get('explanation', '')}" for p in report.get("patterns", [])]
    parts += [str(m) for m in report.get("mitigating_factors", [])]
    parts += [str(k.get("fact", "")) for k in report.get("key_facts", [])]
    return [(s, p) for p in parts for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]


def _claims_strong_pass_through(sentence):
    """True for "a strong pass-through", False for "too slow for a strong pass-through"."""
    for m in STRONG_PT.finditer(sentence):
        clause = re.split(r"[,;:]|\b(?:but|while|however|although)\b", sentence[:m.start()], flags=re.I)[-1]
        if not NOT_STRONG.search(clause):
            return True
    return False


def _accounts_meant(sentence, passage, sender, receiver):
    """Which account a claim is about: sender, receiver, or both when the wording does not say."""
    for text in (sentence, passage):
        about_sender = sender in text or re.search(r"\bsender", text, re.I)
        about_receiver = receiver in text or re.search(r"\breceiver", text, re.I)
        if about_sender and about_receiver:
            break
        if about_sender or about_receiver:
            return [sender if about_sender else receiver]
    return [sender, receiver]


def consistency_check(report, tools):
    """
    Does the report agree with what the check tools found?

    The fact check above only asks "does this ID or amount exist?". This asks "is the
    claim right?": a report can cite real numbers and still say there is no loop when
    check_money_loop found one, or call a weak pass-through strong.
    """
    a = tools.alert
    sender, receiver = str(a["from_account_id"]), str(a["to_account_id"])
    alert_amount = float(a["amount_usd"])
    sentences = _report_sentences(report)
    text = " ".join(s for s, _ in sentences)
    # Pattern titles that claim something was found ("No money loop" is not such a claim)
    claimed = " ".join(name for name in (str(p.get("pattern", "")) for p in report.get("patterns", []))
                       if not (ABSENT_PATTERN.search(name) or NO_LOOP.search(name)))
    rec = report.get("recommendation")                    # only in reports saved before it was removed
    mitigating = report.get("mitigating_factors", []) or []
    issues, checks = [], ["alert_amount", "mitigating_factors"]

    for m in mitigating:
        if NORMAL_CLAIM.search(str(m)):
            issues.append(f'Unsupported mitigating factor (no tool compares activity with a "normal" '
                          f'level): "{m}"')

    for m in ALERT_AMOUNT.finditer(text):
        x = _to_float(m.group(1))
        if abs(x - alert_amount) > max(1.0, 0.01 * alert_amount):
            issues.append(f"The report gives the alert amount as ${x:,.2f}, "
                          f"but it is ${alert_amount:,.2f}.")

    loop = tools.findings["money_loop"].get(tuple(sorted((sender, receiver))))
    if loop is not None:
        checks.append("money_loop")
        if loop["loop"]:
            if NO_LOOP.search(text):
                issues.append("The report says there is no money loop, but check_money_loop found one.")
            elif not LOOP_WORDS.search(claimed):
                issues.append("check_money_loop found a money loop, but the report lists no loop pattern.")
        elif LOOP_WORDS.search(claimed):
            issues.append("The report lists a loop pattern, but check_money_loop found no loop.")
        if loop["loop"] and any(LOOP_WORDS.search(str(m)) for m in mitigating):
            issues.append("A mitigating factor mentions the money loop, but a loop is never "
                          "mitigating under the agent's own rules.")

    # The agent may check both accounts, so each claim is compared with the account it is about.
    results = tools.findings["pass_through"]
    pt = results.get(sender) or next(iter(results.values()), None)
    if pt is not None:
        checks.append("pass_through")
        for sentence, passage in sentences:
            meant = [results[x] for x in _accounts_meant(sentence, passage, sender, receiver)
                     if x in results] or [pt]
            strengths = {f["strength"] for f in meant}
            if "strong" not in strengths and _claims_strong_pass_through(sentence):
                issues.append(f"The report calls the pass-through strong, but check_pass_through "
                              f"rated it {meant[0]['strength']}.")
            if strengths == {"strong"} and WEAK_PT.search(sentence):
                issues.append("The report calls the pass-through weak, but check_pass_through rated it strong.")
            measured = [f["hours_from_first_in_to_first_out"] for f in meant
                        if f["hours_from_first_in_to_first_out"] is not None]
            if not measured or not INFLOW_WORDS.search(sentence):
                continue
            for m in MORE_THAN_HOURS.finditer(sentence):
                if max(measured) <= float(m.group(1)):
                    issues.append(f"The report says more than {m.group(1)} hours, but "
                                  f"check_pass_through measured {max(measured)} hours.")
            for m in WITHIN_HOURS.finditer(sentence):
                if min(measured) > float(m.group(1)):
                    issues.append(f"The report says within {m.group(1)} hours, but "
                                  f"check_pass_through measured {min(measured)} hours.")

    strong = [name for name, found in [("a money loop", loop is not None and loop["loop"]),
                                       ("a strong pass-through", pt is not None and pt["strength"] == "strong")]
              if found]
    if rec is None and ADVICE.search(text):
        issues.append("The report says what to do with the alert. That is the analyst's decision.")
    if rec and strong and rec != "escalate":
        issues.append(f"The tools found {' and '.join(strong)} (strong evidence under the agent's "
                      f"own rules), but it recommends {rec.upper()}.")

    issues = list(dict.fromkeys(issues))                  # the same claim can appear twice
    return {"consistent": not issues, "issues": issues, "checks_run": checks}


# ---------------------------------------------------------------- agent
class Investigator:
    def __init__(self, llm, tools, max_steps=MAX_STEPS):
        self.llm, self.tools, self.max_steps = llm, tools, max_steps

    def _run_tool(self, name, args, trace, source, repaired=False):
        result = self.tools.call(name, args)
        trace.append({"step": len(trace) + 1, "tool": name, "arguments": args or {},
                      "source": source, "error": result.get("error"), "repaired": repaired})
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
        a = self.tools.alert
        s, r = str(a["from_account_id"]), str(a["to_account_id"])
        # The first step is always the same, so code does it and saves a model round.
        details = self._run_tool("get_alert_details", {}, trace, "prefetch")
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content":
                     f"Investigate alert {alert_id}. The sender is {s} and the receiver is {r}.\n"
                     "Alert details (get_alert_details):\n"
                     + json.dumps(details, default=str, separators=(",", ":"))
                     + "\n\nNow call the tools you need to check both accounts."}]
        if hasattr(self.llm, "call_seconds"):
            self.llm.call_seconds = []
        if hasattr(self.llm, "call_stats"):
            self.llm.call_stats = []

        # ---- 1. the model chooses tools
        failed_rounds = 0
        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            calls = reply.get("tool_calls") or []
            if not calls:
                break
            # Only the tool calls are kept: any prose the model wrote alongside them would
            # just fill the 4,096-token context and push the instructions out.
            messages.append({"role": "assistant", "content": "", "tool_calls": calls})
            errors = 0
            for call in calls:
                fn = call.get("function", {})
                name, args, repaired = normalize_tool_call(fn.get("name", ""), fn.get("arguments", {}))
                result = self._run_tool(name, args, trace, "agent", repaired)
                errors += "error" in result
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(result, default=str, separators=(",", ":"))})
            failed_rounds = failed_rounds + 1 if errors == len(calls) else 0
            if failed_rounds >= MAX_FAILED_ROUNDS:        # it is stuck; the standard plan takes over
                break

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

        # ---- 3. make sure the two key checks ran for the alerted pair (cheap, no model call)
        auto_checks = []
        if r != s and tuple(sorted((s, r))) not in self.tools.findings["money_loop"]:
            auto_checks.append(("check_money_loop", {"account_a": s, "account_b": r}))
        if s not in self.tools.findings["pass_through"]:
            auto_checks.append(("check_pass_through", {"account_id": s}))
        for name, args in auto_checks:
            self._run_tool(name, args, trace, "auto_check")

        # ---- 4. structured report, with the code-computed verdicts restated just before it
        evidence = "\n".join(f"- {line}" for line in self.tools.evidence_summary())
        messages.append({"role": "user", "content":
                         "Evidence summary, worked out by code from the tool results. These are "
                         "facts: do not contradict them or redo the arithmetic.\n"
                         f"{evidence}\n\n{FINAL_PROMPT}"})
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
                      "mitigating_factors": [], "key_facts": [], "error": parse_error}
        for field in ("recommendation", "confidence"):        # not the agent's call to make
            report.pop(field, None)
        # Told to list only patterns it found, the model still adds "No money loop" and similar
        report["patterns"] = [p for p in report.get("patterns", [])
                              if not ABSENT_PATTERN.search(str(p.get("pattern", "")))]
        for p in report["patterns"]:                          # the model sometimes repeats IDs
            p["evidence_txn_ids"] = list(dict.fromkeys(map(str, p.get("evidence_txn_ids", []))))

        return {
            "alert_id": alert_id,
            "model": getattr(self.llm, "model", "unknown"),
            "report": report,
            "fact_check": fact_check(report, self.tools),
            "consistency_check": consistency_check(report, self.tools),
            "evidence_summary": self.tools.evidence_summary(),
            "trace": trace,
            "tools_used": sorted({t["tool"] for t in trace}),
            "fallback_used": fallback_used,
            "auto_checks": [name for name, _ in auto_checks],
            "seconds": round(time.time() - started, 1),
            "model_call_seconds": list(getattr(self.llm, "call_seconds", [])),
            "model_call_stats": list(getattr(self.llm, "call_stats", [])),
            "agent_tool_calls": sum(t["source"] == "agent" for t in trace),
            "agent_tool_errors": sum(t["source"] == "agent" and bool(t["error"]) for t in trace),
            "agent_calls_repaired": sum(t["source"] == "agent" and t.get("repaired", False) for t in trace),
        }


# ---------------------------------------------------------------- helpers
def build_default(dataset="HI-Small", model=None, root=".", num_gpu=None, num_ctx=None):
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
    return Investigator(OllamaClient(model or DEFAULT_MODEL, num_gpu=num_gpu, num_ctx=num_ctx), tools)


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
    print("What the checks found (worked out by code):")
    for line in result.get("evidence_summary", []):
        print(f"  - {line}")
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
          + ("  (standard plan added)" if result["fallback_used"] else "")
          + (f"  (code also ran: {', '.join(result['auto_checks'])})" if result.get("auto_checks") else ""))
    if result.get("model_call_seconds"):
        print(f"Model calls: {len(result['model_call_seconds'])}, seconds each: "
              f"{result['model_call_seconds']}")
    stats = [c for c in result.get("model_call_stats", []) if c.get("output_tokens_per_s")]
    if stats:
        print("Tokens per call (prompt -> output): "
              + ", ".join(f"{c['prompt_tokens']}->{c['output_tokens']}" for c in stats))
        avg = lambda key: round(sum(c[key] or 0 for c in stats) / len(stats), 1)
        print(f"Average speed: prompt {avg('prompt_tokens_per_s')} tokens/s, "
              f"output {avg('output_tokens_per_s')} tokens/s")
        capped = sum(bool(c.get("hit_token_limit")) for c in stats)
        if capped:
            print(f"{capped} model call(s) were cut off at the output cap (the model was writing too much)")
    if result.get("agent_tool_calls"):
        print(f"Agent tool calls: {result['agent_tool_calls']} "
              f"({result['agent_tool_errors']} failed, {result['agent_calls_repaired']} repaired)")
    print(f"Fact check: {'PASSED' if fc['grounded'] else 'ISSUES FOUND'} - "
          f"{fc['cited_txn_ids']} transaction IDs and {fc['amounts_checked']} amounts checked")
    for key in ["unknown_txn_ids", "unknown_accounts", "unsupported_amounts"]:
        if fc[key]:
            print(f"  {key}: {fc[key]}")
    cc = result.get("consistency_check")
    if cc:
        print(f"Consistency check: {'PASSED' if cc['consistent'] else 'CONTRADICTIONS FOUND'} - "
              f"checked {', '.join(cc['checks_run'])}")
        for issue in cc["issues"]:
            print(f"  - {issue}")


def main():
    parser = argparse.ArgumentParser(description="Run the AI investigation agent on one alert.")
    parser.add_argument("--alert", default="ALERT-000001")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--model", default=None)
    parser.add_argument("--num-gpu", type=int, default=None,
                        help="Model layers to put on the GPU (99 = all). Default: let Ollama decide.")
    parser.add_argument("--num-ctx", type=int, default=None,
                        help="Context size in tokens (default 8192, or AGENT_NUM_CTX if set).")
    args = parser.parse_args()

    agent = build_default(args.dataset, args.model, num_gpu=args.num_gpu, num_ctx=args.num_ctx)
    ok, msg = agent.llm.is_available()
    print(msg)
    if not ok:
        return
    result = agent.investigate(args.alert)
    print_result(result)
    print(f"\nSaved {save_result(result, args.dataset)}")


if __name__ == "__main__":
    main()