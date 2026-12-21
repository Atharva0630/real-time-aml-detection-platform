import json

import pandas as pd
import pytest

from src.agent.investigator import Investigator, consistency_check, fact_check
from src.agent.tools import TOOL_NAMES, InvestigationTools, normalize_tool_call

T = pd.Timestamp("2022-09-09 12:00")


def edges_df():
    rows = [  # (id, from, to, hours before alert, amount)
        ("HI-Small-000000001", "10_AAAAAA", "20_BBBBBB", 0, 9000.0),       # the alerted payment
        ("HI-Small-000000002", "20_BBBBBB", "10_AAAAAA", 5, 3000.0),       # loop back
        ("HI-Small-000000003", "70_CCCCCC", "10_AAAAAA", 2, 8800.0),       # money in shortly before
        ("HI-Small-000000004", "10_AAAAAA", "80_DDDDDD", 30, 50.0),
        ("HI-Small-000000005", "20_BBBBBB", "90_EEEEEE", 10, 400.0),
        ("HI-Small-000000006", "10_AAAAAA", "20_BBBBBB", -5, 999.0),       # AFTER the alert
    ]
    return pd.DataFrame([{"txn_id": i, "timestamp": T - pd.Timedelta(hours=h),
                          "from_account_id": f, "to_account_id": to, "amount_usd": a,
                          "payment_format": "ACH", "is_laundering": 1} for i, f, to, h, a in rows])


def alerts_df():
    return pd.DataFrame([
        {"alert_id": "ALERT-000001", "txn_id": "HI-Small-000000001", "timestamp": T,
         "from_account_id": "10_AAAAAA", "to_account_id": "20_BBBBBB", "amount_usd": 9000.0,
         "payment_format": "ACH", "risk_score": 99.99, "risk_tier": "High",
         "est_probability": 0.72, "reason_1": "First payment between these two accounts",
         "reason_1_impact": 0.7, "payment_format_impact": 2.9},
        {"alert_id": "ALERT-000002", "txn_id": "HI-Small-000000002",
         "timestamp": T - pd.Timedelta(hours=5), "from_account_id": "20_BBBBBB",
         "to_account_id": "10_AAAAAA", "amount_usd": 3000.0, "payment_format": "ACH",
         "risk_score": 99.5, "risk_tier": "Medium", "est_probability": 0.05},
    ])


def make_tools(edges=None):
    edges = edges_df() if edges is None else edges
    loader = lambda accounts: edges[edges["from_account_id"].isin(accounts)
                                    | edges["to_account_id"].isin(accounts)]
    tools = InvestigationTools(alerts_df(), loader)
    tools.set_alert("ALERT-000001")
    return tools


def weak_tools():
    """Like ALERT-000001 in the real data: a small inflow 20 hours earlier and no loop."""
    rows = [("HI-Small-000000001", "10_AAAAAA", "20_BBBBBB", 0, 9000.0),
            ("HI-Small-000000011", "30_GGGGGG", "10_AAAAAA", 20, 1000.0)]
    edges = pd.DataFrame([{"txn_id": i, "timestamp": T - pd.Timedelta(hours=h),
                           "from_account_id": f, "to_account_id": to, "amount_usd": a,
                           "payment_format": "ACH"} for i, f, to, h, a in rows])
    return make_tools(edges)


# ---------------------------------------------------------------- tools
def test_tools_never_see_future_or_labels():
    tools = make_tools()
    act = tools.call("get_account_activity", {"account_id": "10_AAAAAA", "hours": 72})
    ids = {t["txn_id"] for t in act["largest_transactions"]}
    assert "HI-Small-000000006" not in ids                     # after the alert
    assert "is_laundering" not in json.dumps(act)
    assert act["payments_in"]["count"] == 2 and act["payments_out"]["count"] == 2


def test_money_loop_detected():
    loop = make_tools().call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    assert loop["direct_loop"] is True
    assert loop["direct_b_to_a"][0]["txn_id"] == "HI-Small-000000002"


def test_pass_through_detected():
    pt = make_tools().call("check_pass_through", {"account_id": "10_AAAAAA", "hours": 24})
    assert pt["received_usd"] == pytest.approx(11800.0)
    assert pt["paid_out_after_receiving_usd"] == pytest.approx(9000.0)
    assert pt["minutes_from_first_in_to_first_out"] == pytest.approx(300.0)
    assert pt["received_as_share_of_alert_amount"] == pytest.approx(11800 / 9000, abs=0.001)


def test_related_alerts_only_earlier():
    rel = make_tools().call("get_related_alerts", {"account_id": "10_AAAAAA"})
    assert rel["earlier_alerts"] == 1 and rel["alerts"][0]["alert_id"] == "ALERT-000002"


def test_bad_tool_calls_return_errors_not_crashes():
    tools = make_tools()
    assert "error" in tools.call("delete_everything", {})
    assert "error" in tools.call("get_counterparties", {"wrong_arg": 1})
    assert "error" in tools.call("get_counterparties", "{not json")
    assert "error" not in tools.call("get_counterparties", '{"account_id": "10_AAAAAA"}')


# ---------------------------------------------------------------- fact check
def test_fact_check_flags_invented_ids_and_amounts():
    tools = make_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    good = {"summary": "Sender paid $9,000 to 20_BBBBBB, who paid $3,000 back.",
            "patterns": [{"pattern": "loop", "explanation": "x",
                          "evidence_txn_ids": ["HI-Small-000000001", "HI-Small-000000002"]}],
            "key_facts": [], "mitigating_factors": [], "recommendation": "escalate",
            "confidence": "high"}
    assert fact_check(good, tools)["grounded"]
    bad = dict(good, summary="Sender paid $55,555 to 99_FFFFFF in HI-Small-000999999.")
    fc = fact_check(bad, tools)
    assert not fc["grounded"]
    assert fc["unknown_txn_ids"] == ["HI-Small-000999999"]
    assert fc["unknown_accounts"] == ["99_FFFFFF"]
    assert fc["unsupported_amounts"] == [55555.0]


# ---------------------------------------------------------------- agent loop
REPORT = {"summary": "Money moved in a loop: $9,000 out and $3,000 back.",
          "patterns": [{"pattern": "Loop", "explanation": "B paid A back",
                        "evidence_txn_ids": ["HI-Small-000000002"]}],
          "mitigating_factors": [], "recommendation": "escalate", "confidence": "medium",
          "key_facts": [{"fact": "Alerted payment", "txn_id": "HI-Small-000000001"}]}


class ScriptedLLM:
    """Plays back a fixed list of replies, like a model would."""
    model = "fake"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools=None, format=None):
        self.calls.append({"tools": bool(tools), "format": format is not None,
                           "n_messages": len(messages)})
        return self.replies.pop(0)


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def test_agent_uses_tools_then_reports():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [call("get_alert_details")]},
        {"content": "", "tool_calls": [call("check_money_loop", account_a="10_AAAAAA",
                                            account_b="20_BBBBBB"),
                                       call("check_pass_through", account_id="10_AAAAAA")]},
        {"content": "done", "tool_calls": []},
        {"content": json.dumps(REPORT), "tool_calls": []},
    ])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["fallback_used"] is False
    assert result["tools_used"] == ["check_money_loop", "check_pass_through", "get_alert_details"]
    assert "recommendation" not in result["report"]            # the analyst decides, not the agent
    assert result["fact_check"]["grounded"]
    assert llm.calls[-1]["format"] is True                     # final turn uses the JSON schema


def test_agent_falls_back_to_standard_plan_when_model_skips_tools():
    llm = ScriptedLLM([{"content": "Looks fine.", "tool_calls": []},
                       {"content": json.dumps(REPORT), "tool_calls": []}])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["fallback_used"] is True
    assert {"get_alert_details", "check_money_loop", "check_pass_through"} <= set(result["tools_used"])
    assert [t["source"] for t in result["trace"]][0] == "prefetch"      # alert details, fetched by code
    assert all(t["source"] == "standard_plan" for t in result["trace"][1:])


def test_agent_survives_invalid_json_and_drops_a_recommendation():
    llm = ScriptedLLM([{"content": "", "tool_calls": [call("get_alert_details"),
                                                     call("get_counterparties", account_id="10_AAAAAA"),
                                                     call("check_pass_through", account_id="10_AAAAAA")]},
                       {"content": "", "tool_calls": []},
                       {"content": "not json", "tool_calls": []},
                       {"content": json.dumps(dict(REPORT, recommendation="arrest")), "tool_calls": []}])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert "recommendation" not in result["report"] and "confidence" not in result["report"]
    assert result["report"]["summary"] == REPORT["summary"]


def test_agent_stops_after_max_steps():
    looping = [{"content": "", "tool_calls": [call("get_alert_details")]}] * 3
    llm = ScriptedLLM(looping + [{"content": json.dumps(REPORT), "tool_calls": []}])
    result = Investigator(llm, make_tools(), max_steps=3).investigate("ALERT-000001")
    assert len([t for t in result["trace"] if t["source"] == "agent"]) == 3


def test_tool_names_match_schemas():
    tools = make_tools()
    for name in TOOL_NAMES:
        assert hasattr(tools, name)


def test_evaluation_summary():
    from src.agent.evaluate_agent import sample_alerts, summarise
    alerts = pd.DataFrame({"alert_id": [f"A{i}" for i in range(20)], "risk_tier": "High",
                           "is_laundering": [1] * 10 + [0] * 10})
    s = sample_alerts(alerts, 6)
    assert len(s) == 6 and s["is_laundering"].sum() == 3
    rows = [{"is_laundering": 1, "recommendation": "escalate", "grounded": True,
             "fallback_used": False, "seconds": 10},
            {"is_laundering": 0, "recommendation": "close", "grounded": False,
             "fallback_used": True, "seconds": 20}]
    out = summarise(rows)
    assert out["escalate_rate_laundering_%"] == 100 and out["close_rate_not_laundering_%"] == 100
    assert out["fact_check_pass_%"] == 50 and out["avg_seconds"] == 15

# ---------------------------------------------------------------- verdicts worked out in code
def test_money_loop_verdict_in_plain_words():
    tools = make_tools()
    loop = tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    assert loop["verdict"].startswith("LOOP FOUND")
    none = tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "80_DDDDDD"})
    assert none["verdict"].startswith("NO LOOP") and none["direct_loop"] is False


def test_pass_through_verdict_strong_weak_and_none():
    strong = make_tools().call("check_pass_through", {"account_id": "10_AAAAAA"})
    assert strong["strength"] == "strong" and strong["hours_from_first_in_to_first_out"] == 5.0
    assert strong["verdict"].startswith("STRONG PASS-THROUGH")

    weak = weak_tools().call("check_pass_through", {"account_id": "10_AAAAAA"})
    assert weak["strength"] == "weak" and weak["hours_from_first_in_to_first_out"] == 20.0
    assert "11% of the alert amount" in weak["verdict"] and "20.0 hours passed" in weak["verdict"]
    assert weak["alert_amount_usd"] == 9000.0

    none = make_tools().call("check_pass_through", {"account_id": "20_BBBBBB"})
    assert none["strength"] == "none"                          # received, but paid nothing out after


def test_fact_check_reads_usd_amounts():
    tools = weak_tools()
    tools.call("check_pass_through", {"account_id": "10_AAAAAA"})
    report = {"summary": "Received 1,000.00 USD before paying USD 9,000 out; also 55,555 USD.",
              "patterns": [], "mitigating_factors": [], "key_facts": []}
    fc = fact_check(report, tools)
    assert fc["amounts_checked"] == 3                          # the old check found 0 of these
    assert fc["unsupported_amounts"] == [55555.0]


# ---------------------------------------------------------------- consistency check
def test_consistency_flags_missed_loop_and_weak_recommendation():
    tools = make_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    report = {"summary": "No money loop found between the two accounts.", "patterns": [],
              "mitigating_factors": [], "recommendation": "monitor", "key_facts": []}
    cc = consistency_check(report, tools)
    assert not cc["consistent"]
    assert any("no money loop" in i for i in cc["issues"])
    assert any("recommends MONITOR" in i for i in cc["issues"])


def test_consistency_flags_the_alert_000001_mistakes():
    tools = weak_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    tools.call("check_pass_through", {"account_id": "10_AAAAAA"})
    report = {"summary": "This shows a strong pass-through pattern.",
              "patterns": [{"pattern": "pass-through", "explanation": "x", "evidence_txn_ids": []}],
              "mitigating_factors": ["Small inflow (1000.00 USD) vs the alert amount (10,435,189.17 USD)",
                                     "The inflow happened more than 24 hours ago (1200 minutes)"],
              "recommendation": "monitor", "key_facts": []}
    issues = " | ".join(consistency_check(report, tools)["issues"])
    assert "calls the pass-through strong" in issues
    assert "alert amount as $10,435,189.17" in issues
    assert "more than 24 hours" in issues


def test_consistency_passes_a_correct_report():
    tools = make_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    tools.call("check_pass_through", {"account_id": "10_AAAAAA"})
    cc = consistency_check(dict(REPORT), tools)
    assert cc["consistent"], cc["issues"]
    assert cc["checks_run"] == ["alert_amount", "mitigating_factors", "money_loop", "pass_through"]


class RecordingLLM(ScriptedLLM):
    def chat(self, messages, tools=None, format=None):
        self.last_messages = [dict(m) for m in messages]
        return super().chat(messages, tools, format)


def test_agent_runs_missing_checks_and_restates_verdicts():
    llm = RecordingLLM([
        {"content": "", "tool_calls": [call("get_alert_details"),
                                       call("get_account_activity", account_id="10_AAAAAA"),
                                       call("get_counterparties", account_id="20_BBBBBB")]},
        {"content": "done", "tool_calls": []},
        {"content": json.dumps(REPORT), "tool_calls": []},
    ])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["fallback_used"] is False
    assert result["auto_checks"] == ["check_money_loop", "check_pass_through"]
    assert {t["source"] for t in result["trace"]} == {"prefetch", "agent", "auto_check"}
    final_prompt = llm.last_messages[-1]["content"]
    assert "LOOP FOUND" in final_prompt and "STRONG PASS-THROUGH" in final_prompt
    assert "Alert amount: $9,000.00" in final_prompt
    assert result["consistency_check"]["consistent"]


def test_evaluation_counts_consistency():
    from src.agent.evaluate_agent import summarise
    rows = [{"is_laundering": 1, "recommendation": "escalate", "grounded": True, "consistent": True,
             "fallback_used": False, "seconds": 10},
            {"is_laundering": 0, "recommendation": "monitor", "grounded": True, "consistent": False,
             "fallback_used": False, "seconds": 20}]
    assert summarise(rows)["consistency_pass_%"] == 50


def test_dashboard_message_shows_contradictions():
    from app.agent_view import fact_check_message
    fc = {"grounded": True, "cited_txn_ids": 2, "amounts_checked": 3}
    assert fact_check_message(fc)[0] == "success"              # old saved reports still work
    level, text = fact_check_message(fc, {"consistent": False, "issues": ["Loop missed."]})
    assert level == "warning" and "Loop missed." in text


# ---------------------------------------------------------------- garbled tool calls
def test_normalize_unwraps_nested_calls_like_qwen_produced():
    # exactly what qwen3:4b sent on ALERT-000001
    name, args, fixed = normalize_tool_call(
        "get_alert_details", {"function": "get_account_activity",
                              "arguments": {"account_id": "222_811D80C30", "hours": 72}})
    assert (name, args, fixed) == ("get_account_activity", {"account_id": "222_811D80C30", "hours": 72}, True)

    name, args, fixed = normalize_tool_call(
        "check_money_loop", {"function": "check_money_loop",
                             "arguments": {"receiver": "118_811B6E170", "sender": "222_811D80C30"}})
    assert args == {"account_a": "222_811D80C30", "account_b": "118_811B6E170"} and fixed

    _, args, _ = normalize_tool_call("check_money_loop", {"receiver_account": "B_1", "sender_account": "A_1"})
    assert args == {"account_a": "A_1", "account_b": "B_1"}


def test_normalize_leaves_good_calls_alone():
    assert normalize_tool_call("get_counterparties", {"account_id": "10_AAAAAA"}) == \
        ("get_counterparties", {"account_id": "10_AAAAAA"}, False)
    assert normalize_tool_call("get_alert_details", {}) == ("get_alert_details", {}, False)
    assert normalize_tool_call("get_alert_details", '{"function": "get_alert_details"}')[1] == {}


def test_placeholder_account_ids_are_rejected_with_a_hint():
    out = make_tools().call("get_account_activity", {"account_id": "...", "hours": 72})
    assert "not an account ID" in out["error"] and "10_AAAAAA" in out["error"]
    out = make_tools().call("check_money_loop", {"account_a": "10_AAAAAA"})
    assert '"account_b": "20_BBBBBB"' in out["error"]          # shows a correct example call


def test_agent_repairs_garbled_calls():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [call("get_alert_details")]},
        {"content": "", "tool_calls": [
            {"function": {"name": "check_money_loop", "arguments": {
                "function": "check_money_loop",
                "arguments": {"sender": "10_AAAAAA", "receiver": "20_BBBBBB"}}}},
            call("check_pass_through", account="10_AAAAAA")]},
        {"content": "done", "tool_calls": []},
        {"content": json.dumps(REPORT), "tool_calls": []},
    ])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["agent_tool_errors"] == 0 and result["agent_calls_repaired"] == 2
    assert result["fallback_used"] is False and result["auto_checks"] == []


def test_agent_gives_up_after_two_failed_rounds():
    hopeless = {"content": "", "tool_calls": [call("get_account_activity", account_id="...")]}
    llm = ScriptedLLM([{"content": "", "tool_calls": [call("get_alert_details")]},
                       hopeless, hopeless,                      # two rounds where every call fails
                       {"content": json.dumps(REPORT), "tool_calls": []}])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")   # max_steps is 6
    assert len(llm.calls) == 4                                  # 1 good + 2 failed rounds + report
    assert result["fallback_used"] is True and result["agent_tool_errors"] == 2


def test_first_message_names_the_accounts():
    llm = RecordingLLM([{"content": "", "tool_calls": []}, {"content": json.dumps(REPORT), "tool_calls": []}])
    llm.first = None
    original = llm.chat

    def chat(messages, tools=None, format=None):
        llm.first = llm.first or messages[1]["content"]
        return original(messages, tools, format)
    llm.chat = chat
    Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert "sender is 10_AAAAAA" in llm.first and "receiver is 20_BBBBBB" in llm.first


def test_model_prose_is_not_sent_back_and_evidence_ids_deduplicated():
    llm = RecordingLLM([
        {"content": "A very long essay. " * 200, "tool_calls": [call("get_alert_details")]},
        {"content": "DONE", "tool_calls": []},
        {"content": json.dumps(dict(REPORT, patterns=[dict(REPORT["patterns"][0],
                     evidence_txn_ids=["HI-Small-000000002", "HI-Small-000000002"])])), "tool_calls": []},
    ])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assistant_turns = [m for m in llm.last_messages if m["role"] == "assistant"]
    assert assistant_turns and all(m["content"] == "" for m in assistant_turns)
    assert result["report"]["patterns"][0]["evidence_txn_ids"] == ["HI-Small-000000002"]


def test_alert_details_are_prefetched_into_the_first_message():
    llm = RecordingLLM([{"content": "DONE", "tool_calls": []}, {"content": json.dumps(REPORT), "tool_calls": []}])
    seen = []
    original = llm.chat
    llm.chat = lambda messages, tools=None, format=None: (seen.append(messages[1]["content"]),
                                                          original(messages, tools, format))[1]
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["trace"][0] == {"step": 1, "tool": "get_alert_details", "arguments": {},
                                  "source": "prefetch", "error": None, "repaired": False}
    assert '"risk_tier":"High"' in seen[0] and "HI-Small-000000001" in seen[0]


def test_consistency_flags_bad_mitigating_factors():
    # the two weak mitigating factors qwen3:4b-instruct wrote on ALERT-000001
    tools = make_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    report = dict(REPORT, mitigating_factors=[
        "The receiver has many counterparties and diverse payment formats, indicating normal activity.",
        "The loop involves a direct and indirect flow, but the amounts are not unusually large."])
    issues = " | ".join(consistency_check(report, tools)["issues"])
    assert "Unsupported mitigating factor" in issues and "indicating normal activity" in issues
    assert "mentions the money loop" in issues
    ok = dict(REPORT, mitigating_factors=["No earlier alerts involve the sender."])
    assert consistency_check(ok, tools)["consistent"]


# ---------------------------------------------------------------- false alarms seen in the first evaluation run
def test_pattern_titled_no_loop_is_not_a_loop_claim():
    # ALERT-000154, 000332 and 000715: the model listed "No money loop" under patterns
    tools = weak_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    report = {"summary": "One payment, nothing came back.", "mitigating_factors": [],
              "recommendation": "monitor", "key_facts": []}
    for title in ["No money loop", "No pass-through or loop"]:
        absent = dict(report, patterns=[{"pattern": title, "explanation": "x", "evidence_txn_ids": []}])
        cc = consistency_check(absent, tools)
        assert cc["consistent"], cc["issues"]
    wrong = dict(report, patterns=[{"pattern": "Money loop", "explanation": "x", "evidence_txn_ids": []}])
    assert not consistency_check(wrong, tools)["consistent"]


def test_no_loop_title_is_flagged_when_a_loop_exists():
    tools = make_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    report = dict(REPORT, summary="One payment.", patterns=[
        {"pattern": "No pass-through or loop", "explanation": "x", "evidence_txn_ids": []}])
    assert not consistency_check(report, tools)["consistent"]


def test_pass_through_claims_are_matched_to_the_right_account():
    # ALERT-000598: weak for the sender, strong for the receiver, and the report said exactly that
    tools = weak_tools()
    tools.findings["pass_through"] = {
        "10_AAAAAA": {"strength": "weak", "hours_from_first_in_to_first_out": 22.4},
        "20_BBBBBB": {"strength": "strong", "hours_from_first_in_to_first_out": 2.5}}
    report = {"summary": "Worth a look.", "mitigating_factors": [], "key_facts": [],
              "recommendation": "escalate"}
    right = dict(report, patterns=[{"pattern": "Strong pass-through", "evidence_txn_ids": [],
                                    "explanation": "The receiver paid out within 2.5 hours of receiving money."}])
    cc = consistency_check(right, tools)
    assert cc["consistent"], cc["issues"]
    wrong = dict(report, patterns=[{"pattern": "Strong pass-through", "evidence_txn_ids": [],
                                    "explanation": "The sender paid out within 2.5 hours of receiving money."}])
    issues = " | ".join(consistency_check(wrong, tools)["issues"])
    assert "calls the pass-through strong" in issues and "within 2.5 hours" in issues


# ---------------------------------------------------------------- false alarms seen in the 20-alert evaluation
def fact_report(**changes):
    return dict({"summary": "One payment.", "patterns": [], "mitigating_factors": [],
                 "key_facts": [], "recommendation": "monitor"}, **changes)


def test_fact_check_accepts_none_and_several_ids_in_one_field():
    tools = make_tools()
    tools.call("check_money_loop", {"account_a": "10_AAAAAA", "account_b": "20_BBBBBB"})
    fc = fact_check(fact_report(key_facts=[
        {"fact": "No alerts.", "txn_id": "none"},
        {"fact": "Both.", "txn_id": "HI-Small-000000001, HI-Small-000000002"}]), tools)
    assert fc["grounded"] and fc["cited_txn_ids"] == 2
    fc = fact_check(fact_report(key_facts=[
        {"fact": "x", "txn_id": "HI-Small-000000001, HI-Small-000999999"},
        {"fact": "y", "txn_id": "made-up"}]), tools)
    assert fc["unknown_txn_ids"] == ["HI-Small-000999999", "made-up"]


def test_fact_check_reads_millions():
    tools = make_tools()
    tools._record_amount(180_401_520.45)
    assert fact_check(fact_report(summary="It received $180 million by cheque."), tools)["grounded"]
    assert fact_check(fact_report(summary="It received $250 million by cheque."),
                      tools)["unsupported_amounts"] == [250e6]


def test_fact_check_accepts_a_correct_total_only():
    tools = make_tools()
    tools.call("check_pass_through", {"account_id": "10_AAAAAA"})        # sees 3,000 and 8,800
    tools.seen_amounts = [a for a in tools.seen_amounts if a != 11800.0]
    right = "It received $3,000 and $8,800, totaling $11,800."
    wrong = "It received $3,000 and $8,800, totaling $12,900."
    assert fact_check(fact_report(summary=right), tools)["grounded"]
    assert fact_check(fact_report(summary=wrong), tools)["unsupported_amounts"] == [12900.0]


def test_saying_it_is_not_strong_is_not_a_strong_claim():
    tools = weak_tools()
    tools.call("check_pass_through", {"account_id": "10_AAAAAA"})
    for text in ["Paid out 20 hours later, which is longer than the 6-hour threshold for strong pass-through.",
                 "Only 11% came in, which is insufficient for a strong pass-through signal.",
                 "The gap was too long to constitute a strong pass-through.",
                 "A cheque came in, which is not a typical laundering pattern."]:
        cc = consistency_check(fact_report(mitigating_factors=[text]), tools)
        assert cc["consistent"], cc["issues"]
    for text in ["This is a strong pass-through.", "There is no loop, but a strong pass-through exists."]:
        assert not consistency_check(fact_report(summary=text), tools)["consistent"]


# ---------------------------------------------------------------- the rule behind the recommendations
def test_code_rule_and_signal_comparison():
    from src.agent.evaluate_agent import code_rule, compare_signals, rule_signals
    assert code_rule({"evidence_summary": ["Alert amount: $1.", "LOOP FOUND: x"]}) == "escalate"
    assert code_rule({"evidence_summary": ["NO LOOP: x", "WEAK PASS-THROUGH: y"]}) == "monitor"
    alerts = alerts_df().assign(is_laundering=[1, 0], model_score=[0.9, 0.8])
    edges = edges_df()
    loader = lambda accounts: edges[edges["from_account_id"].isin(accounts)
                                    | edges["to_account_id"].isin(accounts)]
    signals = rule_signals(alerts, loader)
    assert signals["money_loop"].tolist() == [True, False]       # at the earlier alert, no loop yet
    row = compare_signals(alerts, signals).iloc[0]
    assert row["alerts_flagged"] == 1 and row["laundering_if_flagged_%"] == 100.0
    assert row["laundering_if_not_flagged_%"] == 0.0 and row["same_number_by_risk_score_%"] == 100.0


# ---------------------------------------------------------------- evidence only, no recommendation
def test_mistyped_account_is_an_error_not_a_finding():
    # in the evaluation the model typed 15_80442C4990 for 15_80442C490 and was told
    # the account "received no money"
    tools = make_tools()
    for name, args in [("check_pass_through", {"account_id": "10_AAAAAAA"}),
                       ("get_counterparties", {"account_id": "10_AAAAAAA"}),
                       ("check_money_loop", {"account_a": "10_AAAAAAA", "account_b": "20_BBBBBB"})]:
        error = tools.call(name, args)["error"]
        assert "No account '10_AAAAAAA'" in error and "10_AAAAAA " in error
    assert tools.findings == {"money_loop": {}, "pass_through": {}}


def test_consistency_flags_advice_in_new_reports_only():
    tools = weak_tools()
    new = {"summary": "This alert should be escalated.", "patterns": [], "mitigating_factors": [],
           "key_facts": []}
    assert "analyst's decision" in " ".join(consistency_check(new, tools)["issues"])
    assert consistency_check(dict(new, recommendation="escalate"), tools)["consistent"]
    assert consistency_check(dict(new, summary="One payment."), tools)["consistent"]


def test_evaluation_works_without_recommendations():
    from src.agent.evaluate_agent import eval_row, file_prefix, print_row, summarise
    result = {"alert_id": "ALERT-000001", "report": {"summary": "x"}, "fact_check": {"grounded": True},
              "consistency_check": {"consistent": False, "issues": ["y"]}, "fallback_used": False,
              "agent_tool_calls": 4, "agent_tool_errors": 1, "tools_used": ["a"], "seconds": 10}
    row = eval_row(result, 1)
    print_row(1, 1, row)
    out = summarise([row])
    assert not any("escalate" in k or "rule" in k for k in out)
    assert out["fact_check_pass_%"] == 100 and out["consistency_pass_%"] == 0
    assert out["agent_tool_call_failure_%"] == 25
    assert row["matches_code_rule"] is None                    # nothing to compare, so left blank
    assert file_prefix("HI-Small", 42) == "hi_small" and file_prefix("HI-Small", 7) == "hi_small_seed7"


def test_dashboard_shows_code_verdicts_and_escapes_dollars():
    from app.agent_view import case_note, check_verdicts, md
    result = {"model": "m", "report": {"summary": "Paid $5."}, "fact_check": {"grounded": True},
              "evidence_summary": ["Alert amount: $5.", "NO LOOP: none.", "STRONG PASS-THROUGH: $9."]}
    assert check_verdicts(result) == [("○", "NO LOOP: none."), ("●", "STRONG PASS-THROUGH: $9.")]
    assert "STRONG PASS-THROUGH" in case_note(result) and "Suggests" not in case_note(result)
    assert md("$5 and $9") == "\\$5 and \\$9"
    old = {"report": {"summary": "x", "recommendation": "monitor"}, "fact_check": {"grounded": True}}
    assert check_verdicts(old) == [] and "x" in case_note(old)


def test_absent_patterns_are_not_listed_as_found():
    # 11 of the 20 reports in the second evaluation listed "No money loop" or similar as a pattern
    report = dict(REPORT, patterns=REPORT["patterns"] + [
        {"pattern": "No pass-through", "explanation": "x", "evidence_txn_ids": []}])
    llm = ScriptedLLM([{"content": "DONE", "tool_calls": []},
                       {"content": json.dumps(report), "tool_calls": []}])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert [p["pattern"] for p in result["report"]["patterns"]] == ["Loop"]
