import json

import pandas as pd
import pytest

from src.agent.investigator import Investigator, fact_check
from src.agent.tools import TOOL_NAMES, InvestigationTools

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


def make_tools():
    edges = edges_df()
    loader = lambda accounts: edges[edges["from_account_id"].isin(accounts)
                                    | edges["to_account_id"].isin(accounts)]
    tools = InvestigationTools(alerts_df(), loader)
    tools.set_alert("ALERT-000001")
    return tools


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
    assert result["report"]["recommendation"] == "escalate"
    assert result["fact_check"]["grounded"]
    assert llm.calls[-1]["format"] is True                     # final turn uses the JSON schema


def test_agent_falls_back_to_standard_plan_when_model_skips_tools():
    llm = ScriptedLLM([{"content": "Looks fine.", "tool_calls": []},
                       {"content": json.dumps(REPORT), "tool_calls": []}])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["fallback_used"] is True
    assert {"get_alert_details", "check_money_loop", "check_pass_through"} <= set(result["tools_used"])
    assert all(t["source"] == "standard_plan" for t in result["trace"])


def test_agent_survives_invalid_json_and_bad_recommendation():
    llm = ScriptedLLM([{"content": "", "tool_calls": [call("get_alert_details"),
                                                     call("get_counterparties", account_id="10_AAAAAA"),
                                                     call("check_pass_through", account_id="10_AAAAAA")]},
                       {"content": "", "tool_calls": []},
                       {"content": "not json", "tool_calls": []},
                       {"content": json.dumps(dict(REPORT, recommendation="arrest")), "tool_calls": []}])
    result = Investigator(llm, make_tools()).investigate("ALERT-000001")
    assert result["report"]["recommendation"] == "monitor"     # invalid value replaced safely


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