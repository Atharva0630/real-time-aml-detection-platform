import pandas as pd
import pytest

from app import data as d


def sample_alerts():
    return pd.DataFrame({
        "alert_id": ["ALERT-000001", "ALERT-000002", "ALERT-000003", "ALERT-000004"],
        "txn_id": ["T1", "T2", "T3", "T4"],
        "timestamp": pd.to_datetime(["2022-09-09 01:00", "2022-09-09 05:00",
                                     "2022-09-10 02:00", "2022-09-10 03:00"]),
        "from_account_id": ["10_AAA", "20_BBB", "10_AAA", "30_CCC"],
        "to_account_id": ["20_BBB", "40_DDD", "50_EEE", "60_FFF"],
        "payment_format": ["ACH", "ACH", "Cheque", "ACH"],
        "amount_usd": [9000.0, 500.0, 1200.0, 70.0],
        "risk_score": [100.0, 99.95, 99.5, 99.1],
        "risk_tier": ["High", "High", "Medium", "Medium"],
        "est_probability": [0.95, 0.7, 0.05, 0.02],
        "status": "New",
        "reason_1": ["First payment between these two accounts", "Amount of $500",
                     "Made on a Saturday", "Amount of $70"],
        "reason_1_feature": ["is_new_counterparty", "log_amount_usd", "day_of_week", "log_amount_usd"],
        "reason_1_impact": [0.7, 0.5, 0.2, 0.1],
        "reason_2": ["Amount of $9,000", None, None, None],
        "reason_2_feature": ["log_amount_usd", None, None, None],
        "reason_2_impact": [0.5, None, None, None],
        "is_laundering": [1, 1, 0, 0],
    })


def test_filter_by_tier_format_and_score():
    a = sample_alerts()
    assert list(d.filter_alerts(a, tiers=["High"])["alert_id"]) == ["ALERT-000001", "ALERT-000002"]
    assert list(d.filter_alerts(a, formats=["Cheque"])["alert_id"]) == ["ALERT-000003"]
    assert len(d.filter_alerts(a, min_risk=99.9)) == 2


def test_filter_by_date_range_is_inclusive():
    a = sample_alerts()
    out = d.filter_alerts(a, date_range=(pd.Timestamp("2022-09-10").date(),
                                         pd.Timestamp("2022-09-10").date()))
    assert list(out["alert_id"]) == ["ALERT-000003", "ALERT-000004"]


def test_filter_by_account_search_is_case_insensitive():
    a = sample_alerts()
    out = d.filter_alerts(a, account_query="aaa")
    assert list(out["alert_id"]) == ["ALERT-000001", "ALERT-000003"]


def test_reasons_table_skips_empty():
    a = sample_alerts()
    r = d.reasons_table(a.iloc[0].to_dict())
    assert list(r["reason"]) == ["First payment between these two accounts", "Amount of $9,000"]
    assert d.reasons_table(a.iloc[1].to_dict())["reason"].tolist() == ["Amount of $500"]


def test_related_alerts_share_an_account():
    a = sample_alerts()
    rel = d.related_alerts(a, a.iloc[0])
    assert set(rel["alert_id"]) == {"ALERT-000002", "ALERT-000003"}


def test_overview_kpis():
    a = sample_alerts()
    scored = pd.DataFrame({"x": range(400)})
    k = d.overview_kpis(a, scored)
    assert k["alerts"] == 4 and k["high"] == 2 and k["medium"] == 2
    assert k["share_flagged_%"] == 1.0


def test_alerts_per_day_and_by_format():
    a = sample_alerts()
    per_day = d.alerts_per_day(a)
    assert per_day.loc[pd.Timestamp("2022-09-09").date(), "High"] == 2
    by_fmt = d.alerts_by_format(a)
    assert by_fmt.loc["ACH", "High"] == 2 and by_fmt.loc["Cheque", "Medium"] == 1


def test_calibration_table():
    scored = pd.DataFrame({"est_probability": [0.001, 0.002, 0.5, 0.9],
                           "is_laundering": [0, 0, 1, 1]})
    t = d.calibration_table(scored)
    assert t["transactions"].sum() == 4
    assert t.iloc[-1]["actual_laundering_rate"] == 1.0


def test_load_alerts_from_csv(tmp_path):
    paths = d.output_paths("HI-Small", tmp_path)
    paths["alerts_csv"].parent.mkdir(parents=True)
    sample_alerts().iloc[::-1].to_csv(paths["alerts_csv"], index=False)
    loaded = d.load_alerts(paths)
    assert loaded["risk_score"].is_monotonic_decreasing
    assert str(loaded["timestamp"].dtype).startswith("datetime64")


def test_missing_files_return_none(tmp_path):
    paths = d.output_paths("HI-Small", tmp_path)
    assert d.load_alerts(paths) is None
    assert d.read_optional(paths["risk_tiers"]) is None


# ---------------------------------------------------------------- new features
def sample_edges():
    t = pd.Timestamp("2022-09-09 12:00")
    rows = [
        # (from, to, hours before alert, amount, laundering)
        ("10_AAA", "20_BBB", 0, 9000.0, 1),      # the alerted payment
        ("20_BBB", "10_AAA", 5, 3000.0, 1),      # loop back
        ("70_GGG", "10_AAA", 2, 8000.0, 1),      # money in to sender shortly before
        ("10_AAA", "80_HHH", 30, 50.0, 0),       # sender's other counterparty
        ("20_BBB", "90_III", 10, 400.0, 0),      # receiver's other counterparty
        ("10_AAA", "55_SHR", 20, 100.0, 0),      # shared counterparty
        ("55_SHR", "20_BBB", 15, 100.0, 0),
        ("10_AAA", "20_BBB", -5, 999.0, 0),      # AFTER the alert
    ]
    return pd.DataFrame([{"txn_id": f"T{i}", "timestamp": t - pd.Timedelta(hours=h),
                          "from_account_id": f, "to_account_id": to, "amount_usd": amt,
                          "payment_format": "ACH", "is_laundering": lab}
                         for i, (f, to, h, amt, lab) in enumerate(rows)]), t


def test_ego_network_roles_and_layout():
    edges, t = sample_edges()
    nodes, links = d.ego_network(edges, "10_AAA", "20_BBB", t)
    role = nodes.set_index("account")["role"]
    assert role["10_AAA"] == "Sender" and role["20_BBB"] == "Receiver"
    assert role["55_SHR"] == "Shared counterparty"
    assert role["80_HHH"] == "Sender's counterparty"
    assert role["90_III"] == "Receiver's counterparty"
    pos = nodes.set_index("account")
    assert pos.loc["10_AAA", "x"] < 0 < pos.loc["20_BBB", "x"]


def test_ego_network_flags_alert_pair_and_loops_and_excludes_future():
    edges, t = sample_edges()
    _, links = d.ego_network(edges, "10_AAA", "20_BBB", t)
    pair = links[(links["from_account_id"] == "10_AAA") & (links["to_account_id"] == "20_BBB")].iloc[0]
    assert pair["is_alert_pair"] and pair["loop"]
    assert pair["transactions"] == 1                     # the later payment is excluded
    _, links_all = d.ego_network(edges, "10_AAA", "20_BBB", t, include_after=True)
    pair_all = links_all[(links_all["from_account_id"] == "10_AAA")
                         & (links_all["to_account_id"] == "20_BBB")].iloc[0]
    assert pair_all["transactions"] == 2


def test_ego_network_self_transfer():
    edges, t = sample_edges()
    nodes, _ = d.ego_network(edges, "10_AAA", "10_AAA", t)
    assert nodes.set_index("account").loc["10_AAA", "role"] == "Sender = Receiver"


def test_account_timeline_directions():
    edges, t = sample_edges()
    rows = d.account_timeline(edges, "10_AAA", t, hours_before=24)
    dirs = dict(zip(rows["txn_id"], rows["direction"]))
    assert dirs["T0"] == "Paid out" and dirs["T2"] == "Received"
    assert "T3" not in dirs                                # 30h before: outside the window
    assert "T7" not in dirs                                # after the alert


def test_budget_curve_reaches_full_recall():
    scored = pd.DataFrame({"model_score": [0.9, 0.8, 0.1, 0.05] * 25,
                           "is_laundering": [1, 0, 0, 0] * 25})
    curve = d.budget_curve(scored, max_share=1.0, points=4)
    assert curve["laundering_caught_%"].iloc[0] == 100      # top 25% holds all positives
    assert curve["laundering_caught_%"].is_monotonic_increasing


def test_top_reasons_groups_by_feature():
    a = sample_alerts()
    t = d.top_reasons(a)
    assert t.iloc[0]["reason_1_feature"] == "log_amount_usd" and t.iloc[0]["alerts"] == 2


def test_cases_roundtrip(tmp_path):
    from app import cases
    db = tmp_path / "cases.sqlite"
    a = sample_alerts()
    cases.save_case(db, "ALERT-000002", "In review", "atharva", "checking loop")
    cases.save_case(db, "ALERT-000002", "Escalated", "atharva", "loop confirmed")
    merged = cases.apply_cases(a, cases.load_cases(db))
    row = merged.set_index("alert_id").loc["ALERT-000002"]
    assert row["status"] == "Escalated" and row["note"] == "loop confirmed"
    assert merged.set_index("alert_id").loc["ALERT-000001", "status"] == "New"
    assert len(cases.case_history(db, "ALERT-000002")) == 2
    with pytest.raises(ValueError):
        cases.save_case(db, "ALERT-000001", "Not a status")


def test_chart_specs_are_json_serialisable():
    import json
    from app import charts
    a = sample_alerts()
    edges, t = sample_edges()
    nodes, links = d.ego_network(edges, "10_AAA", "20_BBB", t)
    scored = pd.DataFrame({"model_score": [0.9, 0.1] * 50, "is_laundering": [1, 0] * 50,
                           "est_probability": [0.8, 0.001] * 50})
    specs = [
        charts.alerts_over_time(d.alerts_per_hour(a)),
        charts.tier_by_format(d.alerts_by_format(a)),
        charts.reason_impacts(d.reasons_table(a.iloc[0].to_dict())),
        charts.network(nodes, links, eval_mode=True),
        charts.timeline(d.account_timeline(edges, "10_AAA", t), "T0"),
        charts.budget_curve(d.budget_curve(scored)),
        charts.calibration(d.calibration_table(scored)),
    ]
    for spec in specs:
        json.dumps(spec)                     # must not raise
        assert "layer" in spec or "mark" in spec


def test_top_reasons_use_a_name_for_the_whole_group():
    # one alert's own wording ("9.5 days since...") must not label thousands of alerts
    a = pd.DataFrame({"alert_id": ["A", "B"], "reason_1": ["9.5 days since...", "2 min since..."],
                      "reason_1_feature": ["sender_minutes_since_prev_out"] * 2})
    t = d.top_reasons(a)
    assert t.loc[0, "label"] == "Time since the sender's previous payment" and t.loc[0, "alerts"] == 2


def test_case_database_is_closed_after_use(tmp_path):
    import sqlite3
    from app import cases
    db = tmp_path / "cases.sqlite"
    cases.save_case(db, "ALERT-000001", "In review", "me", "note")
    with cases._connect(db) as conn:
        pass
    with pytest.raises(sqlite3.ProgrammingError):          # closed, so Windows can move the file
        conn.execute("SELECT 1")
    assert cases.load_cases(db).loc[0, "note"] == "note"


# ---------------------------------------------------------------- live stream
def test_live_status():
    from datetime import datetime
    now = datetime(2026, 1, 1, 12, 0, 0)
    stats = {"running": True, "updated_at": "2026-01-01T11:59:58", "waiting": 0, "per_second": 900}
    assert d.live_status({})[0] == "Not started"
    assert d.live_status(stats, now)[0] == "Running"
    assert d.live_status({**stats, "waiting": 80_000}, now) == ("Catching up", "80,000 payments waiting")
    assert d.live_status({**stats, "updated_at": "2026-01-01T11:50:00"}, now)[0] == "No response"
    assert d.live_status({**stats, "running": False}, now)[0] == "Stopped"


def test_format_delay():
    assert [d.format_delay(x) for x in (None, 45.4, 2500, 600_000)] == ["–", "45 ms", "2.5 s", "10 min"]


def test_newest_alerts():
    a = pd.DataFrame({"alert_id": ["A", "B", "C"], "txn_id": ["1", "2", "3"], "risk_tier": ["High", "Medium", "High"],
                      "timestamp": pd.to_datetime(["2022-09-09 01:00", "2022-09-09 03:00", "2022-09-09 02:00"])})
    assert d.newest_alerts(a)["alert_id"].tolist() == ["B", "C", "A"]
    assert d.newest_alerts(a, n=1, high_only=True)["alert_id"].tolist() == ["C"]


def test_live_and_batch_use_different_files():
    paths = d.output_paths("HI-Small", "x")
    assert paths["cases_db"] != paths["live_cases_db"]
    assert d.load_live_alerts(d.output_paths("HI-Small", "does-not-exist")) is None


def test_overview_kpis_with_a_known_total():
    k = d.overview_kpis(sample_alerts(), total=1000)
    assert k["transactions_scored"] == 1000 and k["share_flagged_%"] == round(len(sample_alerts()) / 10, 2)


def test_alert_chart_has_hour_wide_bars_and_no_unused_tier():
    from app import charts
    spec = charts.alerts_over_time(pd.DataFrame({"hour": pd.to_datetime(["2022-09-09 01:00"]),
                                                 "risk_tier": ["High"], "alerts": [3]}))
    assert spec["encoding"]["x"]["timeUnit"] == "yearmonthdatehours"
    assert spec["encoding"]["color"]["scale"]["domain"] == ["High", "Medium"]
