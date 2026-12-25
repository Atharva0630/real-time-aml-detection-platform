"""
AML Monitoring & Investigation Dashboard (Streamlit).

Run from the project root:
    streamlit run app/dashboard.py

The dashboard is the presentation layer: it reads what the pipeline produced
(via app/data.py) and stores investigators' decisions (via app/cases.py).
It never retrains or rescores anything itself. The page "Import data" (app/import_page.py)
prepares new datasets in their own folders and leaves the published results alone.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import agent_view, charts, data as d, import_page, theme  # noqa: E402
from app.cases import (  # noqa: E402
    OPEN_STATUSES, STATUSES, apply_cases, case_history, load_cases, save_case,
)

DATASET = "HI-Small"
BATCH, LIVE = "Batch pipeline", "Live stream"
PAGES = ["Overview", "Live monitor", "Alert queue", "Investigation", "Model performance", "Import data", "About"]
PAGE_ICON = {"Overview": "dashboard", "Live monitor": "monitoring", "Alert queue": "notifications",
             "Investigation": "search", "Model performance": "analytics",
             "Import data": "upload_file", "About": "info"}

st.set_page_config(page_title="AML Monitoring", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(theme.CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading pipeline outputs…")
def load_outputs(dataset):
    paths = d.output_paths(dataset, PROJECT_ROOT)
    return {
        "paths": paths,
        "alerts": d.load_alerts(paths),
        "scored": d.read_optional(paths["scored"]),
        "risk_tiers": d.read_optional(paths["risk_tiers"]),
        "baseline_summary": d.read_optional(paths["baseline_summary"]),
        "alert_budgets": d.read_optional(paths["alert_budgets"]),
        "per_format": d.read_optional(paths["per_format"]),
        "shap_global": d.read_optional(paths["shap_global"]),
    }


@st.cache_resource(show_spinner="Starting the AI agent…")
def get_agent(model):
    from src.agent.investigator import build_default
    return build_default(DATASET, model, PROJECT_ROOT)


@st.cache_data(show_spinner=False)          # the page shows its own loader
def load_edges(features_dir, accounts):
    return d.load_account_edges(features_dir, accounts)


out = load_outputs(DATASET)
paths = out["paths"]
if out["alerts"] is None:
    st.error("No alerts found. Run the pipeline first:\n\n"
             "`python -m src.scoring.risk_scoring --dataset HI-Small`")
    st.stop()


# ---------------------------------------------------------------- navigation
def go_to(page, alert_id=None, source=None):
    st.session_state["page"] = page
    if alert_id:
        st.session_state["alert_id"] = alert_id
    if source:
        st.session_state["source"] = source


st.session_state.setdefault("page", PAGES[0])
st.session_state.setdefault("source", BATCH)

with st.sidebar:
    st.markdown(theme.brand(), unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed",
                    format_func=lambda p: f":material/{PAGE_ICON[p]}: {p}")
    st.divider()
    source = st.radio("Alerts from", [BATCH, LIVE], key="source",
                      help="Which alerts the overview, the queue and the investigation pages show. "
                           "Decisions are saved separately for each.")
    evaluation_mode = st.toggle(
        "Evaluation mode", value=False,
        help="Shows the true labels from the synthetic dataset. Real investigators would not "
             "see these; use it only to check how the system performs.")
    with st.expander("AI agent settings"):
        from src.agent.llm import DEFAULT_MODEL
        agent_model = st.text_input("Local model (Ollama)", value=DEFAULT_MODEL)
    st.caption(f"Dataset: IBM synthetic AML · {DATASET} · test period")

    live = source == LIVE
    cases_db = paths["live_cases_db"] if live else paths["cases_db"]
    alerts = d.load_live_alerts(paths) if live else out["alerts"]      # live alerts are never cached
    if alerts is None:
        alerts = out["alerts"].iloc[:0]
    alerts = apply_cases(alerts, load_cases(cases_db))
    open_cases = int(alerts["status"].isin(OPEN_STATUSES).sum())
    st.caption(f"Open cases: **{open_cases:,}** of {len(alerts):,}")

if not evaluation_mode:
    alerts = alerts.drop(columns=["is_laundering"], errors="ignore")


def chart(spec):
    # transparent, so the panel behind the chart shows through
    st.vega_lite_chart(spec={"background": "transparent", **spec}, width="stretch")


def panel(name, height="content"):
    """A card for a chart and its title. The name must be unique on the page.

    height="stretch" makes cards that stand side by side equally tall."""
    return st.container(key=f"panel_{name}", height=height)


# ---------------------------------------------------------------- pages
def page_overview():
    st.markdown(theme.header("Overview", "What the model flagged in the monitoring period"),
                unsafe_allow_html=True)
    k = (d.overview_kpis(alerts, total=d.load_live_stats(paths).get("scored")) if live
         else d.overview_kpis(alerts, out["scored"]))
    period = f"{k['period'][0]:%d %b} – {k['period'][1]:%d %b %Y}"
    st.markdown(theme.kpi_cards([
        ("Transactions scored", f"{k['transactions_scored']:,}" if k["transactions_scored"] else "–", period),
        ("Alerts", f"{k['alerts']:,}", f"{k['share_flagged_%']}% of transactions" if k["share_flagged_%"] else ""),
        ("▲ High", f"{k['high']:,}", "top 0.1% — review first"),
        ("◆ Medium", f"{k['medium']:,}", "top 1% — as capacity allows"),
        ("Open cases", f"{k['open_cases']:,}", "New · In review · Escalated"),
    ]), unsafe_allow_html=True)

    with panel("time"):
        st.subheader("Alerts over time")
        chart(charts.alerts_over_time(d.alerts_per_hour(alerts)))

    left, right = st.columns(2, gap="small")
    with left, panel("format", height="stretch"):
        st.subheader("By payment format")
        chart(charts.tier_by_format(d.alerts_by_format(alerts)))
    with right, panel("reasons", height="stretch"):
        st.subheader("Most common top reason")
        reasons = d.top_reasons(alerts)
        if not reasons.empty:
            chart(charts.horizontal_bars(reasons, "label", "alerts", title="Alerts"))

    status_counts = (alerts["status"].value_counts().reindex(STATUSES, fill_value=0)
                     .rename_axis("status").reset_index(name="alerts"))
    with panel("cases"):
        st.subheader("Case status")
        chart(charts.horizontal_bars(status_counts, "status", "alerts", title="Alerts"))

    if evaluation_mode and not live and out["risk_tiers"] is not None:
        st.subheader("How the tiers performed (evaluation)")
        st.dataframe(out["risk_tiers"], hide_index=True, width="stretch")


STATUS_COLOR = {"Running": theme.TIER_COLOR["Low"], "Catching up": theme.SERIES[0],
                "No response": theme.TIER_COLOR["High"]}


@st.fragment(run_every=2)
def live_panel():
    """Refreshes by itself every 2 seconds, without reloading the rest of the page."""
    stats = d.load_live_stats(paths)
    found = d.load_live_alerts(paths)
    status, note = d.live_status(stats)
    if found is None or not stats:
        st.info("The live scorer has not run yet. Start Kafka and the scorer first (see the README, "
                "\"Streaming\"):\n\n`python -m src.streaming.stream_scorer`")
        return
    color = STATUS_COLOR.get(status, theme.NEUTRAL)
    clock = pd.Timestamp(stats["payment_time"]) if stats.get("payment_time") else None
    st.markdown(theme.status_badge(status, color, running=status == "Running") +
                f'&nbsp;&nbsp;<span class="muted">{note}</span>', unsafe_allow_html=True)
    st.markdown(theme.kpi_cards([
        ("Payment time", f"{clock:%d %b %H:%M}" if clock is not None else "–", "clock of the replayed payments"),
        ("Payments scored", f"{stats.get('scored', 0):,}", f"{stats.get('per_second') or 0:,} per second"),
        ("▲ High", f"{stats.get('high', 0):,}", "review first"),
        ("◆ Medium", f"{stats.get('medium', 0):,}", "as capacity allows"),
        ("Typical delay", d.format_delay(stats.get("delay_ms_median")), "from Kafka to a finished score"),
        ("Rejected", f"{stats.get('rejected', 0):,}", f"{stats.get('duplicates', 0):,} duplicates ignored"),
    ]), unsafe_allow_html=True)
    if found.empty:
        st.caption("No alerts yet.")
        return

    with panel("live_time"):
        st.subheader("Alerts over time")
        chart(charts.alerts_over_time(d.alerts_per_hour(found)))

    head, switch = st.columns([3, 1])
    head.subheader("Newest alerts")
    high_only = switch.toggle("High tier only", value=True, key="live_high_only")
    newest = d.newest_alerts(found, high_only=high_only)
    view = newest[["alert_id", "risk_tier", "timestamp", "risk_score", "payment_format", "amount_usd",
                   "from_account_id", "to_account_id", "reason_1"]].copy()
    view["risk_tier"] = view["risk_tier"].map(lambda t: f"{theme.TIER_ICON.get(t, '')} {t}")
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "alert_id": st.column_config.TextColumn("Alert", width=130),
        "risk_tier": st.column_config.TextColumn("Tier"),
        "timestamp": st.column_config.DatetimeColumn("Payment time", format="D MMM, HH:mm"),
        "risk_score": st.column_config.NumberColumn("Risk score", format="%.2f"),
        "payment_format": st.column_config.TextColumn("Format"),
        "amount_usd": st.column_config.NumberColumn("Amount (USD)", format="dollar"),
        "from_account_id": st.column_config.TextColumn("From", width=150),
        "to_account_id": st.column_config.TextColumn("To", width=150),
        "reason_1": st.column_config.TextColumn("Top reason", width=330),
    })
    b1, b2, _ = st.columns([1.3, 1.3, 2])
    clicked = False
    if not newest.empty:
        first = newest.iloc[0]["alert_id"]
        clicked = b1.button("Investigate the newest →", type="primary", on_click=go_to,
                            args=("Investigation", first, LIVE), key="live_open_newest")
    clicked = b2.button("Open all in the queue →", on_click=go_to, args=("Alert queue", None, LIVE),
                        key="live_open_queue") or clicked
    if clicked:
        st.rerun()                 # a click in here refreshes only this panel, so ask for the whole page


def page_live():
    st.markdown(theme.header("Live monitor", "Payments scored as they arrive from Kafka"),
                unsafe_allow_html=True)
    live_panel()


def page_queue():
    st.markdown(theme.header("Alert queue", "Highest risk first · click a row to investigate"),
                unsafe_allow_html=True)
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.6, 1.4])
        tiers = f1.multiselect("Risk tier", ["High", "Medium"], default=["High"])
        statuses = f2.multiselect("Status", STATUSES, default=OPEN_STATUSES)
        formats = f3.multiselect("Payment format", sorted(alerts["payment_format"].unique()))
        min_risk = f4.slider("Minimum risk score", 99.0, 100.0, 99.0, 0.01)
        g1, g2 = st.columns([1, 1])
        start, end = alerts["timestamp"].min().date(), alerts["timestamp"].max().date()
        date_range = g1.date_input("Dates", value=(start, end), min_value=start, max_value=end)
        account_query = g2.text_input("Search account ID", "", placeholder="e.g. 8000F4580")

    shown = d.filter_alerts(alerts, tiers, formats, min_risk, date_range, account_query, statuses)
    st.markdown(f'<span class="muted"><b>{len(shown):,}</b> alerts match '
                f'(of {len(alerts):,})</span>', unsafe_allow_html=True)

    cols = ["alert_id", "risk_tier", "risk_score", "est_probability", "status", "timestamp",
            "payment_format", "amount_usd", "from_account_id", "to_account_id", "reason_1"]
    if evaluation_mode and "is_laundering" in shown:
        cols.append("is_laundering")
    view = shown[[c for c in cols if c in shown]].reset_index(drop=True)
    view["risk_tier"] = view["risk_tier"].map(lambda t: f"{theme.TIER_ICON.get(t, '')} {t}")

    event = st.dataframe(
        view, hide_index=True, width="stretch", height=540,
        on_select="rerun", selection_mode="single-row",
        column_config={
            "alert_id": st.column_config.TextColumn("Alert", width=130),
            "risk_tier": st.column_config.TextColumn("Tier"),
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", min_value=99.0, max_value=100.0, format="%.2f"),
            "est_probability": st.column_config.NumberColumn("Probability", format="percent"),
            "status": st.column_config.TextColumn("Status"),
            "payment_format": st.column_config.TextColumn("Format"),
            "timestamp": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
            "amount_usd": st.column_config.NumberColumn("Amount (USD)", format="dollar"),
            "from_account_id": st.column_config.TextColumn("From", width=150),
            "to_account_id": st.column_config.TextColumn("To", width=150),
            "reason_1": st.column_config.TextColumn("Top reason", width="large"),
            "is_laundering": st.column_config.CheckboxColumn("Laundering (eval)"),
        })

    rows = getattr(getattr(event, "selection", None), "rows", []) if event is not None else []
    b1, b2 = st.columns([1, 3])
    if rows:
        chosen = view.iloc[rows[0]]["alert_id"]
        b1.button(f"Investigate {chosen} →", type="primary", on_click=go_to,
                  args=("Investigation", chosen))
    else:
        b1.button("Investigate →", disabled=True, help="Select a row first")
    b2.download_button("Download filtered alerts (CSV)", shown.to_csv(index=False),
                       file_name="aml_alerts_filtered.csv", mime="text/csv")


def page_investigation():
    ids = alerts["alert_id"].tolist()
    current = st.session_state.get("alert_id", ids[0])
    if current not in ids:
        current = ids[0]
    labels = _alert_labels(alerts)
    choice = st.selectbox("Alert", ids, index=ids.index(current),
                          format_func=lambda i: labels.get(i, i))
    st.session_state["alert_id"] = choice
    alert = alerts[alerts["alert_id"] == choice].iloc[0]

    st.markdown(theme.header(f"Investigation · {choice}", f"Transaction {alert['txn_id']}"),
                unsafe_allow_html=True)
    st.markdown(theme.badge(alert["risk_tier"]) + "&nbsp;&nbsp;" +
                f'<span class="pill">Status: {alert["status"]}</span>'
                f'<span class="pill">{alert["payment_format"]}</span>',
                unsafe_allow_html=True)
    st.markdown(theme.kpi_cards([
        ("Risk score", f"{alert['risk_score']:.2f}", "percentile vs normal days"),
        ("Est. probability", f"{alert['est_probability']:.1%}", "calibrated on validation"),
        ("Amount", f"${alert['amount_usd']:,.0f}", alert["payment_format"]),
        ("Time", f"{pd.Timestamp(alert['timestamp']):%d %b %H:%M}",
         f"{pd.Timestamp(alert['timestamp']):%A}"),
    ]), unsafe_allow_html=True)

    edges = None
    if paths["features_dir"].exists():
        accounts = (alert["from_account_id"], alert["to_account_id"])
        opened = st.session_state.setdefault("opened_accounts", set())
        slot = st.empty()
        if accounts not in opened:              # already read: nothing to wait for
            slot.markdown(theme.network_loader("Tracing connected accounts…"), unsafe_allow_html=True)
        edges = load_edges(str(paths["features_dir"]), accounts)
        opened.add(accounts)
        slot.empty()

    tab_why, tab_net, tab_time, tab_ai, tab_case = st.tabs(
        ["Why flagged", "Account network", "Sender timeline", "AI investigation", "Case"])

    with tab_why:
        reasons = d.reasons_table(alert)
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            if reasons.empty:
                st.info("No positive reasons recorded for this alert.")
            for _, r in reasons.iterrows():
                st.markdown(theme.reason_item(r["reason"], r["impact"]), unsafe_allow_html=True)
            if pd.notna(alert.get("payment_format_impact")):
                st.markdown(f'<p class="muted">Payment format ({alert["payment_format"]}) also '
                            f'added {alert["payment_format_impact"]:+.2f}. It is shown separately '
                            'because it drives almost every alert in this dataset.</p>',
                            unsafe_allow_html=True)
        with right:
            if not reasons.empty:
                with panel("impacts"):
                    chart(charts.reason_impacts(reasons))
        st.markdown('<p class="muted">A high risk score means <b>worth reviewing</b>, '
                    'not proof of money laundering.</p>', unsafe_allow_html=True)
        if evaluation_mode and "is_laundering" in alert:
            label = "Laundering" if int(alert["is_laundering"]) == 1 else "Not laundering"
            st.info(f"Evaluation label: **{label}**")

    with tab_net:
        if edges is None:
            st.warning("Feature files not found (data/features/…). Run build_features first.")
        else:
            c1, c2 = st.columns([1, 1])
            include_after = c1.toggle("Include activity after the alert", value=False)
            max_n = c2.slider("Counterparties per account", 3, 20, 10)
            nodes, links = d.ego_network(edges, alert["from_account_id"], alert["to_account_id"],
                                         alert["timestamp"], max_n, include_after)
            with panel("network"):
                chart(charts.network(nodes, links, evaluation_mode))
            st.markdown('<p class="muted">Red line = the alerted payment. Dashed line = money '
                        'flows both ways between two accounts (a loop). Thicker = more '
                        'transactions. Hover for details.</p>', unsafe_allow_html=True)

    with tab_time:
        if edges is None:
            st.warning("Feature files not found (data/features/…). Run build_features first.")
        else:
            hours = st.select_slider("Look back", options=[24, 48, 72, 168], value=72,
                                     format_func=lambda h: f"{h // 24} day(s)" if h >= 24 else f"{h} h")
            rows = d.account_timeline(edges, alert["from_account_id"], alert["timestamp"], hours)
            if rows.empty:
                st.info("No other activity for this sender in that window.")
            else:
                with panel("timeline"):
                    chart(charts.timeline(rows, alert["txn_id"]))
                st.markdown('<p class="muted">Ringed point = the alerted payment. Money received '
                            'shortly before a large payment out can indicate pass-through.</p>',
                            unsafe_allow_html=True)

    with tab_ai:
        render_ai_tab(choice, alert)

    with tab_case:
        left, right = st.columns([1, 1], gap="large")
        with left:
            with st.form(f"case_{choice}"):
                status = st.selectbox("Status", STATUSES, index=STATUSES.index(alert["status"])
                                      if alert["status"] in STATUSES else 0)
                assignee = st.text_input("Assignee", value=alert.get("assignee", "") or "")
                note = st.text_area("Investigation notes", value=alert.get("note", "") or "",
                                    height=140)
                if st.form_submit_button("Save case", type="primary"):
                    save_case(cases_db, choice, status, assignee, note)
                    st.success("Saved.")
                    st.rerun()
        with right:
            st.markdown("**History**")
            hist = case_history(cases_db, choice)
            if hist.empty:
                st.caption("No changes yet.")
            else:
                st.dataframe(hist, hide_index=True, width="stretch")
            rel = d.related_alerts(alerts, alert)
            st.markdown(f"**Other alerts on these accounts:** {len(rel)}")
            if not rel.empty:
                st.dataframe(rel[["alert_id", "risk_tier", "risk_score", "status", "timestamp"]],
                             hide_index=True, width="stretch", column_config={
                                 "alert_id": st.column_config.TextColumn("Alert"),
                                 "risk_tier": st.column_config.TextColumn("Tier"),
                                 "risk_score": st.column_config.NumberColumn("Risk score", format="%.2f"),
                                 "status": st.column_config.TextColumn("Status"),
                                 "timestamp": st.column_config.DatetimeColumn("Time", format="D MMM, HH:mm"),
                             })


def render_ai_tab(choice, alert):
    st.markdown('<p class="muted">A local language model investigates this alert by calling '
                'tools on the transaction data (only data up to the alert time, never the true '
                'labels), then writes a case summary. Every ID and amount it cites is fact-checked. '
                '<b>The analyst makes the decision.</b></p>', unsafe_allow_html=True)
    saved = agent_view.load_saved(PROJECT_ROOT, DATASET, choice)
    c1, c2 = st.columns([1, 3])
    run = c1.button("Run AI investigation" if saved is None else "Run again", type="primary",
                    key=f"run_ai_{choice}")
    if saved is not None:
        c2.caption(f"Showing saved result ({saved.get('model', '')}, {saved.get('seconds', '?')}s).")
    if run:
        agent = get_agent(agent_model)
        ok, msg = agent.llm.is_available()
        if not ok:
            st.error(msg)
            return
        with st.spinner("The agent is investigating… (usually 30 seconds to 2 minutes)"):
            try:
                from src.agent.investigator import save_result
                # the same alerts as on screen (batch or live), without the true labels
                agent.tools.alerts = alerts.drop(columns=["is_laundering"], errors="ignore")
                saved = agent.investigate(choice)
                save_result(saved, DATASET, PROJECT_ROOT)
            except Exception as exc:
                st.error(f"The investigation failed: {exc}")
                return
    if saved is None:
        st.info("No AI investigation yet for this alert. Click **Run AI investigation**. "
                "Make sure the Ollama app is running.")
        return

    r, fc = saved["report"], saved["fact_check"]
    md = agent_view.md
    st.markdown(f"#### Summary\n{md(r['summary'])}")
    verdicts = agent_view.check_verdicts(saved)
    if verdicts:
        st.markdown("#### What the checks found")
        st.markdown("\n".join(f"- {icon} {md(text)}" for icon, text in verdicts))
        st.caption("Worked out by code from the transactions, not by the language model.")

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown("#### Patterns found")
        if not r.get("patterns"):
            st.caption("No suspicious pattern reported.")
        for p in r.get("patterns", []):
            st.markdown(f"**{md(p['pattern'])}** — {md(p['explanation'])}<br>"
                        f"{agent_view.evidence_chips(p.get('evidence_txn_ids', []))}",
                        unsafe_allow_html=True)
        if r.get("key_facts"):
            st.markdown("#### Key facts")
            st.dataframe(pd.DataFrame(r["key_facts"]), hide_index=True, width="stretch")
    with right:
        st.markdown("#### Mitigating factors")
        for m in r.get("mitigating_factors", []) or ["None reported."]:
            st.markdown(f"- {md(m)}")
        level, text = agent_view.fact_check_message(fc, saved.get("consistency_check"))
        (st.success if level == "success" else st.warning)(md(text))
        if st.button("Add AI summary to case notes", key=f"note_ai_{choice}"):
            note = ((alert.get("note") or "") + "\n\n" + agent_view.case_note(saved)).strip()
            save_case(cases_db, choice,
                      alert["status"] if alert["status"] in STATUSES else "New",
                      alert.get("assignee", "") or "", note)
            st.success("Added to the case notes (see the Case tab).")

    with st.expander(f"How the agent investigated ({len(saved['trace'])} tool calls"
                     + (", standard plan added" if saved.get("fallback_used") else "") + ")"):
        trace = pd.DataFrame(saved["trace"])
        if not trace.empty:
            trace["arguments"] = trace["arguments"].astype(str)
            st.dataframe(trace, hide_index=True, width="stretch")
    st.caption("AI output can be wrong. The assistant summarises evidence; it does not judge whether an alert is laundering.")


def _alert_labels(df):
    """Dropdown text for every alert, built in one pass: a lookup per alert took seconds."""
    return {i: f"{i} · {theme.TIER_ICON.get(tier, '')} {tier} · {score:.2f} · {fmt} ${amount:,.0f}"
            for i, tier, score, fmt, amount in zip(
                df["alert_id"], df["risk_tier"], df["risk_score"],
                df["payment_format"], df["amount_usd"])}


def page_performance():
    st.markdown(theme.header("Model performance", "Test period only · settings chosen on validation"),
                unsafe_allow_html=True)
    tiers_df = out["risk_tiers"]
    if tiers_df is not None:
        t = tiers_df.set_index("tier")
        st.markdown(theme.kpi_cards([
            ("High-tier precision", f"{t.loc['High', 'precision_%']:.1f}%", "alerts that were laundering"),
            ("Caught by High", f"{t.loc['High', 'share_of_all_laundering_%']:.1f}%", "of all laundering"),
            ("Caught by High + Medium", f"{t.loc['Medium', 'cumulative_recall_%']:.1f}%", "top ~1% reviewed"),
            ("Missed (Low tier)", f"{t.loc['Low', 'share_of_all_laundering_%']:.1f}%", "incl. most non-ACH"),
        ]), unsafe_allow_html=True)

    scored = out["scored"]
    left, right = st.columns(2, gap="small")
    with left, panel("budget", height="stretch"):
        st.subheader("Laundering caught vs review budget")
        if scored is not None:
            chart(charts.budget_curve(d.budget_curve(scored)))
    with right, panel("calibration", height="stretch"):
        st.subheader("Calibration")
        if scored is not None:
            chart(charts.calibration(d.calibration_table(scored)))
            st.caption("Points on the dashed line = the estimated probability matches reality.")

    shap = out["shap_global"]
    if shap is not None:
        shap = shap.rename(columns={shap.columns[0]: "feature"}).head(12)
        shap["feature"] = shap["feature"].str.replace("_", " ")
        with panel("shap"):
            st.subheader("What drives the risk score (SHAP, global)")
            chart(charts.horizontal_bars(shap, "feature", "mean_abs_shap",
                                         title="Mean |SHAP| (impact on log-odds)", value_format=".2f"))

    with st.expander("Detailed tables"):
        for title, key in [("Risk tiers", "risk_tiers"), ("Alert budgets", "alert_budgets"),
                           ("Model comparison", "baseline_summary"),
                           ("Recall by payment format", "per_format")]:
            if out[key] is not None:
                st.markdown(f"**{title}**")
                st.dataframe(out[key].round(4), hide_index=True, width="stretch")
    st.caption("Known limitation: laundering outside ACH payments is rarely caught. "
               "Results are on a synthetic benchmark.")


def page_import():
    import_page.show(PROJECT_ROOT)


def page_about():
    st.markdown(theme.header("About", "How this platform works"), unsafe_allow_html=True)
    st.markdown("""
**Explainable AML detection & monitoring platform** on the IBM synthetic anti-money-laundering
dataset (HI-Small, 5.1M transactions).

| Stage | What happens |
|---|---|
| Ingestion | Raw CSV validated row by row → Parquet; invalid rows quarantined |
| Features | 28 leakage-safe features from strictly earlier transactions: history, fan-in/out, pass-through, cycles |
| Model | XGBoost, tuned with Optuna; thresholds chosen on a separate validation period; the test period only reports results |
| Explanations | Exact SHAP values → plain-English reason codes per alert |
| Scoring | 0–100 risk score, High / Medium / Low tiers, calibrated probability |
| This dashboard | Presentation layer + case management (SQLite) |

**Batch and live.** The same model and rules run in two ways: on files (batch) and on payments
read one by one from Kafka (live). Replaying the test period through Kafka gives the same alerts
as the batch run. Choose which alerts to see under "Alerts from" in the sidebar.

**Architecture.** The dashboard reads both through one data-access module and stores
investigators' decisions separately.

**Other data.** The page "Import data" cleans payments from another bank and builds the same features,
ready for training. The alerts in this dashboard always come from the IBM data.

**Limitations**
- Synthetic data: results are not evidence of performance on real bank data.
- A high risk score means *worth reviewing*, never proof of money laundering.
- Laundering outside ACH payments is rarely caught by the current model.
- Payment format is a strong shortcut in this dataset; its impact is shown separately.
""")


NEEDS_ALERTS = {"Overview", "Alert queue", "Investigation"}
if page in NEEDS_ALERTS and alerts.empty:
    st.info("No live alerts yet. Start the scorer (see the Live monitor page), or switch "
            f"\"Alerts from\" to {BATCH} in the sidebar.")
    st.stop()

st.markdown(theme.page_transition(page), unsafe_allow_html=True)
with st.container(key=theme.page_key(page)):
    {"Overview": page_overview, "Live monitor": page_live, "Alert queue": page_queue,
     "Investigation": page_investigation, "Model performance": page_performance,
     "Import data": page_import, "About": page_about}[page]()