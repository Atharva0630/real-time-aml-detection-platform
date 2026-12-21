"""
Data access for the dashboard.

All reading of pipeline outputs goes through this module, so the dashboard never
needs to know where data lives. Alerts come from one of two places: the files written
by the batch pipeline, or the SQLite file that the live scorer keeps up to date.

Kept free of Streamlit so it can be unit-tested.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain.labels import group_label
from src.streaming.live_store import live_path, read_alerts, read_stats

TIER_ORDER = ["High", "Medium", "Low"]
EDGE_COLUMNS = ["txn_id", "timestamp", "from_account_id", "to_account_id",
                "amount_usd", "payment_format", "is_laundering"]


# ---------------------------------------------------------------- paths & loading
def output_paths(dataset="HI-Small", root="."):
    folder = dataset.lower().replace("-", "_")
    root = Path(root)
    out = root / "outputs"
    return {
        "alerts_parquet": out / "alerts" / f"{folder}_alerts.parquet",
        "alerts_csv": out / "alerts" / f"{folder}_alerts.csv",
        "scored": out / "scored" / f"{folder}_test_scored.parquet",
        "risk_tiers": out / "metrics" / f"{folder}_risk_tiers.csv",
        "baseline_summary": out / "metrics" / f"{folder}_baseline_summary.csv",
        "alert_budgets": out / "metrics" / f"{folder}_alert_budgets.csv",
        "per_format": out / "metrics" / f"{folder}_per_payment_format.csv",
        "shap_global": out / "metrics" / f"{folder}_shap_global.csv",
        "shap_figure": out / "figures" / f"{folder}_shap_global.png",
        "cases_db": out / "cases" / f"{folder}_cases.sqlite",
        "live_db": live_path(dataset, root),
        "live_cases_db": out / "cases" / f"{folder}_live_cases.sqlite",
        "features_dir": root / "data" / "features" / folder,
    }


def read_optional(path, reader=None):
    """Read a CSV/Parquet file if it exists, otherwise return None."""
    path = Path(path)
    if not path.exists():
        return None
    reader = reader or (pd.read_parquet if path.suffix == ".parquet" else pd.read_csv)
    return reader(path)


def load_alerts(paths):
    """Alerts from Parquet (preferred) or CSV, with clean types, highest risk first."""
    alerts = read_optional(paths["alerts_parquet"])
    if alerts is None:
        alerts = read_optional(paths["alerts_csv"])
    if alerts is None:
        return None
    alerts = alerts.copy()
    alerts["timestamp"] = pd.to_datetime(alerts["timestamp"])
    for col in ["alert_id", "txn_id", "from_account_id", "to_account_id",
                "payment_format", "risk_tier", "status"]:
        if col in alerts:
            alerts[col] = alerts[col].astype(str)
    return alerts.sort_values("risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- live stream
def load_live_alerts(paths):
    """Alerts found by the live scorer, in the same shape as load_alerts. None if it never ran."""
    alerts = read_alerts(paths["live_db"])
    return None if alerts is None else alerts.reset_index(drop=True)


def load_live_stats(paths):
    return read_stats(paths["live_db"])


def live_status(stats, now=None, stale_after=20):
    """(status, note) for the live scorer, from the statistics it saves every few seconds."""
    if not stats:
        return "Not started", "start the scorer to see alerts here"
    if not stats.get("running"):
        return "Stopped", "showing the results of the last run"
    quiet = ((now or datetime.now()) - datetime.fromisoformat(stats["updated_at"])).total_seconds()
    if quiet > stale_after:
        return "No response", f"last update {quiet:,.0f} seconds ago"
    if (stats.get("waiting") or 0) > 5000:
        return "Catching up", f"{stats['waiting']:,} payments waiting"
    return "Running", "waiting for payments" if not stats.get("per_second") else "up to date"


def format_delay(milliseconds):
    if milliseconds is None:
        return "–"
    if milliseconds < 1000:
        return f"{milliseconds:,.0f} ms"
    seconds = milliseconds / 1000
    return f"{seconds:,.1f} s" if seconds < 120 else f"{seconds / 60:,.0f} min"


def newest_alerts(alerts, n=15, high_only=False):
    """The most recent payments that raised an alert, newest first."""
    rows = alerts[alerts["risk_tier"] == "High"] if high_only else alerts
    return rows.sort_values(["timestamp", "txn_id"], ascending=False, kind="stable").head(n)


def load_account_edges(features_dir, accounts, splits=("train", "val", "test")):
    """
    All transactions where any of `accounts` is the sender or receiver.
    Reads only matching rows from the Parquet feature files (fast, low memory).
    """
    accounts = sorted({str(a) for a in accounts})
    frames = []
    for split in splits:
        path = Path(features_dir) / f"{split}.parquet"
        if not path.exists():
            continue
        frames.append(pd.read_parquet(
            path, columns=EDGE_COLUMNS,
            filters=[[("from_account_id", "in", accounts)],
                     [("to_account_id", "in", accounts)]]))
    if not frames:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    edges = pd.concat(frames, ignore_index=True)
    edges["timestamp"] = pd.to_datetime(edges["timestamp"])
    for col in ["txn_id", "from_account_id", "to_account_id", "payment_format"]:
        edges[col] = edges[col].astype(str)
    edges["amount_usd"] = edges["amount_usd"].to_numpy(dtype="float64")
    edges["is_laundering"] = edges["is_laundering"].to_numpy(dtype="int64")
    return edges.drop_duplicates("txn_id").sort_values("timestamp").reset_index(drop=True)


# ---------------------------------------------------------------- alert queue
def filter_alerts(alerts, tiers=None, formats=None, min_risk=0.0,
                  date_range=None, account_query="", statuses=None):
    """Apply the alert-queue filters."""
    out = alerts
    if tiers:
        out = out[out["risk_tier"].isin(tiers)]
    if formats:
        out = out[out["payment_format"].isin(formats)]
    if statuses and "status" in out:
        out = out[out["status"].isin(statuses)]
    if min_risk:
        out = out[out["risk_score"] >= min_risk]
    if date_range and len(date_range) == 2:
        start = pd.Timestamp(date_range[0])
        end = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        out = out[(out["timestamp"] >= start) & (out["timestamp"] < end)]
    query = (account_query or "").strip().lower()
    if query:
        out = out[out["from_account_id"].str.lower().str.contains(query, regex=False)
                  | out["to_account_id"].str.lower().str.contains(query, regex=False)]
    return out


def reasons_table(alert):
    """The alert's reasons as a small table (reason text, feature, impact)."""
    rows = []
    for n in range(1, 10):
        text = alert.get(f"reason_{n}")
        if not isinstance(text, str) or not text:
            continue
        rows.append({
            "reason": text,
            "feature": alert.get(f"reason_{n}_feature", ""),
            "impact": float(alert.get(f"reason_{n}_impact", 0.0)),
        })
    return pd.DataFrame(rows, columns=["reason", "feature", "impact"])


def related_alerts(alerts, alert):
    """Other alerts that involve either account of this alert."""
    accounts = {alert["from_account_id"], alert["to_account_id"]}
    mask = (alerts["from_account_id"].isin(accounts) | alerts["to_account_id"].isin(accounts))
    return alerts[mask & (alerts["alert_id"] != alert["alert_id"])]


# ---------------------------------------------------------------- overview
def overview_kpis(alerts, scored=None, total=None):
    """Headline numbers for the overview page. `total` = payments scored, if already known."""
    if total is None and scored is not None:
        total = len(scored)
    return {
        "transactions_scored": total,
        "alerts": len(alerts),
        "high": int((alerts["risk_tier"] == "High").sum()),
        "medium": int((alerts["risk_tier"] == "Medium").sum()),
        "share_flagged_%": round(len(alerts) / total * 100, 2) if total else None,
        "open_cases": int(alerts["status"].isin(["New", "In review", "Escalated"]).sum())
                      if "status" in alerts else None,
        "period": (alerts["timestamp"].min(), alerts["timestamp"].max()),
    }


def alerts_per_day(alerts):
    """Alert counts per day and tier (columns High, Medium)."""
    day = alerts["timestamp"].dt.date.rename("date")
    table = alerts.groupby([day, "risk_tier"]).size().unstack(fill_value=0)
    return table.reindex(columns=[t for t in TIER_ORDER if t in table.columns])


def alerts_per_hour(alerts):
    """Long table: hour of day, tier, alert count (for a stacked chart)."""
    hours = alerts.assign(hour=alerts["timestamp"].dt.floor("h"))
    return (hours.groupby(["hour", "risk_tier"]).size().rename("alerts").reset_index())


def alerts_by_format(alerts):
    return (alerts.groupby(["payment_format", "risk_tier"]).size()
            .unstack(fill_value=0)
            .reindex(columns=[t for t in TIER_ORDER[:2] if t in alerts["risk_tier"].unique()],
                     fill_value=0))


def top_reasons(alerts, n=8):
    """Most common top reason, by feature group, with a name for the whole group."""
    if "reason_1_feature" not in alerts:
        return pd.DataFrame(columns=["reason_1_feature", "alerts", "label"])
    counts = alerts.groupby("reason_1_feature").agg(alerts=("alert_id", "size"))
    counts = counts.sort_values("alerts", ascending=False).head(n).reset_index()
    counts["label"] = counts["reason_1_feature"].map(group_label)
    return counts


# ---------------------------------------------------------------- investigation
def ego_network(edges, sender, receiver, alert_time, max_neighbours=12, include_after=False):
    """
    Accounts directly connected to the alert's sender or receiver, as nodes and
    links with a fixed, readable layout:
      sender on the left, receiver on the right, their other counterparties
      around them, accounts linked to BOTH in the middle.
    Links are aggregated per direction (count, total USD).
    """
    e = edges if include_after else edges[edges["timestamp"] <= pd.Timestamp(alert_time)]
    centre = {sender, receiver}
    links = (e.groupby(["from_account_id", "to_account_id"])
             .agg(transactions=("txn_id", "size"), total_usd=("amount_usd", "sum"),
                  first=("timestamp", "min"), last=("timestamp", "max"),
                  laundering=("is_laundering", "sum"))
             .reset_index() if not e.empty else
             pd.DataFrame(columns=["from_account_id", "to_account_id", "transactions",
                                   "total_usd", "first", "last", "laundering"]))

    def neighbours(account):
        mask = (links["from_account_id"] == account) | (links["to_account_id"] == account)
        other = np.where(links.loc[mask, "from_account_id"] == account,
                         links.loc[mask, "to_account_id"], links.loc[mask, "from_account_id"])
        weight = links.loc[mask, "total_usd"].to_numpy()
        s = pd.Series(weight, index=other).groupby(level=0).sum()
        return s.drop(labels=[a for a in centre if a in s.index]).sort_values(ascending=False)

    n_s, n_r = neighbours(sender), neighbours(receiver)
    shared = [a for a in n_s.index if a in n_r.index][:max_neighbours]
    only_s = [a for a in n_s.index if a not in n_r.index][:max_neighbours]
    only_r = [a for a in n_r.index if a not in n_s.index][:max_neighbours]

    pos = {}
    if sender == receiver:
        pos[sender] = (0.0, 0.0)
    else:
        pos[sender], pos[receiver] = (-1.0, 0.0), (1.0, 0.0)
    pos.update(_arc(only_s, centre=(-1.0, 0.0), start=100, end=260, radius=1.1))
    pos.update(_arc(only_r, centre=(1.0, 0.0), start=-80, end=80, radius=1.1))
    pos.update({a: (0.0, y) for a, y in zip(shared, _spread(len(shared)))})

    role = {a: "Shared counterparty" for a in shared}
    role.update({a: "Sender's counterparty" for a in only_s})
    role.update({a: "Receiver's counterparty" for a in only_r})
    role[receiver] = "Receiver"
    role[sender] = "Sender" if sender != receiver else "Sender = Receiver"

    nodes = pd.DataFrame([{"account": a, "x": xy[0], "y": xy[1], "role": role[a]}
                          for a, xy in pos.items()])
    keep = set(pos)
    links = links[links["from_account_id"].isin(keep) & links["to_account_id"].isin(keep)].copy()
    links["x"] = links["from_account_id"].map(lambda a: pos[a][0])
    links["y"] = links["from_account_id"].map(lambda a: pos[a][1])
    links["x2"] = links["to_account_id"].map(lambda a: pos[a][0])
    links["y2"] = links["to_account_id"].map(lambda a: pos[a][1])
    links["is_alert_pair"] = (links["from_account_id"] == sender) & (links["to_account_id"] == receiver)
    links["loop"] = links.apply(
        lambda r: ((links["from_account_id"] == r["to_account_id"])
                   & (links["to_account_id"] == r["from_account_id"])).any(), axis=1) \
        if not links.empty else pd.Series(dtype=bool)
    degree = pd.concat([links["from_account_id"], links["to_account_id"]]).value_counts()
    nodes["connections"] = nodes["account"].map(degree).fillna(0).astype(int)
    return nodes, links.reset_index(drop=True)


def _arc(accounts, centre, start, end, radius):
    if not accounts:
        return {}
    angles = np.radians(np.linspace(start, end, len(accounts) + 2)[1:-1])
    return {a: (centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t))
            for a, t in zip(accounts, angles)}


def _spread(n, span=1.6):
    if n == 0:
        return []
    if n == 1:
        return [0.9]
    ys = np.linspace(-span, span, n)
    return list(ys)


def account_timeline(edges, account, alert_time, hours_before=72, hours_after=0):
    """The account's money in and out around the alert, for a timeline chart."""
    t = pd.Timestamp(alert_time)
    window = edges[(edges["timestamp"] >= t - pd.Timedelta(hours=hours_before))
                   & (edges["timestamp"] <= t + pd.Timedelta(hours=hours_after))]
    rows = window[(window["from_account_id"] == account) | (window["to_account_id"] == account)].copy()
    rows["direction"] = np.where(rows["from_account_id"] == account, "Paid out", "Received")
    rows.loc[(rows["from_account_id"] == account) & (rows["to_account_id"] == account),
             "direction"] = "Self-transfer"
    rows["counterparty"] = np.where(rows["direction"] == "Paid out",
                                    rows["to_account_id"], rows["from_account_id"])
    return rows


# ---------------------------------------------------------------- performance
def calibration_table(scored, bins=(0, 0.01, 0.1, 0.3, 0.6, 1.0)):
    """Estimated probability vs actual laundering rate (evaluation view)."""
    cut = pd.cut(scored["est_probability"], list(bins), include_lowest=True)
    return (scored.groupby(cut, observed=True)
            .agg(transactions=("is_laundering", "size"),
                 avg_est_probability=("est_probability", "mean"),
                 actual_laundering_rate=("is_laundering", "mean"))
            .reset_index().rename(columns={"est_probability": "probability_band"})
            .assign(probability_band=lambda d: d["probability_band"].astype(str)))


def budget_curve(scored, max_share=0.05, points=200):
    """Share of laundering caught when reviewing the top X% of transactions."""
    order = np.argsort(-scored["model_score"].to_numpy(), kind="stable")
    y = scored["is_laundering"].to_numpy()[order]
    caught = np.cumsum(y)
    total = max(int(y.sum()), 1)
    n = len(y)
    shares = np.linspace(max_share / points, max_share, points)
    k = np.clip(np.round(shares * n).astype(int), 1, n)
    return pd.DataFrame({"reviewed_%": shares * 100,
                         "laundering_caught_%": caught[k - 1] / total * 100,
                         "alerts": k})