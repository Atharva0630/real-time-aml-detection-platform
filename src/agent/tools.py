"""
Investigation tools the AI agent can call.

Rules built into every tool:
- The agent only sees transactions up to the alert's own time (no future data).
- Ground-truth labels (is_laundering) are never exposed.
- Every transaction ID and amount a tool returns is recorded, so the final
  report can be fact-checked against what the agent actually saw.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

EDGE_COLUMNS = ["txn_id", "timestamp", "from_account_id", "to_account_id",
                "amount_usd", "payment_format"]
MAX_ROWS = 5          # transactions listed per tool call (keeps prompts small and fast)


# ---------------------------------------------------------------- data access
def parquet_edge_loader(features_dir, splits=("train", "val", "test")):
    """Return a function that loads all transactions touching the given accounts."""
    features_dir = Path(features_dir)

    def load(accounts):
        accounts = sorted({str(a) for a in accounts})
        frames = []
        for split in splits:
            path = features_dir / f"{split}.parquet"
            if path.exists():
                frames.append(pd.read_parquet(
                    path, columns=EDGE_COLUMNS,
                    filters=[[("from_account_id", "in", accounts)],
                             [("to_account_id", "in", accounts)]]))
        if not frames:
            return pd.DataFrame(columns=EDGE_COLUMNS)
        return pd.concat(frames, ignore_index=True)
    return load


def _clean_edges(edges):
    edges = edges[EDGE_COLUMNS].copy()          # labels are dropped here, always
    edges["timestamp"] = pd.to_datetime(edges["timestamp"])
    for col in ["txn_id", "from_account_id", "to_account_id", "payment_format"]:
        edges[col] = edges[col].astype(str)
    edges["amount_usd"] = edges["amount_usd"].to_numpy(dtype="float64")
    return edges.drop_duplicates("txn_id").sort_values("timestamp").reset_index(drop=True)


# ---------------------------------------------------------------- tool schemas
def _fn(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": list(required)}}}


ACCOUNT = {"type": "string", "description": "Account ID, e.g. '3208_8000F4580'"}
TOOL_SCHEMAS = [
    _fn("get_alert_details",
        "Details of the alert being investigated: the flagged transaction, risk score, "
        "and the model's reasons. Call this first."),
    _fn("get_account_activity",
        "Money in and out of an account in the hours before the alert: totals, number of "
        "counterparties, and the largest transactions.",
        {"account_id": ACCOUNT,
         "hours": {"type": "integer", "description": "Look-back window in hours (default 72)"}},
        ["account_id"]),
    _fn("get_counterparties",
        "Who an account has paid and been paid by before the alert, with counts and totals.",
        {"account_id": ACCOUNT}, ["account_id"]),
    _fn("check_money_loop",
        "Check whether money flowed back between two accounts (A to B and B to A), directly "
        "or through one intermediary account.",
        {"account_a": ACCOUNT, "account_b": ACCOUNT}, ["account_a", "account_b"]),
    _fn("check_pass_through",
        "Check whether an account received money shortly before paying money out "
        "(possible layering / pass-through).",
        {"account_id": ACCOUNT,
         "hours": {"type": "integer", "description": "Window in hours (default 24)"}},
        ["account_id"]),
    _fn("get_related_alerts",
        "Other alerts raised earlier involving this account.",
        {"account_id": ACCOUNT}, ["account_id"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


# ---------------------------------------------------------------- tools
class InvestigationTools:
    """The agent's view of the data for ONE alert at a time."""

    def __init__(self, alerts, edge_loader):
        self.alerts = alerts.copy()
        self.alerts["timestamp"] = pd.to_datetime(self.alerts["timestamp"])
        self.edge_loader = edge_loader
        self.alert = None

    # ---- context
    def set_alert(self, alert_id):
        rows = self.alerts[self.alerts["alert_id"] == alert_id]
        if rows.empty:
            raise KeyError(f"Unknown alert: {alert_id}")
        self.alert = rows.iloc[0]
        self.cutoff = pd.Timestamp(self.alert["timestamp"])
        self._edges = {}
        self.seen_txn_ids = set()
        self.seen_accounts = {str(self.alert["from_account_id"]), str(self.alert["to_account_id"])}
        self.seen_amounts = []
        self._record_amount(self.alert["amount_usd"])
        self.seen_txn_ids.add(str(self.alert["txn_id"]))
        self._load([self.alert["from_account_id"], self.alert["to_account_id"]])

    def _load(self, accounts):
        missing = [a for a in map(str, accounts) if a not in self._edges]
        if missing:
            edges = _clean_edges(self.edge_loader(missing))
            edges = edges[edges["timestamp"] <= self.cutoff]          # no future data
            for a in missing:
                self._edges[a] = edges[(edges["from_account_id"] == a)
                                       | (edges["to_account_id"] == a)]
        return pd.concat([self._edges[str(a)] for a in accounts]).drop_duplicates("txn_id")

    def _record_amount(self, value):
        self.seen_amounts.append(round(float(value), 2))

    def _txn_rows(self, df, account):
        rows = []
        for _, r in df.iterrows():
            out = r["from_account_id"] == account
            rows.append({"txn_id": r["txn_id"], "time": f"{r['timestamp']:%Y-%m-%d %H:%M}",
                         "direction": "out" if out else "in",
                         "counterparty": r["to_account_id"] if out else r["from_account_id"],
                         "amount_usd": round(float(r["amount_usd"]), 2),
                         "payment_format": r["payment_format"]})
            self.seen_txn_ids.add(r["txn_id"])
            self.seen_accounts.add(rows[-1]["counterparty"])
            self._record_amount(r["amount_usd"])
        return rows

    def _check_account(self, account_id):
        account_id = str(account_id).strip()
        if not account_id:
            raise ValueError("account_id is required")
        return account_id

    # ---- dispatcher
    def call(self, name, arguments=None):
        """Run a tool by name. Errors come back as {'error': ...} so the agent can recover."""
        if self.alert is None:
            return {"error": "No alert selected."}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                return {"error": "Arguments must be JSON."}
        arguments = arguments or {}
        if name not in TOOL_NAMES:
            return {"error": f"Unknown tool '{name}'. Available: {', '.join(TOOL_NAMES)}"}
        try:
            return getattr(self, name)(**arguments)
        except TypeError as exc:
            return {"error": f"Bad arguments for {name}: {exc}"}
        except (ValueError, KeyError) as exc:
            return {"error": str(exc)}

    # ---- the tools
    def get_alert_details(self):
        a = self.alert
        reasons = []
        for n in range(1, 4):
            text = a.get(f"reason_{n}")
            if isinstance(text, str) and text:
                reasons.append({"reason": text, "impact": float(a.get(f"reason_{n}_impact", 0))})
        details = {
            "alert_id": a["alert_id"], "txn_id": a["txn_id"],
            "time": f"{pd.Timestamp(a['timestamp']):%Y-%m-%d %H:%M}",
            "sender": a["from_account_id"], "receiver": a["to_account_id"],
            "amount_usd": round(float(a["amount_usd"]), 2),
            "payment_format": a["payment_format"],
            "risk_score_0_100": float(a["risk_score"]), "risk_tier": a["risk_tier"],
            "estimated_probability": round(float(a["est_probability"]), 4),
            "model_reasons": reasons,
            "note": "A high score means worth reviewing, not proof of laundering.",
        }
        if pd.notna(a.get("payment_format_impact")):
            details["payment_format_impact"] = float(a["payment_format_impact"])
        return details

    def get_account_activity(self, account_id, hours=72):
        account_id = self._check_account(account_id)
        hours = int(min(max(int(hours), 1), 24 * 14))
        df = self._load([account_id])
        df = df[df["timestamp"] >= self.cutoff - pd.Timedelta(hours=hours)]
        out = df[df["from_account_id"] == account_id]
        inc = df[df["to_account_id"] == account_id]
        for v in (out["amount_usd"].sum(), inc["amount_usd"].sum()):
            self._record_amount(v)
        largest = df.sort_values("amount_usd", ascending=False).head(MAX_ROWS)
        cps = set(out["to_account_id"]) | set(inc["from_account_id"])
        self.seen_accounts.add(account_id)
        return {
            "account_id": account_id, "window_hours": hours,
            "payments_out": {"count": len(out), "total_usd": round(float(out["amount_usd"].sum()), 2)},
            "payments_in": {"count": len(inc), "total_usd": round(float(inc["amount_usd"].sum()), 2)},
            "distinct_counterparties": len(cps - {account_id}),
            "payment_formats": df["payment_format"].value_counts().to_dict(),
            "largest_transactions": self._txn_rows(largest, account_id),
        }

    def get_counterparties(self, account_id):
        account_id = self._check_account(account_id)
        df = self._load([account_id])
        rows = []
        for direction, mine, other in [("paid_to", "from_account_id", "to_account_id"),
                                       ("received_from", "to_account_id", "from_account_id")]:
            part = df[df[mine] == account_id]
            g = (part.groupby(other).agg(transactions=("txn_id", "size"),
                                         total_usd=("amount_usd", "sum"),
                                         first_seen=("timestamp", "min"))
                 .sort_values("total_usd", ascending=False).head(MAX_ROWS))
            for acct, r in g.iterrows():
                rows.append({"direction": direction, "account": acct,
                             "transactions": int(r["transactions"]),
                             "total_usd": round(float(r["total_usd"]), 2),
                             "first_seen": f"{r['first_seen']:%Y-%m-%d %H:%M}"})
                self.seen_accounts.add(acct)
                self._record_amount(r["total_usd"])
        recent = df[df["timestamp"] >= self.cutoff - pd.Timedelta(hours=24)]
        return {
            "account_id": account_id,
            "distinct_paid_to": int(df.loc[df["from_account_id"] == account_id, "to_account_id"].nunique()),
            "distinct_received_from": int(df.loc[df["to_account_id"] == account_id, "from_account_id"].nunique()),
            "counterparties_active_last_24h": int(pd.concat([
                recent.loc[recent["from_account_id"] == account_id, "to_account_id"],
                recent.loc[recent["to_account_id"] == account_id, "from_account_id"]]).nunique()),
            "top_counterparties": rows,
        }

    def check_money_loop(self, account_a, account_b):
        a, b = self._check_account(account_a), self._check_account(account_b)
        df = self._load([a, b])
        ab = df[(df["from_account_id"] == a) & (df["to_account_id"] == b)]
        ba = df[(df["from_account_id"] == b) & (df["to_account_id"] == a)]
        # one intermediary: a -> x -> b  or  b -> x -> a
        def via(src, dst):
            out_src = set(df.loc[df["from_account_id"] == src, "to_account_id"])
            in_dst = set(df.loc[df["to_account_id"] == dst, "from_account_id"])
            return sorted((out_src & in_dst) - {a, b})[:MAX_ROWS]
        via_ab, via_ba = via(a, b), via(b, a)
        self.seen_accounts.update(via_ab + via_ba)
        return {
            "account_a": a, "account_b": b,
            "direct_a_to_b": self._txn_rows(ab.tail(MAX_ROWS), a),
            "direct_b_to_a": self._txn_rows(ba.tail(MAX_ROWS), a),
            "direct_loop": bool(len(ab) and len(ba)),
            "intermediaries_a_to_b": via_ab,
            "intermediaries_b_to_a": via_ba,
            "loop_through_intermediary": bool(via_ba) and bool(len(ab) or via_ab),
        }

    def check_pass_through(self, account_id, hours=24):
        account_id = self._check_account(account_id)
        hours = int(min(max(int(hours), 1), 24 * 7))
        df = self._load([account_id])
        df = df[df["timestamp"] >= self.cutoff - pd.Timedelta(hours=hours)]
        inc = df[(df["to_account_id"] == account_id) & (df["from_account_id"] != account_id)]
        out = df[(df["from_account_id"] == account_id) & (df["to_account_id"] != account_id)]
        if not inc.empty:
            out = out[out["timestamp"] >= inc["timestamp"].min()]
        received, paid = float(inc["amount_usd"].sum()), float(out["amount_usd"].sum())
        for v in (received, paid):
            self._record_amount(v)
        minutes = None
        if not inc.empty and not out.empty:
            minutes = round((out["timestamp"].min() - inc["timestamp"].min()).total_seconds() / 60, 1)
        alert_amount = float(self.alert["amount_usd"])
        return {
            "account_id": account_id, "window_hours": hours,
            "received_usd": round(received, 2), "paid_out_after_receiving_usd": round(paid, 2),
            "received_as_share_of_alert_amount": round(received / alert_amount, 3) if alert_amount else None,
            "paid_out_share_of_received": round(paid / received, 3) if received else None,
            "minutes_from_first_in_to_first_out": minutes,
            "guide": "Strong pass-through: received is at least half of the alert amount AND "
                     "money left within a few hours. Small or old inflows are weak evidence.",
            "incoming": self._txn_rows(inc.tail(MAX_ROWS), account_id),
            "outgoing_after": self._txn_rows(out.tail(MAX_ROWS), account_id),
        }

    def get_related_alerts(self, account_id):
        account_id = self._check_account(account_id)
        rel = self.alerts[((self.alerts["from_account_id"] == account_id)
                           | (self.alerts["to_account_id"] == account_id))
                          & (self.alerts["timestamp"] <= self.cutoff)
                          & (self.alerts["alert_id"] != self.alert["alert_id"])]
        rel = rel.sort_values("timestamp", ascending=False).head(MAX_ROWS)
        items = []
        for _, r in rel.iterrows():
            items.append({"alert_id": r["alert_id"], "txn_id": r["txn_id"],
                          "time": f"{r['timestamp']:%Y-%m-%d %H:%M}", "risk_tier": r["risk_tier"],
                          "risk_score_0_100": float(r["risk_score"]),
                          "amount_usd": round(float(r["amount_usd"]), 2)})
            self.seen_txn_ids.add(r["txn_id"])
            self._record_amount(r["amount_usd"])
        return {"account_id": account_id, "earlier_alerts": len(items), "alerts": items}