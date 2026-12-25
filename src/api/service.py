"""
What the API does, without any web code, so it can be tested without a server.

- ScoringService scores one payment with the same live features, model, risk scorer and
  reason codes as the Kafka scorer (src/streaming/stream_scorer.py).
- AlertBook looks up the published batch alerts. The true label (is_laundering) is in that
  file for evaluation only, so it is removed while loading and can never be returned.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from src.schema.transaction import TIME_FORMAT, parse_message
from src.streaming.online_features import LatePayment
from src.streaming.stream_scorer import ALERT_TIERS

ALERT_FIELDS = ["alert_id", "txn_id", "timestamp", "from_account_id", "to_account_id", "payment_format",
                "amount_usd", "risk_score", "risk_tier", "est_probability", "model_score",
                "payment_format_impact"]


class PaymentConflict(ValueError):
    """The payment is valid, but does not fit with the ones already scored."""


def reasons_list(record):
    """reason_1, reason_1_feature, reason_1_impact, reason_2 ... -> a list of reasons."""
    reasons = []
    for n in (1, 2, 3):
        text = record.get(f"reason_{n}")
        if isinstance(text, str) and text:                      # an empty slot is None or NaN
            reasons.append({"text": text, "feature": record[f"reason_{n}_feature"],
                            "impact": float(record[f"reason_{n}_impact"])})
    return reasons


# ---------------------------------------------------------------- scoring
class ScoringService:
    """
    Scores payments one at a time and remembers them, because each payment is part of the
    history of the next one. Payments must therefore arrive in time order.

    Sending the same payment again returns the first result and counts it once, so a client
    that got no answer can safely try again.
    """

    def __init__(self, scorer):
        self.scorer = scorer             # a StreamScorer: model, live features and settings
        self.results = {}                # txn_id -> (payment, result)
        self.lock = Lock()               # the web server handles requests in several threads

    def score(self, payment):
        """payment: a dictionary with the message fields. Raises InvalidTransaction or PaymentConflict."""
        txn = parse_message(json.dumps(payment))                # the same rules as for Kafka messages
        with self.lock:
            if txn.txn_id in self.results:
                earlier, result = self.results[txn.txn_id]
                if earlier != txn:
                    raise PaymentConflict(f"{txn.txn_id} was already used for a different payment")
                return result
            result = self._score(txn)
            self.results[txn.txn_id] = (txn, result)
            return result

    def _score(self, txn):
        s = self.scorer
        try:
            features = s.engine.process(txn)
        except LatePayment:
            clock = datetime.fromtimestamp(s.engine.now, timezone.utc).strftime(TIME_FORMAT)
            raise PaymentConflict(f"payments must be in time order: the latest one so far is from {clock}, "
                                  f"this one is from {txn.timestamp.strftime(TIME_FORMAT)}") from None

        amount_usd = txn.amount_paid * s.engine.usd_per_unit[txn.payment_currency]
        raw = pd.DataFrame([features], columns=s.feature_columns)
        X = s.prepare(raw, s.feature_columns, True)
        scores = np.asarray(s.model.predict_proba(X)[:, 1], dtype="float64")
        why = s.reasons_factory(s.model, X, raw.assign(amount_usd=amount_usd))(np.array([0]))[0]
        tier = str(s.risk_scorer.tier(scores)[0])
        impact = why.get("payment_format_impact")
        return {
            "txn_id": txn.txn_id,
            "risk_score": float(s.risk_scorer.risk_score(scores)[0]),
            "risk_tier": tier,
            "is_alert": tier in ALERT_TIERS,
            "est_probability": round(float(s.risk_scorer.probability(scores)[0]), 4),
            "model_score": round(float(scores[0]), 6),
            "amount_usd": round(float(amount_usd), 2),
            "reasons": reasons_list(why),
            "payment_format_impact": None if impact is None else float(impact),
        }


# ---------------------------------------------------------------- alerts
class AlertBook:
    """The published batch alerts, highest risk first."""

    def __init__(self, table):
        self.table = table.drop(columns=["is_laundering", "status"], errors="ignore").reset_index(drop=True)

    @classmethod
    def load(cls, dataset="HI-Small", root="."):
        folder = dataset.lower().replace("-", "_")
        return cls(pd.read_csv(Path(root) / "outputs" / "alerts" / f"{folder}_alerts.csv"))

    def __len__(self):
        return len(self.table)

    def search(self, tier=None, payment_format=None, min_risk_score=0.0, account=None, limit=20, offset=0):
        """(number of matching alerts, one page of them)"""
        t = self.table
        keep = t["risk_score"] >= min_risk_score
        if tier:
            keep &= t["risk_tier"] == tier
        if payment_format:
            keep &= t["payment_format"] == payment_format
        if account:
            keep &= (t["from_account_id"] == account) | (t["to_account_id"] == account)
        found = t[keep]
        return len(found), [self._record(row) for row in found.iloc[offset:offset + limit].to_dict("records")]

    def get(self, alert_id):
        """One alert, or None if there is no such ID."""
        found = self.table[self.table["alert_id"] == alert_id]
        return None if found.empty else self._record(found.iloc[0].to_dict())

    @staticmethod
    def _record(row):
        return {**{name: row[name] for name in ALERT_FIELDS}, "reasons": reasons_list(row)}