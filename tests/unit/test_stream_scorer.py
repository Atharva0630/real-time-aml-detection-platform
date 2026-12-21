import sys
from collections import namedtuple
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS, build_features
from src.models.supervised.train_baselines import prepare_features
from src.schema.transaction import to_message
from src.scoring import risk_scoring as rs
from src.streaming.check_alerts import compare_alerts
from src.streaming.live_store import (
    LiveStore, live_alert_id, read_alerts, read_rejected, read_stats,
)
from src.streaming.online_features import OnlineFeatures
from src.streaming.source import in_time_order, iter_transactions
from src.streaming.stream_scorer import StreamScorer, consume
from tests.unit.test_streaming import RATES, T, random_payments, txn

Record = namedtuple("Record", "offset value timestamp")


class FakeModel:
    """A fixed formula instead of a trained model. Uses features from every part of the code."""
    def predict_proba(self, X):
        z = (0.6 * X["log_amount_usd"] + X["is_new_counterparty"] + 0.8 * X["sender_new_receivers_6h"]
             - 0.5 * X["amount_vs_recent_in"] + X["payment_format_ACH"] - 4).to_numpy(dtype="float64")
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


def fake_reasons(model, X, raw):
    def explain(positions):
        return [{"reason_1": f"Amount of ${raw['amount_usd'].iloc[i]:,.0f}", "reason_1_feature": "log_amount_usd",
                 "reason_1_impact": 0.5} for i in positions]
    return explain


def risk_scorer(scores):
    return rs.RiskScorer({"High": 0.02, "Medium": 0.10}).fit(scores, (scores > np.quantile(scores, 0.95)).astype(int))


def new_scorer(fitted=None):
    fitted = fitted or risk_scorer(np.linspace(0, 1, 500))
    return StreamScorer(OnlineFeatures(RATES), FakeModel(), fitted, FEATURE_COLUMNS, fake_reasons, prepare_features)


def test_live_scoring_raises_the_same_alerts_as_batch_scoring():
    payments = in_time_order(random_payments(seed=3))
    raw = build_features(payments, RATES)
    scores = FakeModel().predict_proba(prepare_features(raw, FEATURE_COLUMNS, True))[:, 1]
    fitted = risk_scorer(scores)
    tiers = fitted.tier(scores)
    batch = rs.build_alerts(raw.assign(is_laundering=0), scores, fitted.risk_score(scores), tiers,
                            fitted.probability(scores), fake_reasons(None, None, raw))

    scorer, live = new_scorer(fitted), []
    messages = [(i, to_message(t)) for i, t in enumerate(iter_transactions(payments))]
    for start in range(0, len(messages), 170):               # batches cut through shared minutes
        live += scorer.handle(messages[start:start + 170])[0]
    result = compare_alerts(pd.DataFrame(live), batch, "2030-01-01")
    assert result["batch_alerts"] == len(batch) > 100
    assert result["only_in_batch"] == [] and result["only_in_live"] == []
    assert result["different_score"] == result["different_tier"] == result["different_top_reason"] == 0
    assert scorer.stats["high"] == (tiers == "High").sum() and scorer.stats["scored"] == len(payments)


def test_duplicates_late_and_invalid_messages():
    scorer = new_scorer()
    later = txn(2, when=T + timedelta(minutes=5))
    alerts, rejected = scorer.handle([
        (0, to_message(txn(1))), (1, to_message(later)), (2, to_message(txn(1))),        # 2: sent twice
        (3, to_message(txn(3, when=T + timedelta(minutes=1)))),                           # 3: too late
        (4, b"broken"), (5, None)])
    assert scorer.stats["scored"] == 2 and scorer.stats["duplicates"] == 1
    assert [(offset, reason.split(":")[0]) for offset, reason, _ in rejected] == [
        (3, "late"), (4, "invalid"), (5, "invalid")]
    assert scorer.stats["rejected"] == 3
    assert scorer.handle([(6, b"{}")])[0] == []                   # a batch with nothing usable


class FakeConsumer:
    """Hands out prepared batches, then stays quiet while the clock runs."""
    def __init__(self, batches, clock):
        self.batches, self.clock = list(batches), clock

    def poll(self, timeout_ms, max_records):
        self.clock[0] += 1
        return {"p0": self.batches.pop(0)} if self.batches else {}

    def highwater(self, partition):
        return 601


def test_consume_saves_alerts_and_stops_when_idle(tmp_path):
    payments = in_time_order(random_payments(n=600, seed=4))
    records = [Record(i, to_message(t), 0) for i, t in enumerate(iter_transactions(payments))]
    records.append(Record(600, b"broken", 0))
    clock, path = [0.0], tmp_path / "live.sqlite"
    scorer, store = new_scorer(), LiveStore(path)
    consumer = FakeConsumer([records[:250], records[250:]], clock)
    stats = consume(consumer, "p0", scorer, store, stop_when_idle=10, clock=lambda: clock[0])
    assert stats["scored"] == 600 and stats["running"] is False
    assert stats["waiting"] == 0 and stats["per_second"] == 0     # quiet at the end
    saved = read_alerts(path)                                     # readable while the writer is open
    store.close()
    assert len(saved) == stats["high"] + stats["medium"] > 0
    assert saved["model_score"].is_monotonic_decreasing and saved["timestamp"].notna().all()
    assert read_stats(path)["scored"] == 600                      # and after it has closed
    assert read_rejected(path)["kafka_offset"].tolist() == [600]
    assert "is_laundering" not in saved


def test_scoring_the_same_messages_again_changes_nothing(tmp_path):
    messages = [(i, to_message(t)) for i, t in enumerate(iter_transactions(in_time_order(random_payments(400, 5))))]
    tables = []
    for _ in range(2):                                            # the scorer is stopped and started again
        scorer, store = new_scorer(), LiveStore(tmp_path / "live.sqlite")
        store.clear()
        store.save(*scorer.handle(messages), scorer.stats)
        store.close()
        tables.append(read_alerts(tmp_path / "live.sqlite").drop(columns="detected_at"))
    pd.testing.assert_frame_equal(*tables)


def test_live_results_before_the_first_run(tmp_path):
    assert read_alerts(tmp_path / "none.sqlite") is None and read_stats(tmp_path / "none.sqlite") == {}


def test_live_alert_id():
    assert live_alert_id("HI-Small-002132665") == "LIVE-002132665"


def test_only_complete_minutes_are_compared():
    batch = pd.DataFrame({"txn_id": ["a", "b"], "timestamp": ["2022-09-09 00:01", "2022-09-09 00:02"],
                          "model_score": [0.9, 0.8], "risk_tier": ["High", "High"], "reason_1": ["x", None]})
    live = batch.iloc[:1]
    assert compare_alerts(live, batch, "2022-09-09 00:02")["only_in_batch"] == []
    assert compare_alerts(live, batch, "2022-09-09 00:03")["only_in_batch"] == ["b"]


def test_scorer_saved_by_running_the_file_can_be_loaded(tmp_path, monkeypatch):
    # `python -m src.scoring.risk_scoring` used to save the class as __main__.RiskScorer
    main_module, path = sys.modules["__main__"], tmp_path / "scorer.joblib"
    fitted = risk_scorer(np.linspace(0, 1, 100))
    monkeypatch.setattr(rs.RiskScorer, "__module__", "__main__")
    monkeypatch.setattr(main_module, "RiskScorer", rs.RiskScorer, raising=False)
    joblib.dump(fitted, path)
    monkeypatch.undo()
    with pytest.raises(AttributeError):
        joblib.load(path)
    assert rs.load_scorer(path).cutoffs_ == fitted.cutoffs_
    assert not hasattr(main_module, "RiskScorer")
