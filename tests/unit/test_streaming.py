import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS, build_features
from src.producers.replay_producer import replay
from src.schema.transaction import (
    FIELDS, InvalidTransaction, Transaction, parse_message, to_message,
)
from src.streaming.check_features import compare, load_history
from src.streaming.online_features import LatePayment, OnlineFeatures
from src.streaming.source import in_time_order, iter_transactions

T = datetime(2022, 9, 9, 12, 0)
RATES = {"US Dollar": 1.0, "Euro": 1.17, "Yen": 0.0095}


def txn(n=1, sender="AAAAAA", receiver="BBBBBB", when=T, amount=100.0, **changes):
    values = dict(txn_id=f"HI-Small-{n:09d}", timestamp=when, from_bank=10, from_account=sender,
                  to_bank=20, to_account=receiver, amount_received=amount,
                  receiving_currency="US Dollar", amount_paid=amount,
                  payment_currency="US Dollar", payment_format="ACH")
    return Transaction(**{**values, **changes})


def random_payments(n=2500, seed=1):
    """Few accounts and a coarse clock, so loops, self-transfers and shared minutes are common."""
    rng = np.random.default_rng(seed)
    accounts = [f"{bank}_{i:06X}" for bank in (1, 2) for i in range(20)]
    sender = rng.choice(accounts, n)
    receiver = np.where(rng.random(n) < 0.1, sender, rng.choice(accounts, n))
    paid = rng.choice(list(RATES), n)
    split = lambda ids, part: [x.split("_")[part] for x in ids]
    return pd.DataFrame({
        "txn_id": [f"X-{i:09d}" for i in range(n)],
        "timestamp": pd.Timestamp("2022-09-01") + pd.to_timedelta(rng.integers(0, 300, n) * 20, unit="min"),
        "from_bank": [int(b) for b in split(sender, 0)], "from_account": split(sender, 1),
        "to_bank": [int(b) for b in split(receiver, 0)], "to_account": split(receiver, 1),
        "amount_received": rng.lognormal(7, 3, n), "receiving_currency": rng.choice(list(RATES), n),
        "amount_paid": rng.lognormal(7, 3, n), "payment_currency": paid,
        "payment_format": rng.choice(["ACH", "Cheque"], n),
        "from_account_id": sender, "to_account_id": receiver, "is_self_transfer": sender == receiver})


# ---------------------------------------------------------------- message format
def test_message_round_trip_and_no_label():
    raw = to_message(txn())
    assert parse_message(raw) == txn()
    assert "is_laundering" not in json.loads(raw) and "is_laundering" not in FIELDS
    assert txn().from_account_id == "10_AAAAAA"


@pytest.mark.parametrize("change, reason", [
    ({"amount_paid": 0}, "positive"), ({"amount_paid": float("nan")}, "positive"),
    ({"amount_paid": "abc"}, "wrong type"), ({"payment_currency": "Gold"}, "unknown currency"),
    ({"payment_format": "Barter"}, "unknown payment format"), ({"to_account": ""}, "missing to_account"),
    ({"timestamp": "yesterday"}, "wrong type")])
def test_bad_messages_say_what_is_wrong(change, reason):
    data = {**json.loads(to_message(txn())), **change}
    with pytest.raises(InvalidTransaction, match=reason):
        parse_message(json.dumps(data).encode())


def test_messages_that_are_not_json():
    for raw in (b"hello", b"\xff\xfe", b"[1, 2]"):
        with pytest.raises(InvalidTransaction):
            parse_message(raw)


# ---------------------------------------------------------------- live features
def test_live_features_equal_batch_features():
    payments = in_time_order(random_payments())
    batch = build_features(payments, RATES)
    engine, rows = OnlineFeatures(RATES), []
    for n, t in enumerate(iter_transactions(payments)):
        rows.append(engine.process(t))
        if n % 97 == 0:                 # cleaning up in the middle of a minute must change nothing
            engine.compact()
    table = compare(pd.DataFrame(rows), batch, FEATURE_COLUMNS)
    assert list(rows[0]) == FEATURE_COLUMNS
    assert table["different"].sum() == 0, table[table["different"] > 0]


def test_loading_history_first_gives_the_same_features():
    payments = in_time_order(random_payments(seed=2))
    batch = build_features(payments, RATES)
    cut = int(payments["timestamp"].searchsorted(pd.Timestamp("2022-09-04")))
    engine = OnlineFeatures(RATES)
    load_history(engine, payments.iloc[:cut], compact_every=100)
    live = pd.DataFrame([engine.process(t) for t in iter_transactions(payments.iloc[cut:])])
    assert compare(live, batch.iloc[cut:], FEATURE_COLUMNS)["different"].sum() == 0


def test_payments_in_the_same_minute_do_not_see_each_other():
    engine = OnlineFeatures(RATES)
    engine.process(txn(1))
    same = engine.process(txn(2))
    assert same["sender_out_count_24h"] == 0 and same["is_new_counterparty"]
    later = engine.process(txn(3, when=T + timedelta(minutes=1)))
    assert later["sender_out_count_24h"] == 2 and not later["is_new_counterparty"]


def test_window_edges():
    engine = OnlineFeatures(RATES)
    engine.process(txn(1))
    assert engine.process(txn(2, when=T + timedelta(hours=6)))["sender_out_count_6h"] == 1
    at_24h = engine.process(txn(3, when=T + timedelta(hours=24)))
    assert at_24h["sender_out_count_24h"] == 2                       # exactly 24 hours still counts
    after = engine.process(txn(4, when=T + timedelta(hours=24, minutes=1)))
    assert after["sender_out_count_24h"] == 2                        # the first payment has dropped out


def test_an_older_payment_is_refused():
    engine = OnlineFeatures(RATES)
    engine.process(txn(1))
    with pytest.raises(LatePayment):
        engine.process(txn(2, when=T - timedelta(minutes=1)))


def test_compare_reports_differences_and_missing_values():
    batch = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]})
    live = pd.DataFrame({"a": [1.0, 2.0], "b": [1.5, np.nan]})
    assert compare(live, batch, ["a", "b"])["different"].tolist() == [0, 2]


# ---------------------------------------------------------------- replay
def test_replay_waits_in_step_with_payment_time():
    now = [0.0]
    sent = []

    def sleep(seconds):
        now[0] += seconds
    payments = [txn(1), txn(2, when=T + timedelta(minutes=10)), txn(3, when=T + timedelta(minutes=30))]
    n = replay(payments, lambda key, value: sent.append((now[0], key)), speed=600,
               clock=lambda: now[0], sleep=sleep)
    assert n == 3
    assert [round(at, 6) for at, _ in sent] == [0.0, 1.0, 3.0]
    assert sent[0][1] == b"HI-Small-000000001"


def test_payments_are_sorted_by_time_then_id():
    df = pd.DataFrame({"txn_id": ["c", "b", "a"], "timestamp": pd.to_datetime(
        ["2022-09-01 00:01", "2022-09-01 00:00", "2022-09-01 00:01"])})
    assert in_time_order(df)["txn_id"].tolist() == ["b", "a", "c"]


# ---------------------------------------------------------------- settings
def test_config_and_environment_override(monkeypatch):
    from src.config import load_config
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
    kafka = load_config()["kafka"]
    assert kafka["bootstrap_servers"] == "127.0.0.1:9092" and kafka["topics"]["transactions"]
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "other:1234")
    assert load_config()["kafka"]["bootstrap_servers"] == "other:1234"
