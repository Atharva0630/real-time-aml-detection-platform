import json
from datetime import timedelta
from typing import get_args

import numpy as np
import pandas as pd
import pytest

from src.api.service import AlertBook, PaymentConflict, ScoringService
from src.ingestion.csv_to_parquet import VALID_PAYMENT_FORMATS
from src.schema.transaction import InvalidTransaction, to_message
from src.streaming.source import in_time_order, iter_transactions
from tests.unit.test_stream_scorer import new_scorer, risk_scorer
from tests.unit.test_streaming import T, random_payments, txn


def body(*args, **changes):
    """A payment as the API receives it."""
    return json.loads(to_message(txn(*args, **changes)))


def alert_book():
    rows = []
    for n, (tier, fmt, risk) in enumerate([("High", "ACH", 99.99), ("High", "Cheque", 99.95),
                                           ("Medium", "ACH", 99.5)], start=1):
        rows.append({"alert_id": f"ALERT-{n:06d}", "txn_id": f"X-{n}", "timestamp": "2022-09-09 10:00:00",
                     "from_account_id": f"1_A{n}", "to_account_id": "2_B", "payment_format": fmt,
                     "amount_usd": 100.0, "risk_score": risk, "risk_tier": tier, "est_probability": 0.5,
                     "model_score": 0.9, "status": "New", "is_laundering": 1, "payment_format_impact": 1.0,
                     "reason_1": "Amount of $100", "reason_1_feature": "log_amount_usd", "reason_1_impact": 0.5,
                     "reason_2": np.nan, "reason_2_feature": np.nan, "reason_2_impact": np.nan})
    return AlertBook(pd.DataFrame(rows))


# ---------------------------------------------------------------- scoring
def test_api_gives_the_same_results_as_the_kafka_scorer():
    payments = list(iter_transactions(in_time_order(random_payments(n=600, seed=6))))
    fitted = risk_scorer(np.linspace(0, 0.5, 500))              # low cut-offs, so there are many alerts
    kafka_alerts, _ = new_scorer(fitted).handle([(i, to_message(t)) for i, t in enumerate(payments)])
    service = ScoringService(new_scorer(fitted))
    results = [service.score(json.loads(to_message(t))) for t in payments]

    from_api = {r["txn_id"]: r for r in results if r["is_alert"]}
    assert len(from_api) == len(kafka_alerts) > 20
    for alert in kafka_alerts:
        result = from_api[alert["txn_id"]]
        for name in ("risk_score", "risk_tier", "est_probability", "model_score", "amount_usd"):
            assert result[name] == alert[name]
        assert result["reasons"][0]["text"] == alert["reason_1"]


def test_sending_a_payment_again_returns_the_first_result_and_counts_it_once():
    service, once = ScoringService(new_scorer()), ScoringService(new_scorer())
    later = body(2, when=T + timedelta(minutes=5))
    first = service.score(body(1))
    assert service.score(body(1)) == first
    once.score(body(1))
    assert service.score(later) == once.score(later)            # the repeat left no trace in the history
    with pytest.raises(PaymentConflict, match="different payment"):
        service.score(body(1, amount=5.0))


def test_payments_must_be_in_time_order():
    service = ScoringService(new_scorer())
    service.score(body(1))
    with pytest.raises(PaymentConflict, match="2022-09-09T12:00:00.*2022-09-09T11:59:00"):
        service.score(body(2, when=T - timedelta(minutes=1)))
    service.score(body(3))                                       # the same minute is fine
    assert set(service.results) == {txn(1).txn_id, txn(3).txn_id}


def test_invalid_payment_is_refused():
    with pytest.raises(InvalidTransaction, match="unknown currency"):
        ScoringService(new_scorer()).score(body(payment_currency="Gold"))


# ---------------------------------------------------------------- alerts
def test_alert_filters_and_pages():
    book = alert_book()
    ids = lambda **filters: [a["alert_id"][-1] for a in book.search(**filters)[1]]
    assert ids() == ["1", "2", "3"]
    assert ids(tier="High") == ["1", "2"] and ids(payment_format="ACH") == ["1", "3"]
    assert ids(min_risk_score=99.9) == ["1", "2"] and ids(account="1_A3") == ["3"] and ids(account="9_Z") == []
    total, page = book.search(limit=1, offset=1)
    assert total == 3 and [a["alert_id"] for a in page] == ["ALERT-000002"]


def test_alerts_never_contain_the_true_label():
    alert = alert_book().get("ALERT-000001")
    assert "is_laundering" not in alert and "is_laundering" not in alert_book().table
    assert alert["reasons"] == [{"text": "Amount of $100", "feature": "log_amount_usd", "impact": 0.5}]
    assert alert_book().get("ALERT-999999") is None


def test_the_published_alerts_can_be_loaded():
    book = AlertBook.load()
    tiers = pd.read_csv("outputs/metrics/hi_small_risk_tiers.csv").set_index("tier")["transactions"]
    total, page = book.search(tier="High", limit=5)
    assert len(book) == tiers["High"] + tiers["Medium"] and total == tiers["High"] and len(page) == 5
    json.dumps(page, allow_nan=False)                            # everything can be sent as JSON


# ---------------------------------------------------------------- the web layer
@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from src.api.main import create_app
    with TestClient(create_app(lambda: ScoringService(new_scorer()), alert_book)) as test_client:
        yield test_client


def test_score_endpoint(client):
    answer = client.post("/score", json=body(1))
    assert answer.status_code == 200
    assert answer.json()["txn_id"] == txn(1).txn_id and 0 <= answer.json()["risk_score"] <= 100
    health = client.get("/health").json()
    assert health["scoring_ready"] is True and health["payments_scored"] == 1 and health["alerts_loaded"] == 3


@pytest.mark.parametrize("change", [
    {"amount_paid": -5}, {"payment_currency": "Gold"}, {"payment_format": "Barter"},
    {"timestamp": "yesterday"}, {"is_laundering": 1}, {"to_account": ""}])
def test_bad_payments_get_422(client, change):
    assert client.post("/score", json={**body(1), **change}).status_code == 422
    assert client.get("/health").json()["payments_scored"] == 0


def test_conflicts_get_409(client):
    client.post("/score", json=body(1))
    late = client.post("/score", json=body(2, when=T - timedelta(days=1)))
    assert late.status_code == 409 and "time order" in late.json()["detail"]


def test_alert_endpoints(client):
    page = client.get("/alerts", params={"tier": "High", "limit": 1}).json()
    assert page["total"] == 2 and len(page["items"]) == 1 and "is_laundering" not in page["items"][0]
    assert client.get("/alerts/ALERT-000003").json()["risk_tier"] == "Medium"
    assert client.get("/alerts/ALERT-999999").status_code == 404
    assert client.get("/alerts", params={"limit": 1000}).status_code == 422


def test_without_a_model_the_alerts_still_work():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from src.api.main import create_app

    def no_model():
        raise FileNotFoundError("metadata.json")

    with TestClient(create_app(no_model, alert_book)) as client:
        assert client.post("/score", json=body(1)).status_code == 503
        assert client.get("/health").json()["scoring_ready"] is False
        assert client.get("/alerts").json()["total"] == 3


def test_payment_formats_match_the_ingestion_rules():
    pytest.importorskip("fastapi")
    from src.api.main import PaymentFormat
    assert set(get_args(PaymentFormat)) == VALID_PAYMENT_FORMATS