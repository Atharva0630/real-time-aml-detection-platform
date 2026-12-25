"""
A web API for the AML platform: score a payment, look up alerts.

Usage (from the project root):
    python -m uvicorn src.api.main:app

Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

Starting takes about half a minute, because the account history before the test period is
loaded first. Without the trained model (a fresh clone), the API still starts: the alert
endpoints work and POST /score answers 503 with the reason.

Use one worker only (the default). The account history is kept in memory, and a second
worker would have its own, different copy.
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from src.api.service import AlertBook, PaymentConflict, ScoringService
from src.schema.transaction import InvalidTransaction

PaymentFormat = Literal["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]


# ---------------------------------------------------------------- what goes in and out
class Payment(BaseModel):
    # a misspelled or extra field (such as the true label) is an error, not ignored
    model_config = ConfigDict(extra="forbid")

    txn_id: str = Field(min_length=1, max_length=100, examples=["DEMO-1"])
    timestamp: str = Field(description="YYYY-MM-DDTHH:MM:SS, not earlier than the last scored payment",
                           examples=["2022-09-09T10:00:00"])
    from_bank: int = Field(examples=[222])
    from_account: str = Field(min_length=1, max_length=100, examples=["811D80C30"])
    to_bank: int = Field(examples=[118])
    to_account: str = Field(min_length=1, max_length=100, examples=["811B6E170"])
    amount_received: float = Field(gt=0, allow_inf_nan=False, examples=[9370.64])
    receiving_currency: str = Field(examples=["US Dollar"])
    amount_paid: float = Field(gt=0, allow_inf_nan=False, examples=[9370.64])
    payment_currency: str = Field(examples=["US Dollar"])
    payment_format: PaymentFormat = Field(examples=["ACH"])


class Reason(BaseModel):
    text: str
    feature: str
    impact: float = Field(description="SHAP value: how much this pushed the model score up")


class ScoreResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())     # allows a field called model_score

    txn_id: str
    risk_score: float = Field(description="0-100: riskier than this % of validation payments")
    risk_tier: Literal["Low", "Medium", "High"]
    is_alert: bool = Field(description="True for Medium and High")
    est_probability: float
    model_score: float
    amount_usd: float
    reasons: list[Reason]
    payment_format_impact: float | None


class Alert(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    alert_id: str
    txn_id: str
    timestamp: str
    from_account_id: str
    to_account_id: str
    payment_format: str
    amount_usd: float
    risk_score: float
    risk_tier: Literal["Medium", "High"]
    est_probability: float
    model_score: float
    payment_format_impact: float | None
    reasons: list[Reason]


class AlertPage(BaseModel):
    total: int = Field(description="Alerts that match the filters, on all pages")
    limit: int
    offset: int
    items: list[Alert]


class Health(BaseModel):
    status: Literal["ok"]
    scoring_ready: bool
    scoring_problem: str | None
    payments_scored: int
    alerts_loaded: int


# ---------------------------------------------------------------- start-up
def load_scoring():
    from src.streaming.stream_scorer import build_scorer
    return ScoringService(build_scorer())


def create_app(load_scoring=load_scoring, load_alerts=AlertBook.load):
    """The two loaders can be replaced, so the tests need no trained model."""

    @asynccontextmanager
    async def lifespan(app):
        app.state.alerts = load_alerts()
        app.state.scoring, app.state.problem = None, None
        try:
            app.state.scoring = load_scoring()
        except FileNotFoundError as exc:
            app.state.problem = "The trained model or its data is missing. Run the pipeline first (see the README)."
            print(f"POST /score is not available: {exc}")
        yield

    app = FastAPI(title="AML Detection API", version="1.0.0", lifespan=lifespan,
                  description="Scores payments for money-laundering risk and lists the alerts. An educational "
                              "prototype on synthetic data: a score is a signal for human review, not proof.")

    # Plain "def", not "async def": FastAPI then runs each call in a worker thread, so a slow
    # request does not block the others.
    @app.get("/health", response_model=Health, tags=["Service"])
    def health(request: Request):
        """Is the API running, and is the model loaded?"""
        state = request.app.state
        return {"status": "ok", "scoring_ready": state.scoring is not None, "scoring_problem": state.problem,
                "payments_scored": len(state.scoring.results) if state.scoring else 0,
                "alerts_loaded": len(state.alerts)}

    @app.post("/score", response_model=ScoreResult, tags=["Scoring"],
              responses={409: {"description": "Out of time order, or the ID belongs to another payment"},
                         503: {"description": "The model is not loaded"}})
    def score(payment: Payment, request: Request):
        """
        Score one payment. It then becomes history for the payments after it, so send them in
        time order. Sending the same payment twice returns the first result again.
        """
        state = request.app.state
        if state.scoring is None:
            raise HTTPException(503, state.problem)
        try:
            return state.scoring.score(payment.model_dump())
        except InvalidTransaction as exc:
            raise HTTPException(422, str(exc)) from None
        except PaymentConflict as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/alerts", response_model=AlertPage, tags=["Alerts"])
    def list_alerts(request: Request,
                    tier: Literal["High", "Medium"] | None = None,
                    payment_format: PaymentFormat | None = None,
                    min_risk_score: float = Query(0, ge=0, le=100),
                    account: str | None = Query(None, description="Sender or receiver, such as 222_811D80C30"),
                    limit: int = Query(20, ge=1, le=100),
                    offset: int = Query(0, ge=0)):
        """The batch alerts of the test period, highest risk first."""
        total, items = request.app.state.alerts.search(tier, payment_format, min_risk_score, account, limit, offset)
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    @app.get("/alerts/{alert_id}", response_model=Alert, tags=["Alerts"],
             responses={404: {"description": "No such alert"}})
    def get_alert(alert_id: str, request: Request):
        """One alert with its reasons."""
        alert = request.app.state.alerts.get(alert_id)
        if alert is None:
            raise HTTPException(404, f"There is no alert {alert_id}")
        return alert

    return app


app = create_app()