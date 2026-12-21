"""
The message format for one payment on the Kafka topic (JSON, UTF-8).

Both sides use this file, so the producer and the consumer cannot drift apart.
The true label (is_laundering) is never part of a message: a real payment does
not arrive with the answer attached.
"""

import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime

from src.ingestion.csv_to_parquet import VALID_CURRENCIES, VALID_PAYMENT_FORMATS

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


class InvalidTransaction(ValueError):
    """The message cannot be used. The text says why."""


@dataclass(frozen=True, slots=True)
class Transaction:
    txn_id: str
    timestamp: datetime
    from_bank: int
    from_account: str
    to_bank: int
    to_account: str
    amount_received: float
    receiving_currency: str
    amount_paid: float
    payment_currency: str
    payment_format: str

    @property
    def from_account_id(self):
        return f"{self.from_bank}_{self.from_account}"

    @property
    def to_account_id(self):
        return f"{self.to_bank}_{self.to_account}"


FIELDS = [f.name for f in fields(Transaction)]


def to_message(txn):
    """Transaction -> bytes for Kafka."""
    data = asdict(txn)
    data["timestamp"] = txn.timestamp.strftime(TIME_FORMAT)
    return json.dumps(data, separators=(",", ":")).encode("utf-8")


def parse_message(raw):
    """Bytes from Kafka -> Transaction. Raises InvalidTransaction with the reason."""
    try:
        data = json.loads(raw)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:      # TypeError: empty message
        raise InvalidTransaction(f"not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise InvalidTransaction("not a JSON object")
    missing = [name for name in FIELDS if data.get(name) in (None, "")]
    if missing:
        raise InvalidTransaction(f"missing {', '.join(missing)}")
    try:
        txn = Transaction(
            txn_id=str(data["txn_id"]),
            timestamp=datetime.strptime(data["timestamp"], TIME_FORMAT),
            from_bank=int(data["from_bank"]), from_account=str(data["from_account"]).strip(),
            to_bank=int(data["to_bank"]), to_account=str(data["to_account"]).strip(),
            amount_received=float(data["amount_received"]),
            receiving_currency=str(data["receiving_currency"]),
            amount_paid=float(data["amount_paid"]),
            payment_currency=str(data["payment_currency"]),
            payment_format=str(data["payment_format"]))
    except (TypeError, ValueError) as exc:
        raise InvalidTransaction(f"wrong type: {exc}") from None

    # the same rules as the batch ingestion (src/ingestion/csv_to_parquet.py)
    for name in ("amount_received", "amount_paid"):
        if not 0 < getattr(txn, name) < float("inf"):          # also rejects NaN
            raise InvalidTransaction(f"{name} must be a positive number")
    for name in ("receiving_currency", "payment_currency"):
        if getattr(txn, name) not in VALID_CURRENCIES:
            raise InvalidTransaction(f"unknown currency: {getattr(txn, name)}")
    if txn.payment_format not in VALID_PAYMENT_FORMATS:
        raise InvalidTransaction(f"unknown payment format: {txn.payment_format}")
    return txn
