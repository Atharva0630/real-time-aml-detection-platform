"""Read past payments from the processed Parquet files, in time order."""

import json
from pathlib import Path

import pandas as pd

from src.schema.transaction import FIELDS, Transaction


def load_metadata(dataset="HI-Small"):
    """Split dates and exchange rates saved by build_features."""
    folder = dataset.lower().replace("-", "_")
    return json.loads((Path("data/features") / folder / "metadata.json").read_text())


def load_payments(dataset, start, end, columns=FIELDS):
    """
    Payments in [start, end), oldest first. The raw file is NOT in time order, so the
    sort matters. Only the message fields are read, never the label.
    """
    folder = dataset.lower().replace("-", "_")
    df = pd.read_parquet(Path("data/processed") / folder / "transactions", columns=list(columns),
                         filters=[("timestamp", ">=", pd.Timestamp(start)),
                                  ("timestamp", "<", pd.Timestamp(end))])
    return in_time_order(df)


def in_time_order(df):
    return df.sort_values(["timestamp", "txn_id"], kind="stable").reset_index(drop=True)


def iter_transactions(df):
    """The rows of a table as Transaction objects."""
    columns = [df[name].dt.to_pydatetime().tolist() if name == "timestamp" else df[name].tolist()
               for name in FIELDS]
    for values in zip(*columns):
        yield Transaction(*values)
