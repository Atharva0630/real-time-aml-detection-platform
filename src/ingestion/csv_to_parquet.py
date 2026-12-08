"""
Convert raw IBM AML transaction CSV files into validated Parquet files.

- Reads the raw CSV in chunks (the raw file is never modified).
- Renames columns to snake_case and applies a fixed schema.
- Builds bank-qualified account IDs (account codes are only unique per bank).
- Assigns a stable transaction ID based on the row's position in the raw file.
- Sends rows that fail validation to a quarantine folder with a reason.
- Writes valid rows as Parquet part files.

Usage (from the project root):
    python -m src.ingestion.csv_to_parquet --dataset HI-Small
"""

import argparse
import time
from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
    "Amount Received", "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format", "Is Laundering",
]

RENAME_MAP = {
    "Timestamp": "timestamp",
    "From Bank": "from_bank",
    "Account": "from_account",
    "To Bank": "to_bank",
    "Account.1": "to_account",
    "Amount Received": "amount_received",
    "Receiving Currency": "receiving_currency",
    "Amount Paid": "amount_paid",
    "Payment Currency": "payment_currency",
    "Payment Format": "payment_format",
    "Is Laundering": "is_laundering",
}

VALID_CURRENCIES = {
    "Australian Dollar", "Bitcoin", "Brazil Real", "Canadian Dollar", "Euro",
    "Mexican Peso", "Ruble", "Rupee", "Saudi Riyal", "Shekel", "Swiss Franc",
    "UK Pound", "US Dollar", "Yen", "Yuan",
}

VALID_PAYMENT_FORMATS = {
    "ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire",
}

TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"


def check_columns(columns):
    """Raise an error if the CSV header is not what we expect."""
    if list(columns) != RAW_COLUMNS:
        raise ValueError(
            f"Unexpected columns.\nExpected: {RAW_COLUMNS}\nFound:    {list(columns)}"
        )


def transform_chunk(chunk, start_row, dataset_name):
    """
    Clean and validate one chunk of raw rows.

    Returns (valid_rows, invalid_rows). invalid_rows has an extra
    'failure_reason' column and keeps the original raw values.
    """
    check_columns(chunk.columns)
    df = chunk.rename(columns=RENAME_MAP).copy()

    # Stable ID: dataset name + 1-based row number in the raw file
    row_numbers = range(start_row + 1, start_row + 1 + len(df))
    df.insert(0, "txn_id", [f"{dataset_name}-{n:09d}" for n in row_numbers])

    # Parse types (bad values become NaT / NaN instead of crashing)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TIMESTAMP_FORMAT, errors="coerce")
    for col in ["from_bank", "to_bank", "is_laundering"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["amount_received", "amount_paid"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["from_account", "to_account", "receiving_currency",
                "payment_currency", "payment_format"]:
        df[col] = df[col].astype("string").str.strip()

    # Validation rules: each rule marks rows that FAIL it
    rules = {
        "invalid_timestamp": df["timestamp"].isna(),
        "missing_bank": df["from_bank"].isna() | df["to_bank"].isna(),
        "missing_account": df["from_account"].isna() | df["to_account"].isna()
            | (df["from_account"] == "") | (df["to_account"] == ""),
        "invalid_amount": df["amount_received"].isna() | df["amount_paid"].isna()
            | (df["amount_received"] <= 0) | (df["amount_paid"] <= 0),
        "unknown_currency": ~df["receiving_currency"].isin(VALID_CURRENCIES)
            | ~df["payment_currency"].isin(VALID_CURRENCIES),
        "unknown_payment_format": ~df["payment_format"].isin(VALID_PAYMENT_FORMATS),
        "invalid_label": ~df["is_laundering"].isin([0, 1]),
    }

    reasons = pd.Series("", index=df.index, dtype="string")
    for name, failed in rules.items():
        failed = failed.fillna(True)
        reasons = reasons.where(~failed, reasons + name + ";")
    is_invalid = reasons != ""

    invalid = chunk.loc[is_invalid].copy()
    invalid.insert(0, "txn_id", df.loc[is_invalid, "txn_id"])
    invalid["failure_reason"] = reasons[is_invalid].str.rstrip(";")

    valid = df.loc[~is_invalid].copy()
    valid["from_bank"] = valid["from_bank"].astype("int64")
    valid["to_bank"] = valid["to_bank"].astype("int64")
    valid["is_laundering"] = valid["is_laundering"].astype("int8")

    # Bank-qualified account IDs
    valid["from_account_id"] = valid["from_bank"].astype("string") + "_" + valid["from_account"]
    valid["to_account_id"] = valid["to_bank"].astype("string") + "_" + valid["to_account"]
    valid["is_self_transfer"] = valid["from_account_id"] == valid["to_account_id"]

    return valid, invalid


def convert(raw_path, output_dir, quarantine_dir, dataset_name, chunksize=500_000):
    """Read the raw CSV in chunks and write Parquet part files."""
    raw_path, output_dir, quarantine_dir = Path(raw_path), Path(output_dir), Path(quarantine_dir)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_path}")
    if output_dir.exists() and any(output_dir.glob("*.parquet")):
        raise FileExistsError(
            f"{output_dir} already has Parquet files. Delete the folder and run again."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    total_rows = valid_rows = invalid_rows = 0
    started = time.time()

    reader = pd.read_csv(raw_path, chunksize=chunksize, dtype=str, keep_default_na=False,
                         na_values=[""])
    for part, chunk in enumerate(reader):
        valid, invalid = transform_chunk(chunk, total_rows, dataset_name)

        valid.to_parquet(output_dir / f"part-{part:05d}.parquet", index=False)
        if len(invalid):
            invalid.to_csv(quarantine_dir / f"invalid-part-{part:05d}.csv", index=False)

        total_rows += len(chunk)
        valid_rows += len(valid)
        invalid_rows += len(invalid)
        print(f"Part {part:05d}: {total_rows:,} rows read "
              f"({time.time() - started:.0f}s elapsed)")

    print("\n========== CONVERSION SUMMARY ==========")
    print(f"Dataset        : {dataset_name}")
    print(f"Rows read      : {total_rows:,}")
    print(f"Valid rows     : {valid_rows:,}")
    print(f"Quarantined    : {invalid_rows:,}")
    print(f"Output folder  : {output_dir}")
    print(f"Time taken     : {time.time() - started:.0f}s")

    return {"total": total_rows, "valid": valid_rows, "invalid": invalid_rows}


def main():
    parser = argparse.ArgumentParser(description="Convert IBM AML CSV to Parquet.")
    parser.add_argument("--dataset", required=True, choices=["HI-Small", "HI-Large"])
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    folder = args.dataset.lower().replace("-", "_")  # hi_small / hi_large
    convert(
        raw_path=Path("data/raw/ibm_aml") / f"{args.dataset}_Trans.csv",
        output_dir=Path("data/processed") / folder / "transactions",
        quarantine_dir=Path("data/quarantine") / folder,
        dataset_name=args.dataset,
        chunksize=args.chunksize,
    )


if __name__ == "__main__":
    main()