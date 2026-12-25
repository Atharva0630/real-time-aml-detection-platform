"""
Import payment data from any bank: match the columns, clean the rows, build the features.

The IBM files have their own reader (csv_to_parquet.py), which expects IBM's exact columns.
This one is told which column holds what, so it can read other CSV files too.

    CSV -> match columns -> check every row -> data/processed/<name>/transactions
                                 |          -> 28 features, split by date -> data/features/<name>
                                 +-> rows that fail, with the reason -> data/quarantine/<name>

The results have the same layout as the IBM data, so the training step works on them:
    python -m src.models.supervised.train_baselines --dataset <name>

Use the dashboard page "Import data", or the command line for large files:
    python -m src.ingestion.import_data payments.csv --name my_bank
    python -m src.ingestion.import_data payments.csv --name my_bank --map amount=Value --currency Rupee

Nothing is dropped silently: every row is either accepted or in the quarantine file.
"""

import argparse
import csv
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_features import FEATURE_COLUMNS, WINDOW, build_features, estimate_usd_rates
from src.ingestion.csv_to_parquet import VALID_PAYMENT_FORMATS

MAX_ROWS = 6_000_000            # building features for 5 million rows already needs 4.5 GB of memory
SAMPLE_ROWS = 100_000
OTHER = "Other"                 # a payment format the model has no name for
SHARES = (0.6, 0.8)             # train up to 60% of the rows, validation up to 80%, test the rest
RESERVED = {"hi_small", "hi_medium", "hi_large", "li_small", "li_medium", "li_large"}


class ImportProblem(ValueError):
    """The file cannot be imported like this. The text says why, for the user."""


# ---------------------------------------------------------------- the columns
@dataclass(frozen=True)
class Field:
    label: str
    required: bool
    aliases: tuple
    help: str = ""


FIELDS = {
    "timestamp": Field("Date and time", True, (
        "timestamp", "datetime", "transactiondatetime", "transactiontimestamp", "transactiontime",
        "txndatetime", "txntime", "date", "transactiondate", "txndate", "valuedate", "bookingdate")),
    "time": Field("Time, if it has its own column", False, ("time", "timeofday")),
    "from_account": Field("Sender account", True, (
        "fromaccount", "senderaccount", "sender", "account", "sourceaccount", "source", "payeraccount", "payer",
        "nameorig", "debitaccount", "originaccount", "accountfrom", "fromacct", "senderaccountnumber",
        "senderid", "fromaccountid", "fromaccountnumber", "remitteraccount", "orig")),
    "to_account": Field("Receiver account", True, (
        "toaccount", "receiveraccount", "receiver", "account1", "destinationaccount", "destination", "dest",
        "payeeaccount", "payee", "namedest", "creditaccount", "beneficiaryaccount", "beneficiary", "accountto",
        "toacct", "receiveraccountnumber", "receiverid", "toaccountid", "toaccountnumber", "target")),
    "from_bank": Field("Sender bank", False, (
        "frombank", "senderbank", "sourcebank", "payerbank", "senderbankid", "frombankid", "senderifsc",
        "remitterbank", "senderbanklocation"),
        "Without it, all accounts count as one bank."),
    "to_bank": Field("Receiver bank", False, (
        "tobank", "receiverbank", "destinationbank", "payeebank", "beneficiarybank", "receiverbankid", "tobankid",
        "receiverifsc", "receiverbanklocation")),
    "amount": Field("Amount paid", True, (
        "amountpaid", "amount", "transactionamount", "txnamount", "value", "amt", "paidamount")),
    "amount_received": Field("Amount received", False, ("amountreceived", "receivedamount"),
                             "Only needed when payments change currency."),
    "payment_currency": Field("Currency paid", False, (
        "paymentcurrency", "currency", "currencycode", "transactioncurrency", "ccy", "sentcurrency")),
    "receiving_currency": Field("Currency received", False, ("receivingcurrency", "receivedcurrency")),
    "payment_format": Field("Payment type", False, (
        "paymentformat", "paymenttype", "paymentmethod", "transactiontype", "txntype", "type", "channel", "mode",
        "paymentmode")),
    "is_laundering": Field("Laundering label", False, (
        "islaundering", "laundering", "label", "issuspicious", "suspicious", "isfraud", "fraud", "issar", "target",
        "class"),
        "1 / 0 or yes / no. Without it, the data can be cleaned but no model can be trained on it."),
}

CURRENCY_NAMES = {
    "AUD": "Australian Dollar", "BTC": "Bitcoin", "BRL": "Brazil Real", "CAD": "Canadian Dollar", "EUR": "Euro",
    "MXN": "Mexican Peso", "RUB": "Ruble", "INR": "Rupee", "RS": "Rupee", "SAR": "Saudi Riyal", "ILS": "Shekel",
    "CHF": "Swiss Franc", "GBP": "UK Pound", "USD": "US Dollar", "JPY": "Yen", "CNY": "Yuan",
    "INDIANRUPEE": "Rupee", "INDIANRUPEES": "Rupee", "RUPEES": "Rupee", "UKPOUNDS": "UK Pound",
    "POUNDSTERLING": "UK Pound", "JAPANESEYEN": "Yen", "CHINESEYUAN": "Yuan", "DOLLAR": "US Dollar",
    "USDOLLARS": "US Dollar",
}

# Rough values of one unit in US dollars, for files whose own payments do not show the rate.
# They only bring amounts to a similar size: the features use the logarithm of the amount.
ROUGH_USD = {
    "US Dollar": 1.0, "Euro": 1.1, "UK Pound": 1.3, "Swiss Franc": 1.15, "Australian Dollar": 0.66,
    "Canadian Dollar": 0.73, "Rupee": 0.012, "Yen": 0.0067, "Yuan": 0.14, "Mexican Peso": 0.055,
    "Brazil Real": 0.18, "Ruble": 0.012, "Saudi Riyal": 0.267, "Shekel": 0.28, "Bitcoin": 60_000.0,
}

FORMAT_ALIASES = {
    "ACH": ("ach", "neft", "imps", "upi", "sepa", "banktransfer", "transfer", "directdebit", "nach", "eft", "ecs"),
    "Wire": ("wire", "wiretransfer", "rtgs", "swift", "crossborder"),
    "Cash": ("cash", "cashdeposit", "cashwithdrawal", "cashin", "cashout", "atm"),
    "Cheque": ("cheque", "check", "chq", "demanddraft", "dd"),
    "Credit Card": ("creditcard", "card", "cc"),
    "Bitcoin": ("bitcoin", "btc", "crypto"),
    "Reinvestment": ("reinvestment",),
}

LABELS = {"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1, "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0}


def _plain(text):
    """'Sender_Account ' -> 'senderaccount'"""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def guess_mapping(columns):
    """{field: column} for every column whose name is recognised. The user can correct it."""
    names, used, mapping = {}, set(), {}
    for column in columns:
        names.setdefault(_plain(column), column)
    for key, spec in FIELDS.items():
        for alias in spec.aliases:
            column = names.get(alias)
            if column is not None and column not in used:
                mapping[key] = column
                used.add(column)
                break
    if "timestamp" not in mapping and "time" in mapping:      # one column called "Time" holds everything
        mapping["timestamp"] = mapping.pop("time")
    return mapping


def guess_format(value):
    name = _plain(value)
    return next((target for target, aliases in FORMAT_ALIASES.items() if name in aliases), OTHER)


def currency_name(value):
    """'usd' -> 'US Dollar'. An unknown currency keeps its own name."""
    text = str(value).strip()
    known = {_plain(n): n for n in CURRENCY_NAMES.values()}
    return known.get(_plain(text)) or CURRENCY_NAMES.get(_plain(text).upper(), text)


# ---------------------------------------------------------------- reading
def _rewind(source):
    if hasattr(source, "seek"):
        source.seek(0)
    return source


def file_style(source):
    """The separator and text encoding of a CSV file (a path or an uploaded file)."""
    if hasattr(source, "read"):
        head = _rewind(source).read(200_000)
        _rewind(source)
    else:
        with open(source, "rb") as f:
            head = f.read(200_000)
    if not head.strip():
        raise ImportProblem("The file is empty.")
    if b"\x00" in head or head[:2] == b"PK":
        raise ImportProblem("This is not a CSV file. In Excel, use Save As and choose CSV UTF-8.")
    head = head[: head.rfind(b"\n") + 1] or head               # do not cut a letter in half
    try:
        text, encoding = head.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        text, encoding = head.decode("latin-1"), "latin-1"
    first = text.splitlines()[0]
    counts = {sep: len(next(csv.reader([first], delimiter=sep))) for sep in ",;\t|"}
    separator = max(counts, key=counts.get)
    if counts[separator] < 4:
        raise ImportProblem("The first line must hold the column names, and at least 4 columns are needed.")
    return {"sep": separator, "encoding": encoding}


def read_chunks(source, chunksize=500_000, nrows=None):
    """The file as text, in parts. Nothing is converted yet, so '007' stays '007'."""
    style = file_style(source)
    try:
        # index_col=False: a row with too many values is an error, never a shifted row
        yield from pd.read_csv(_rewind(source), dtype=str, keep_default_na=False, na_values=[""], index_col=False,
                               chunksize=chunksize, nrows=nrows, on_bad_lines="error", **style)
    except pd.errors.ParserError as exc:
        raise ImportProblem(f"A row does not have the same number of values as the header: {exc}") from None
    except UnicodeDecodeError:
        raise ImportProblem("The file mixes text encodings. Save it again as CSV UTF-8.") from None


def read_sample(source, rows=SAMPLE_ROWS):
    sample = next(read_chunks(source, chunksize=rows, nrows=rows), None)
    if sample is None or sample.empty:
        raise ImportProblem("The file has column names but no rows.")
    return sample


# ---------------------------------------------------------------- dates
_DATES = ["%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y",
          "%m/%d/%Y", "%m-%d-%Y"]
_TIMES = [" %H:%M:%S", " %H:%M", "T%H:%M:%S", "T%H:%M", " %H:%M:%S.%f", "T%H:%M:%S.%f", " %I:%M %p", " %I:%M:%S %p", ""]


def date_text(df, mapping):
    text = df[mapping["timestamp"]].str.strip()
    if mapping.get("time"):
        text = text + " " + df[mapping["time"]].str.strip()
    return text.str.replace(r"Z$", "", regex=True)


def detect_date_formats(text):
    """
    Every date format that fits the sample best. More than one means that the file does not
    say: 03/04/2026 can be 3 April or March 4, so the user has to choose.
    """
    values = pd.Series(text.dropna().unique()[:5000], dtype="object")
    if values.empty:
        return []
    fits = {}
    for date in _DATES:
        for time in _TIMES:
            parsed = pd.to_datetime(values, format=date + time, errors="coerce")
            share = float(parsed.notna().mean())
            if share >= 0.5:
                fits[date + time] = share
    best = max(fits.values(), default=0)
    return [fmt for fmt, share in fits.items() if share == best]


# ---------------------------------------------------------------- cleaning
@dataclass
class Options:
    mapping: dict                                  # field -> column name
    date_format: str
    currency: str = "US Dollar"                    # used when the file has no currency column
    formats: dict = field(default_factory=dict)    # payment type in the file -> one of the model's names
    rates: dict = field(default_factory=dict)      # currency -> value in US dollars, given by the user


def check_mapping(mapping, columns):
    missing = [spec.label for key, spec in FIELDS.items() if spec.required and not mapping.get(key)]
    if missing:
        raise ImportProblem(f"Choose a column for: {', '.join(missing)}")
    for key, column in mapping.items():
        if key not in FIELDS:
            raise ImportProblem(f"Unknown field: {key}. The fields are {', '.join(FIELDS)}")
        if column not in columns:
            raise ImportProblem(f"The file has no column called {column}")
    chosen = list(mapping.values())
    twice = sorted({c for c in chosen if chosen.count(c) > 1})
    if twice:
        raise ImportProblem(f"Used for more than one field: {', '.join(twice)}")


_NUMBER = re.compile(r"(\d+|\d{1,3}(,\d{2,3})*,\d{3})(\.\d*)?([eE][+-]?\d+)?")


def parse_amounts(text):
    """
    '1,00,000.50' and 'Rs. 250' become numbers. Anything unclear, such as '12,50' (a decimal
    comma?), becomes missing and is quarantined instead of being read as 1250.
    """
    cleaned = (text.str.strip().str.replace(r"^(?:[A-Za-z]{2,3}\.?|[$€£¥₹])\s*", "", regex=True))
    good = cleaned.map(lambda v: isinstance(v, str) and _NUMBER.fullmatch(v) is not None).astype(bool)
    return pd.to_numeric(cleaned.where(good).str.replace(",", ""), errors="coerce").astype("float64")


def clean_chunk(chunk, options, start_row, name):
    """(valid rows in the project's layout, rows that failed with the reason)"""
    m = options.mapping
    column = lambda key: chunk[m[key]].astype("string").str.strip()
    df = pd.DataFrame(index=chunk.index)
    df["txn_id"] = [f"{name}-{n:09d}" for n in range(start_row + 1, start_row + 1 + len(chunk))]
    df["timestamp"] = pd.to_datetime(date_text(chunk, m), format=options.date_format, errors="coerce")
    for side in ("from", "to"):
        df[f"{side}_bank"] = column(f"{side}_bank") if m.get(f"{side}_bank") else "1"
        df[f"{side}_bank"] = df[f"{side}_bank"].astype("string")
        df[f"{side}_account"] = column(f"{side}_account")
    df["amount_paid"] = parse_amounts(chunk[m["amount"]])
    df["amount_received"] = parse_amounts(chunk[m["amount_received"]]) if m.get("amount_received") else df["amount_paid"]

    def currencies(key):
        values = column(key)
        return values.map({v: currency_name(v) for v in values.dropna().unique()}).astype("string")

    df["payment_currency"] = currencies("payment_currency") if m.get("payment_currency") else options.currency
    df["receiving_currency"] = (currencies("receiving_currency") if m.get("receiving_currency")
                                else df["payment_currency"])
    if m.get("payment_format"):
        types = column("payment_format").fillna("")
        df["payment_format"] = types.map({v: options.formats.get(v, guess_format(v)) for v in types.unique()})
    else:
        df["payment_format"] = OTHER
    if m.get("is_laundering"):
        df["is_laundering"] = column("is_laundering").str.lower().map(LABELS).astype("float64")
    else:
        df["is_laundering"] = 0.0                              # a placeholder, see "has_labels" in the report
    for text in ("payment_currency", "receiving_currency", "payment_format"):
        df[text] = df[text].astype("string")

    empty = lambda name: df[name].isna() | (df[name] == "")
    rules = {
        "invalid_timestamp": df["timestamp"].isna(),
        "missing_bank": empty("from_bank") | empty("to_bank"),
        "missing_account": empty("from_account") | empty("to_account"),
        "invalid_amount": ~((df["amount_paid"] > 0) & (df["amount_received"] > 0)),
        "missing_currency": empty("payment_currency") | empty("receiving_currency"),
        "invalid_label": df["is_laundering"].isna(),
    }
    reasons = np.full(len(df), "", dtype=object)
    for rule, failed in rules.items():
        reasons[failed.fillna(True).to_numpy(dtype=bool)] += rule + ";"
    bad = reasons != ""

    invalid = chunk.loc[bad].copy()
    invalid.insert(0, "row", np.arange(start_row + 1, start_row + 1 + len(chunk))[bad])
    invalid["failure_reason"] = pd.Series([r.rstrip(";") for r in reasons[bad]], index=invalid.index, dtype="str")

    valid = df.loc[~bad].copy()
    valid["is_laundering"] = valid["is_laundering"].astype("int8")
    valid["from_account_id"] = valid["from_bank"] + "_" + valid["from_account"]
    valid["to_account_id"] = valid["to_bank"] + "_" + valid["to_account"]
    valid["is_self_transfer"] = valid["from_account_id"] == valid["to_account_id"]
    return valid, invalid


# ---------------------------------------------------------------- split and rates
def choose_splits(timestamps):
    """
    Train, validation and test periods in time order, about 60/20/20 by rows. The borders are
    at midnight when that stays close to the shares, otherwise at an exact time.
    """
    ts = pd.Series(np.sort(timestamps.to_numpy()))
    n, day = len(ts), pd.Timedelta(days=1)

    def border(share):
        exact = ts.iloc[int(share * n)]
        nights = [exact.normalize(), exact.normalize() + day]
        off, night = min((abs(float((ts < t).mean()) - share), t) for t in nights)
        return night if off <= 0.1 else exact

    first, second = (border(s) for s in SHARES)
    start, end = ts.iloc[0].normalize(), ts.iloc[-1].normalize() + day
    if not (ts.iloc[0] < first < second <= ts.iloc[-1]):
        raise ImportProblem("The payments cover too short a time to split them into training, validation and "
                            "test periods.")
    points = [t.isoformat() for t in (start, first, second, end)]
    return {name: [points[i], points[i + 1]] for i, name in enumerate(("train", "val", "test"))}


def assign_splits(timestamps, splits):
    result = pd.Series("", index=timestamps.index, dtype="object")
    for name, (start, end) in splits.items():
        result[(timestamps >= pd.Timestamp(start)) & (timestamps < pd.Timestamp(end))] = name
    return result


def usd_rates(train, currencies, given=None, both_amounts=True):
    """
    ({currency: value in US dollars}, where they come from). Rates seen in the training
    payments are used when they cover every currency, otherwise the rough table.
    """
    given = {c: float(r) for c, r in (given or {}).items()}
    try:
        if not both_amounts:                                   # one amount says nothing about the rate
            raise ValueError
        rates, origin = estimate_usd_rates(train), "estimated from the training payments"
    except ValueError:
        rates, origin = dict(ROUGH_USD), "rough built-in values"
    if set(currencies) - set(rates):                           # a currency that starts after the training period
        rates = {**ROUGH_USD, **rates}
    rates.update(given)
    unknown = sorted(set(currencies) - set(rates))
    if unknown:
        raise ImportProblem(f"Give the value in US dollars of one unit of: {', '.join(unknown)}")
    if given:
        origin += ", with your own values for " + ", ".join(sorted(given))
    if set(currencies) == {"US Dollar"}:
        origin = "not needed, everything is in US dollars"
    return {c: float(rates[c]) for c in sorted(currencies)}, origin


# ---------------------------------------------------------------- the whole import
def dataset_name(text):
    """'My Bank 2026' -> 'my_bank_2026', used for folders and with --dataset."""
    name = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    if not 2 <= len(name) <= 40:
        raise ImportProblem("Give the dataset a name of 2 to 40 letters or digits.")
    if name in RESERVED:
        raise ImportProblem(f"{name} is reserved for the IBM data. Choose another name.")
    return name


def folders(name, root="."):
    data = Path(root) / "data"
    return {"processed": data / "processed" / name, "features": data / "features" / name,
            "quarantine": data / "quarantine" / name}


def imported_datasets(root="."):
    """The reports of all earlier imports, newest first."""
    reports = [json.loads(p.read_text(encoding="utf-8"))
               for p in (Path(root) / "data" / "processed").glob("*/import.json")]
    return sorted(reports, key=lambda r: r["created"], reverse=True)


def prepare(source, options, name, root=".", replace=False, progress=None, chunksize=500_000, max_rows=MAX_ROWS):
    """Clean, build features, save. Returns the report. Nothing is written if a step fails."""
    say = progress or (lambda text: None)
    name = dataset_name(name)
    paths = folders(name, root)
    exists = [p for p in paths.values() if p.exists()]
    if exists and not (paths["processed"] / "import.json").exists():
        raise ImportProblem(f"{exists[0]} exists but was not made by an import. Choose another name.")
    if exists and not replace:
        raise ImportProblem(f"There is already a dataset called {name}. Choose another name or replace it.")

    good, bad, total = [], [], 0
    for chunk in read_chunks(source, chunksize):
        if total == 0:
            check_mapping(options.mapping, list(chunk.columns))
        valid, invalid = clean_chunk(chunk, options, total, name)
        good.append(valid)
        bad.append(invalid)
        total += len(chunk)
        say(f"Checked {total:,} rows")
        if total > max_rows:
            raise ImportProblem(f"The file has more than {max_rows:,} rows, too many to build features for in "
                                "memory. Use a shorter period.")
    if not total:
        raise ImportProblem("The file has column names but no rows.")
    df, rejected = pd.concat(good, ignore_index=True), pd.concat(bad, ignore_index=True)
    del good, bad
    reasons = rejected["failure_reason"].str.split(";").explode().value_counts()
    if df.empty:
        raise ImportProblem(f"No row passed the checks. Most common reason: {reasons.index[0]}. "
                            "Check the matched columns and the date format.")

    has_labels = bool(options.mapping.get("is_laundering"))
    splits = choose_splits(df["timestamp"])
    df["split"] = assign_splits(df["timestamp"], splits)
    currencies = set(df["payment_currency"]) | set(df["receiving_currency"])
    rates, origin = usd_rates(df[df["split"] == "train"], currencies, options.rates,
                              bool(options.mapping.get("amount_received")))

    say("Building the features")
    table = build_features(df, rates)
    keep = ["txn_id", "timestamp", "from_account_id", "to_account_id", "amount_usd", *FEATURE_COLUMNS]
    keep += ["is_laundering"] if has_labels else []
    parts = {s: table.loc[table["split"] == s, keep] for s in splits}
    split_rows = [{"part": s, "from": splits[s][0], "to": splits[s][1], "rows": len(p),
                   "laundering": int(p["is_laundering"].sum()) if has_labels else None}
                  for s, p in parts.items()]

    problems, warnings = [], []
    if not has_labels:
        problems.append("There is no laundering label, so a model cannot be trained on this data.")
    else:
        problems += [f"There is no laundering payment in the {r['part']} part." for r in split_rows
                     if r["laundering"] == 0]
        problems += [f"Every payment in the {r['part']} part is laundering." for r in split_rows
                     if r["laundering"] == r["rows"]]
        few = [r["part"] for r in split_rows if 0 < r["laundering"] < 50]
        if few:
            warnings.append(f"Fewer than 50 laundering payments in: {', '.join(few)}. Results will be unstable.")
    if len(rejected) > 0.05 * total:
        warnings.append(f"{len(rejected) / total:.0%} of the rows were rejected. Check the matched columns.")
    if (df["timestamp"] == df["timestamp"].dt.normalize()).all():
        warnings.append("The dates have no time of day. Payments of the same day cannot be put in order, so the "
                        "account history features are weaker.")
    compared = ["timestamp", "from_account_id", "to_account_id", "amount_paid", "payment_currency", "payment_format"]
    repeats = int(df.duplicated(compared).sum())
    if repeats:
        warnings.append(f"{repeats:,} payments are identical to an earlier one. They were kept, because equal "
                        "payments can be real.")
    other = df["payment_format"].eq(OTHER).mean()
    if other > 0:
        warnings.append(f"{other:.0%} of the payments have a payment type that the model does not know ({OTHER}).")
    if len(rates) > 1 or "US Dollar" not in rates:
        warnings.append(f"Exchange rates: {origin}.")

    report = {
        "name": name, "created": datetime.now().isoformat(timespec="seconds"),
        "rows": total, "accepted": len(df), "rejected": len(rejected),
        "rejected_reasons": {k: int(v) for k, v in reasons.items()},
        "accounts": int(pd.concat([df["from_account_id"], df["to_account_id"]]).nunique()),
        "from": df["timestamp"].min().isoformat(), "to": df["timestamp"].max().isoformat(),
        "has_labels": has_labels, "laundering": int(df["is_laundering"].sum()) if has_labels else None,
        "splits": split_rows, "ready_for_training": not problems, "problems": problems, "warnings": warnings,
        "usd_per_unit": rates, "options": asdict(options),
    }

    say("Saving")
    for path in exists:                                        # checked above: made by an earlier import
        shutil.rmtree(path)
    for path in paths.values():
        path.mkdir(parents=True)
    (paths["processed"] / "transactions").mkdir()
    clean = df.drop(columns=["split"] if has_labels else ["split", "is_laundering"])
    clean.to_parquet(paths["processed"] / "transactions" / "part-00000.parquet", index=False)
    if len(rejected):
        rejected.to_csv(paths["quarantine"] / "rejected.csv", index=False)
    if has_labels:
        for part, rows in parts.items():
            rows.to_parquet(paths["features"] / f"{part}.parquet", index=False)
    else:
        table[keep].to_parquet(paths["features"] / "all.parquet", index=False)
    (paths["features"] / "metadata.json").write_text(json.dumps({
        "dataset": name, "splits": splits, "window": WINDOW, "feature_columns": FEATURE_COLUMNS,
        "usd_per_unit": rates, "has_labels": has_labels}, indent=2), encoding="utf-8")
    (paths["processed"] / "import.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------- command line
def _pairs(items, what):
    pairs = {}
    for item in items or []:
        key, equals, value = item.partition("=")
        if not equals:
            sys.exit(f"Write {what} as {what.split()[0].upper()}=VALUE, not {item}")
        pairs[key.strip()] = value.strip()
    return pairs


def print_report(report):
    print("\n========== IMPORT ==========")
    print(f"Dataset   : {report['name']}  ({report['from'][:10]} to {report['to'][:10]})")
    print(f"Rows      : {report['rows']:,} read, {report['accepted']:,} accepted, {report['rejected']:,} rejected")
    for reason, count in report["rejected_reasons"].items():
        print(f"            {reason}: {count:,}")
    print(f"Accounts  : {report['accounts']:,}")
    for r in report["splits"]:
        labels = "" if r["laundering"] is None else f", {r['laundering']:,} laundering"
        print(f"{r['part']:<10}: {r['rows']:,} rows{labels}")
    for text in report["warnings"]:
        print(f"Note      : {text}")
    for text in report["problems"]:
        print(f"PROBLEM   : {text}")
    if report["ready_for_training"]:
        print(f"\nReady for training:\n  python -m src.models.supervised.train_baselines --dataset {report['name']}")


def main():
    parser = argparse.ArgumentParser(description="Import payment data from a CSV file.")
    parser.add_argument("file")
    parser.add_argument("--name", required=True, help="Name of the dataset, such as my_bank")
    parser.add_argument("--map", nargs="*", metavar="FIELD=COLUMN", help=f"Fields: {', '.join(FIELDS)}")
    parser.add_argument("--date-format", help="Such as %%d/%%m/%%Y %%H:%%M. Needed only when it is unclear.")
    parser.add_argument("--currency", default="US Dollar", help="When the file has no currency column")
    parser.add_argument("--rate", nargs="*", metavar="CURRENCY=USD", help="Value of one unit in US dollars")
    parser.add_argument("--replace", action="store_true", help="Replace an earlier import with this name")
    args = parser.parse_args()
    try:
        if not Path(args.file).is_file():
            raise ImportProblem(f"File not found: {args.file}")
        sample = read_sample(args.file)
        given = _pairs(args.map, "field and column")
        guessed = {k: c for k, c in guess_mapping(sample.columns).items() if c not in given.values()}
        mapping = {**guessed, **given}
        check_mapping(mapping, list(sample.columns))
        print("Matched columns:")
        for key, column in mapping.items():
            print(f"  {FIELDS[key].label:<32} <- {column}")
        formats = [args.date_format] if args.date_format else detect_date_formats(date_text(sample, mapping))
        if len(formats) != 1:
            hint = f"It could be: {', '.join(formats)}" if formats else "No known format fits."
            raise ImportProblem(f"The date format is unclear. {hint} Give it with --date-format.")
        rates = {currency_name(c): float(r) for c, r in _pairs(args.rate, "currency and rate").items()}
        options = Options(mapping, formats[0], currency_name(args.currency), rates=rates)
        print_report(prepare(args.file, options, args.name, replace=args.replace, progress=print))
    except ImportProblem as exc:
        sys.exit(f"Not imported. {exc}")


if __name__ == "__main__":
    main()