import io
import json

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS, build_features
from src.ingestion import import_data as imp
from src.ingestion.csv_to_parquet import RAW_COLUMNS, transform_chunk

HEADER = ["Txn Date", "Sender Account", "Receiver Account", "Sender Bank", "Receiver Bank", "Amount", "Currency",
          "Payment Mode", "Is Suspicious"]


def bank_rows(n=2000, days=20, seed=0):
    """An invented Indian bank: day-first dates, Indian number format, rupees, its own payment types."""
    rng = np.random.default_rng(seed)
    times = pd.Timestamp("2026-04-01") + pd.to_timedelta(np.sort(rng.integers(0, days * 1440, n)), unit="min")
    return pd.DataFrame({
        "Txn Date": times.strftime("%d/%m/%Y %H:%M"),
        "Sender Account": [f"00{i:04d}" for i in rng.integers(0, 60, n)],
        "Receiver Account": [f"00{i:04d}" for i in rng.integers(0, 60, n)],
        "Sender Bank": rng.choice(["ALPHA", "BETA"], n), "Receiver Bank": rng.choice(["ALPHA", "BETA"], n),
        "Amount": [f"{v:.2f}" for v in rng.lognormal(8, 1, n)], "Currency": "INR",
        "Payment Mode": rng.choice(["NEFT", "RTGS", "Cash Deposit", "Mystery"], n),
        "Is Suspicious": np.where(rng.random(n) < 0.1, "Yes", "No")})


def write(tmp_path, rows, name="bank.csv", **how):
    path = tmp_path / name
    rows.to_csv(path, index=False, **how)
    return path


def options(rows, **changes):
    mapping = imp.guess_mapping(rows.columns)
    return imp.Options(**{"mapping": mapping, "date_format": "%d/%m/%Y %H:%M", **changes})


# ---------------------------------------------------------------- recognising the file
def test_column_names_are_recognised():
    ibm = imp.guess_mapping(RAW_COLUMNS)
    assert len(ibm) == 11 and ibm["from_account"] == "Account" and ibm["to_account"] == "Account.1"
    bank = imp.guess_mapping(HEADER)
    assert bank["timestamp"] == "Txn Date" and bank["payment_format"] == "Payment Mode"
    assert bank["is_laundering"] == "Is Suspicious" and "amount_received" not in bank
    two = imp.guess_mapping(["Time", "Date", "Sender_account", "Receiver_account", "Amount"])
    assert two["timestamp"] == "Date" and two["time"] == "Time"
    assert imp.guess_mapping(["Time", "Sender", "Receiver", "Amount"])["timestamp"] == "Time"


def test_mapping_mistakes_are_explained():
    good = imp.guess_mapping(HEADER)
    imp.check_mapping(good, HEADER)
    with pytest.raises(imp.ImportProblem, match="Sender account"):
        imp.check_mapping({k: v for k, v in good.items() if k != "from_account"}, HEADER)
    with pytest.raises(imp.ImportProblem, match="more than one field: Amount"):
        imp.check_mapping({**good, "amount_received": "Amount"}, HEADER)
    with pytest.raises(imp.ImportProblem, match="no column called Nope"):
        imp.check_mapping({**good, "amount": "Nope"}, HEADER)


@pytest.mark.parametrize("values, expected", [
    (["2026-04-13 10:20:30"], ["%Y-%m-%d %H:%M:%S"]),
    (["2026-04-13T10:20:30Z"], ["%Y-%m-%dT%H:%M:%S"]),
    (["13/04/2026 10:20", "01/02/2026 11:00"], ["%d/%m/%Y %H:%M"]),
    (["04/13/2026", "01/02/2026"], ["%m/%d/%Y"]),
    (["03/04/2026"], ["%d/%m/%Y", "%m/%d/%Y"]),                  # unclear: the user must choose
    (["yesterday"], [])])
def test_date_formats(values, expected):
    df = pd.DataFrame({"when": values}, dtype="str")
    assert imp.detect_date_formats(imp.date_text(df, {"timestamp": "when"})) == expected


def test_amounts_are_read_carefully():
    text = pd.Series(["1,00,000.50", "Rs. 250", "₹1,234", "$5", "12,345", "1e5"], dtype="str")
    assert imp.parse_amounts(text).tolist() == [100000.5, 250, 1234, 5, 12345, 100000]
    unclear = pd.Series(["12,50", "1.234,56", "-5", "abc", None, "nan", "inf"], dtype="str")
    assert imp.parse_amounts(unclear).isna().all()


def test_names_of_currencies_and_payment_types():
    assert imp.currency_name("inr") == imp.currency_name("Rupee") == "Rupee"
    assert imp.currency_name("Taka") == "Taka"
    assert imp.guess_format("neft") == "ACH" and imp.guess_format("RTGS") == "Wire"
    assert imp.guess_format("Mystery") == imp.OTHER


def test_separator_and_encoding(tmp_path):
    rows = bank_rows(20)
    rows.loc[0, "Sender Bank"] = "Crédit"
    for how in ({"sep": ";"}, {"sep": "\t"}, {"encoding": "utf-8-sig"}, {"encoding": "latin-1"}):
        sample = imp.read_sample(write(tmp_path, rows, **how))
        assert list(sample.columns) == HEADER and sample.loc[0, "Sender Bank"] == "Crédit"
        assert sample.loc[0, "Sender Account"].startswith("00")           # leading zeros survive


@pytest.mark.parametrize("content, reason", [
    (b"", "empty"), (b"PK\x03\x04rest", "not a CSV"), (b"a,b\n1,2\n", "at least 4 columns"),
    (b"a,b,c,d\n", "no rows"), (b"a,b,c,d\n1,2,3,4\n1,2,3,4,5\n", "same number of values")])
def test_unusable_files_are_explained(content, reason):
    with pytest.raises(imp.ImportProblem, match=reason):
        imp.read_sample(io.BytesIO(content))


# ---------------------------------------------------------------- cleaning
def test_bad_rows_are_kept_with_the_reason():
    rows = bank_rows(8)
    rows.loc[1, "Txn Date"] = "31/02/2026 10:00"
    rows.loc[2, "Amount"] = "-5"
    rows.loc[3, "Sender Account"] = None
    rows.loc[4, "Is Suspicious"] = "maybe"
    rows.loc[5, "Currency"] = None
    rows.loc[6, ["Amount", "Receiver Bank"]] = None
    valid, invalid = imp.clean_chunk(rows.astype("str").where(rows.notna()), options(rows), 100, "bank")
    assert valid["txn_id"].tolist() == ["bank-000000101", "bank-000000108"]
    assert dict(zip(invalid["row"], invalid["failure_reason"])) == {
        102: "invalid_timestamp", 103: "invalid_amount", 104: "missing_account", 105: "invalid_label",
        106: "missing_currency", 107: "missing_bank;invalid_amount"}
    assert set(HEADER) <= set(invalid.columns)                            # the original values are kept
    assert valid["payment_currency"].eq("Rupee").all()


def test_ibm_rows_give_the_same_features_as_the_ibm_reader():
    rng = np.random.default_rng(5)
    n, start = 600, pd.Timestamp("2022-09-01")
    raw = pd.DataFrame([[(start + pd.Timedelta(minutes=int(m))).strftime("%Y/%m/%d %H:%M"),
                         str(a % 2 + 1), f"A{a}", str(b % 2 + 1), f"A{b}", "10.5", "US Dollar", f"{v:.2f}",
                         "US Dollar", rng.choice(["ACH", "Cheque"]), "0"]
                        for m, a, b, v in zip(rng.integers(0, 4000, n), rng.integers(0, 15, n),
                                              rng.integers(0, 15, n), rng.uniform(1, 900, n))],
                       columns=RAW_COLUMNS, dtype="str")
    ours, rejected = imp.clean_chunk(raw, imp.Options(imp.guess_mapping(RAW_COLUMNS), "%Y/%m/%d %H:%M"), 0, "X")
    theirs, _ = transform_chunk(raw, 0, "X")
    assert rejected.empty
    a, b = (build_features(t, {"US Dollar": 1.0})[FEATURE_COLUMNS] for t in (ours, theirs))
    for name in FEATURE_COLUMNS:
        assert a[name].astype(str).tolist() == b[name].astype(str).tolist(), name


# ---------------------------------------------------------------- split and rates
def test_split_is_in_time_order_and_at_midnight():
    times = pd.Series(pd.date_range("2026-04-01", periods=2400, freq="12min"))     # 20 days
    splits = imp.choose_splits(times.sample(frac=1, random_state=0))
    assert splits == {"train": ["2026-04-01T00:00:00", "2026-04-13T00:00:00"],
                      "val": ["2026-04-13T00:00:00", "2026-04-17T00:00:00"],
                      "test": ["2026-04-17T00:00:00", "2026-04-21T00:00:00"]}
    assert imp.assign_splits(times, splits).value_counts().to_dict() == {"train": 1440, "val": 480, "test": 480}
    one_day = imp.assign_splits(times[:100], imp.choose_splits(times[:100]))
    assert one_day.value_counts().to_dict() == {"train": 60, "val": 20, "test": 20}
    with pytest.raises(imp.ImportProblem, match="too short"):
        imp.choose_splits(pd.Series([pd.Timestamp("2026-04-01")] * 50))


def test_exchange_rates():
    train = pd.DataFrame({"payment_currency": ["Euro", "US Dollar"], "receiving_currency": ["US Dollar"] * 2,
                          "amount_paid": [100.0, 5.0], "amount_received": [120.0, 5.0]})
    assert imp.usd_rates(train, {"Euro", "US Dollar"})[0] == {"Euro": 1.2, "US Dollar": 1.0}
    # with one amount column, both amounts are equal and say nothing about the rate
    assert imp.usd_rates(train, {"Euro"}, both_amounts=False)[0] == {"Euro": imp.ROUGH_USD["Euro"]}
    with pytest.raises(imp.ImportProblem, match="Taka"):
        imp.usd_rates(train, {"Taka"})
    assert imp.usd_rates(train, {"Taka"}, {"Taka": 0.008})[0] == {"Taka": 0.008}


# ---------------------------------------------------------------- the whole import
def test_import_makes_data_the_training_step_can_use(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from src.models.supervised import train_baselines as tb
    rows = bank_rows()
    rows.loc[7, "Amount"] = "abc"
    source = write(tmp_path, rows)
    report = imp.prepare(source, options(rows), "My Bank", tmp_path, chunksize=300)
    assert report["name"] == "my_bank" and report["ready_for_training"]
    assert (report["rows"], report["accepted"], report["rejected"]) == (2000, 1999, 1)
    assert sum(r["rows"] for r in report["splits"]) == 1999 and report["rejected_reasons"] == {"invalid_amount": 1}
    assert imp.imported_datasets(tmp_path) == [report]
    rejected = pd.read_csv(tmp_path / "data/quarantine/my_bank/rejected.csv", dtype=str)
    assert rejected.loc[0, "row"] == "8" and rejected.loc[0, "Amount"] == "abc"

    monkeypatch.chdir(tmp_path)
    summary = tb.run("my_bank", models=("logistic_regression",))
    assert len(summary) == 2 and summary["pr_auc"].notna().all()


def test_parts_of_the_file_do_not_change_the_result(tmp_path):
    pytest.importorskip("pyarrow")
    rows = bank_rows(500)
    source = write(tmp_path, rows)
    tables = []
    for n, size in enumerate((500, 37)):
        imp.prepare(source, options(rows), "bank", tmp_path / str(n), chunksize=size)
        tables.append(pd.read_parquet(tmp_path / str(n) / "data/features/bank/train.parquet"))
    pd.testing.assert_frame_equal(*tables)


def test_data_without_labels_is_cleaned_but_not_ready_for_training(tmp_path):
    pytest.importorskip("pyarrow")
    rows = bank_rows(300).drop(columns="Is Suspicious")
    report = imp.prepare(write(tmp_path, rows), options(rows), "bank", tmp_path)
    assert not report["ready_for_training"] and "no laundering label" in report["problems"][0]
    features = pd.read_parquet(tmp_path / "data/features/bank/all.parquet")
    assert len(features) == 300 and "is_laundering" not in features
    assert not (tmp_path / "data/features/bank/train.parquet").exists()


def test_existing_data_is_protected(tmp_path):
    pytest.importorskip("pyarrow")
    rows = bank_rows(300)
    source = write(tmp_path, rows)
    with pytest.raises(imp.ImportProblem, match="reserved"):
        imp.prepare(source, options(rows), "HI-Small", tmp_path)
    (tmp_path / "data/features/mine").mkdir(parents=True)
    with pytest.raises(imp.ImportProblem, match="not made by an import"):
        imp.prepare(source, options(rows), "mine", tmp_path, replace=True)

    imp.prepare(source, options(rows), "bank", tmp_path)
    with pytest.raises(imp.ImportProblem, match="already a dataset"):
        imp.prepare(source, options(rows), "bank", tmp_path)
    before = (tmp_path / "data/processed/bank/import.json").read_text()
    with pytest.raises(imp.ImportProblem, match="No row passed"):         # a failed import changes nothing
        imp.prepare(source, options(rows, date_format="%Y-%m-%d"), "bank", tmp_path, replace=True)
    assert (tmp_path / "data/processed/bank/import.json").read_text() == before
    shorter = write(tmp_path, rows.head(200), "short.csv")
    assert imp.prepare(shorter, options(rows), "bank", tmp_path, replace=True)["rows"] == 200


def test_too_many_rows_are_refused(tmp_path):
    rows = bank_rows(300)
    with pytest.raises(imp.ImportProblem, match="more than 250 rows"):
        imp.prepare(write(tmp_path, rows), options(rows), "bank", tmp_path, chunksize=100, max_rows=250)
    assert not (tmp_path / "data").exists()


def test_metadata_has_what_the_other_steps_read(tmp_path):
    pytest.importorskip("pyarrow")
    rows = bank_rows(300)
    imp.prepare(write(tmp_path, rows), options(rows), "bank", tmp_path)
    meta = json.loads((tmp_path / "data/features/bank/metadata.json").read_text())
    assert meta["feature_columns"] == FEATURE_COLUMNS and list(meta["splits"]) == ["train", "val", "test"]
    assert meta["usd_per_unit"] == {"Rupee": imp.ROUGH_USD["Rupee"]}


# ---------------------------------------------------------------- the dashboard page
def test_import_page_opens(tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")

    def page(root):
        from app import import_page
        import_page.show(root)

    app = testing.AppTest.from_function(page, args=(str(tmp_path),), default_timeout=30).run()
    assert not app.exception and len(app.error) == 0