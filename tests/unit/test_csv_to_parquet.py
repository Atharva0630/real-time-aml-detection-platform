import pandas as pd
import pytest

from src.ingestion.csv_to_parquet import RAW_COLUMNS, transform_chunk


def make_chunk(rows):
    return pd.DataFrame(rows, columns=RAW_COLUMNS, dtype=str)


GOOD_ROW = ["2022/09/01 00:20", "10", "8000EBD30", "10", "8000EBD30",
            "3697.34", "US Dollar", "3697.34", "US Dollar", "Reinvestment", "0"]
GOOD_ROW_2 = ["2022/09/01 00:21", "3208", "8000F4580", "1", "8000F5340",
              "0.01", "US Dollar", "0.01", "US Dollar", "Cheque", "1"]


def test_valid_rows_pass_and_get_ids():
    valid, invalid = transform_chunk(make_chunk([GOOD_ROW, GOOD_ROW_2]), 0, "HI-Small")
    assert len(valid) == 2
    assert len(invalid) == 0
    assert list(valid["txn_id"]) == ["HI-Small-000000001", "HI-Small-000000002"]
    assert valid.iloc[1]["from_account_id"] == "3208_8000F4580"
    assert valid.iloc[1]["to_account_id"] == "1_8000F5340"


def test_txn_id_continues_across_chunks():
    valid, _ = transform_chunk(make_chunk([GOOD_ROW]), 500_000, "HI-Small")
    assert valid.iloc[0]["txn_id"] == "HI-Small-000500001"


def test_self_transfer_flag():
    valid, _ = transform_chunk(make_chunk([GOOD_ROW, GOOD_ROW_2]), 0, "HI-Small")
    assert list(valid["is_self_transfer"]) == [True, False]


def test_same_account_code_in_different_banks_is_different_account():
    row = GOOD_ROW.copy()
    row[3] = "99"  # same account code, different receiving bank
    valid, _ = transform_chunk(make_chunk([row]), 0, "HI-Small")
    assert valid.iloc[0]["from_account_id"] != valid.iloc[0]["to_account_id"]


@pytest.mark.parametrize("column, bad_value, reason", [
    (0, "not a date", "invalid_timestamp"),
    (5, "-5", "invalid_amount"),
    (7, "abc", "invalid_amount"),
    (6, "Monopoly Money", "unknown_currency"),
    (9, "Carrier Pigeon", "unknown_payment_format"),
    (10, "7", "invalid_label"),
])
def test_bad_rows_are_quarantined(column, bad_value, reason):
    bad = GOOD_ROW.copy()
    bad[column] = bad_value
    valid, invalid = transform_chunk(make_chunk([GOOD_ROW, bad]), 0, "HI-Small")
    assert len(valid) == 1
    assert len(invalid) == 1
    assert reason in invalid.iloc[0]["failure_reason"]
    assert invalid.iloc[0]["txn_id"] == "HI-Small-000000002"


def test_wrong_columns_raise_error():
    df = make_chunk([GOOD_ROW]).rename(columns={"Account.1": "To Account"})
    with pytest.raises(ValueError):
        transform_chunk(df, 0, "HI-Small")