"""
Case management: investigation status, assignee and notes per alert.

Stored in a small SQLite database (outputs/cases/*.sqlite, git-ignored), so
decisions survive restarts. SQLite is part of Python's standard library.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

STATUSES = ["New", "In review", "Escalated", "Closed - false positive", "Closed - reported"]
OPEN_STATUSES = ["New", "In review", "Escalated"]


@contextmanager
def _connect(db_path):
    """Open the database, save the changes on success, and always close it again."""
    conn = _open(db_path)
    try:
        with conn:                 # commits, or rolls back on an error (it does not close)
            yield conn
    finally:
        conn.close()


def _open(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cases (
            alert_id   TEXT PRIMARY KEY,
            status     TEXT NOT NULL,
            assignee   TEXT,
            note       TEXT,
            updated_at TEXT NOT NULL
        )""")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS case_history (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_id   TEXT NOT NULL,
            status     TEXT NOT NULL,
            assignee   TEXT,
            note       TEXT,
            changed_at TEXT NOT NULL
        )""")
    return conn


def save_case(db_path, alert_id, status, assignee="", note=""):
    if status not in STATUSES:
        raise ValueError(f"Unknown status: {status}")
    now = datetime.now().isoformat(timespec="seconds")
    with _connect(db_path) as conn:
        conn.execute("""
            INSERT INTO cases (alert_id, status, assignee, note, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(alert_id) DO UPDATE SET
                status = excluded.status, assignee = excluded.assignee,
                note = excluded.note, updated_at = excluded.updated_at""",
                     (alert_id, status, assignee, note, now))
        conn.execute("""INSERT INTO case_history (alert_id, status, assignee, note, changed_at)
                        VALUES (?, ?, ?, ?, ?)""", (alert_id, status, assignee, note, now))
    return now


def load_cases(db_path):
    if not Path(db_path).exists():
        return pd.DataFrame(columns=["alert_id", "status", "assignee", "note", "updated_at"])
    with _connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM cases", conn)


def case_history(db_path, alert_id):
    if not Path(db_path).exists():
        return pd.DataFrame(columns=["status", "assignee", "note", "changed_at"])
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT status, assignee, note, changed_at FROM case_history "
            "WHERE alert_id = ? ORDER BY id DESC", conn, params=(alert_id,))


def apply_cases(alerts, cases):
    """Overlay saved case status/assignee/notes onto the alerts table."""
    out = alerts.copy()
    if "status" not in out:
        out["status"] = "New"
    out["assignee"] = ""
    out["note"] = ""
    if cases is None or cases.empty:
        return out
    c = cases.set_index("alert_id")
    known = out["alert_id"].isin(c.index)
    for col in ["status", "assignee", "note"]:
        out.loc[known, col] = out.loc[known, "alert_id"].map(c[col]).fillna("")
    return out