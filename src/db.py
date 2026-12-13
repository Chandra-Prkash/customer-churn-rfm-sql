"""Small helpers: load the raw CDNOW file into SQLite and run .sql files."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "CDNOW_master.txt"
SQL_DIR = ROOT / "sql"


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the whitespace-separated CDNOW master file."""
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        skiprows=1,  # file has a header line
        names=["customer_id", "date", "n_items", "amount"],
        dtype={"customer_id": int, "date": str, "n_items": int, "amount": float},
    )
    df["order_date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    return df.drop(columns="date")


def build_database(db_path: Path | str = ":memory:") -> sqlite3.Connection:
    """Create the SQLite database: raw_transactions table + cleaned orders."""
    con = sqlite3.connect(db_path)
    load_raw().to_sql("raw_transactions", con, if_exists="replace", index=False)
    run_sql_file(con, "01_clean_orders.sql")
    return con


def _statements(sql: str) -> list[str]:
    """Split a SQL script into complete statements (sqlite-aware)."""
    out, buf = [], ""
    for line in sql.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            if buf.strip():
                out.append(buf.strip())
            buf = ""
    if buf.strip() and not all(l.strip().startswith("--") or not l.strip() for l in buf.splitlines()):
        out.append(buf.strip())
    return out


def run_sql_file(con: sqlite3.Connection, name: str) -> pd.DataFrame | None:
    """Run every statement in sql/<name>; return the last SELECT as a DataFrame."""
    stmts = _statements((SQL_DIR / name).read_text(encoding="utf-8"))
    result = None
    for stmt in stmts:
        body = "\n".join(l for l in stmt.splitlines() if not l.strip().startswith("--")).lstrip().upper()
        if body.startswith(("SELECT", "WITH")):
            result = pd.read_sql_query(stmt, con)
        else:
            con.execute(stmt)
    con.commit()
    return result


def set_params(con: sqlite3.Connection, cutoff_date: str, horizon_end: str | None = None) -> None:
    """One-row table read by the RFM and churn SQL."""
    con.execute("DROP TABLE IF EXISTS params")
    con.execute("CREATE TABLE params (cutoff_date TEXT, horizon_end TEXT)")
    con.execute("INSERT INTO params VALUES (?, ?)", (cutoff_date, horizon_end or cutoff_date))
    con.commit()
