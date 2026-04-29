"""
db.py – SQLite persistence layer.

Tables
------
transactions : raw on-chain data + derived ML scores
"""

import sqlite3
import logging
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from utils.config import DB_PATH

log = logging.getLogger(__name__)


# ── Connection helper ─────────────────────────────────────────────────────────

@contextmanager
def get_conn():
    """Yield a connection with row_factory set so rows behave like dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Schema ────────────────────────────────────────────────────────────────────

CREATE_TRANSACTIONS = """
CREATE TABLE IF NOT EXISTS transactions (
    hash            TEXT PRIMARY KEY,
    block_number    INTEGER,
    timestamp       INTEGER,           -- Unix epoch
    from_address    TEXT,
    to_address      TEXT,
    value_eth       REAL,              -- ETH (not Wei)
    gas             INTEGER,
    gas_price_gwei  REAL,
    gas_fee_eth     REAL,
    is_error        INTEGER DEFAULT 0,
    -- Engineered features
    tx_freq_from    REAL DEFAULT 0.0,  -- tx count from sender in dataset
    avg_val_from    REAL DEFAULT 0.0,  -- avg ETH sent by sender
    activity_score  REAL DEFAULT 0.0,  -- composite address activity
    -- ML output
    anomaly_score   REAL DEFAULT 0.0,  -- Isolation Forest raw score
    is_anomaly      INTEGER DEFAULT 0  -- 1 = flagged suspicious
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_tx_from  ON transactions(from_address);",
    "CREATE INDEX IF NOT EXISTS idx_tx_to    ON transactions(to_address);",
    "CREATE INDEX IF NOT EXISTS idx_tx_time  ON transactions(timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_anomaly  ON transactions(is_anomaly);",
]


def init_db() -> None:
    """Create tables and indexes if they don't exist."""
    with get_conn() as conn:
        conn.execute(CREATE_TRANSACTIONS)
        for idx in CREATE_INDEXES:
            conn.execute(idx)
    log.info("Database initialised at %s", DB_PATH)


# ── Write helpers ─────────────────────────────────────────────────────────────

def upsert_transactions(records: list[dict]) -> int:
    """
    Insert or replace transaction records.

    Parameters
    ----------
    records : list of dicts matching the transactions schema.

    Returns
    -------
    Number of rows affected.
    """
    if not records:
        return 0

    sql = """
    INSERT OR REPLACE INTO transactions (
        hash, block_number, timestamp, from_address, to_address,
        value_eth, gas, gas_price_gwei, gas_fee_eth, is_error
    ) VALUES (
        :hash, :block_number, :timestamp, :from_address, :to_address,
        :value_eth, :gas, :gas_price_gwei, :gas_fee_eth, :is_error
    )
    """
    with get_conn() as conn:
        conn.executemany(sql, records)
    log.info("Upserted %d transactions", len(records))
    return len(records)


def update_features(df: pd.DataFrame) -> None:
    """Write engineered features + ML scores back to the DB."""
    sql = """
    UPDATE transactions
    SET tx_freq_from   = :tx_freq_from,
        avg_val_from   = :avg_val_from,
        activity_score = :activity_score,
        anomaly_score  = :anomaly_score,
        is_anomaly     = :is_anomaly
    WHERE hash = :hash
    """
    records = df[
        ["hash", "tx_freq_from", "avg_val_from",
         "activity_score", "anomaly_score", "is_anomaly"]
    ].to_dict(orient="records")

    with get_conn() as conn:
        conn.executemany(sql, records)
    log.info("Updated features for %d rows", len(records))


# ── Read helpers ──────────────────────────────────────────────────────────────

def fetch_all(limit: int = 5000) -> pd.DataFrame:
    """Return all transactions as a DataFrame."""
    with get_conn() as conn:
        return pd.read_sql(
            f"SELECT * FROM transactions ORDER BY timestamp DESC LIMIT {limit}",
            conn,
        )


def fetch_anomalies(limit: int = 1000) -> pd.DataFrame:
    """Return only flagged anomalous transactions."""
    with get_conn() as conn:
        return pd.read_sql(
            f"SELECT * FROM transactions WHERE is_anomaly = 1 "
            f"ORDER BY anomaly_score ASC LIMIT {limit}",
            conn,
        )


def fetch_stats() -> dict:
    """Aggregate statistics for the /stats endpoint."""
    sql = """
    SELECT
        COUNT(*)                                AS total_transactions,
        SUM(is_anomaly)                         AS total_anomalies,
        ROUND(AVG(value_eth), 6)                AS avg_value_eth,
        ROUND(MAX(value_eth), 6)                AS max_value_eth,
        ROUND(SUM(value_eth), 4)                AS total_volume_eth,
        ROUND(AVG(gas_fee_eth), 8)              AS avg_gas_fee_eth,
        COUNT(DISTINCT from_address)            AS unique_senders,
        COUNT(DISTINCT to_address)              AS unique_receivers,
        MIN(timestamp)                          AS earliest_ts,
        MAX(timestamp)                          AS latest_ts
    FROM transactions
    """
    with get_conn() as conn:
        row = conn.execute(sql).fetchone()
    return dict(row) if row else {}
