"""
preprocess.py – Clean raw transaction data and engineer ML features.

Feature engineering
-------------------
tx_freq_from   : How many transactions this sender has in the dataset (log-scaled)
avg_val_from   : Average ETH value sent by this sender
activity_score : Composite score = log(tx_freq) + log1p(avg_val) + log1p(gas_fee)
"""

import logging

import numpy as np
import pandas as pd

from database.db import fetch_all, update_features

log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_log(series: pd.Series) -> pd.Series:
    """log(x+1) with zero floor to avoid -inf."""
    return np.log1p(series.clip(lower=0))


# ── Main pipeline ─────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Load transactions from the DB (or use *df* directly), clean and engineer
    features, write results back to the DB, and return the enriched DataFrame.
    """
    if df is None:
        df = fetch_all()

    if df.empty:
        log.warning("No transactions to preprocess – run the scraper first.")
        return df

    log.info("Preprocessing %d transactions …", len(df))

    # ── 1. Basic cleaning ─────────────────────────────────────────────────────
    df = df.copy()

    # Drop rows that are completely empty hashes (shouldn't happen, but guard)
    df = df[df["hash"].notna() & (df["hash"] != "")]

    # Fill numeric NaNs with 0
    num_cols = ["value_eth", "gas", "gas_price_gwei", "gas_fee_eth"]
    df[num_cols] = df[num_cols].fillna(0.0)

    # Normalise addresses to lowercase
    df["from_address"] = df["from_address"].str.lower().fillna("unknown")
    df["to_address"]   = df["to_address"].str.lower().fillna("unknown")

    # ── 2. Timestamp conversion ───────────────────────────────────────────────
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["date"]     = df["datetime"].dt.date
    df["hour"]     = df["datetime"].dt.hour

    # ── 3. Feature engineering ────────────────────────────────────────────────

    # a) Transaction frequency per sender
    freq_map           = df.groupby("from_address")["hash"].transform("count")
    df["tx_freq_from"] = _safe_log(freq_map)

    # b) Average ETH value per sender
    avg_val_map        = df.groupby("from_address")["value_eth"].transform("mean")
    df["avg_val_from"] = avg_val_map.fillna(0.0)

    # c) Composite activity score
    df["activity_score"] = (
        df["tx_freq_from"]
        + _safe_log(df["avg_val_from"])
        + _safe_log(df["gas_fee_eth"])
    )

    # ── 4. Fraud rule heuristics (bonus) ─────────────────────────────────────
    # Flag obvious rule-based red flags (these are supplementary to ML output)
    df["rule_high_value"]    = (df["value_eth"] > df["value_eth"].quantile(0.99)).astype(int)
    df["rule_high_gas"]      = (df["gas_price_gwei"] > df["gas_price_gwei"].quantile(0.99)).astype(int)
    df["rule_zero_value"]    = (df["value_eth"] == 0).astype(int)  # possible contract spam
    df["rule_flag_count"]    = df[["rule_high_value", "rule_high_gas", "rule_zero_value"]].sum(axis=1)

    log.info("Feature engineering complete.")

    # ── 5. Persist features (without ML scores yet – model writes those) ──────
    # We write placeholder 0.0 for anomaly columns; model will overwrite them.
    if "anomaly_score" not in df.columns:
        df["anomaly_score"] = 0.0
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = 0

    update_features(df)
    return df


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only the numeric feature columns the ML model will train on.
    Ensures no NaNs or infinities remain.
    """
    features = [
        "value_eth",
        "gas",
        "gas_price_gwei",
        "gas_fee_eth",
        "tx_freq_from",
        "avg_val_from",
        "activity_score",
    ]
    X = df[features].copy()
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return X


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = preprocess()
    print(result[["hash", "value_eth", "tx_freq_from", "activity_score"]].head(10))
    print(f"\n✅  Preprocessed {len(result)} rows.")
