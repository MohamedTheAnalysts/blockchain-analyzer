"""
anomaly_model.py – Isolation Forest anomaly detection + wallet clustering.

Steps
-----
1. Load preprocessed data from DB.
2. Scale features with RobustScaler (handles ETH value outliers well).
3. Fit Isolation Forest and score every transaction.
4. Apply KMeans for wallet clustering (bonus).
5. Write anomaly scores + labels back to the DB.
6. Export results to CSV.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from database.db import fetch_all, update_features
from processing.preprocess import get_feature_matrix, preprocess
from utils.config import ANOMALY_CONTAMINATION, EXPORT_PATH, RANDOM_STATE

log = logging.getLogger(__name__)


# ── Anomaly detection ─────────────────────────────────────────────────────────

def train_and_score(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Fit an Isolation Forest on the transaction feature matrix, attach anomaly
    scores and binary labels to *df*, persist them to the DB, and return *df*.

    Parameters
    ----------
    df : Pre-processed DataFrame (will be loaded from DB if None).
    """
    if df is None:
        df = fetch_all()
        if df.empty:
            log.warning("No data – run scraper then preprocessor first.")
            return df
        df = preprocess(df)

    log.info("Training Isolation Forest on %d samples …", len(df))

    X = get_feature_matrix(df)

    # RobustScaler is less sensitive to ETH value outliers than StandardScaler
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=ANOMALY_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    # decision_function: lower (more negative) = more anomalous
    raw_scores    = model.decision_function(X_scaled)
    predictions   = model.predict(X_scaled)          # -1 anomaly, +1 normal

    # Normalise score to [0, 1] where 1 = most anomalous
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s > min_s:
        normalised = 1 - (raw_scores - min_s) / (max_s - min_s)
    else:
        normalised = np.zeros(len(raw_scores))

    df = df.copy()
    df["anomaly_score"] = np.round(normalised, 6)
    df["is_anomaly"]    = (predictions == -1).astype(int)

    n_anomalies = df["is_anomaly"].sum()
    log.info("Anomaly detection complete – %d / %d flagged (%.1f %%)",
             n_anomalies, len(df), 100 * n_anomalies / len(df))

    update_features(df)
    return df


# ── Wallet clustering (bonus) ─────────────────────────────────────────────────

def cluster_wallets(df: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    """
    Aggregate per-wallet stats and assign cluster labels with KMeans.

    Returns a DataFrame with one row per unique wallet address and columns:
    address, total_sent_eth, tx_count, avg_gas_fee, cluster_id, cluster_label
    """
    if df.empty:
        return df

    wallet_stats = (
        df.groupby("from_address")
        .agg(
            total_sent_eth=("value_eth",      "sum"),
            tx_count      =("hash",           "count"),
            avg_gas_fee   =("gas_fee_eth",    "mean"),
            avg_gas_price =("gas_price_gwei", "mean"),
            anomaly_rate  =("is_anomaly",     "mean"),
        )
        .reset_index()
        .rename(columns={"from_address": "address"})
    )

    if len(wallet_stats) < n_clusters:
        n_clusters = max(2, len(wallet_stats))

    feats = ["total_sent_eth", "tx_count", "avg_gas_fee", "avg_gas_price", "anomaly_rate"]
    X_w   = wallet_stats[feats].fillna(0.0)

    scaler  = RobustScaler()
    X_ws    = scaler.fit_transform(X_w)
    km      = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels  = km.fit_predict(X_ws)

    wallet_stats["cluster_id"] = labels

    # Assign human-readable labels based on cluster centroid characteristics
    cluster_labels = _name_clusters(wallet_stats, feats)
    wallet_stats["cluster_label"] = wallet_stats["cluster_id"].map(cluster_labels)

    log.info("Wallet clustering complete – %d wallets in %d clusters",
             len(wallet_stats), n_clusters)
    return wallet_stats


def _name_clusters(df: pd.DataFrame, feats: list[str]) -> dict[int, str]:
    """Heuristically name clusters by their dominant feature."""
    centroids = df.groupby("cluster_id")[feats].mean()
    names = {}
    for cid, row in centroids.iterrows():
        if row["anomaly_rate"] > 0.3:
            names[cid] = "🚨 High-Risk"
        elif row["total_sent_eth"] > centroids["total_sent_eth"].median() * 2:
            names[cid] = "🐋 Whale"
        elif row["tx_count"] > centroids["tx_count"].median() * 2:
            names[cid] = "⚡ High-Frequency"
        elif row["avg_gas_price"] > centroids["avg_gas_price"].median() * 1.5:
            names[cid] = "💨 Gas Spender"
        else:
            names[cid] = "🔵 Regular"
    return names


# ── Export ────────────────────────────────────────────────────────────────────

def export_to_csv(df: pd.DataFrame | None = None) -> Path:
    """Export the full transaction DataFrame to CSV and return its path."""
    if df is None:
        df = fetch_all()

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXPORT_PATH, index=False)
    log.info("Exported %d rows to %s", len(df), EXPORT_PATH)
    return EXPORT_PATH


# ── Full pipeline runner ──────────────────────────────────────────────────────

def run_full_pipeline() -> pd.DataFrame:
    """Scrape → preprocess → score → export. Returns the scored DataFrame."""
    from scraper.scraper import scrape_and_store

    scrape_and_store()
    df = preprocess()
    df = train_and_score(df)
    export_to_csv(df)
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    scored = train_and_score()
    print(scored[["hash", "value_eth", "anomaly_score", "is_anomaly"]].head(15))
    print(f"\n✅  Total anomalies: {scored['is_anomaly'].sum()} / {len(scored)}")

    clusters = cluster_wallets(scored)
    print("\nWallet clusters:")
    print(clusters[["address", "tx_count", "total_sent_eth", "cluster_label"]].to_string(index=False))
