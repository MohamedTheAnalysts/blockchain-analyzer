"""
app.py – Streamlit dashboard for the AI Blockchain Transaction Analyzer.

Run:
    streamlit run dashboard/app.py

The dashboard reads directly from the SQLite database and calls the full
analysis pipeline on demand – no FastAPI process required.
"""

import sys
from pathlib import Path

# Allow imports from the project root when running with `streamlit run`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database.db import fetch_all, fetch_anomalies, fetch_stats, init_db
from model.anomaly_model import cluster_wallets, export_to_csv, train_and_score
from processing.preprocess import preprocess
from scraper.scraper import scrape_and_store
from utils.config import EXPORT_PATH

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Blockchain Analyzer",
    page_icon="⛓️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }
    .anomaly-badge {
        background: #ff4444;
        color: white;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Init ──────────────────────────────────────────────────────────────────────

init_db()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⛓️ Blockchain Analyzer")
    st.caption("AI-powered transaction intelligence")
    st.divider()

    st.subheader("🔄 Data Pipeline")
    address_input = st.text_input(
        "Ethereum Address (optional)",
        placeholder="0x…  (leave blank for demo data)",
    )
    tx_limit = st.slider("Transaction limit", 50, 500, 200, step=50)
    use_demo = st.checkbox("Use synthetic demo data", value=True)

    if st.button("▶  Run Full Pipeline", type="primary", use_container_width=True):
        with st.spinner("Scraping & analysing …"):
            scrape_and_store(
                address       = address_input or "demo",
                limit         = tx_limit,
                use_synthetic = use_demo,
            )
            df_pre  = preprocess()
            train_and_score(df_pre)
            export_to_csv()
        st.success("✅ Pipeline complete!")
        st.rerun()

    st.divider()
    st.subheader("🔍 Filters")
    min_val = st.number_input("Min value (ETH)", min_value=0.0, value=0.0, step=0.01)
    max_val = st.number_input("Max value (ETH)", min_value=0.0, value=0.0, step=1.0,
                              help="0 = no upper limit")
    addr_filter  = st.text_input("Address contains", placeholder="0x…")
    anomaly_only = st.checkbox("Show anomalies only")

    st.divider()
    if EXPORT_PATH.exists():
        with open(EXPORT_PATH, "rb") as f:
            st.download_button(
                "⬇  Download CSV",
                f,
                file_name="transactions.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ── Load data ─────────────────────────────────────────────────────────────────

@st.cache_data(ttl=30)
def load_data():
    df = fetch_all(limit=5000)
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["date"]     = df["datetime"].dt.date
    return df


df_all = load_data()

if df_all.empty:
    st.info(
        "👈 No data yet. Click **Run Full Pipeline** in the sidebar to get started.",
        icon="ℹ️",
    )
    st.stop()


# ── Apply filters ─────────────────────────────────────────────────────────────

df = df_all.copy()

if addr_filter:
    mask = (
        df["from_address"].str.contains(addr_filter, case=False, na=False)
        | df["to_address"].str.contains(addr_filter, case=False, na=False)
    )
    df = df[mask]

df = df[df["value_eth"] >= min_val]
if max_val > 0:
    df = df[df["value_eth"] <= max_val]

if anomaly_only:
    df = df[df["is_anomaly"] == 1]


# ── KPI row ───────────────────────────────────────────────────────────────────

stats   = fetch_stats()
n_total = stats.get("total_transactions", 0)
n_anom  = stats.get("total_anomalies", 0)
vol_eth = stats.get("total_volume_eth", 0)
n_send  = stats.get("unique_senders", 0)

k1, k2, k3, k4 = st.columns(4)
k1.metric("🔢 Total Transactions", f"{n_total:,}")
k2.metric("🚨 Anomalies Detected", f"{n_anom:,}",
          delta=f"{100*n_anom/n_total:.1f} %" if n_total else "—",
          delta_color="inverse")
k3.metric("💰 Total Volume (ETH)", f"{vol_eth:,.2f}")
k4.metric("👤 Unique Senders", f"{n_send:,}")

st.divider()

# ── Tab layout ────────────────────────────────────────────────────────────────

tab_overview, tab_anomaly, tab_wallets, tab_table = st.tabs(
    ["📈 Overview", "🚨 Anomalies", "🗂️ Wallet Clusters", "📋 Transaction Table"]
)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 – Overview
# ═══════════════════════════════════════════════════════════════════════════════

with tab_overview:
    col_left, col_right = st.columns(2)

    # ── Transactions over time ────────────────────────────────────────────────
    with col_left:
        st.subheader("📅 Transactions Over Time")
        ts_df = (
            df.groupby("date")
            .agg(count=("hash", "count"), volume=("value_eth", "sum"))
            .reset_index()
        )
        fig_time = px.bar(
            ts_df, x="date", y="count",
            color="volume", color_continuous_scale="teal",
            labels={"count": "Transactions", "date": "Date", "volume": "Volume (ETH)"},
        )
        fig_time.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_time, use_container_width=True)

    # ── Value distribution ────────────────────────────────────────────────────
    with col_right:
        st.subheader("💹 ETH Value Distribution")
        log_vals = df["value_eth"].clip(lower=1e-10)
        fig_hist = px.histogram(
            df[df["value_eth"] > 0], x="value_eth", nbins=60,
            log_x=True, color_discrete_sequence=["#00d4ff"],
            labels={"value_eth": "ETH Value (log scale)"},
        )
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Top senders ──────────────────────────────────────────────────────────
    st.subheader("🏆 Top 10 Senders by Volume")
    top_senders = (
        df.groupby("from_address")["value_eth"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    top_senders["short_addr"] = top_senders["from_address"].str[:10] + "…"
    fig_top = px.bar(
        top_senders, x="short_addr", y="value_eth",
        color="value_eth", color_continuous_scale="sunset",
        labels={"short_addr": "Address", "value_eth": "Total ETH Sent"},
    )
    fig_top.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False, margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_top, use_container_width=True)

    # ── Gas price over time ───────────────────────────────────────────────────
    st.subheader("⛽ Gas Price Trend (Gwei)")
    gas_df = (
        df.groupby("date")["gas_price_gwei"].mean().reset_index()
        .rename(columns={"gas_price_gwei": "avg_gas_gwei"})
    )
    fig_gas = px.line(
        gas_df, x="date", y="avg_gas_gwei",
        color_discrete_sequence=["#f9ca24"],
        labels={"avg_gas_gwei": "Avg Gas (Gwei)", "date": "Date"},
    )
    fig_gas.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_gas, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 – Anomalies
# ═══════════════════════════════════════════════════════════════════════════════

with tab_anomaly:
    st.subheader("🚨 Anomaly Detection Results")

    anom_df = df[df["is_anomaly"] == 1].copy()
    norm_df = df[df["is_anomaly"] == 0].copy()

    col_a, col_b = st.columns(2)

    # ── Scatter: value vs gas, coloured by anomaly ────────────────────────────
    with col_a:
        st.markdown("**Value vs Gas Price (coloured by anomaly)**")
        scatter_df = df.copy()
        scatter_df["label"] = scatter_df["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
        fig_scat = px.scatter(
            scatter_df, x="gas_price_gwei", y="value_eth",
            color="label",
            color_discrete_map={"Normal": "#00d4ff", "Anomaly": "#ff4444"},
            opacity=0.6,
            log_y=True,
            hover_data=["hash", "from_address", "anomaly_score"],
            labels={"gas_price_gwei": "Gas Price (Gwei)", "value_eth": "ETH Value"},
        )
        fig_scat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    # ── Anomaly score distribution ────────────────────────────────────────────
    with col_b:
        st.markdown("**Anomaly Score Distribution**")
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=norm_df["anomaly_score"], name="Normal",
            marker_color="#00d4ff", opacity=0.7, nbinsx=40,
        ))
        fig_dist.add_trace(go.Histogram(
            x=anom_df["anomaly_score"], name="Anomaly",
            marker_color="#ff4444", opacity=0.7, nbinsx=40,
        ))
        fig_dist.update_layout(
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Anomaly Score (0 = normal, 1 = highly anomalous)",
            legend=dict(orientation="h"),
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # ── Top anomalous transactions ────────────────────────────────────────────
    st.subheader("🔴 Most Suspicious Transactions")
    if anom_df.empty:
        st.info("No anomalies in current filtered view.")
    else:
        top_anom = (
            anom_df[["hash", "datetime", "from_address", "to_address",
                      "value_eth", "gas_price_gwei", "anomaly_score"]]
            .sort_values("anomaly_score", ascending=False)
            .head(20)
        )
        st.dataframe(
            top_anom.style
            .background_gradient(subset=["anomaly_score"], cmap="Reds")
            .format({"value_eth": "{:.6f}", "anomaly_score": "{:.4f}",
                     "gas_price_gwei": "{:.2f}"}),
            use_container_width=True,
        )

    # ── Anomaly timeline ──────────────────────────────────────────────────────
    st.subheader("📆 Anomalies Over Time")
    anom_ts = (
        anom_df.groupby("date")["hash"].count().reset_index()
        .rename(columns={"hash": "anomaly_count"})
    )
    if not anom_ts.empty:
        fig_at = px.area(
            anom_ts, x="date", y="anomaly_count",
            color_discrete_sequence=["#ff4444"],
            labels={"anomaly_count": "Anomalies", "date": "Date"},
        )
        fig_at.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_at, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 – Wallet Clusters
# ═══════════════════════════════════════════════════════════════════════════════

with tab_wallets:
    st.subheader("🗂️ Wallet Clustering (KMeans)")

    n_clust = st.slider("Number of clusters", 2, 10, 5)
    clusters = cluster_wallets(df, n_clusters=n_clust)

    if clusters.empty:
        st.info("Not enough wallet data for clustering.")
    else:
        col_c, col_d = st.columns(2)

        with col_c:
            st.markdown("**Cluster Distribution**")
            clust_counts = clusters["cluster_label"].value_counts().reset_index()
            clust_counts.columns = ["Cluster", "Wallets"]
            fig_pie = px.pie(
                clust_counts, names="Cluster", values="Wallets",
                color_discrete_sequence=px.colors.qualitative.Bold,
                hole=0.4,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_d:
            st.markdown("**Total ETH Sent by Cluster**")
            clust_eth = (
                clusters.groupby("cluster_label")["total_sent_eth"]
                .sum()
                .reset_index()
                .sort_values("total_sent_eth", ascending=False)
            )
            fig_clust_bar = px.bar(
                clust_eth, x="cluster_label", y="total_sent_eth",
                color="cluster_label",
                color_discrete_sequence=px.colors.qualitative.Bold,
                labels={"cluster_label": "Cluster", "total_sent_eth": "Total ETH"},
            )
            fig_clust_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False, margin=dict(t=10, b=10),
            )
            st.plotly_chart(fig_clust_bar, use_container_width=True)

        st.markdown("**Wallet Cluster Table**")
        st.dataframe(
            clusters[["address", "tx_count", "total_sent_eth",
                       "avg_gas_fee", "anomaly_rate", "cluster_label"]]
            .style
            .background_gradient(subset=["anomaly_rate"], cmap="Reds")
            .format({
                "total_sent_eth": "{:.4f}",
                "avg_gas_fee":    "{:.8f}",
                "anomaly_rate":   "{:.2%}",
            }),
            use_container_width=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 – Transaction Table
# ═══════════════════════════════════════════════════════════════════════════════

with tab_table:
    st.subheader("📋 Transaction Table")

    display_cols = [
        "datetime", "hash", "from_address", "to_address",
        "value_eth", "gas_price_gwei", "gas_fee_eth",
        "anomaly_score", "is_anomaly",
    ]

    show_cols = [c for c in display_cols if c in df.columns]
    styled = (
        df[show_cols]
        .sort_values("anomaly_score", ascending=False)
        .style
        .applymap(
            lambda v: "background-color: #3d0000; color: #ff6666;" if v == 1 else "",
            subset=["is_anomaly"]
        )
        .background_gradient(subset=["anomaly_score"], cmap="Reds")
        .format({
            "value_eth":      "{:.6f}",
            "gas_price_gwei": "{:.2f}",
            "gas_fee_eth":    "{:.8f}",
            "anomaly_score":  "{:.4f}",
        })
    )

    st.dataframe(styled, use_container_width=True, height=600)
    st.caption(f"Showing {len(df):,} of {len(df_all):,} transactions (after filters)")
