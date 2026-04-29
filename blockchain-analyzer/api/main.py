"""
main.py – FastAPI backend for the Blockchain Transaction Analyzer.

Endpoints
---------
GET  /transactions   – paginated transaction list with optional filters
GET  /anomalies      – only flagged anomalous transactions
POST /fetch-data     – trigger scrape → preprocess → model pipeline
GET  /stats          – aggregate statistics
GET  /clusters       – wallet cluster summary
GET  /export         – download all transactions as CSV
GET  /health         – liveness probe
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from database.db import fetch_all, fetch_anomalies, fetch_stats, init_db
from model.anomaly_model import cluster_wallets, export_to_csv, run_full_pipeline, train_and_score
from processing.preprocess import preprocess
from scraper.scraper import scrape_and_store
from utils.config import API_HOST, API_PORT, EXPORT_PATH

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
log = logging.getLogger(__name__)

# ── App factory ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Blockchain Transaction Analyzer",
    description=(
        "Fetch, store, and ML-score Ethereum transactions. "
        "Detects anomalies with Isolation Forest and clusters wallets with KMeans."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialise the DB on startup
init_db()


# ── Pydantic models ───────────────────────────────────────────────────────────

class FetchRequest(BaseModel):
    address:       Optional[str] = None
    limit:         int           = 200
    use_synthetic: Optional[bool] = None   # None → auto-detect


class PipelineStatus(BaseModel):
    success:    bool
    message:    str
    rows_added: int = 0
    anomalies:  int = 0


# ── Background task ───────────────────────────────────────────────────────────

_pipeline_running: bool = False

def _run_pipeline_task(address: str | None, limit: int, use_synthetic: bool | None):
    global _pipeline_running
    _pipeline_running = True
    try:
        n = scrape_and_store(
            address  = address or "demo",
            limit    = limit,
            use_synthetic = use_synthetic,
        )
        df = preprocess()
        train_and_score(df)
        export_to_csv()
        log.info("Background pipeline finished: %d rows", n)
    except Exception as exc:
        log.exception("Pipeline error: %s", exc)
    finally:
        _pipeline_running = False


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.get("/transactions", tags=["Data"])
def get_transactions(
    limit:   int           = Query(100, ge=1, le=5000),
    offset:  int           = Query(0, ge=0),
    address: Optional[str] = Query(None, description="Filter by from/to address"),
    min_val: float         = Query(0.0, ge=0),
    max_val: Optional[float] = Query(None),
    anomaly_only: bool     = Query(False),
):
    """
    Return transactions with optional filtering.

    Filters stack (AND logic): address substring, value range, anomaly flag.
    """
    df = fetch_all(limit=5000)
    if df.empty:
        return {"total": 0, "data": []}

    if address:
        mask = (
            df["from_address"].str.contains(address, case=False, na=False)
            | df["to_address"].str.contains(address, case=False, na=False)
        )
        df = df[mask]

    df = df[df["value_eth"] >= min_val]

    if max_val is not None:
        df = df[df["value_eth"] <= max_val]

    if anomaly_only:
        df = df[df["is_anomaly"] == 1]

    total = len(df)
    page  = df.iloc[offset : offset + limit]

    return {
        "total":  total,
        "offset": offset,
        "limit":  limit,
        "data":   page.to_dict(orient="records"),
    }


@app.get("/anomalies", tags=["ML"])
def get_anomalies(limit: int = Query(200, ge=1, le=2000)):
    """Return transactions flagged as anomalies, sorted by anomaly score."""
    df = fetch_anomalies(limit=limit)
    return {
        "total": len(df),
        "data":  df.to_dict(orient="records"),
    }


@app.post("/fetch-data", response_model=PipelineStatus, tags=["Pipeline"])
def fetch_data(req: FetchRequest, background_tasks: BackgroundTasks):
    """
    Trigger the full data pipeline asynchronously:
    Scrape → Store → Preprocess → Anomaly Detection → Export CSV.

    Returns immediately; check /stats to see updated results.
    """
    if _pipeline_running:
        raise HTTPException(
            status_code=409,
            detail="A pipeline run is already in progress. Please wait.",
        )

    background_tasks.add_task(
        _run_pipeline_task,
        req.address,
        req.limit,
        req.use_synthetic,
    )

    return PipelineStatus(
        success=True,
        message="Pipeline started in background. Check /stats for results.",
    )


@app.get("/stats", tags=["Analytics"])
def get_stats():
    """Aggregate statistics over all stored transactions."""
    stats = fetch_stats()
    if not stats:
        return {"message": "No data yet. POST to /fetch-data first."}

    # Convert Unix timestamps to ISO strings
    for key in ("earliest_ts", "latest_ts"):
        ts = stats.get(key)
        if ts:
            stats[key] = datetime.utcfromtimestamp(ts).isoformat() + "Z"

    stats["pipeline_running"] = _pipeline_running
    return stats


@app.get("/clusters", tags=["Analytics"])
def get_clusters(n_clusters: int = Query(5, ge=2, le=20)):
    """Return KMeans wallet cluster assignments."""
    df = fetch_all()
    if df.empty:
        return {"message": "No data yet."}

    clusters = cluster_wallets(df, n_clusters=n_clusters)
    return {
        "n_clusters": n_clusters,
        "wallets":    clusters.to_dict(orient="records"),
    }


@app.get("/export", tags=["Data"])
def download_csv():
    """Download all transactions as a CSV file."""
    df = fetch_all()
    if df.empty:
        raise HTTPException(status_code=404, detail="No data to export.")
    export_to_csv(df)

    if not EXPORT_PATH.exists():
        raise HTTPException(status_code=500, detail="Export file not found.")

    return FileResponse(
        path        = str(EXPORT_PATH),
        media_type  = "text/csv",
        filename    = "blockchain_transactions.csv",
    )


# ── Dev server ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=True)
