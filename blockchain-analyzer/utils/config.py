"""
config.py - Central configuration for the Blockchain Transaction Analyzer.
All API keys, paths, and tunable parameters live here.
"""

import os
from pathlib import Path

# ── Project root ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

# ── Data / DB paths ───────────────────────────────────────────────────────────
DATA_DIR    = BASE_DIR / "data"
DB_PATH     = BASE_DIR / "database" / "transactions.db"
EXPORT_PATH = DATA_DIR / "export.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "database").mkdir(parents=True, exist_ok=True)

# ── Blockchain API ─────────────────────────────────────────────────────────────
# Free Etherscan API key – sign up at https://etherscan.io/apis
# Set via environment variable or paste directly (no paid tier needed).
ETHERSCAN_API_KEY = os.getenv("ETHERSCAN_API_KEY", "YourApiKeyToken")
ETHERSCAN_BASE    = "https://api.etherscan.io/api"

# Default Ethereum address to analyse when none is supplied
DEFAULT_ADDRESS   = "0xde0B295669a9FD93d5F28D9Ec85E40f4cb697BAe"  # EF Dev Fund
DEFAULT_TX_LIMIT  = 100   # max transactions to pull per request

# ── ML model ──────────────────────────────────────────────────────────────────
ANOMALY_CONTAMINATION = 0.05   # expected fraction of anomalies (5 %)
RANDOM_STATE          = 42

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Streamlit ─────────────────────────────────────────────────────────────────
DASHBOARD_PORT = 8501
