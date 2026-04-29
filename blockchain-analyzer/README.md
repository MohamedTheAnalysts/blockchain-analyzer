# ⛓️ AI Blockchain Transaction Analyzer

A **production-ready** end-to-end pipeline that collects Ethereum transaction
data, stores it in SQLite, applies Isolation Forest anomaly detection, clusters
wallets with KMeans, exposes a FastAPI REST backend, and renders an interactive
Streamlit dashboard — all for free.

---

## 🗂️ Project Structure

```
blockchain-analyzer/
├── data/                    # CSV exports
├── database/
│   └── db.py               # SQLite schema + CRUD helpers
├── scraper/
│   └── scraper.py          # Etherscan API + synthetic data generator
├── processing/
│   └── preprocess.py       # Cleaning, timestamp parsing, feature engineering
├── model/
│   └── anomaly_model.py    # Isolation Forest + KMeans wallet clustering
├── api/
│   └── main.py             # FastAPI REST backend
├── dashboard/
│   └── app.py              # Streamlit interactive dashboard
├── utils/
│   └── config.py           # Central configuration
├── requirements.txt
└── README.md
```

---

## ⚙️ Quick Start

### 1. Clone & install dependencies

```bash
git clone <repo-url>
cd blockchain-analyzer
pip install -r requirements.txt
```

### 2. (Optional) Set your free Etherscan API key

Sign up for a **free** key at <https://etherscan.io/apis>.

```bash
# Linux / macOS
export ETHERSCAN_API_KEY="YourKeyHere"

# Windows PowerShell
$env:ETHERSCAN_API_KEY="YourKeyHere"
```

> **No key?** The system automatically generates realistic synthetic data so
> you can explore every feature without any sign-up.

---

## ▶️ Running the Project

### Option A – Dashboard only (simplest)

```bash
streamlit run dashboard/app.py
```

Open <http://localhost:8501> in your browser, then click **Run Full Pipeline**
in the sidebar.

---

### Option B – FastAPI backend + Dashboard

**Terminal 1 — API server**

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs: <http://localhost:8000/docs>

**Terminal 2 — Dashboard**

```bash
streamlit run dashboard/app.py
```

---

### Option C – Run each module individually

```bash
# 1. Fetch & store data
python -m scraper.scraper

# 2. Clean & engineer features
python -m processing.preprocess

# 3. Train Isolation Forest + score anomalies
python -m model.anomaly_model
```

---

## 🔌 API Reference

| Method | Endpoint        | Description                                |
|--------|-----------------|--------------------------------------------|
| GET    | `/health`       | Liveness check                             |
| GET    | `/transactions` | Paginated list with filters                |
| GET    | `/anomalies`    | Flagged anomalous transactions             |
| POST   | `/fetch-data`   | Trigger full pipeline (async)              |
| GET    | `/stats`        | Aggregate KPIs                             |
| GET    | `/clusters`     | KMeans wallet cluster assignments          |
| GET    | `/export`       | Download all data as CSV                   |

### Fetch new data via API

```bash
curl -X POST http://localhost:8000/fetch-data \
  -H "Content-Type: application/json" \
  -d '{"limit": 200, "use_synthetic": true}'
```

### Filter transactions

```bash
# All transactions > 1 ETH from a specific address
curl "http://localhost:8000/transactions?min_val=1.0&address=0xabc1"

# Only anomalies, latest 50
curl "http://localhost:8000/anomalies?limit=50"
```

---

## 🤖 Machine Learning Details

### Anomaly Detection – Isolation Forest

- **Algorithm**: `sklearn.ensemble.IsolationForest`
- **Features used**:
  - `value_eth` – Transaction value in ETH
  - `gas`, `gas_price_gwei`, `gas_fee_eth` – Gas metrics
  - `tx_freq_from` – Log-scaled sender frequency in the dataset
  - `avg_val_from` – Average ETH sent by this sender
  - `activity_score` – Composite engagement metric
- **Contamination**: 5 % (configurable in `utils/config.py`)
- **Output**: Normalised score in [0, 1] and a binary `is_anomaly` flag

### Wallet Clustering – KMeans

Aggregates per-wallet statistics and groups wallets into behavioural archetypes:
`🐋 Whale`, `⚡ High-Frequency`, `💨 Gas Spender`, `🚨 High-Risk`, `🔵 Regular`

### Rule-based heuristics (bonus)

Three supplementary flag columns are computed during preprocessing:
- `rule_high_value` – Top 1 % ETH transfers
- `rule_high_gas` – Top 1 % gas price
- `rule_zero_value` – Possible contract spam / dust attacks

---

## 📊 Dashboard Features

| Section | Visualisations |
|---------|---------------|
| **Overview** | Transactions over time (bar), ETH distribution (histogram), Top senders (bar), Gas trend (line) |
| **Anomalies** | Value vs Gas scatter coloured by label, Score distribution histogram, Top suspicious tx table, Anomaly timeline |
| **Wallet Clusters** | Cluster pie chart, ETH by cluster bar, Wallet detail table |
| **Transaction Table** | Full sortable/filterable table with colour-coded anomalies |

All charts are interactive Plotly figures. Use the sidebar filters to drill into
specific addresses, value ranges, or anomaly status.

---

## 🔐 Configuration

Edit `utils/config.py` to change:

| Variable | Default | Purpose |
|----------|---------|---------|
| `ETHERSCAN_API_KEY` | `YourApiKeyToken` | Free Etherscan key |
| `DEFAULT_ADDRESS` | EF Dev Fund | Wallet analysed by default |
| `DEFAULT_TX_LIMIT` | 100 | Transactions per API page |
| `ANOMALY_CONTAMINATION` | 0.05 | Expected anomaly fraction |
| `DB_PATH` | `database/transactions.db` | SQLite file location |
| `EXPORT_PATH` | `data/export.csv` | CSV export destination |

---

## 📦 Example Output

```
INFO  Scrape complete – 200 transactions stored.
INFO  Preprocessing 200 transactions …
INFO  Feature engineering complete.
INFO  Training Isolation Forest on 200 samples …
INFO  Anomaly detection complete – 10 / 200 flagged (5.0 %)
INFO  Exported 200 rows to data/export.csv
```

Anomaly table preview:

```
hash            value_eth  anomaly_score  is_anomaly
0x3fa8…c12     2874.50    0.9821         1
0xb712…88f      943.17    0.9654         1
0xc091…001        0.00    0.9102         1   ← zero-value spam
…
```

---

## 🚀 Tech Stack

| Layer | Technology |
|-------|-----------|
| Data collection | Requests + Etherscan free API |
| Storage | SQLite via `sqlite3` stdlib |
| Processing | Pandas, NumPy |
| ML | scikit-learn (IsolationForest, KMeans, RobustScaler) |
| Backend API | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Visualisation | Plotly |

---

## 📄 License

MIT – free to use, modify, and distribute.
