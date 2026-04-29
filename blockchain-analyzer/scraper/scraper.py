"""
scraper.py – Pull Ethereum transaction data from the free Etherscan API.

If no real API key is provided the module falls back to *synthetic* data so
the rest of the pipeline (DB → ML → API → dashboard) can still be exercised
without any network access or sign-up.
"""

import logging
import random
import time
from datetime import datetime, timezone

import requests

from database.db import upsert_transactions, init_db
from utils.config import (
    DEFAULT_ADDRESS,
    DEFAULT_TX_LIMIT,
    ETHERSCAN_API_KEY,
    ETHERSCAN_BASE,
)

log = logging.getLogger(__name__)

WEI_TO_ETH   = 1e-18
GWEI_TO_ETH  = 1e-9
RETRY_DELAY  = 2   # seconds between retries
MAX_RETRIES  = 3


# ── Etherscan fetcher ─────────────────────────────────────────────────────────

def _fetch_etherscan(address: str, limit: int) -> list[dict]:
    """
    Call the Etherscan 'txlist' endpoint.

    Returns a list of raw transaction dicts or raises on unrecoverable error.
    """
    params = {
        "module":     "account",
        "action":     "txlist",
        "address":    address,
        "startblock": 0,
        "endblock":   99999999,
        "page":       1,
        "offset":     limit,
        "sort":       "desc",
        "apikey":     ETHERSCAN_API_KEY,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(ETHERSCAN_BASE, params=params, timeout=15)
            resp.raise_for_status()
            payload = resp.json()

            if payload.get("status") == "1":
                return payload["result"]

            # Etherscan returns status "0" with message "No transactions found"
            # when the address is valid but empty – treat as empty list.
            msg = payload.get("message", "")
            if "No transactions" in msg or payload.get("result") == []:
                log.warning("Etherscan: no transactions for %s", address)
                return []

            log.error("Etherscan API error: %s", payload)
            return []

        except requests.RequestException as exc:
            log.warning("Attempt %d/%d failed: %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

    log.error("All retries exhausted for address %s", address)
    return []


def _parse_tx(raw: dict) -> dict:
    """Convert a raw Etherscan tx dict to our schema."""
    gas        = int(raw.get("gas", 0))
    gas_price  = int(raw.get("gasPrice", 0))
    value_wei  = int(raw.get("value", 0))
    gas_fee    = gas * gas_price * GWEI_TO_ETH / 1e9   # gas_price is in Wei

    return {
        "hash":           raw["hash"],
        "block_number":   int(raw.get("blockNumber", 0)),
        "timestamp":      int(raw.get("timeStamp", 0)),
        "from_address":   raw.get("from", "").lower(),
        "to_address":     (raw.get("to") or "").lower(),
        "value_eth":      value_wei * WEI_TO_ETH,
        "gas":            gas,
        "gas_price_gwei": gas_price / 1e9,
        "gas_fee_eth":    gas_fee,
        "is_error":       int(raw.get("isError", 0)),
    }


# ── Synthetic data generator (demo / offline mode) ───────────────────────────

_WALLETS = [
    "0xabc1000000000000000000000000000000000001",
    "0xabc2000000000000000000000000000000000002",
    "0xabc3000000000000000000000000000000000003",
    "0xabc4000000000000000000000000000000000004",
    "0xabc5000000000000000000000000000000000005",
    # Known "whale" – will appear anomalous
    "0xwhale00000000000000000000000000000000001",
]


def _generate_synthetic(n: int = 200) -> list[dict]:
    """
    Generate *n* realistic-looking synthetic Ethereum transactions.

    ~5 % of records are injected as obvious anomalies (very large value,
    unusually high gas) to give the ML model something to find.
    """
    rng   = random.Random(42)
    now   = int(datetime.now(timezone.utc).timestamp())
    txs   = []

    for i in range(n):
        sender    = rng.choice(_WALLETS)
        receiver  = rng.choice([w for w in _WALLETS if w != sender])
        ts        = now - rng.randint(0, 30 * 24 * 3600)   # last 30 days

        # ~5 % anomalies
        if rng.random() < 0.05:
            value_eth      = rng.uniform(500, 5000)    # whale transfer
            gas_price_gwei = rng.uniform(500, 2000)    # absurd gas price
        else:
            value_eth      = rng.expovariate(1 / 0.5)  # typical ~0.5 ETH
            gas_price_gwei = rng.uniform(10, 80)

        gas     = rng.randint(21_000, 200_000)
        gas_fee = gas * gas_price_gwei * 1e-9

        txs.append({
            "hash":           f"0x{''.join(rng.choices('0123456789abcdef', k=64))}",
            "block_number":   18_000_000 + i,
            "timestamp":      ts,
            "from_address":   sender,
            "to_address":     receiver,
            "value_eth":      round(value_eth, 8),
            "gas":            gas,
            "gas_price_gwei": round(gas_price_gwei, 4),
            "gas_fee_eth":    round(gas_fee, 10),
            "is_error":       0,
        })

    return txs


# ── Public interface ──────────────────────────────────────────────────────────

def scrape_and_store(
    address: str = DEFAULT_ADDRESS,
    limit:   int = DEFAULT_TX_LIMIT,
    use_synthetic: bool | None = None,
) -> int:
    """
    Fetch transactions, store them in SQLite, and return the count inserted.

    Parameters
    ----------
    address       : Ethereum wallet / contract address.
    limit         : Max number of transactions to retrieve.
    use_synthetic : Force synthetic data (True) or live API (False).
                    Auto-detects when None (falls back if key looks default).
    """
    init_db()

    # Auto-detect: use synthetic data when the key looks like a placeholder
    if use_synthetic is None:
        use_synthetic = ETHERSCAN_API_KEY in ("", "YourApiKeyToken", "demo")

    if use_synthetic:
        log.info("Using SYNTHETIC data (set ETHERSCAN_API_KEY for live data)")
        raw_txs = _generate_synthetic(max(limit, 200))
    else:
        log.info("Fetching %d txs for %s from Etherscan …", limit, address)
        raw_list = _fetch_etherscan(address, limit)

        if not raw_list:
            log.warning("No live data returned; falling back to synthetic data")
            raw_txs = _generate_synthetic(200)
        else:
            raw_txs = [_parse_tx(r) for r in raw_list]

    stored = upsert_transactions(raw_txs)
    log.info("Scrape complete – %d transactions stored.", stored)
    return stored


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    addr  = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ADDRESS
    count = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TX_LIMIT
    n     = scrape_and_store(addr, count)
    print(f"✅  {n} transactions stored.")
