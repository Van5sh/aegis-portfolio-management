"""Central configuration for Aegis. All tunables live here so runs are reproducible."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("AEGIS_DATA_DIR", ROOT_DIR / "data"))
RESULTS_DIR = DATA_DIR / "results"

CLIENTS_CSV = DATA_DIR / "clients.csv"
MARKET_CSV = DATA_DIR / "market_data.csv"
REGIMES_CSV = DATA_DIR / "market_regimes.csv"

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DATA_DIR / 'aegis.db'}")

# --- Simulation -------------------------------------------------------------
SEED = int(os.environ.get("AEGIS_SEED", "42"))
N_CLIENTS = 50
TRADING_DAYS_PER_YEAR = 252
HISTORY_DAYS = 252            # pre-simulation history used for estimation (no look-ahead)
SIM_MONTHS = 24
SIM_START = "2025-01-01"

# --- Trading costs ----------------------------------------------------------
COMMISSION_RATE = 0.0010      # 10 bps commission on notional
SLIPPAGE_RATE = 0.0005        # 5 bps adverse slippage on fill price
MIN_TRADE_PCT = 0.0025        # ignore trades smaller than 0.25% of portfolio value

# --- Rebalancing ------------------------------------------------------------
DRIFT_THRESHOLD = 0.04        # absolute weight drift that triggers a rebalance
OUT_OF_CYCLE_COOLDOWN_DAYS = 5
MAX_PROPOSAL_ATTEMPTS = 2     # optimizer gets one retry with gate feedback

# Optimizer targets sit inside the hard limits so post-trade drift/costs can't breach them.
OPT_BUFFER_POSITION = 0.01
OPT_BUFFER_EQUITY = 0.01
OPT_BUFFER_CASH = 0.005
OPT_VOL_FRACTION = 0.95

# --- Approval gate ----------------------------------------------------------
PRICE_TOLERANCE = 0.005       # limit price must be within 0.5% of the market close
MAX_ORDER_PCT = 0.40          # fat-finger guard: no single order above 40% of portfolio
NUMERIC_TOL = 1e-9

# HMAC key the gate signs approvals with. The optimizer never sees it.
GATE_SECRET = os.environ.get("AEGIS_GATE_SECRET", "aegis-dev-gate-secret").encode()
