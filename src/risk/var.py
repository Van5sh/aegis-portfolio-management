"""Risk model: covariance estimation, volatility, VaR and CVaR.

The optimizer and the approval gate both call `RiskModel.covariance` so the
optimizer's volatility constraint and the gate's verification agree exactly;
the gate still recomputes it itself from raw prices rather than trusting a
number passed in by the optimizer.
"""
from __future__ import annotations

import math
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd
from pypfopt import risk_models

from src.config import TRADING_DAYS_PER_YEAR
from src.core.market_data import MarketDataStore
from src.core.universe import SYMBOLS

Z_95 = 1.6448536269514722
COV_WINDOW = 252
EWMA_SPAN = 60


class RiskModel:
    def __init__(self, market: MarketDataStore):
        self.market = market

    @lru_cache(maxsize=2048)
    def covariance(self, as_of: date) -> np.ndarray:
        """Annualised covariance: 50/50 blend of Ledoit-Wolf (stable) and EWMA (responsive)."""
        px = self.market.history(as_of, COV_WINDOW)
        lw = risk_models.CovarianceShrinkage(px, frequency=TRADING_DAYS_PER_YEAR).ledoit_wolf()
        ew = risk_models.exp_cov(px, span=EWMA_SPAN, frequency=TRADING_DAYS_PER_YEAR)
        cov = 0.5 * lw.values + 0.5 * ew.loc[SYMBOLS, SYMBOLS].values
        cov = (cov + cov.T) / 2
        vals, vecs = np.linalg.eigh(cov)
        return vecs @ np.diag(np.clip(vals, 1e-10, None)) @ vecs.T

    @lru_cache(maxsize=2048)
    def daily_returns(self, as_of: date, window: int = COV_WINDOW) -> pd.DataFrame:
        return self.market.history(as_of, window + 1).pct_change().dropna()

    def volatility(self, weights: np.ndarray, as_of: date) -> float:
        cov = self.covariance(as_of)
        return float(math.sqrt(max(weights @ cov @ weights, 0.0)))


def weights_vector(weights: dict[str, float]) -> np.ndarray:
    return np.array([weights.get(s, 0.0) for s in SYMBOLS])


def parametric_var(vol_annual: float, horizon_days: int = 1) -> float:
    """Gaussian 95% VaR as a positive fraction of portfolio value."""
    return Z_95 * vol_annual * math.sqrt(horizon_days / TRADING_DAYS_PER_YEAR)


def historical_var_cvar(weights: np.ndarray, returns: pd.DataFrame, level: float = 0.95) -> tuple[float, float]:
    """Historical-simulation 1-day VaR and CVaR (expected shortfall), positive fractions."""
    pnl = returns.values @ weights
    if len(pnl) == 0:
        return 0.0, 0.0
    cutoff = np.quantile(pnl, 1 - level)
    tail = pnl[pnl <= cutoff]
    return float(-cutoff), float(-tail.mean()) if len(tail) else float(-cutoff)


def max_drawdown(values: pd.Series) -> float:
    peak = values.cummax()
    return float((values / peak - 1).min()) if len(values) else 0.0
