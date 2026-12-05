"""Read-only market data access with a strict no-look-ahead contract."""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import pandas as pd

from src.config import MARKET_CSV, REGIMES_CSV, SIM_START
from src.core.universe import SYMBOLS


class MarketDataStore:
    def __init__(self, prices: pd.DataFrame, regimes: pd.Series | None = None):
        missing = set(SYMBOLS) - set(prices.columns)
        if missing:
            raise ValueError(f"market data missing symbols: {sorted(missing)}")
        self._prices = prices[SYMBOLS].sort_index().astype(float)
        self._prices.index = pd.DatetimeIndex(self._prices.index)
        self.regimes = regimes

    @classmethod
    def from_csv(cls, path=MARKET_CSV, regimes_path=REGIMES_CSV) -> "MarketDataStore":
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        regimes = None
        try:
            regimes = pd.read_csv(regimes_path, index_col=0, parse_dates=True)["regime"]
        except FileNotFoundError:
            pass
        return cls(prices, regimes)

    @property
    def all_dates(self) -> pd.DatetimeIndex:
        return self._prices.index

    def simulation_dates(self, start: str = SIM_START) -> pd.DatetimeIndex:
        return self._prices.index[self._prices.index >= pd.Timestamp(start)]

    def prices_on(self, as_of: date) -> dict[str, float]:
        row = self._prices.loc[pd.Timestamp(as_of)]
        return {s: float(row[s]) for s in SYMBOLS}

    def price(self, symbol: str, as_of: date) -> float:
        return float(self._prices.at[pd.Timestamp(as_of), symbol])

    @lru_cache(maxsize=4096)
    def history(self, as_of: date, window: int) -> pd.DataFrame:
        """Prices for the `window` rows ending at (and including) `as_of`. Never later."""
        upto = self._prices.loc[: pd.Timestamp(as_of)]
        return upto.iloc[-window:]
