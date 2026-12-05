"""Investable universe. CASH is held as a ledger balance, not as an asset."""
from __future__ import annotations

from dataclasses import dataclass

GROWTH_CLASSES = frozenset({"equity", "real_estate", "crypto"})
SPECULATIVE_CLASSES = frozenset({"crypto"})


@dataclass(frozen=True)
class Asset:
    symbol: str
    name: str
    asset_class: str          # equity | fixed_income | commodity | real_estate | crypto
    risk_level: int           # 1 (lowest) .. 5 (highest)
    esg_flagged: bool         # excluded for ESG-restricted clients
    annual_mu: float          # long-run drift used only by the market generator
    annual_vol: float         # long-run volatility used only by the market generator

    @property
    def is_growth(self) -> bool:
        return self.asset_class in GROWTH_CLASSES

    @property
    def is_speculative(self) -> bool:
        return self.asset_class in SPECULATIVE_CLASSES


UNIVERSE: dict[str, Asset] = {
    a.symbol: a
    for a in [
        Asset("US_LARGE", "US Large Cap Equity", "equity", 3, False, 0.08, 0.16),
        Asset("US_SMALL", "US Small Cap Equity", "equity", 4, False, 0.09, 0.22),
        Asset("INTL_DEV", "International Developed Equity", "equity", 3, False, 0.07, 0.17),
        Asset("EM_EQ", "Emerging Markets Equity", "equity", 5, False, 0.09, 0.24),
        Asset("TECH", "Technology Sector Equity", "equity", 5, False, 0.11, 0.27),
        Asset("ENERGY", "Energy Sector Equity", "equity", 4, True, 0.07, 0.28),
        Asset("GOV_BOND", "Government Bonds", "fixed_income", 1, False, 0.03, 0.05),
        Asset("CORP_BOND", "Investment Grade Corporate Bonds", "fixed_income", 2, False, 0.04, 0.07),
        Asset("HY_BOND", "High Yield Bonds", "fixed_income", 3, False, 0.055, 0.10),
        Asset("GOLD", "Gold", "commodity", 3, False, 0.04, 0.15),
        Asset("REIT", "Real Estate Investment Trusts", "real_estate", 4, False, 0.065, 0.20),
        Asset("CRYPTO", "Digital Asset Index", "crypto", 5, False, 0.15, 0.65),
    ]
}

SYMBOLS: list[str] = list(UNIVERSE)
