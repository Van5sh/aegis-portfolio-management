"""Deterministic suitability policy: ClientProfile -> InvestmentPolicy (IPS).

This single function is the source of truth for client limits. Both the Client
Profile Agent (to brief the optimizer) and the Approval Gate (to verify) call it
independently from the client registry, so the gate never trusts limits that
travelled through the optimizer's state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.config import DRIFT_THRESHOLD, TRADING_DAYS_PER_YEAR
from src.core.schemas import ClientProfile, InvestmentPolicy
from src.core.universe import UNIVERSE

Z_95 = 1.6448536269514722


@dataclass(frozen=True)
class RiskTier:
    label: str
    max_asset_risk: int
    max_position_pct: float
    max_growth_pct: float
    max_speculative_pct: float
    min_cash_pct: float
    max_volatility: float
    risk_aversion: float


RISK_TIERS: dict[int, RiskTier] = {
    1: RiskTier("Conservative", 3, 0.40, 0.25, 0.00, 0.05, 0.06, 12.0),
    2: RiskTier("Moderately Conservative", 3, 0.35, 0.45, 0.00, 0.04, 0.09, 8.0),
    3: RiskTier("Moderate", 4, 0.30, 0.65, 0.00, 0.03, 0.13, 5.0),
    4: RiskTier("Growth", 5, 0.30, 0.80, 0.03, 0.02, 0.17, 3.0),
    5: RiskTier("Aggressive", 5, 0.30, 0.95, 0.07, 0.02, 0.22, 2.0),
}


def var_limit_from_vol(max_vol: float) -> float:
    """1-day parametric 95% VaR limit consistent with the vol limit (+10% headroom)."""
    return Z_95 * max_vol / math.sqrt(TRADING_DAYS_PER_YEAR) * 1.10


def derive_policy(profile: ClientProfile) -> InvestmentPolicy:
    tier = RISK_TIERS[profile.risk_tolerance]
    max_growth = tier.max_growth_pct
    max_vol = tier.max_volatility
    min_cash = max(tier.min_cash_pct, profile.liquidity_need_pct)

    # Short horizons get less growth exposure and a tighter vol budget.
    if profile.horizon_years < 3:
        max_growth = max(0.10, max_growth - 0.15)
        max_vol *= 0.80
    if profile.goal == "capital_preservation":
        min_cash += 0.03
        max_vol = min(max_vol, 0.08)

    excluded = set(profile.excluded_assets)
    allowed = tuple(
        s for s, a in UNIVERSE.items()
        if a.risk_level <= tier.max_asset_risk
        and s not in excluded
        and not (profile.esg_exclusion and a.esg_flagged)
        and not (a.is_speculative and tier.max_speculative_pct <= 0)
    )

    return InvestmentPolicy(
        client_id=profile.client_id,
        risk_tolerance=profile.risk_tolerance,
        allowed_assets=allowed,
        max_asset_risk=tier.max_asset_risk,
        max_position_pct=tier.max_position_pct,
        max_growth_pct=round(max_growth, 4),
        max_speculative_pct=tier.max_speculative_pct,
        min_cash_pct=round(min_cash, 4),
        max_volatility=round(max_vol, 4),
        max_var_95=round(var_limit_from_vol(max_vol), 6),
        risk_aversion=tier.risk_aversion,
        drift_threshold=DRIFT_THRESHOLD,
    )
