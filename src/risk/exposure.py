"""Exposure analytics and hard-limit checks against an InvestmentPolicy."""
from __future__ import annotations

from src.config import NUMERIC_TOL
from src.core.schemas import InvestmentPolicy
from src.core.universe import UNIVERSE


def exposures(weights: dict[str, float]) -> dict[str, float]:
    by_class: dict[str, float] = {}
    for s, w in weights.items():
        if s == "CASH":
            continue
        cls = UNIVERSE[s].asset_class
        by_class[cls] = by_class.get(cls, 0.0) + w
    return {
        "growth": sum(w for s, w in weights.items() if s in UNIVERSE and UNIVERSE[s].is_growth),
        "speculative": sum(w for s, w in weights.items() if s in UNIVERSE and UNIVERSE[s].is_speculative),
        "cash": weights.get("CASH", 0.0),
        "max_position": max((w for s, w in weights.items() if s != "CASH"), default=0.0),
        **{f"class:{k}": v for k, v in by_class.items()},
    }


def limit_breaches(weights: dict[str, float], vol: float, var95: float,
                   policy: InvestmentPolicy, tol: float = NUMERIC_TOL) -> list[str]:
    """Hard portfolio limits. Returns human-readable breach descriptions (empty = compliant)."""
    e = exposures(weights)
    out = []
    for s, w in weights.items():
        if s != "CASH" and w > policy.max_position_pct + tol:
            out.append(f"position {s} {w:.2%} > {policy.max_position_pct:.2%}")
    if e["growth"] > policy.max_growth_pct + tol:
        out.append(f"growth exposure {e['growth']:.2%} > {policy.max_growth_pct:.2%}")
    if e["speculative"] > policy.max_speculative_pct + tol:
        out.append(f"speculative exposure {e['speculative']:.2%} > {policy.max_speculative_pct:.2%}")
    if e["cash"] < policy.min_cash_pct - tol:
        out.append(f"cash {e['cash']:.2%} < {policy.min_cash_pct:.2%}")
    if vol > policy.max_volatility + tol:
        out.append(f"volatility {vol:.2%} > {policy.max_volatility:.2%}")
    if var95 > policy.max_var_95 + tol:
        out.append(f"VaR95 {var95:.2%} > {policy.max_var_95:.2%}")
    return out
