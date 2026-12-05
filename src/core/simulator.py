"""24-month, 50-client simulation driver.

Daily loop:
  1. mark every account to market (close prices)
  2. day 0: onboarding cycle for every client (all-cash -> target allocation)
     month end: scheduled cycle for every client
     otherwise: risk monitor; hard-limit breach -> immediate out-of-cycle cycle,
                drift beyond threshold -> out-of-cycle cycle (with cooldown)
  3. end-of-day snapshot (value, weights, risk, limit status) per client
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from src.agents.context import AegisContext
from src.agents.orchestrator import Orchestrator
from src.agents.risk_agent import assess
from src.core.adversary import Adversary
from src.config import OUT_OF_CYCLE_COOLDOWN_DAYS
from src.core.market_data import MarketDataStore
from src.core.policy import derive_policy
from src.core.rebalancer import max_abs_drift
from src.core.schemas import ClientProfile
from src.core.universe import SYMBOLS

log = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    ctx: AegisContext
    snapshots: pd.DataFrame
    benchmarks: pd.DataFrame
    dates: list[date]
    elapsed_s: float
    graph_runs: int
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)


def month_end_flags(dates: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(dates.to_period("M"), index=dates)
    return (s != s.shift(-1)).values


def constant_mix_benchmark(market: MarketDataStore, registry: Mapping[str, ClientProfile],
                           dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-client 'policy benchmark': US_LARGE/GOV_BOND mix at 75% of the client's growth cap,
    rebalanced daily, cost-free. A transparent yardstick, not a strategy."""
    px = market.history(dates[-1].date(), len(market.all_dates))
    rets = px.pct_change().loc[dates].fillna(0.0)
    rets.iloc[0] = 0.0
    out = {}
    for cid, prof in registry.items():
        g = derive_policy(prof).max_growth_pct * 0.75
        r = g * rets["US_LARGE"] + (1 - g) * rets["GOV_BOND"]
        out[cid] = prof.initial_capital * (1 + r).cumprod()
    return pd.DataFrame(out, index=dates)


def performance_metrics(snapshots: pd.DataFrame, benchmarks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, g in snapshots.groupby("client_id"):
        v = g.set_index("date")["value"]
        r = v.pct_change().dropna()
        years = len(v) / 252
        b = benchmarks[cid]
        dd = (v / v.cummax() - 1).min()
        rows.append({
            "client_id": cid,
            "start_value": v.iloc[0], "end_value": v.iloc[-1],
            "total_return": v.iloc[-1] / v.iloc[0] - 1,
            "cagr": (v.iloc[-1] / v.iloc[0]) ** (1 / years) - 1,
            "volatility": r.std() * np.sqrt(252),
            "sharpe": (r.mean() * 252 - 0.02) / (r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
            "max_drawdown": dd,
            "benchmark_return": b.iloc[-1] / b.iloc[0] - 1,
            "benchmark_max_drawdown": (b / b.cummax() - 1).min(),
        })
    df = pd.DataFrame(rows)
    df["excess_return"] = df["total_return"] - df["benchmark_return"]
    return df


class Simulation:
    def __init__(self, market: MarketDataStore, registry: Mapping[str, ClientProfile],
                 months: int | None = None, adversarial: bool = True):
        self.market = market
        self.registry = dict(registry)
        dates = market.simulation_dates()
        if months is not None:
            cutoff = dates[0] + pd.DateOffset(months=months)
            dates = dates[dates < cutoff]
        self.dates = dates
        self.ctx = AegisContext.build(market, self.registry)
        self.orchestrator = Orchestrator(self.ctx)
        self.adversary = Adversary(self.ctx) if adversarial else None

    def run(self, progress: Callable[[int, int, date], None] | None = None) -> SimulationResult:
        ctx, orch = self.ctx, self.orchestrator
        t0 = time.perf_counter()
        month_end = month_end_flags(self.dates)
        policies = {cid: derive_policy(p) for cid, p in self.registry.items()}
        last_oob: dict[str, int] = {}
        runs = 0
        snaps = []

        for i, ts in enumerate(self.dates):
            as_of = ts.date()
            prices = ctx.market.prices_on(as_of)
            ctx.ledger.mark_to_market(prices)

            for cid in self.registry:
                trigger = None
                if i == 0:
                    trigger = "onboarding"
                elif month_end[i]:
                    trigger = "scheduled"
                else:
                    snap = ctx.ledger.snapshot(cid)
                    risk = assess(snap, prices, policies[cid], ctx.risk_model, as_of)
                    if risk["breaches"]:
                        trigger = "risk_breach"
                    elif (cid in ctx.last_target
                          and max_abs_drift(risk["weights"], ctx.last_target[cid]) > policies[cid].drift_threshold
                          and i - last_oob.get(cid, -10**9) >= OUT_OF_CYCLE_COOLDOWN_DAYS):
                        trigger = "drift"
                if trigger:
                    orch.run_cycle(cid, as_of, trigger)
                    runs += 1
                    if trigger in ("risk_breach", "drift"):
                        last_oob[cid] = i

            # Red team: at each month end, attack two rotating clients with every attack type.
            if self.adversary and month_end[i] and len(self.registry) > 1:
                ids = list(self.registry)
                k = int(month_end[: i + 1].sum())
                for j in (2 * k, 2 * k + 1):
                    self.adversary.run(as_of, ids[j % len(ids)], ids[(j + 1) % len(ids)])

            for cid in self.registry:
                acct = ctx.ledger.account(cid)
                risk = assess(acct.snapshot(), prices, policies[cid], ctx.risk_model, as_of,
                              ctx.high_water_mark.get(cid))
                ctx.high_water_mark[cid] = max(ctx.high_water_mark.get(cid, 0.0), risk["value"])
                snaps.append({
                    "date": as_of, "client_id": cid, "value": risk["value"], "cash": acct.cash,
                    "holdings_value": risk["value"] - acct.cash,
                    "volatility": risk["volatility"], "var_95": risk["var_95"], "cvar_95": risk["cvar_95"],
                    "drawdown": risk["drawdown"], "growth": risk["exposures"]["growth"],
                    "speculative": risk["exposures"]["speculative"], "cash_weight": risk["exposures"]["cash"],
                    "max_position": risk["exposures"]["max_position"],
                    "breaches": "; ".join(risk["breaches"]),
                    "market_pnl": acct.market_pnl, "total_costs": acct.total_commission + acct.total_slippage,
                    **{f"w_{s}": risk["weights"].get(s, 0.0) for s in SYMBOLS},
                    "w_CASH": risk["weights"].get("CASH", 0.0),
                })
            if progress:
                progress(i + 1, len(self.dates), as_of)

        snapshots = pd.DataFrame(snaps)
        benchmarks = constant_mix_benchmark(ctx.market, self.registry, self.dates)
        result = SimulationResult(ctx=ctx, snapshots=snapshots, benchmarks=benchmarks,
                                  dates=[d.date() for d in self.dates],
                                  elapsed_s=time.perf_counter() - t0, graph_runs=runs)
        result.metrics = performance_metrics(snapshots, benchmarks)
        return result
