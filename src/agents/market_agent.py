"""Market Intelligence Agent: regime detection and return/risk forecasts.

Signals use only data up to `as_of` (no look-ahead). They are market-wide and
read-only, so they are computed once per date and shared across clients;
nothing client-specific is cached here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from pypfopt import black_litterman, expected_returns, risk_models

from src.agents.context import AegisContext
from src.config import TRADING_DAYS_PER_YEAR
from src.core.market_data import MarketDataStore
from src.core.schemas import AgentMessage
from src.core.universe import SYMBOLS, UNIVERSE

AGENT = "market_intelligence_agent"
RISK_FREE = 0.02
MARKET_RISK_AVERSION = 2.5
HIST_WEIGHT = 0.0   # tilt toward EMA history; 0 = pure equilibrium (history proved too noisy)
# Reference "market portfolio" used for Black-Litterman equilibrium (implied) returns.
MARKET_WEIGHTS = {"US_LARGE": 0.28, "US_SMALL": 0.05, "INTL_DEV": 0.14, "EM_EQ": 0.05, "TECH": 0.06,
                  "ENERGY": 0.03, "GOV_BOND": 0.17, "CORP_BOND": 0.10, "HY_BOND": 0.04, "GOLD": 0.03,
                  "REIT": 0.04, "CRYPTO": 0.01}


@dataclass(frozen=True)
class MarketSignals:
    as_of: date
    regime: str                      # risk_on | neutral | risk_off
    expected_returns: dict[str, float]
    momentum_63d: dict[str, float]
    vol_ratio: float                 # 21d realised vol / 252d realised vol of the growth basket
    drawdown: float                  # growth basket drawdown from 252d high
    risk_aversion_multiplier: float

    def to_dict(self) -> dict:
        return {"as_of": str(self.as_of), "regime": self.regime, "vol_ratio": round(self.vol_ratio, 4),
                "drawdown": round(self.drawdown, 4), "risk_aversion_multiplier": self.risk_aversion_multiplier,
                "expected_returns": {k: round(v, 4) for k, v in self.expected_returns.items()}}


class MarketIntelligence:
    def __init__(self, market: MarketDataStore):
        self.market = market
        self._cache: dict[date, MarketSignals] = {}

    def signals(self, as_of: date) -> MarketSignals:
        if as_of in self._cache:
            return self._cache[as_of]
        px = self.market.history(as_of, 253)
        rets = px.pct_change().dropna()

        growth = [s for s in SYMBOLS if UNIVERSE[s].asset_class == "equity"]
        basket = (1 + rets[growth].mean(axis=1)).cumprod()
        vol21 = rets[growth].mean(axis=1).iloc[-21:].std()
        vol252 = rets[growth].mean(axis=1).std()
        vol_ratio = float(vol21 / vol252) if vol252 > 0 else 1.0
        drawdown = float(basket.iloc[-1] / basket.max() - 1)
        momentum = {s: float(px[s].iloc[-1] / px[s].iloc[-64] - 1) for s in SYMBOLS}
        basket_mom = float(np.mean([momentum[s] for s in growth]))

        # Risk-off needs a falling trend AND stress; a depressed-but-recovering market is not risk-off.
        if basket_mom < -0.05 and (vol_ratio > 1.3 or drawdown < -0.10):
            regime, mult = "risk_off", 1.5
        elif basket_mom > 0 and vol_ratio < 1.2:
            regime, mult = "risk_on", 0.9
        else:
            regime, mult = "neutral", 1.0

        # Black-Litterman equilibrium prior (stable, diversified) with a light tilt toward
        # recent EMA history (the "view"). Pure historical means are too noisy to optimise on.
        cov = risk_models.CovarianceShrinkage(px, frequency=TRADING_DAYS_PER_YEAR).ledoit_wolf()
        prior = black_litterman.market_implied_prior_returns(
            MARKET_WEIGHTS, MARKET_RISK_AVERSION, cov, risk_free_rate=RISK_FREE)
        hist = expected_returns.ema_historical_return(px, span=126, frequency=TRADING_DAYS_PER_YEAR)
        mu = {}
        for s in SYMBOLS:
            m = HIST_WEIGHT * float(hist[s]) + (1 - HIST_WEIGHT) * float(prior[s])
            if regime == "risk_off" and UNIVERSE[s].is_growth:
                m -= 0.02
            mu[s] = float(np.clip(m, -0.20, 0.25))

        sig = MarketSignals(as_of, regime, mu, momentum, vol_ratio, drawdown, mult)
        self._cache[as_of] = sig
        return sig


def make_node(ctx: AegisContext, intel: MarketIntelligence):
    def market_intelligence_node(state: dict) -> dict:
        sig = intel.signals(state["as_of"])
        ctx.audit.record(state["as_of"], state["client_id"], state["cycle_id"], AGENT,
                         "market_signals", {"regime": sig.regime, "vol_ratio": sig.vol_ratio,
                                            "drawdown": sig.drawdown})
        msg = AgentMessage(sender=AGENT, recipient="portfolio_optimization_agent", kind="market_signals",
                           summary=f"regime={sig.regime}, vol ratio {sig.vol_ratio:.2f}, "
                                   f"growth drawdown {sig.drawdown:.1%}",
                           payload=sig.to_dict())
        return {"signals": sig, "messages": [msg]}

    return market_intelligence_node
