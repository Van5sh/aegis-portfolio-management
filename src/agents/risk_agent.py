"""Risk Management Agent: exposure, VaR/CVaR, drawdown and limit monitoring."""
from __future__ import annotations

from datetime import date
from typing import Mapping

from src.agents.context import AegisContext
from src.core.portfolio import AccountSnapshot
from src.core.schemas import AgentMessage, InvestmentPolicy
from src.risk.exposure import exposures, limit_breaches
from src.risk.var import RiskModel, historical_var_cvar, parametric_var, weights_vector

AGENT = "risk_management_agent"


def assess(snapshot: AccountSnapshot, prices: Mapping[str, float], policy: InvestmentPolicy,
           risk_model: RiskModel, as_of: date, high_water_mark: float | None = None) -> dict:
    value = snapshot.value(prices)
    w = snapshot.weights(prices)
    wv = weights_vector(w)
    vol = risk_model.volatility(wv, as_of)
    var95 = parametric_var(vol)
    hvar, cvar = historical_var_cvar(wv, risk_model.daily_returns(as_of))
    hwm = max(high_water_mark or value, value)
    unsuitable = [s for s, x in w.items() if s != "CASH" and x > 1e-9 and s not in policy.allowed_assets]
    breaches = limit_breaches(w, vol, var95, policy)
    breaches += [f"unsuitable holding {s}" for s in unsuitable]
    return {"value": value, "weights": w, "volatility": vol, "var_95": var95,
            "hist_var_95": hvar, "cvar_95": cvar, "drawdown": value / hwm - 1,
            "exposures": exposures(w), "breaches": breaches}


def make_node(ctx: AegisContext):
    def risk_assessment_node(state: dict) -> dict:
        cid, as_of = state["client_id"], state["as_of"]
        report = assess(ctx.ledger.snapshot(cid), ctx.market.prices_on(as_of), state["policy"],
                        ctx.risk_model, as_of, ctx.high_water_mark.get(cid))
        ctx.audit.record(as_of, cid, state["cycle_id"], AGENT, "risk_assessment",
                         {k: report[k] for k in ("value", "volatility", "var_95", "cvar_95",
                                                 "drawdown", "breaches")})
        msg = AgentMessage(
            sender=AGENT, recipient="portfolio_optimization_agent", kind="risk_report",
            summary=(f"vol {report['volatility']:.1%} (limit {state['policy'].max_volatility:.1%}), "
                     f"VaR95 {report['var_95']:.2%}, {len(report['breaches'])} breach(es)"),
            payload={"breaches": report["breaches"]})
        return {"risk": report, "messages": [msg]}

    return risk_assessment_node
