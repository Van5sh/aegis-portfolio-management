"""Portfolio Optimization Agent: constrained mean-variance allocation + rebalancing proposals.

It can only PROPOSE. It receives read-only account snapshots and has no access
to the execution engine or the gate's signing key.
"""
from __future__ import annotations

import logging
from typing import Mapping

import cvxpy as cp
import numpy as np

from src.agents.context import AegisContext
from src.agents.market_agent import MarketSignals
from src.config import (COMMISSION_RATE, OPT_BUFFER_CASH, OPT_BUFFER_EQUITY, OPT_BUFFER_POSITION,
                        OPT_VOL_FRACTION, SLIPPAGE_RATE)
from src.core.rebalancer import generate_orders, max_abs_drift
from src.core.schemas import AgentMessage, InvestmentPolicy, TradeProposal
from src.core.universe import SYMBOLS, UNIVERSE

AGENT = "portfolio_optimization_agent"
TURNOVER_AVERSION = 3.0
log = logging.getLogger(__name__)


def optimize_weights(policy: InvestmentPolicy, signals: MarketSignals, cov: np.ndarray,
                     current: Mapping[str, float], tighten: float = 1.0,
                     penalise_turnover: bool = True) -> tuple[dict[str, float], str]:
    """Maximise  mu'w - (lambda/2) w'Σw - turnover_cost * |w - w0|_1  subject to the IPS.

    Constraints sit inside the hard limits by configurable buffers; `tighten` < 1
    shrinks them further when the gate has rejected a previous attempt.
    Returns (weights incl. CASH, solver status).
    """
    n = len(SYMBOLS)
    mu = np.array([signals.expected_returns[s] for s in SYMBOLS])
    w0 = np.array([current.get(s, 0.0) for s in SYMBOLS])
    allowed = np.array([s in policy.allowed_assets for s in SYMBOLS], dtype=float)
    growth = np.array([UNIVERSE[s].is_growth for s in SYMBOLS], dtype=float)
    spec = np.array([UNIVERSE[s].is_speculative for s in SYMBOLS], dtype=float)

    ub = allowed * (policy.max_position_pct - OPT_BUFFER_POSITION) * tighten
    max_growth = max(0.0, (policy.max_growth_pct - OPT_BUFFER_EQUITY) * tighten)
    max_spec = max(0.0, (policy.max_speculative_pct - 0.005) * tighten)
    min_cash = policy.min_cash_pct + OPT_BUFFER_CASH
    vol_cap = policy.max_volatility * OPT_VOL_FRACTION * tighten
    lam = policy.risk_aversion * signals.risk_aversion_multiplier
    # Penalise turnover well above the raw trading cost: estimation error in mu makes
    # small "improvements" illusory, so the optimizer should only trade for real gains.
    turnover_cost = TURNOVER_AVERSION * (COMMISSION_RATE + SLIPPAGE_RATE) if penalise_turnover else 0.0

    w = cp.Variable(n, nonneg=True)
    c = cp.Variable(nonneg=True)
    sigma = cp.psd_wrap(cov)
    objective = cp.Maximize(mu @ w - (lam / 2) * cp.quad_form(w, sigma)
                            - turnover_cost * cp.norm1(w - w0))
    constraints = [cp.sum(w) + c == 1, w <= ub, c >= min_cash,
                   growth @ w <= max_growth, spec @ w <= max_spec,
                   cp.quad_form(w, sigma) <= vol_cap ** 2]
    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        prob.status = "solver_error"

    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        log.warning("optimizer %s for %s; falling back to all-cash", prob.status, policy.client_id)
        return {"CASH": 1.0}, f"fallback:{prob.status}"

    raw = np.clip(w.value, 0, None)
    raw[raw < 1e-4] = 0.0
    raw = np.minimum(raw, ub)
    weights = {s: float(x) for s, x in zip(SYMBOLS, raw) if x > 0}
    weights["CASH"] = 1.0 - sum(weights.values())
    return weights, str(prob.status)


def make_node(ctx: AegisContext):
    def portfolio_optimization_node(state: dict) -> dict:
        cid, as_of, cycle_id = state["client_id"], state["as_of"], state["cycle_id"]
        policy: InvestmentPolicy = state["policy"]
        risk = state["risk"]
        attempt = state.get("attempt", 0) + 1
        tighten = 1.0 if attempt == 1 else 0.90 ** (attempt - 1)

        current = risk["weights"]
        target, status = optimize_weights(policy, state["signals"], ctx.risk_model.covariance(as_of),
                                          current, tighten,
                                          penalise_turnover=state["trigger"] != "onboarding")
        drift = max_abs_drift(current, target)
        reasons = []
        if state["trigger"] == "onboarding":
            reasons.append("initial allocation")
        if risk["breaches"]:
            reasons.append("limit breach: " + "; ".join(risk["breaches"][:3]))
        if drift > policy.drift_threshold:
            reasons.append(f"drift {drift:.1%} > {policy.drift_threshold:.0%}")
        if state.get("feedback"):
            reasons.append("re-proposal after gate feedback")

        proposal = None
        if reasons:
            orders = generate_orders(ctx.ledger.snapshot(cid), ctx.market.prices_on(as_of), target,
                                     policy.min_cash_pct, f"{cycle_id}#a{attempt}" if attempt > 1 else cycle_id,
                                     as_of)
            if orders:
                proposal = TradeProposal(
                    proposal_id=f"P:{cid}:{cycle_id}:a{attempt}", client_id=cid, cycle_id=cycle_id,
                    as_of=as_of, attempt=attempt, target_weights=target, orders=orders,
                    rationale="; ".join(reasons) + f" | solver={status}")

        ctx.audit.record(as_of, cid, cycle_id, AGENT, "allocation_computed",
                         {"attempt": attempt, "status": status, "drift": drift, "target": target,
                          "reasons": reasons, "proposal_id": proposal.proposal_id if proposal else None,
                          "n_orders": len(proposal.orders) if proposal else 0})
        if proposal:
            ctx.records.proposals.append(proposal)
            ctx.audit.record(as_of, cid, cycle_id, AGENT, "proposal_submitted",
                             {"proposal_id": proposal.proposal_id, "hash": proposal.content_hash(),
                              "orders": [o.model_dump(mode="json") for o in proposal.orders]})
        msg = AgentMessage(
            sender=AGENT, recipient="compliance_agent" if proposal else "reporting_agent",
            kind="trade_proposal" if proposal else "no_action",
            summary=(f"attempt {attempt}: {len(proposal.orders)} orders ({proposal.rationale})" if proposal
                     else f"no rebalance needed (drift {drift:.1%})"),
            payload={"target": {k: round(v, 4) for k, v in target.items()}})
        return {"target": target, "drift": drift, "proposal": proposal, "attempt": attempt,
                "decision": None, "messages": [msg]}

    return portfolio_optimization_node
