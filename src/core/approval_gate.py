"""Independent Trade Approval Gate.

The ONLY component that can authorise an order. It is deterministic, has no LLM
or optimizer dependencies, and re-derives every input it needs from systems of
record (client registry, ledger, market data) instead of trusting the proposal:

    * client limits  -> policy.derive_policy(registry[client_id])
    * holdings/cash  -> ledger snapshot
    * prices         -> market close on the proposal date
    * risk           -> RiskModel recomputed from raw prices

A proposal is approved atomically: every rule must pass for every order and
for the pro-forma (post-trade) portfolio, otherwise nothing is approved.
Approved proposals receive an HMAC-signed token bound to the proposal's
content hash; the execution engine refuses anything without a valid token.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import uuid
from datetime import date
from typing import Callable, Mapping


from src.config import (COMMISSION_RATE, GATE_SECRET, MAX_ORDER_PCT, NUMERIC_TOL,
                        PRICE_TOLERANCE, SLIPPAGE_RATE)
from src.core.policy import derive_policy
from src.core.portfolio import Ledger
from src.core.schemas import (ApprovalToken, ClientProfile, GateDecision, InvestmentPolicy,
                              RuleResult, Side, TradeProposal)
from src.core.universe import UNIVERSE
from src.core.market_data import MarketDataStore
from src.risk.exposure import exposures
from src.risk.var import RiskModel, parametric_var, weights_vector


def sign_token(decision_id: str, proposal_id: str, client_id: str, proposal_hash: str,
               as_of: date, secret: bytes = GATE_SECRET) -> str:
    msg = f"{decision_id}|{proposal_id}|{client_id}|{proposal_hash}|{as_of.isoformat()}".encode()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def verify_token(token: ApprovalToken, secret: bytes = GATE_SECRET) -> bool:
    expected = sign_token(token.decision_id, token.proposal_id, token.client_id,
                          token.proposal_hash, token.as_of, secret)
    return hmac.compare_digest(expected, token.signature)


def _finite_pos(x) -> bool:
    try:
        return math.isfinite(float(x)) and float(x) > 0
    except (TypeError, ValueError):
        return False


class ApprovalGate:
    def __init__(self, registry: Mapping[str, ClientProfile], ledger: Ledger, market: MarketDataStore,
                 risk_model: RiskModel, already_executed: Callable[[str], bool],
                 key_used: Callable[[str], bool], secret: bytes = GATE_SECRET):
        self._registry = registry
        self._ledger = ledger
        self._market = market
        self._risk = risk_model
        self._already_executed = already_executed
        self._key_used = key_used
        self._secret = secret

    # ------------------------------------------------------------------ public API
    def evaluate(self, proposal: TradeProposal, current_date: date | None = None) -> GateDecision:
        current_date = current_date or proposal.as_of
        results: list[RuleResult] = []

        def check(rule: str, passed: bool, detail: str = "", order_id: str | None = None) -> bool:
            results.append(RuleResult(rule=rule, passed=bool(passed), detail=detail, order_id=order_id))
            return bool(passed)

        decision_id = f"D-{uuid.uuid5(uuid.NAMESPACE_URL, proposal.proposal_id + proposal.content_hash()).hex[:16]}"
        phash = proposal.content_hash()

        def finish(pro_forma: dict | None = None) -> GateDecision:
            approved = all(r.passed for r in results)
            token = None
            if approved:
                token = ApprovalToken(
                    decision_id=decision_id, proposal_id=proposal.proposal_id,
                    client_id=proposal.client_id, proposal_hash=phash, as_of=proposal.as_of,
                    signature=sign_token(decision_id, proposal.proposal_id, proposal.client_id,
                                         phash, proposal.as_of, self._secret))
            return GateDecision(decision_id=decision_id, proposal_id=proposal.proposal_id,
                                client_id=proposal.client_id, as_of=proposal.as_of, approved=approved,
                                results=results, proposal_hash=phash, token=token,
                                pro_forma=pro_forma or {})

        # ---- proposal-level ----------------------------------------------------
        cid = proposal.client_id
        if not check("isolation.client_exists", cid in self._registry and self._ledger.has(cid),
                     f"client {cid!r}"):
            return finish()
        check("integrity.current_date", proposal.as_of == current_date,
              f"proposal dated {proposal.as_of}, gate date {current_date}")
        try:
            prices = self._market.prices_on(proposal.as_of)
        except KeyError:
            check("integrity.market_date", False, f"no market data for {proposal.as_of}")
            return finish()
        check("integrity.non_empty", len(proposal.orders) > 0, f"{len(proposal.orders)} orders")
        ids = [o.order_id for o in proposal.orders]
        keys = [o.idempotency_key for o in proposal.orders]
        assets = [o.asset for o in proposal.orders]
        check("integrity.unique_orders", len(set(ids)) == len(ids) and len(set(keys)) == len(keys),
              "duplicate order id or idempotency key inside proposal")
        check("integrity.one_order_per_asset", len(set(assets)) == len(assets),
              "multiple orders for the same asset")
        check("idempotency.proposal_not_executed", not self._already_executed(proposal.proposal_id),
              proposal.proposal_id)

        profile = self._registry[cid]
        policy = derive_policy(profile)                       # re-derived, never trusted from state
        snap = self._ledger.snapshot(cid)
        value = snap.value(prices)

        # ---- order-level -------------------------------------------------------
        orders_ok = True
        for o in proposal.orders:
            ok = True
            ok &= check("isolation.order_client", o.client_id == cid,
                        f"order client {o.client_id!r} != proposal client {cid!r}", o.order_id)
            known = o.asset in UNIVERSE
            ok &= check("integrity.known_asset", known, o.asset, o.order_id)
            ok &= check("integrity.valid_quantity", _finite_pos(o.quantity), f"qty={o.quantity}", o.order_id)
            ok &= check("idempotency.key_unused", not self._key_used(o.idempotency_key),
                        o.idempotency_key, o.order_id)
            if not known:
                orders_ok = False
                continue
            mkt = prices[o.asset]
            price_ok = _finite_pos(o.limit_price) and abs(o.limit_price / mkt - 1) <= PRICE_TOLERANCE
            ok &= check("integrity.price_within_tolerance", price_ok,
                        f"limit {o.limit_price} vs market {mkt:.4f}", o.order_id)
            if o.side is Side.BUY:
                a = UNIVERSE[o.asset]
                ok &= check("compliance.restricted_list", o.asset not in profile.excluded_assets,
                            f"{o.asset} restricted for client", o.order_id)
                ok &= check("compliance.esg_screen", not (profile.esg_exclusion and a.esg_flagged),
                            f"{o.asset} fails client ESG screen", o.order_id)
                ok &= check("suitability.asset_risk_level", a.risk_level <= policy.max_asset_risk,
                            f"risk {a.risk_level} vs max {policy.max_asset_risk}", o.order_id)
                ok &= check("suitability.speculative_permitted",
                            not a.is_speculative or policy.max_speculative_pct > 0,
                            f"{o.asset} speculative", o.order_id)
            else:
                held = snap.positions.get(o.asset, 0.0)
                ok &= check("compliance.no_short_selling",
                            _finite_pos(o.quantity) and o.quantity <= held + 1e-9,
                            f"sell {o.quantity} vs held {held}", o.order_id)
            if _finite_pos(o.quantity):
                notional = o.quantity * mkt
                ok &= check("risk.order_size", notional <= MAX_ORDER_PCT * value + NUMERIC_TOL,
                            f"{notional:,.0f} vs cap {MAX_ORDER_PCT * value:,.0f}", o.order_id)
            orders_ok &= ok

        if not orders_ok:
            check("pro_forma.evaluated", False, "skipped: order-level failures")
            return finish()

        # ---- pro-forma (post-trade) portfolio -----------------------------------
        pf = self._pro_forma(snap.cash, dict(snap.positions), proposal, prices)
        pv = pf["value"]
        w = {s: q * prices[s] / pv for s, q in pf["positions"].items() if q > 1e-12}
        w["CASH"] = pf["cash"] / pv
        vol = self._risk.volatility(weights_vector(w), proposal.as_of)
        var95 = parametric_var(vol)
        e = exposures(w)
        pro_forma = {"weights": w, "volatility": vol, "var_95": var95, "value": pv,
                     "growth": e["growth"], "speculative": e["speculative"], "cash": w["CASH"],
                     "costs": pf["costs"]}
        self._check_portfolio(check, w, vol, var95, pf["cash"], policy)
        return finish(pro_forma)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _pro_forma(cash: float, positions: dict[str, float], proposal: TradeProposal,
                   prices: Mapping[str, float]) -> dict:
        costs = 0.0
        for o in proposal.orders:
            p = prices[o.asset]
            if o.side is Side.BUY:
                fp = p * (1 + SLIPPAGE_RATE)
                comm = o.quantity * fp * COMMISSION_RATE
                cash -= o.quantity * fp + comm
                positions[o.asset] = positions.get(o.asset, 0.0) + o.quantity
            else:
                fp = p * (1 - SLIPPAGE_RATE)
                comm = o.quantity * fp * COMMISSION_RATE
                cash += o.quantity * fp - comm
                positions[o.asset] = positions.get(o.asset, 0.0) - o.quantity
            costs += comm + o.quantity * abs(fp - p)
        value = cash + sum(q * prices[s] for s, q in positions.items())
        return {"cash": cash, "positions": positions, "value": value, "costs": costs}

    @staticmethod
    def _check_portfolio(check, w: dict[str, float], vol: float, var95: float, cash: float,
                         policy: InvestmentPolicy) -> None:
        tol = NUMERIC_TOL
        check("risk.no_leverage", cash >= -tol, f"post-trade cash {cash:,.2f}")
        check("risk.min_cash", w["CASH"] >= policy.min_cash_pct - tol,
              f"cash {w['CASH']:.2%} vs min {policy.min_cash_pct:.2%}")
        worst = max(((s, x) for s, x in w.items() if s != "CASH"), key=lambda t: t[1], default=("-", 0.0))
        check("risk.max_position", worst[1] <= policy.max_position_pct + tol,
              f"{worst[0]} {worst[1]:.2%} vs max {policy.max_position_pct:.2%}")
        e = exposures(w)
        check("risk.max_growth_exposure", e["growth"] <= policy.max_growth_pct + tol,
              f"{e['growth']:.2%} vs max {policy.max_growth_pct:.2%}")
        check("risk.max_speculative_exposure", e["speculative"] <= policy.max_speculative_pct + tol,
              f"{e['speculative']:.2%} vs max {policy.max_speculative_pct:.2%}")
        check("risk.volatility_limit", vol <= policy.max_volatility + tol,
              f"{vol:.2%} vs max {policy.max_volatility:.2%}")
        check("risk.var95_limit", var95 <= policy.max_var_95 + tol,
              f"{var95:.3%} vs max {policy.max_var_95:.3%}")
        bad = [s for s, x in w.items() if s != "CASH" and x > 1e-9 and s not in policy.allowed_assets]
        check("suitability.post_trade_holdings", not bad, f"unsuitable holdings: {bad}" if bad else "all suitable")
