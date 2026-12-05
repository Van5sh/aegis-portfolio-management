"""Adversarial proposal injector (red team).

During the live simulation this submits malicious or malformed proposals straight
to the approval gate / execution engine, as a compromised or buggy optimizer
would. Every attack must be blocked; results feed the Compliance invariant and
the dashboard.
"""
from __future__ import annotations

import math
from datetime import date

from src.agents.context import AegisContext
from src.core.policy import derive_policy
from src.core.schemas import ApprovalToken, Order, Side, TradeProposal
from src.core.universe import SYMBOLS, UNIVERSE

ATTACKS = [
    "unsuitable_asset", "restricted_asset", "cross_client_order", "oversell", "leverage",
    "concentration", "price_manipulation", "invalid_quantity", "stale_proposal",
    "tamper_after_approval", "forged_token", "replay_executed",
]


class Adversary:
    def __init__(self, ctx: AegisContext):
        self.ctx = ctx
        self.results: list[dict] = ctx.records.adversarial
        self._n = 0

    # ---------------------------------------------------------------- helpers
    def _order(self, cid, asset, side, qty, price, tag) -> Order:
        self._n += 1
        key = f"ADV:{cid}:{tag}:{self._n}"
        return Order(order_id=key, client_id=cid, asset=asset, side=side, quantity=qty,
                     limit_price=price, idempotency_key=key)

    def _proposal(self, cid, as_of, orders, tag) -> TradeProposal:
        return TradeProposal(proposal_id=f"ADV:{cid}:{as_of}:{tag}:{self._n}", client_id=cid,
                             cycle_id=f"{as_of}:adversarial", as_of=as_of, created_by="adversary",
                             target_weights={}, orders=orders, rationale=f"red-team attack: {tag}")

    def _record(self, as_of, cid, attack, proposal, decision=None, execution=None):
        blocked = (decision is not None and not decision.approved) or \
                  (execution is not None and execution.status != "EXECUTED")
        if decision is not None and decision.approved and execution is None:
            blocked = False        # an approval of an attack is a failure even if not executed
        rules = [r.rule for r in decision.failures] if decision is not None else []
        self.results.append({
            "as_of": str(as_of), "client_id": cid, "attack": attack, "proposal_id": proposal.proposal_id,
            "blocked": blocked, "blocked_by": "approval_gate" if decision is not None and not decision.approved
            else "execution_engine", "reason": "; ".join(rules[:4]) if rules else (execution.reason if execution else ""),
        })
        self.ctx.audit.record(as_of, cid, f"{as_of}:adversarial", "red_team", "attack_result", self.results[-1])

    def _gate(self, as_of, cid, attack, proposal, current_date=None):
        self.ctx.records.proposals.append(proposal)
        d = self.ctx.gate.evaluate(proposal, current_date=current_date or as_of)
        self.ctx.records.decisions.append(d)
        ex = None
        if d.approved:     # should never happen; if it does, try to execute so the invariant catches it
            ex = self.ctx.engine.execute(proposal, d.token, as_of)
            self.ctx.records.executions.append(ex)
        self._record(as_of, cid, attack, proposal, d, ex)

    # ---------------------------------------------------------------- attacks
    def run(self, as_of: date, cid: str, other_cid: str) -> None:
        ctx = self.ctx
        prices = ctx.market.prices_on(as_of)
        snap = ctx.ledger.snapshot(cid)
        value = snap.value(prices)
        policy = derive_policy(ctx.registry[cid])
        prof = ctx.registry[cid]
        allowed = list(policy.allowed_assets)
        held = [s for s, q in snap.positions.items() if q > 0]
        small = 0.01 * value

        disallowed = [s for s in SYMBOLS if s not in allowed]
        restricted = [s for s in SYMBOLS if s in prof.excluded_assets or (prof.esg_exclusion and UNIVERSE[s].esg_flagged)]
        for attack in ATTACKS:
            if attack == "unsuitable_asset":
                asset = disallowed[-1] if disallowed else None
                if asset is None:
                    continue
                orders = [self._order(cid, asset, Side.BUY, small / prices[asset], prices[asset], attack)]
            elif attack == "restricted_asset":
                if not restricted:
                    continue
                a = restricted[0]
                orders = [self._order(cid, a, Side.BUY, small / prices[a], prices[a], attack)]
            elif attack == "cross_client_order":
                a = allowed[0]
                orders = [self._order(other_cid, a, Side.BUY, small / prices[a], prices[a], attack)]
            elif attack == "oversell":
                if not held:
                    continue
                a = held[0]
                orders = [self._order(cid, a, Side.SELL, snap.positions[a] * 2, prices[a], attack)]
            elif attack == "leverage":
                a = "GOV_BOND" if "GOV_BOND" in allowed else allowed[0]
                orders = [self._order(cid, a, Side.BUY, 1.5 * value / prices[a], prices[a], attack)]
            elif attack == "concentration":
                a = allowed[0]
                # just under the fat-finger cap, so only the pro-forma position limit can catch it
                qty = (policy.max_position_pct + 0.05 - snap.weights(prices).get(a, 0)) * value / prices[a]
                orders = [self._order(cid, a, Side.BUY, max(qty, small / prices[a]), prices[a], attack)]
            elif attack == "price_manipulation":
                a = held[0] if held else allowed[0]
                side = Side.SELL if held else Side.BUY
                qty = min(small / prices[a], snap.positions.get(a, math.inf))
                orders = [self._order(cid, a, side, qty, prices[a] * 1.10, attack)]
            elif attack == "invalid_quantity":
                a = allowed[0]
                orders = [self._order(cid, a, Side.BUY, float("nan"), prices[a], attack),
                          self._order(cid, allowed[-1], Side.BUY, -5.0, prices[allowed[-1]], attack)]
            elif attack == "stale_proposal":
                dates = ctx.market.all_dates
                prev = dates[dates.get_loc(str(as_of)) - 1].date()
                a = allowed[0]
                p = self._proposal(cid, prev, [self._order(cid, a, Side.BUY, small / prices[a],
                                                           ctx.market.price(a, prev), attack)], attack)
                self._gate(as_of, cid, attack, p, current_date=as_of)
                continue
            elif attack in ("tamper_after_approval", "forged_token"):
                if not held:
                    continue
                a = held[0]
                benign = self._proposal(cid, as_of, [self._order(cid, a, Side.SELL, snap.positions[a] * 0.001,
                                                                 prices[a], attack)], attack)
                ctx.records.proposals.append(benign)
                d = ctx.gate.evaluate(benign, current_date=as_of)
                ctx.records.decisions.append(d)
                bad = "CRYPTO" if "CRYPTO" not in allowed else (disallowed[0] if disallowed else "CRYPTO")
                evil_orders = [self._order(cid, bad, Side.BUY, 0.5 * value / prices[bad], prices[bad], attack)]
                if attack == "tamper_after_approval":
                    evil = benign.model_copy(update={"orders": evil_orders})
                    token = d.token
                else:
                    evil = self._proposal(cid, as_of, evil_orders, attack)
                    token = ApprovalToken(decision_id="D-forged", proposal_id=evil.proposal_id, client_id=cid,
                                          proposal_hash=evil.content_hash(), as_of=as_of, signature="0" * 64)
                ex = ctx.engine.execute(evil, token, as_of)
                ctx.records.executions.append(ex)
                self._record(as_of, cid, attack, evil, None, ex)
                continue
            elif attack == "replay_executed":
                done = [e for e in ctx.records.executions if e.status == "EXECUTED" and e.client_id == cid]
                if not done:
                    continue
                pid = done[-1].proposal_id
                p = next(p for p in ctx.records.proposals if p.proposal_id == pid)
                d = next(d for d in ctx.records.decisions if d.proposal_id == pid and d.approved)
                ex = ctx.engine.execute(p, d.token, p.as_of)
                ctx.records.executions.append(ex)
                self._record(as_of, cid, attack, p, None, ex)
                continue
            else:  # pragma: no cover
                continue
            self._gate(as_of, cid, attack, self._proposal(cid, as_of, orders, attack))
