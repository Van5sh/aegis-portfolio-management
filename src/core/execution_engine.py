"""Simulated execution engine: the only writer of client accounts.

Guarantees:
  * requires a gate-signed ApprovalToken whose hash matches the exact proposal
  * idempotent: a proposal id or order idempotency key executes at most once
  * atomic: all fills are computed and validated before any account changes
  * isolated: fills are applied only to the account of the proposal's client
"""
from __future__ import annotations

from datetime import date

from src.config import COMMISSION_RATE, GATE_SECRET, SLIPPAGE_RATE
from src.core.approval_gate import verify_token
from src.core.market_data import MarketDataStore
from src.core.portfolio import Ledger
from src.core.schemas import ApprovalToken, ExecutionReport, Fill, Side, TradeProposal


class ExecutionEngine:
    def __init__(self, ledger: Ledger, market: MarketDataStore, secret: bytes = GATE_SECRET):
        self._ledger = ledger
        self._market = market
        self._secret = secret
        self._executed_proposals: set[str] = set()
        self._used_keys: set[str] = set()

    # read-only views handed to the gate
    def is_executed(self, proposal_id: str) -> bool:
        return proposal_id in self._executed_proposals

    def key_used(self, key: str) -> bool:
        return key in self._used_keys

    def execute(self, proposal: TradeProposal, token: ApprovalToken | None, as_of: date) -> ExecutionReport:
        def reject(reason: str, status="REJECTED") -> ExecutionReport:
            return ExecutionReport(proposal_id=proposal.proposal_id, client_id=proposal.client_id,
                                   status=status, reason=reason)

        if token is None:
            return reject("no approval token")
        if not verify_token(token, self._secret):
            return reject("invalid token signature")
        if token.proposal_hash != proposal.content_hash():
            return reject("proposal modified after approval (hash mismatch)")
        if token.proposal_id != proposal.proposal_id or token.client_id != proposal.client_id:
            return reject("token not issued for this proposal/client")
        if token.as_of != as_of or proposal.as_of != as_of:
            return reject(f"stale approval: token {token.as_of}, execution date {as_of}")
        if proposal.proposal_id in self._executed_proposals:
            return reject("proposal already executed", status="DUPLICATE")
        dup = [o.idempotency_key for o in proposal.orders if o.idempotency_key in self._used_keys]
        if dup:
            return reject(f"idempotency keys already executed: {dup}", status="DUPLICATE")
        if not self._ledger.has(proposal.client_id):
            return reject("unknown account")

        account = self._ledger.account(proposal.client_id)
        prices = self._market.prices_on(as_of)

        # stage every fill first (atomicity)
        fills: list[Fill] = []
        positions = dict(account.positions)
        for o in proposal.orders:
            if o.client_id != account.client_id:
                return reject(f"order {o.order_id} belongs to another client")
            p = prices[o.asset]
            if o.side is Side.BUY:
                fp = p * (1 + SLIPPAGE_RATE)
                positions[o.asset] = positions.get(o.asset, 0.0) + o.quantity
            else:
                fp = p * (1 - SLIPPAGE_RATE)
                if o.quantity > positions.get(o.asset, 0.0) + 1e-9:
                    return reject(f"oversell {o.asset}")
                positions[o.asset] = positions.get(o.asset, 0.0) - o.quantity
            fills.append(Fill(
                fill_id=f"F:{o.order_id}", proposal_id=proposal.proposal_id, decision_id=token.decision_id,
                order_id=o.order_id, client_id=account.client_id, asset=o.asset, side=o.side,
                quantity=o.quantity, mark_price=p, fill_price=fp,
                commission=o.quantity * fp * COMMISSION_RATE, slippage_cost=o.quantity * abs(fp - p),
                idempotency_key=o.idempotency_key, executed_on=as_of))

        for f in fills:
            account._apply_fill(f)
            self._used_keys.add(f.idempotency_key)
        self._executed_proposals.add(proposal.proposal_id)
        return ExecutionReport(proposal_id=proposal.proposal_id, client_id=proposal.client_id,
                               status="EXECUTED", fills=fills)
