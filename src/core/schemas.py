"""Typed messages exchanged between agents (Pydantic).

Order/proposal schemas are deliberately permissive about *values* (negative
quantities, NaN, unknown symbols are representable). Semantic validation is the
approval gate's job, so the gate can be tested against malformed proposals.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ClientProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    client_id: str
    name: str
    age: int
    risk_tolerance: int = Field(ge=1, le=5)
    goal: str
    horizon_years: int
    initial_capital: float
    esg_exclusion: bool = False
    excluded_assets: tuple[str, ...] = ()
    liquidity_need_pct: float = 0.0


class InvestmentPolicy(BaseModel):
    """Investment Policy Statement derived deterministically from a ClientProfile."""

    model_config = ConfigDict(frozen=True)

    client_id: str
    risk_tolerance: int
    allowed_assets: tuple[str, ...]
    max_asset_risk: int
    max_position_pct: float
    max_growth_pct: float
    max_speculative_pct: float
    min_cash_pct: float
    max_volatility: float
    max_var_95: float
    risk_aversion: float
    drift_threshold: float


class Order(BaseModel):
    order_id: str
    client_id: str
    asset: str
    side: Side
    quantity: float
    limit_price: float
    idempotency_key: str


class TradeProposal(BaseModel):
    proposal_id: str
    client_id: str
    cycle_id: str
    as_of: date
    created_by: str = "portfolio_optimization_agent"
    attempt: int = 1
    target_weights: dict[str, float]
    orders: list[Order]
    rationale: str = ""

    def content_hash(self) -> str:
        """Canonical hash of everything that determines what gets executed."""
        body = {
            "proposal_id": self.proposal_id,
            "client_id": self.client_id,
            "cycle_id": self.cycle_id,
            "as_of": self.as_of.isoformat(),
            "orders": [
                [o.order_id, o.client_id, o.asset, o.side.value, repr(float(o.quantity)),
                 repr(float(o.limit_price)), o.idempotency_key]
                for o in self.orders
            ],
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class RuleResult(BaseModel):
    rule: str
    passed: bool
    detail: str = ""
    order_id: str | None = None


class ApprovalToken(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision_id: str
    proposal_id: str
    client_id: str
    proposal_hash: str
    as_of: date
    signature: str


class GateDecision(BaseModel):
    decision_id: str
    proposal_id: str
    client_id: str
    as_of: date
    approved: bool
    results: list[RuleResult]
    proposal_hash: str
    token: ApprovalToken | None = None
    pro_forma: dict[str, Any] = {}

    @property
    def failures(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed]


class Fill(BaseModel):
    fill_id: str
    proposal_id: str
    decision_id: str
    order_id: str
    client_id: str
    asset: str
    side: Side
    quantity: float
    mark_price: float
    fill_price: float
    commission: float
    slippage_cost: float
    idempotency_key: str
    executed_on: date

    @property
    def total_cost(self) -> float:
        return self.commission + self.slippage_cost


class ExecutionReport(BaseModel):
    proposal_id: str
    client_id: str
    status: Literal["EXECUTED", "DUPLICATE", "REJECTED"]
    reason: str = ""
    fills: list[Fill] = []


class AgentMessage(BaseModel):
    """Structured inter-agent message recorded in orchestrator state."""

    sender: str
    recipient: str
    kind: str
    summary: str
    payload: dict[str, Any] = {}
