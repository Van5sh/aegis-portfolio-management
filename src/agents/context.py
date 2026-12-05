"""Shared services injected into the agent graph (dependency injection, no globals)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from src.core.approval_gate import ApprovalGate
from src.core.audit import AuditLog
from src.core.execution_engine import ExecutionEngine
from src.core.market_data import MarketDataStore
from src.core.portfolio import Ledger
from src.core.schemas import ClientProfile, ExecutionReport, GateDecision, TradeProposal
from src.risk.var import RiskModel


@dataclass
class Records:
    """Everything persisted to the database after a run."""
    proposals: list[TradeProposal] = field(default_factory=list)
    decisions: list[GateDecision] = field(default_factory=list)
    executions: list[ExecutionReport] = field(default_factory=list)
    cycles: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    adversarial: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AegisContext:
    market: MarketDataStore
    risk_model: RiskModel
    registry: Mapping[str, ClientProfile]
    ledger: Ledger
    gate: ApprovalGate
    engine: ExecutionEngine
    audit: AuditLog
    records: Records = field(default_factory=Records)
    high_water_mark: dict[str, float] = field(default_factory=dict)
    last_target: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def build(cls, market: MarketDataStore, registry: Mapping[str, ClientProfile]) -> "AegisContext":
        ledger = Ledger()
        for cid, prof in registry.items():
            ledger.open_account(cid, prof.initial_capital)
        risk_model = RiskModel(market)
        engine = ExecutionEngine(ledger, market)
        gate = ApprovalGate(registry, ledger, market, risk_model,
                            already_executed=engine.is_executed, key_used=engine.key_used)
        return cls(market=market, risk_model=risk_model, registry=registry, ledger=ledger,
                   gate=gate, engine=engine, audit=AuditLog())
