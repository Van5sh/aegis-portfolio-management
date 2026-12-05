"""SQLAlchemy ORM models. SQLite by default; set DATABASE_URL for PostgreSQL."""
from __future__ import annotations

from sqlalchemy import (Boolean, Column, Float, ForeignKey, Integer, String, Text, UniqueConstraint,
                        create_engine)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import DATABASE_URL

Base = declarative_base()


class ClientRow(Base):
    __tablename__ = "clients"
    client_id = Column(String(16), primary_key=True)
    name = Column(String(64), nullable=False)
    age = Column(Integer)
    risk_tolerance = Column(Integer, nullable=False)
    risk_label = Column(String(32))
    goal = Column(String(32))
    horizon_years = Column(Integer)
    initial_capital = Column(Float, nullable=False)
    esg_exclusion = Column(Boolean)
    excluded_assets = Column(String(128))
    liquidity_need_pct = Column(Float)
    policy_json = Column(Text)


class AccountRow(Base):
    """Final account state; used by the API to evaluate ad-hoc proposals."""
    __tablename__ = "accounts"
    client_id = Column(String(16), ForeignKey("clients.client_id"), primary_key=True)
    cash = Column(Float, nullable=False)
    positions_json = Column(Text, nullable=False)
    total_commission = Column(Float)
    total_slippage = Column(Float)
    market_pnl = Column(Float)


class ProposalRow(Base):
    __tablename__ = "proposals"
    proposal_id = Column(String(96), primary_key=True)
    client_id = Column(String(16), ForeignKey("clients.client_id"), index=True)
    cycle_id = Column(String(64))
    as_of = Column(String(10), index=True)
    attempt = Column(Integer)
    n_orders = Column(Integer)
    rationale = Column(Text)
    target_json = Column(Text)
    content_hash = Column(String(64))


class OrderRow(Base):
    __tablename__ = "orders"
    order_id = Column(String(128), primary_key=True)
    proposal_id = Column(String(96), ForeignKey("proposals.proposal_id"), index=True)
    client_id = Column(String(16), index=True)
    asset = Column(String(16))
    side = Column(String(4))
    quantity = Column(Float)
    limit_price = Column(Float)
    idempotency_key = Column(String(128))


class GateDecisionRow(Base):
    __tablename__ = "gate_decisions"
    decision_id = Column(String(32), primary_key=True)
    proposal_id = Column(String(96), ForeignKey("proposals.proposal_id"), index=True)
    client_id = Column(String(16), index=True)
    as_of = Column(String(10))
    approved = Column(Boolean, nullable=False)
    n_rules = Column(Integer)
    n_failed = Column(Integer)
    failures = Column(Text)
    proposal_hash = Column(String(64))
    signature = Column(String(64))
    pro_forma_json = Column(Text)


class RuleResultRow(Base):
    __tablename__ = "rule_results"
    id = Column(Integer, primary_key=True, autoincrement=True)
    decision_id = Column(String(32), ForeignKey("gate_decisions.decision_id"), index=True)
    rule = Column(String(64), index=True)
    passed = Column(Boolean)
    order_id = Column(String(128))
    detail = Column(Text)


class FillRow(Base):
    __tablename__ = "fills"
    __table_args__ = (UniqueConstraint("idempotency_key", name="uq_fill_idempotency"),)
    fill_id = Column(String(160), primary_key=True)
    proposal_id = Column(String(96), ForeignKey("proposals.proposal_id"), index=True)
    decision_id = Column(String(32), ForeignKey("gate_decisions.decision_id"))
    client_id = Column(String(16), index=True)
    asset = Column(String(16))
    side = Column(String(4))
    quantity = Column(Float)
    mark_price = Column(Float)
    fill_price = Column(Float)
    commission = Column(Float)
    slippage_cost = Column(Float)
    idempotency_key = Column(String(128), nullable=False)
    executed_on = Column(String(10), index=True)


class AuditEventRow(Base):
    __tablename__ = "audit_events"
    seq = Column(Integer, primary_key=True)
    sim_date = Column(String(10), index=True)
    client_id = Column(String(16), index=True)
    cycle_id = Column(String(64))
    agent = Column(String(48))
    event_type = Column(String(48), index=True)
    payload = Column(Text)
    prev_hash = Column(String(64))
    hash = Column(String(64), unique=True)


class CycleReportRow(Base):
    __tablename__ = "cycle_reports"
    id = Column(Integer, primary_key=True, autoincrement=True)
    client_id = Column(String(16), index=True)
    as_of = Column(String(10), index=True)
    cycle_id = Column(String(64))
    trigger = Column(String(16))
    regime = Column(String(16))
    outcome = Column(String(16))
    attempts = Column(Integer)
    pre_value = Column(Float)
    pre_volatility = Column(Float)
    pre_breaches = Column(Integer)
    drift = Column(Float)
    proposal_id = Column(String(96))
    decision_id = Column(String(32))
    n_fills = Column(Integer)
    costs = Column(Float)
    post_value = Column(Float)
    post_volatility = Column(Float)
    post_var_95 = Column(Float)
    post_growth = Column(Float)
    post_cash = Column(Float)
    post_breaches = Column(Text)


class AgentMessageRow(Base):
    __tablename__ = "agent_messages"
    id = Column(Integer, primary_key=True, autoincrement=True)
    client_id = Column(String(16), index=True)
    cycle_id = Column(String(64))
    as_of = Column(String(10))
    sender = Column(String(48))
    recipient = Column(String(48))
    kind = Column(String(32))
    summary = Column(Text)


class InvariantRow(Base):
    __tablename__ = "invariants"
    name = Column(String(48), primary_key=True)
    passed = Column(Boolean)
    metric = Column(Text)
    detail = Column(Text)


def get_engine(url: str = DATABASE_URL):
    return create_engine(url, future=True)


def get_session_factory(url: str = DATABASE_URL):
    return sessionmaker(bind=get_engine(url), future=True)
