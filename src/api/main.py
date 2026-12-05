"""Aegis REST API (read models over the simulation database + dry-run approval gate).

    uvicorn src.api.main:app --reload
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import text

from src.agents.client_agent import load_clients
from src.core.approval_gate import ApprovalGate
from src.core.audit import AuditEvent, verify_chain
from src.core.market_data import MarketDataStore
from src.core.policy import derive_policy
from src.core.portfolio import Ledger
from src.core.schemas import GateDecision, Order, TradeProposal
from src.database.models import get_engine
from src.risk.var import RiskModel

app = FastAPI(title="Aegis Portfolio Management API", version="1.0.0",
              description="Autonomous multi-agent portfolio management: read models and a dry-run approval gate.")


@lru_cache
def _engine():
    return get_engine()


def _q(sql: str, **params) -> list[dict[str, Any]]:
    try:
        with _engine().connect() as c:
            return [dict(r._mapping) for r in c.execute(text(sql), params)]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"database not ready - run `python -m src.cli simulate` first ({exc})")


@lru_cache
def _gate_service() -> tuple[ApprovalGate, MarketDataStore, date]:
    """Gate wired to the end-of-simulation ledger state, for what-if evaluation only."""
    market = MarketDataStore.from_csv()
    registry = load_clients()
    ledger = Ledger()
    for row in _q("SELECT client_id, cash, positions_json FROM accounts"):
        ledger.open_account(row["client_id"], registry[row["client_id"]].initial_capital)
        acct = ledger.account(row["client_id"])
        acct.cash = row["cash"]
        acct.positions = json.loads(row["positions_json"])
    executed = {r["proposal_id"] for r in _q("SELECT DISTINCT proposal_id FROM fills")}
    keys = {r["idempotency_key"] for r in _q("SELECT idempotency_key FROM fills")}
    gate = ApprovalGate(registry, ledger, market, RiskModel(market),
                        already_executed=executed.__contains__, key_used=keys.__contains__)
    last = _q("SELECT MAX(date) AS d FROM daily_snapshots")[0]["d"]
    return gate, market, date.fromisoformat(last)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/summary")
def summary() -> dict:
    meta = _q("SELECT * FROM run_metadata")
    return {"run": meta[0] if meta else {}, "invariants": _q("SELECT * FROM invariants")}


@app.get("/invariants")
def invariants() -> list[dict]:
    return _q("SELECT * FROM invariants")


@app.get("/clients")
def clients() -> list[dict]:
    return _q("""SELECT c.client_id, c.name, c.risk_label, c.goal, c.initial_capital,
                        p.end_value, p.total_return, p.max_drawdown, p.benchmark_return
                 FROM clients c LEFT JOIN performance p USING (client_id) ORDER BY c.client_id""")


@app.get("/clients/{client_id}")
def client(client_id: str) -> dict:
    rows = _q("SELECT * FROM clients WHERE client_id = :c", c=client_id)
    if not rows:
        raise HTTPException(404, "client not found")
    c = rows[0]
    c["policy"] = json.loads(c.pop("policy_json"))
    acct = _q("SELECT * FROM accounts WHERE client_id = :c", c=client_id)[0]
    acct["positions"] = json.loads(acct.pop("positions_json"))
    perf = _q("SELECT * FROM performance WHERE client_id = :c", c=client_id)
    return {"profile": c, "account": acct, "performance": perf[0] if perf else None}


@app.get("/clients/{client_id}/snapshots")
def snapshots(client_id: str, every: int = Query(1, ge=1)) -> list[dict]:
    rows = _q("SELECT date, value, cash, volatility, var_95, drawdown, growth, cash_weight "
              "FROM daily_snapshots WHERE client_id = :c ORDER BY date", c=client_id)
    return rows[::every]


@app.get("/clients/{client_id}/trades")
def trades(client_id: str) -> list[dict]:
    return _q("SELECT * FROM fills WHERE client_id = :c ORDER BY executed_on", c=client_id)


@app.get("/clients/{client_id}/decisions")
def decisions(client_id: str) -> list[dict]:
    return _q("SELECT decision_id, proposal_id, as_of, approved, n_rules, n_failed, failures "
              "FROM gate_decisions WHERE client_id = :c ORDER BY as_of", c=client_id)


@app.get("/clients/{client_id}/audit")
def audit(client_id: str, limit: int = Query(200, le=5000)) -> list[dict]:
    return _q("SELECT seq, sim_date, cycle_id, agent, event_type, payload, hash FROM audit_events "
              "WHERE client_id = :c ORDER BY seq DESC LIMIT :n", c=client_id, n=limit)


@app.get("/audit/verify")
def audit_verify() -> dict:
    events = [AuditEvent(**r) for r in _q("SELECT seq, sim_date, client_id, cycle_id, agent, event_type, "
                                          "payload, prev_hash, hash FROM audit_events ORDER BY seq")]
    ok, why = verify_chain(events)
    return {"valid": ok, "detail": why, "events": len(events)}


class OrderIn(BaseModel):
    asset: str
    side: str
    quantity: float
    limit_price: float | None = None


class ProposalIn(BaseModel):
    client_id: str
    orders: list[OrderIn]
    order_client_id: str | None = None      # set to another client to test isolation


@app.post("/proposals/evaluate", response_model=GateDecision)
def evaluate(body: ProposalIn) -> GateDecision:
    """Dry-run a proposal through the independent approval gate. Never executes."""
    gate, market, as_of = _gate_service()
    orders = []
    for i, o in enumerate(body.orders):
        try:
            px = o.limit_price if o.limit_price is not None else market.price(o.asset, as_of)
        except KeyError:
            px = 0.0
        key = f"API:{body.client_id}:{as_of}:{o.asset}:{o.side}:{i}"
        orders.append(Order(order_id=key, client_id=body.order_client_id or body.client_id, asset=o.asset,
                            side=o.side.upper(), quantity=o.quantity, limit_price=px, idempotency_key=key))
    p = TradeProposal(proposal_id=f"API:{body.client_id}:{pd.Timestamp.now().value}", client_id=body.client_id,
                      cycle_id="api-dry-run", as_of=as_of, created_by="api", target_weights={}, orders=orders)
    return gate.evaluate(p)


@app.get("/clients/{client_id}/policy")
def policy(client_id: str) -> dict:
    reg = load_clients()
    if client_id not in reg:
        raise HTTPException(404, "client not found")
    return derive_policy(reg[client_id]).model_dump()
