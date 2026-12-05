"""Persist a SimulationResult. Time series go through pandas.to_sql; entities via ORM tables."""
from __future__ import annotations

import json

import pandas as pd
from sqlalchemy import insert

from src.config import DATABASE_URL
from src.core.policy import RISK_TIERS, derive_policy
from src.database.models import (AccountRow, AgentMessageRow, AuditEventRow, Base, ClientRow,
                                 CycleReportRow, FillRow, GateDecisionRow, InvariantRow, OrderRow,
                                 ProposalRow, RuleResultRow, get_engine)


def _chunks(rows: list[dict], n: int = 5000):
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


def save_result(result, invariants, url: str = DATABASE_URL, run_meta: dict | None = None) -> None:
    engine = get_engine(url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    ctx, rec = result.ctx, result.ctx.records

    tables: dict = {
        ClientRow: [{
            **p.model_dump(exclude={"excluded_assets"}), "excluded_assets": "|".join(p.excluded_assets),
            "risk_label": RISK_TIERS[p.risk_tolerance].label,
            "policy_json": derive_policy(p).model_dump_json()} for p in ctx.registry.values()],
        AccountRow: [{
            "client_id": cid, "cash": a.cash, "positions_json": json.dumps(a.positions),
            "total_commission": a.total_commission, "total_slippage": a.total_slippage,
            "market_pnl": a.market_pnl} for cid in ctx.registry for a in [ctx.ledger.account(cid)]],
        ProposalRow: [{
            "proposal_id": p.proposal_id, "client_id": p.client_id, "cycle_id": p.cycle_id,
            "as_of": p.as_of.isoformat(), "attempt": p.attempt, "n_orders": len(p.orders),
            "rationale": p.rationale, "target_json": json.dumps(p.target_weights),
            "content_hash": p.content_hash()} for p in rec.proposals],
        OrderRow: [{**o.model_dump(mode="json"), "proposal_id": p.proposal_id}
                   for p in rec.proposals for o in p.orders],
        GateDecisionRow: [{
            "decision_id": d.decision_id, "proposal_id": d.proposal_id, "client_id": d.client_id,
            "as_of": d.as_of.isoformat(), "approved": d.approved, "n_rules": len(d.results),
            "n_failed": len(d.failures), "failures": "; ".join(f"{r.rule}: {r.detail}" for r in d.failures),
            "proposal_hash": d.proposal_hash, "signature": d.token.signature if d.token else None,
            "pro_forma_json": json.dumps(d.pro_forma, default=float)} for d in rec.decisions],
        RuleResultRow: [{"decision_id": d.decision_id, **r.model_dump()}
                        for d in rec.decisions for r in d.results],
        FillRow: [{**{k: v for k, v in f.model_dump(mode="json").items()}}
                  for ex in rec.executions if ex.status == "EXECUTED" for f in ex.fills],
        AuditEventRow: [e.__dict__ for e in ctx.audit.events],
        CycleReportRow: rec.cycles,
        AgentMessageRow: rec.messages,
        InvariantRow: [i.to_dict() for i in invariants],
    }
    with engine.begin() as conn:
        for model, rows in tables.items():
            for chunk in _chunks(rows):
                conn.execute(insert(model), chunk)

    snaps = result.snapshots.copy()
    snaps["date"] = snaps["date"].astype(str)
    snaps.to_sql("daily_snapshots", engine, if_exists="replace", index=False, chunksize=5000)
    bench = result.benchmarks.copy()
    bench.index = bench.index.strftime("%Y-%m-%d")
    bench.rename_axis("date").reset_index().melt(id_vars="date", var_name="client_id", value_name="value") \
        .to_sql("benchmarks", engine, if_exists="replace", index=False, chunksize=5000)
    result.metrics.to_sql("performance", engine, if_exists="replace", index=False)
    if ctx.market.regimes is not None:
        rg = ctx.market.regimes.loc[pd.Timestamp(result.dates[0]):].rename_axis("date").reset_index()
        rg["date"] = rg["date"].dt.strftime("%Y-%m-%d")
        rg.to_sql("market_regimes", engine, if_exists="replace", index=False)
    pd.DataFrame(rec.adversarial or [], columns=["as_of", "client_id", "attack", "proposal_id", "blocked",
                                                  "blocked_by", "reason"]) \
        .to_sql("adversarial_tests", engine, if_exists="replace", index=False)
    pd.DataFrame([run_meta or {}]).to_sql("run_metadata", engine, if_exists="replace", index=False)
