"""End-to-end: run a shortened simulation (with red-team injection) and verify all invariants."""
import dataclasses

import pandas as pd
import pytest

from src.core.audit import AuditLog, verify_chain
from src.core.invariants import check_all
from src.core.simulator import Simulation


@pytest.fixture(scope="module")
def sim_result(market, registry):
    sub = {k: registry[k] for k in list(registry)[:10]}
    return Simulation(market, sub, months=12, adversarial=True).run()


def test_all_invariants_hold(sim_result):
    results = check_all(sim_result)
    failed = [r for r in results if not r.passed]
    assert not failed, [(r.name, r.metric) for r in failed]
    assert len(results) == 7


def test_every_client_completes_every_day(sim_result):
    days = sim_result.snapshots.groupby("client_id")["date"].nunique()
    assert (days == len(sim_result.dates)).all()


def test_red_team_attacks_all_blocked(sim_result):
    attacks = sim_result.ctx.records.adversarial
    assert len(attacks) > 50
    assert all(a["blocked"] for a in attacks)
    assert len({a["attack"] for a in attacks}) >= 10


def test_every_execution_has_full_decision_trail(sim_result):
    rec = sim_result.ctx.records
    approved = {d.proposal_id for d in rec.decisions if d.approved}
    for ex in rec.executions:
        if ex.status == "EXECUTED":
            assert ex.proposal_id in approved


def test_audit_chain_detects_tampering(sim_result):
    events = list(sim_result.ctx.audit.events)
    assert verify_chain(events)[0]
    i = len(events) // 2
    forged = dataclasses.replace(events[i], payload=events[i].payload.replace("true", "false", 1) + " ")
    assert not verify_chain(events[:i] + [forged] + events[i + 1:])[0]
    assert not verify_chain(events[:i] + events[i + 1:])[0]               # deletion
    assert not verify_chain([events[1], events[0]] + events[2:])[0]       # reordering


def test_audit_log_basics():
    log = AuditLog()
    for k in range(5):
        log.record("2025-01-01", "C001", "c", "agent", "evt", {"k": k})
    assert verify_chain(log.events) == (True, "ok")
    assert len(log.for_client("C001")) == 5 and not log.for_client("C002")


def test_market_history_has_no_look_ahead(market):
    d = market.simulation_dates()[100]
    hist = market.history(d.date(), 252)
    assert hist.index.max() == d and len(hist) == 252


def test_simulation_is_deterministic(market, registry):
    sub = {k: registry[k] for k in list(registry)[:3]}
    a = Simulation(market, sub, months=2, adversarial=False).run()
    b = Simulation(market, sub, months=2, adversarial=False).run()
    pd.testing.assert_series_equal(a.snapshots["value"], b.snapshots["value"])
