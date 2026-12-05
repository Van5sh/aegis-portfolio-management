"""Client isolation: no order, fill or state can cross client boundaries."""
import pytest

from src.core.schemas import Fill, Side
from tests.conftest import make_proposal


def test_order_for_other_client_is_rejected(ctx, day0):
    a, b = list(ctx.registry)[:2]
    px = ctx.market.price("GOV_BOND", day0)
    d = ctx.gate.evaluate(make_proposal(a, day0, [("GOV_BOND", "BUY", 10, px, b)]))
    assert not d.approved
    assert any(r.rule == "isolation.order_client" for r in d.failures)


def test_executing_one_client_leaves_others_untouched(funded_ctx, day0):
    ctx = funded_ctx
    ids = list(ctx.registry)
    target = ids[0]
    before = {cid: ctx.ledger.snapshot(cid) for cid in ids}
    asset, qty = next(iter(before[target].positions.items()))
    p = make_proposal(target, day0, [(asset, "SELL", qty * 0.05, ctx.market.price(asset, day0))])
    d = ctx.gate.evaluate(p)
    assert ctx.engine.execute(p, d.token, day0).status == "EXECUTED"
    for cid in ids[1:]:
        assert ctx.ledger.snapshot(cid) == before[cid]
    assert ctx.ledger.snapshot(target) != before[target]


def test_ledger_refuses_fill_for_wrong_account(ctx, day0):
    a, b = list(ctx.registry)[:2]
    fill = Fill(fill_id="f", proposal_id="p", decision_id="d", order_id="o", client_id=b, asset="GOV_BOND",
                side=Side.BUY, quantity=1, mark_price=100, fill_price=100, commission=0, slippage_cost=0,
                idempotency_key="k", executed_on=day0)
    with pytest.raises(PermissionError):
        ctx.ledger.account(a)._apply_fill(fill)


def test_snapshots_are_read_only(funded_ctx):
    cid = list(funded_ctx.registry)[0]
    snap = funded_ctx.ledger.snapshot(cid)
    with pytest.raises(TypeError):
        snap.positions["GOV_BOND"] = 1e9          # MappingProxyType
    with pytest.raises(Exception):
        snap.cash = 1e9                           # frozen dataclass


def test_orchestrator_state_is_single_client(funded_ctx, day0):
    from src.agents.orchestrator import Orchestrator
    cid = list(funded_ctx.registry)[0]
    state = Orchestrator(funded_ctx).run_cycle(cid, day0, "scheduled")
    assert state["client_id"] == cid and state["profile"].client_id == cid
    if state.get("proposal"):
        assert {o.client_id for o in state["proposal"].orders} == {cid}


def test_one_client_rejection_does_not_affect_another(ctx, day0):
    a, b = list(ctx.registry)[:2]
    bad = make_proposal(a, day0, [("CRYPTO", "BUY", 1e6, ctx.market.price("CRYPTO", day0))])
    assert not ctx.gate.evaluate(bad).approved
    px = ctx.market.price("GOV_BOND", day0)
    good = make_proposal(b, day0, [("GOV_BOND", "BUY", 0.05 * ctx.registry[b].initial_capital / px, px)])
    assert ctx.gate.evaluate(good).approved
