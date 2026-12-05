"""Execution engine: approval required, tamper-proof, idempotent, atomic, cost-accurate."""
from src.config import COMMISSION_RATE, SLIPPAGE_RATE
from src.core.schemas import ApprovalToken
from tests.conftest import make_proposal


def _approved(ctx, cid, day0, frac=0.05):
    px = ctx.market.price("GOV_BOND", day0)
    p = make_proposal(cid, day0, [("GOV_BOND", "BUY", frac * ctx.registry[cid].initial_capital / px, px)])
    d = ctx.gate.evaluate(p)
    assert d.approved, d.failures
    return p, d


def test_execution_without_token_is_refused(ctx, day0):
    cid = list(ctx.registry)[0]
    p, _ = _approved(ctx, cid, day0)
    r = ctx.engine.execute(p, None, day0)
    assert r.status == "REJECTED" and not ctx.ledger.snapshot(cid).positions


def test_forged_signature_is_refused(ctx, day0):
    cid = list(ctx.registry)[0]
    p, d = _approved(ctx, cid, day0)
    forged = d.token.model_copy(update={"signature": "f" * 64})
    assert ctx.engine.execute(p, forged, day0).reason == "invalid token signature"


def test_token_signed_with_other_key_is_refused(ctx, day0):
    from src.core.approval_gate import sign_token
    cid = list(ctx.registry)[0]
    p, d = _approved(ctx, cid, day0)
    sig = sign_token(d.decision_id, p.proposal_id, cid, p.content_hash(), day0, secret=b"optimizer-guess")
    t = ApprovalToken(decision_id=d.decision_id, proposal_id=p.proposal_id, client_id=cid,
                      proposal_hash=p.content_hash(), as_of=day0, signature=sig)
    assert ctx.engine.execute(p, t, day0).status == "REJECTED"


def test_tampering_after_approval_is_refused(ctx, day0):
    cid = list(ctx.registry)[0]
    p, d = _approved(ctx, cid, day0)
    tampered = p.model_copy(deep=True)
    tampered.orders[0].quantity *= 10
    r = ctx.engine.execute(tampered, d.token, day0)
    assert r.status == "REJECTED" and "hash mismatch" in r.reason
    assert not ctx.ledger.snapshot(cid).positions


def test_token_cannot_be_reused_for_another_client(ctx, day0):
    a, b = list(ctx.registry)[:2]
    p, d = _approved(ctx, a, day0)
    other = p.model_copy(update={"client_id": b})
    assert ctx.engine.execute(other, d.token, day0).status == "REJECTED"


def test_stale_token_is_refused(ctx, market, day0):
    cid = list(ctx.registry)[0]
    p, d = _approved(ctx, cid, day0)
    assert ctx.engine.execute(p, d.token, market.simulation_dates()[1].date()).status == "REJECTED"


def test_duplicate_execution_is_idempotent(ctx, day0):
    cid = list(ctx.registry)[0]
    p, d = _approved(ctx, cid, day0)
    assert ctx.engine.execute(p, d.token, day0).status == "EXECUTED"
    snap = ctx.ledger.snapshot(cid)
    for _ in range(3):
        assert ctx.engine.execute(p, d.token, day0).status == "DUPLICATE"
    assert ctx.ledger.snapshot(cid) == snap
    # and the gate itself will no longer approve it
    assert not ctx.gate.evaluate(p).approved


def test_reused_idempotency_key_in_new_proposal_is_blocked(ctx, day0):
    cid = list(ctx.registry)[0]
    p, d = _approved(ctx, cid, day0)
    ctx.engine.execute(p, d.token, day0)
    clone = p.model_copy(update={"proposal_id": p.proposal_id + "-retry"})
    d2 = ctx.gate.evaluate(clone)
    assert not d2.approved and any(r.rule == "idempotency.key_unused" for r in d2.failures)


def test_costs_and_cash_accounting(ctx, day0):
    cid = list(ctx.registry)[0]
    cash0 = ctx.ledger.snapshot(cid).cash
    p, d = _approved(ctx, cid, day0)
    r = ctx.engine.execute(p, d.token, day0)
    f = r.fills[0]
    px = ctx.market.price("GOV_BOND", day0)
    assert abs(f.fill_price - px * (1 + SLIPPAGE_RATE)) < 1e-9
    assert abs(f.commission - f.quantity * f.fill_price * COMMISSION_RATE) < 1e-9
    acct = ctx.ledger.account(cid)
    assert abs(acct.cash - (cash0 - f.quantity * f.fill_price - f.commission)) < 1e-6
    value = acct.value(ctx.market.prices_on(day0))
    assert abs(value - (cash0 - f.total_cost)) < 1e-6          # value lost == costs, nothing else


def test_atomicity_no_partial_execution(funded_ctx, day0):
    """If the engine finds a bad leg it applies nothing (defence in depth behind the gate)."""
    from src.core.approval_gate import sign_token
    ctx = funded_ctx
    cid = list(ctx.registry)[0]
    asset, qty = next(iter(ctx.ledger.snapshot(cid).positions.items()))
    px = ctx.market.price("GOV_BOND", day0)
    p = make_proposal(cid, day0, [("GOV_BOND", "BUY", 1, px), (asset, "SELL", qty * 5, ctx.market.price(asset, day0))])
    # simulate a (hypothetically) compromised gate by signing directly with the real key
    t = ApprovalToken(decision_id="D-x", proposal_id=p.proposal_id, client_id=cid, proposal_hash=p.content_hash(),
                      as_of=day0, signature=sign_token("D-x", p.proposal_id, cid, p.content_hash(), day0))
    before = ctx.ledger.snapshot(cid)
    r = ctx.engine.execute(p, t, day0)
    assert r.status == "REJECTED" and "oversell" in r.reason
    assert ctx.ledger.snapshot(cid) == before
