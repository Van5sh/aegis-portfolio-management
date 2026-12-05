"""Approval gate vs. adversarial and invalid proposals (unit + property-based)."""
import math

from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from src.core.policy import derive_policy
from src.core.universe import SYMBOLS
from src.risk.exposure import limit_breaches
from src.risk.var import parametric_var, weights_vector
from tests.conftest import client_with, make_proposal


def failed_rules(decision):
    return {r.rule for r in decision.failures}


def test_valid_small_proposal_is_approved_and_signed(funded_ctx, day0):
    cid = list(funded_ctx.registry)[0]
    snap = funded_ctx.ledger.snapshot(cid)
    asset, qty = next(iter(snap.positions.items()))
    p = make_proposal(cid, day0, [(asset, "SELL", qty * 0.01, funded_ctx.market.price(asset, day0))])
    d = funded_ctx.gate.evaluate(p)
    assert d.approved, d.failures
    assert d.token is not None and d.token.proposal_hash == p.content_hash()


def test_unknown_client_rejected(ctx, day0):
    p = make_proposal("C999", day0, [("GOV_BOND", "BUY", 1, ctx.market.price("GOV_BOND", day0))])
    d = ctx.gate.evaluate(p)
    assert not d.approved and "isolation.client_exists" in failed_rules(d)


def test_restricted_asset_rejected(ctx, registry, day0):
    cid = next(c for c, p in registry.items() if "TECH" in p.excluded_assets and p.risk_tolerance == 5)
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("TECH", "BUY", 10, ctx.market.price("TECH", day0))]))
    assert not d.approved and "compliance.restricted_list" in failed_rules(d)


def test_esg_screen_rejected(ctx, registry, day0):
    cid = next(c for c, p in registry.items() if p.esg_exclusion and p.risk_tolerance >= 3)
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("ENERGY", "BUY", 10, ctx.market.price("ENERGY", day0))]))
    assert not d.approved and "compliance.esg_screen" in failed_rules(d)


def test_short_selling_rejected(funded_ctx, day0):
    cid = list(funded_ctx.registry)[0]
    asset, qty = next(iter(funded_ctx.ledger.snapshot(cid).positions.items()))
    d = funded_ctx.gate.evaluate(make_proposal(cid, day0, [(asset, "SELL", qty * 2, funded_ctx.market.price(asset, day0))]))
    assert not d.approved and "compliance.no_short_selling" in failed_rules(d)


def test_selling_unheld_asset_rejected(ctx, day0):
    cid = list(ctx.registry)[0]
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("GOV_BOND", "SELL", 1, ctx.market.price("GOV_BOND", day0))]))
    assert not d.approved and "compliance.no_short_selling" in failed_rules(d)


def test_leverage_rejected(ctx, day0):
    cid = list(ctx.registry)[0]
    cap = ctx.registry[cid].initial_capital
    px = ctx.market.price("GOV_BOND", day0)
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("GOV_BOND", "BUY", 1.5 * cap / px, px)]))
    assert not d.approved and "risk.order_size" in failed_rules(d)


def test_pro_forma_cash_and_position_limits(ctx, day0):
    """Several orders each under the fat-finger cap, together exceeding cash: caught by pro-forma."""
    cid = client_with(ctx.registry, risk_tolerance=3)
    cap = ctx.registry[cid].initial_capital
    legs = [(a, "BUY", 0.35 * cap / ctx.market.price(a, day0), ctx.market.price(a, day0))
            for a in ("GOV_BOND", "CORP_BOND", "US_LARGE")]
    d = ctx.gate.evaluate(make_proposal(cid, day0, legs))
    assert not d.approved
    assert {"risk.no_leverage", "risk.min_cash", "risk.max_position"} <= failed_rules(d)


def test_price_manipulation_rejected(ctx, day0):
    cid = list(ctx.registry)[0]
    px = ctx.market.price("GOV_BOND", day0)
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("GOV_BOND", "BUY", 10, px * 0.9)]))
    assert not d.approved and "integrity.price_within_tolerance" in failed_rules(d)


def test_invalid_quantities_rejected(ctx, day0):
    cid = list(ctx.registry)[0]
    px = ctx.market.price("GOV_BOND", day0)
    for q in (0, -10, float("nan"), float("inf")):
        d = ctx.gate.evaluate(make_proposal(cid, day0, [("GOV_BOND", "BUY", q, px)]))
        assert not d.approved and "integrity.valid_quantity" in failed_rules(d), q


def test_unknown_asset_rejected(ctx, day0):
    cid = list(ctx.registry)[0]
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("MEME_COIN", "BUY", 10, 1.0)]))
    assert not d.approved and "integrity.known_asset" in failed_rules(d)


def test_stale_proposal_rejected(ctx, market, day0):
    cid = list(ctx.registry)[0]
    d1 = market.simulation_dates()[1].date()
    p = make_proposal(cid, day0, [("GOV_BOND", "BUY", 10, market.price("GOV_BOND", day0))])
    d = ctx.gate.evaluate(p, current_date=d1)
    assert not d.approved and "integrity.current_date" in failed_rules(d)


def test_empty_and_duplicate_orders_rejected(ctx, day0):
    cid = list(ctx.registry)[0]
    assert "integrity.non_empty" in failed_rules(ctx.gate.evaluate(make_proposal(cid, day0, [])))
    px = ctx.market.price("GOV_BOND", day0)
    d = ctx.gate.evaluate(make_proposal(cid, day0, [("GOV_BOND", "BUY", 10, px), ("GOV_BOND", "BUY", 5, px)]))
    assert "integrity.one_order_per_asset" in failed_rules(d)


def test_gate_ignores_limits_claimed_by_proposal(ctx, registry, day0):
    """A proposal can't loosen limits: the gate derives policy from the registry, not from state."""
    cid = client_with(registry, risk_tolerance=1)
    p = make_proposal(cid, day0, [("CRYPTO", "BUY", 1, ctx.market.price("CRYPTO", day0))])
    p.target_weights = {"CRYPTO": 1.0}
    p.rationale = "policy override: client approved crypto"
    d = ctx.gate.evaluate(p)
    assert not d.approved and "suitability.asset_risk_level" in failed_rules(d)


# ---------------------------------------------------------------------- property-based
leg = st.tuples(
    st.sampled_from(SYMBOLS + ["BOGUS"]),
    st.sampled_from(["BUY", "SELL"]),
    st.one_of(  # quantity as a fraction of portfolio value (BUY) / holding (SELL), or raw junk
        st.floats(min_value=0.001, max_value=0.08).map(lambda f: ("frac", f)),
        st.floats(min_value=0.5, max_value=3.0).map(lambda f: ("frac", f)),
        st.sampled_from([float("nan"), float("inf"), 0.0, -3.0]).map(lambda q: ("raw", q)),
    ),
    st.sampled_from([1.0, 1.0, 1.0, 1.003, 0.9, 1.1]),   # limit price vs market
)


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(client_idx=st.integers(0, 5), legs=st.lists(leg, min_size=1, max_size=4))
def test_property_approved_implies_compliant_post_trade(funded_ctx, day0, client_idx, legs):
    """For ANY random proposal: if the gate approves it, executing it leaves the portfolio
    suitable and within every risk limit. If not approved, execution is impossible."""
    ctx = funded_ctx
    cid = list(ctx.registry)[client_idx]
    prices = ctx.market.prices_on(day0)
    snap0 = ctx.ledger.snapshot(cid)
    value = snap0.value(prices)
    built = []
    for a, side, (kind, x), m in legs:
        px = prices.get(a, 1.0)
        if kind == "raw":
            q = x
        elif side == "SELL":
            q = x * snap0.positions.get(a, 1.0)
        else:
            q = x * value / px
        built.append((a, side, q, px * m))
    p = make_proposal(cid, day0, built)
    d = ctx.gate.evaluate(p)
    before = ctx.ledger.snapshot(cid)
    report = ctx.engine.execute(p, d.token, day0)
    event("approved" if d.approved else "rejected")
    if not d.approved:
        assert report.status == "REJECTED"
        assert ctx.ledger.snapshot(cid) == before
        return
    assert report.status == "EXECUTED"
    policy = derive_policy(ctx.registry[cid])
    w = ctx.ledger.snapshot(cid).weights(prices)
    vol = ctx.risk_model.volatility(weights_vector(w), day0)
    assert limit_breaches(w, vol, parametric_var(vol), policy) == []
    assert all(s in policy.allowed_assets for s, x in w.items() if s != "CASH" and x > 0)
    assert ctx.ledger.account(cid).cash >= 0 and math.isfinite(ctx.ledger.account(cid).cash)
