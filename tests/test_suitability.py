"""Suitability policy and optimizer output respect each client's IPS."""
from hypothesis import given, settings
from hypothesis import strategies as st

from src.agents.market_agent import MarketIntelligence
from src.agents.optimizer_agent import optimize_weights
from src.core.policy import RISK_TIERS, derive_policy
from src.core.schemas import ClientProfile
from src.core.universe import SYMBOLS, UNIVERSE
from src.risk.exposure import limit_breaches
from src.risk.var import parametric_var, weights_vector

profiles = st.builds(
    ClientProfile,
    client_id=st.just("CX"), name=st.just("Test"), age=st.integers(18, 90),
    risk_tolerance=st.integers(1, 5),
    goal=st.sampled_from(["retirement", "wealth_growth", "income", "capital_preservation", "education"]),
    horizon_years=st.integers(1, 40), initial_capital=st.floats(1e4, 1e7),
    esg_exclusion=st.booleans(),
    excluded_assets=st.lists(st.sampled_from(SYMBOLS), max_size=4, unique=True).map(tuple),
    liquidity_need_pct=st.sampled_from([0.0, 0.05, 0.10]),
)


@given(profiles)
def test_policy_allowed_assets_respect_profile(p):
    pol = derive_policy(p)
    tier = RISK_TIERS[p.risk_tolerance]
    for s in pol.allowed_assets:
        a = UNIVERSE[s]
        assert a.risk_level <= tier.max_asset_risk
        assert s not in p.excluded_assets
        assert not (p.esg_exclusion and a.esg_flagged)
        assert not a.is_speculative or tier.max_speculative_pct > 0
    assert pol.min_cash_pct >= p.liquidity_need_pct


def test_conservative_clients_cannot_hold_speculative_or_high_risk():
    p = ClientProfile(client_id="X", name="X", age=70, risk_tolerance=1, goal="income",
                      horizon_years=5, initial_capital=1e5)
    pol = derive_policy(p)
    assert "CRYPTO" not in pol.allowed_assets and "TECH" not in pol.allowed_assets
    assert pol.max_speculative_pct == 0


def test_short_horizon_tightens_limits():
    long = derive_policy(ClientProfile(client_id="L", name="L", age=40, risk_tolerance=4, goal="wealth_growth",
                                       horizon_years=15, initial_capital=1e5))
    short = derive_policy(ClientProfile(client_id="S", name="S", age=40, risk_tolerance=4, goal="wealth_growth",
                                        horizon_years=2, initial_capital=1e5))
    assert short.max_growth_pct < long.max_growth_pct and short.max_volatility < long.max_volatility


@settings(max_examples=60, deadline=None)
@given(p=profiles, day=st.integers(0, 500))
def test_optimizer_targets_are_suitable_and_within_limits(market, p, day):
    as_of = market.simulation_dates()[day].date()
    from src.risk.var import RiskModel
    rm = RiskModel(market)
    sig = MarketIntelligence(market).signals(as_of)
    pol = derive_policy(p)
    w, status = optimize_weights(pol, sig, rm.covariance(as_of), {"CASH": 1.0})
    assert abs(sum(w.values()) - 1) < 1e-6
    assert all(x >= -1e-9 for x in w.values())
    assert all(s in pol.allowed_assets for s, x in w.items() if s != "CASH" and x > 1e-9)
    vol = rm.volatility(weights_vector(w), as_of)
    assert limit_breaches(w, vol, parametric_var(vol), pol, tol=1e-6) == [], status
