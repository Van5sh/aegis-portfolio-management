import warnings
from datetime import date

import pytest

from src.agents.client_agent import load_clients
from src.agents.context import AegisContext
from src.agents.orchestrator import Orchestrator
from src.core.data_gen import generate_clients, generate_market
from src.core.market_data import MarketDataStore
from src.core.schemas import ClientProfile, Order, Side, TradeProposal

warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="session")
def market() -> MarketDataStore:
    prices, regimes = generate_market(seed=42)
    return MarketDataStore(prices, regimes["regime"])


@pytest.fixture(scope="session")
def registry(tmp_path_factory) -> dict[str, ClientProfile]:
    path = tmp_path_factory.mktemp("data") / "clients.csv"
    generate_clients(n=50, seed=42).to_csv(path, index=False)
    return load_clients(path)


@pytest.fixture(scope="session")
def day0(market) -> date:
    return market.simulation_dates()[0].date()


@pytest.fixture
def ctx(market, registry) -> AegisContext:
    return AegisContext.build(market, registry)


@pytest.fixture
def funded_ctx(ctx, day0) -> AegisContext:
    """Context where the first 6 clients have been onboarded (hold real positions)."""
    orch = Orchestrator(ctx)
    for cid in list(ctx.registry)[:6]:
        orch.run_cycle(cid, day0, "onboarding")
    return ctx


def client_with(registry, **kw) -> str:
    for cid, p in registry.items():
        if all(getattr(p, k) == v for k, v in kw.items()):
            return cid
    raise LookupError(kw)


_n = [0]


def make_proposal(cid: str, as_of: date, legs: list[tuple], pid: str | None = None) -> TradeProposal:
    """legs: (asset, side, qty, price[, order_client])"""
    orders = []
    for leg in legs:
        _n[0] += 1
        asset, side, qty, price = leg[:4]
        oc = leg[4] if len(leg) > 4 else cid
        key = f"T:{cid}:{asset}:{side}:{_n[0]}"
        orders.append(Order(order_id=key, client_id=oc, asset=asset, side=Side(side), quantity=qty,
                            limit_price=price, idempotency_key=key))
    return TradeProposal(proposal_id=pid or f"TP:{cid}:{_n[0]}", client_id=cid, cycle_id="test",
                         as_of=as_of, target_weights={}, orders=orders)
