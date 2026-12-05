"""Drift detection and conversion of target weights into concrete orders."""
from __future__ import annotations

from datetime import date
from typing import Mapping

from src.config import COMMISSION_RATE, MIN_TRADE_PCT, SLIPPAGE_RATE
from src.core.portfolio import AccountSnapshot
from src.core.schemas import Order, Side


def compute_drift(current: Mapping[str, float], target: Mapping[str, float]) -> dict[str, float]:
    keys = set(current) | set(target)
    return {k: current.get(k, 0.0) - target.get(k, 0.0) for k in keys}


def max_abs_drift(current: Mapping[str, float], target: Mapping[str, float]) -> float:
    return max((abs(v) for v in compute_drift(current, target).values()), default=0.0)


def idempotency_key(client_id: str, cycle_id: str, asset: str, side: Side) -> str:
    return f"{client_id}:{cycle_id}:{asset}:{side.value}"


def generate_orders(snapshot: AccountSnapshot, prices: Mapping[str, float], target: Mapping[str, float],
                    min_cash_pct: float, cycle_id: str, as_of: date) -> list[Order]:
    """Sells first, then buys sized so post-trade cash (after costs) stays >= min_cash_pct."""
    cost_rate = COMMISSION_RATE + SLIPPAGE_RATE
    value = snapshot.value(prices)
    min_trade = MIN_TRADE_PCT * value
    sells: list[tuple[str, float]] = []
    buys: list[tuple[str, float]] = []

    for asset in sorted(set(snapshot.positions) | {s for s in target if s != "CASH"}):
        held = snapshot.positions.get(asset, 0.0)
        p = prices[asset]
        tgt_w = target.get(asset, 0.0)
        delta_val = tgt_w * value - held * p
        if tgt_w <= 0 and held > 0:
            sells.append((asset, held))                       # always fully exit unwanted assets
        elif delta_val < -min_trade:
            sells.append((asset, min(held, -delta_val / p)))
        elif delta_val > min_trade:
            buys.append((asset, delta_val / p))

    cash_after_sells = snapshot.cash + sum(q * prices[a] * (1 - cost_rate) for a, q in sells)
    buy_cost = sum(q * prices[a] * (1 + cost_rate) for a, q in buys)
    est_value_after = value - sum(q * prices[a] for a, q in sells) * cost_rate - \
        sum(q * prices[a] for a, q in buys) * cost_rate
    required_cash = min_cash_pct * est_value_after
    spendable = max(0.0, cash_after_sells - required_cash)
    if buy_cost > spendable and buy_cost > 0:
        scale = spendable / buy_cost * 0.999
        buys = [(a, q * scale) for a, q in buys if q * scale * prices[a] > min_trade]

    orders: list[Order] = []
    for side, legs in ((Side.SELL, sells), (Side.BUY, buys)):
        for asset, qty in legs:
            orders.append(Order(
                order_id=f"O:{snapshot.client_id}:{cycle_id}:{asset}:{side.value}",
                client_id=snapshot.client_id,
                asset=asset,
                side=side,
                quantity=round(qty, 6) if side is Side.BUY else min(round(qty, 6), snapshot.positions[asset]),
                limit_price=prices[asset],
                idempotency_key=idempotency_key(snapshot.client_id, cycle_id, asset, side),
            ))
    return [o for o in orders if o.quantity > 0]
