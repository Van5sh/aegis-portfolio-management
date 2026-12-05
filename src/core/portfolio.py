"""Client accounts and the ledger.

Each client has exactly one Account. Agents only ever receive immutable
`AccountSnapshot` copies; the only code path that mutates an Account is
`ExecutionEngine`, which requires a gate-signed approval token.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from src.core.schemas import Fill, Side


@dataclass(frozen=True)
class AccountSnapshot:
    client_id: str
    cash: float
    positions: Mapping[str, float]

    def value(self, prices: Mapping[str, float]) -> float:
        return self.cash + sum(q * prices[s] for s, q in self.positions.items())

    def weights(self, prices: Mapping[str, float]) -> dict[str, float]:
        v = self.value(prices)
        if v <= 0:
            return {"CASH": 1.0}
        w = {s: q * prices[s] / v for s, q in self.positions.items() if q > 0}
        w["CASH"] = self.cash / v
        return w


@dataclass
class Account:
    client_id: str
    initial_capital: float
    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    total_commission: float = 0.0
    total_slippage: float = 0.0
    market_pnl: float = 0.0          # cumulative mark-to-market P&L on holdings
    _last_prices: dict[str, float] = field(default_factory=dict)

    def snapshot(self) -> AccountSnapshot:
        return AccountSnapshot(self.client_id, self.cash, MappingProxyType(dict(self.positions)))

    def value(self, prices: Mapping[str, float]) -> float:
        return self.cash + sum(q * prices[s] for s, q in self.positions.items())

    # --- mutation: called only by ExecutionEngine / Ledger.mark_to_market -------------
    def _apply_fill(self, fill: Fill) -> None:
        if fill.client_id != self.client_id:
            raise PermissionError(f"fill for {fill.client_id} applied to account {self.client_id}")
        notional = fill.quantity * fill.fill_price
        if fill.side is Side.BUY:
            self.cash -= notional + fill.commission
            self.positions[fill.asset] = self.positions.get(fill.asset, 0.0) + fill.quantity
        else:
            self.cash += notional - fill.commission
            remaining = self.positions.get(fill.asset, 0.0) - fill.quantity
            if remaining < -1e-9:
                raise ValueError("oversell reached the ledger")
            if abs(remaining) < 1e-9:
                self.positions.pop(fill.asset, None)
            else:
                self.positions[fill.asset] = remaining
        self.total_commission += fill.commission
        self.total_slippage += fill.slippage_cost
        self.fills.append(fill)

    def _mark(self, prices: Mapping[str, float]) -> None:
        if self._last_prices:
            self.market_pnl += sum(q * (prices[s] - self._last_prices[s]) for s, q in self.positions.items())
        self._last_prices = dict(prices)


class Ledger:
    """Holds every client's account, strictly keyed by client_id."""

    def __init__(self) -> None:
        self._accounts: dict[str, Account] = {}

    def open_account(self, client_id: str, initial_capital: float) -> None:
        if client_id in self._accounts:
            raise ValueError(f"account {client_id} already exists")
        self._accounts[client_id] = Account(client_id, initial_capital, initial_capital)

    def has(self, client_id: str) -> bool:
        return client_id in self._accounts

    def client_ids(self) -> list[str]:
        return list(self._accounts)

    def snapshot(self, client_id: str) -> AccountSnapshot:
        return self._accounts[client_id].snapshot()

    def account(self, client_id: str) -> Account:
        return self._accounts[client_id]

    def mark_to_market(self, prices: Mapping[str, float]) -> None:
        for acct in self._accounts.values():
            acct._mark(prices)
