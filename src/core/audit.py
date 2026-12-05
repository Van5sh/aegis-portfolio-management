"""Append-only, hash-chained audit trail.

Each event stores the SHA-256 of (previous hash + canonical event body), so any
edit, deletion or reordering of history is detected by `verify_chain`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable

GENESIS = "0" * 64


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    sim_date: str
    client_id: str
    cycle_id: str
    agent: str
    event_type: str
    payload: str            # canonical JSON
    prev_hash: str
    hash: str

    def body(self) -> dict:
        return {"seq": self.seq, "sim_date": self.sim_date, "client_id": self.client_id,
                "cycle_id": self.cycle_id, "agent": self.agent, "event_type": self.event_type,
                "payload": self.payload}


def compute_hash(prev_hash: str, body: dict) -> str:
    return hashlib.sha256((prev_hash + _canonical(body)).encode()).hexdigest()


class AuditLog:
    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)

    @property
    def head(self) -> str:
        return self._events[-1].hash if self._events else GENESIS

    def record(self, sim_date: date | str, client_id: str, cycle_id: str, agent: str,
               event_type: str, payload: dict[str, Any] | None = None) -> AuditEvent:
        body = {"seq": len(self._events), "sim_date": str(sim_date), "client_id": client_id,
                "cycle_id": cycle_id, "agent": agent, "event_type": event_type,
                "payload": _canonical(payload or {})}
        ev = AuditEvent(**body, prev_hash=self.head, hash=compute_hash(self.head, body))
        self._events.append(ev)
        return ev

    def for_client(self, client_id: str) -> list[AuditEvent]:
        return [e for e in self._events if e.client_id == client_id]


def verify_chain(events: Iterable[AuditEvent]) -> tuple[bool, str]:
    prev = GENESIS
    for i, ev in enumerate(events):
        if ev.seq != i:
            return False, f"sequence gap at position {i} (seq={ev.seq})"
        if ev.prev_hash != prev:
            return False, f"broken link at seq {ev.seq}"
        if compute_hash(prev, ev.body()) != ev.hash:
            return False, f"hash mismatch at seq {ev.seq} (event was modified)"
        prev = ev.hash
    return True, "ok"
