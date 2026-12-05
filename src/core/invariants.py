"""Post-run verification of the seven non-negotiable engineering invariants.

Each check re-derives its answer from primary records (fills, ledger, audit
chain, client registry) rather than trusting counters kept by the agents.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass

from src.core.approval_gate import verify_token
from src.core.audit import verify_chain
from src.core.policy import derive_policy
from src.core.schemas import Side


@dataclass
class InvariantResult:
    name: str
    passed: bool
    metric: str
    detail: str

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)

    def to_dict(self) -> dict:
        return asdict(self)


def check_all(result) -> list[InvariantResult]:
    ctx = result.ctx
    rec = ctx.records
    fills = [f for ex in rec.executions if ex.status == "EXECUTED" for f in ex.fills]
    proposals = {p.proposal_id: p for p in rec.proposals}
    executed = [ex for ex in rec.executions if ex.status == "EXECUTED"]
    out: list[InvariantResult] = []

    # 1. Client isolation ------------------------------------------------------------
    cross = 0
    for ex in executed:
        p = proposals[ex.proposal_id]
        cross += sum(o.client_id != p.client_id for o in p.orders)
        cross += sum(f.client_id != p.client_id for f in ex.fills)
    replay_mismatch = []
    for cid in ctx.registry:
        acct = ctx.ledger.account(cid)
        cross += sum(f.client_id != cid for f in acct.fills)
        cash, pos = acct.initial_capital, defaultdict(float)
        for f in (f for f in fills if f.client_id == cid):
            n = f.quantity * f.fill_price
            if f.side is Side.BUY:
                cash -= n + f.commission
                pos[f.asset] += f.quantity
            else:
                cash += n - f.commission
                pos[f.asset] -= f.quantity
        same_pos = all(abs(pos.get(s, 0.0) - acct.positions.get(s, 0.0)) < 1e-6
                       for s in set(pos) | set(acct.positions))
        if abs(cash - acct.cash) > 1e-6 * acct.initial_capital or not same_pos:
            replay_mismatch.append(cid)
    out.append(InvariantResult(
        "Client isolation", cross == 0 and not replay_mismatch,
        f"{cross} cross-client orders/fills; {len(replay_mismatch)} accounts failing own-fills replay",
        "Every account's final cash and positions are reproduced exactly from that client's fills alone."))

    # 2. Suitability ---------------------------------------------------------------
    policies = {cid: derive_policy(p) for cid, p in ctx.registry.items()}
    unsuitable_buys = [f.fill_id for f in fills
                       if f.side is Side.BUY and f.asset not in policies[f.client_id].allowed_assets]
    w_cols = [c for c in result.snapshots.columns if c.startswith("w_") and c != "w_CASH"]
    bad_holdings = 0
    for cid, g in result.snapshots.groupby("client_id"):
        allowed = set(policies[cid].allowed_assets)
        for c in w_cols:
            if c[2:] not in allowed:
                bad_holdings += int((g[c] > 1e-9).sum())
    out.append(InvariantResult(
        "Suitability", not unsuitable_buys and bad_holdings == 0,
        f"{len(unsuitable_buys)} unsuitable executed buys; {bad_holdings} client-days holding unsuitable assets",
        f"Checked {sum(f.side is Side.BUY for f in fills)} executed buys against independently re-derived IPS."))

    # 3. Compliance ----------------------------------------------------------------
    no_approval = 0
    failed_rules = 0
    for ex in executed:
        p = proposals[ex.proposal_id]
        d = next((d for d in rec.decisions if d.proposal_id == ex.proposal_id and d.approved), None)
        if d is None or d.token is None or not verify_token(d.token) or d.token.proposal_hash != p.content_hash():
            no_approval += 1
            continue
        failed_rules += len(d.failures)
    rules_evaluated = sum(len(d.results) for d in rec.decisions)
    attacks = rec.adversarial
    leaked = sum(not a["blocked"] for a in attacks)
    out.append(InvariantResult(
        "Compliance", no_approval == 0 and failed_rules == 0 and leaked == 0,
        f"{no_approval} executions without valid approval; {failed_rules} failed rules on executed proposals; "
        f"{len(attacks) - leaked}/{len(attacks)} adversarial proposals blocked",
        f"{len(executed)} executed proposals, {len(rec.decisions)} gate decisions, "
        f"{rules_evaluated:,} rule evaluations."))

    # 4. Capital conservation ------------------------------------------------------
    worst = 0.0
    last = result.snapshots.groupby("client_id").tail(1).set_index("client_id")
    for cid in ctx.registry:
        a = ctx.ledger.account(cid)
        expected = a.initial_capital + a.market_pnl - a.total_commission - a.total_slippage
        worst = max(worst, abs(last.at[cid, "value"] - expected), abs(
            last.at[cid, "value"] - (last.at[cid, "cash"] + last.at[cid, "holdings_value"])))
    out.append(InvariantResult(
        "Capital conservation", worst < 1e-4,
        f"max reconciliation error {worst:.2e}",
        "value == initial capital + market P&L - commissions - slippage, and value == cash + holdings."))

    # 5. Trade idempotency (passive + active replay attack) --------------------------
    keys = [f.idempotency_key for f in fills]
    dup_keys = len(keys) - len(set(keys))
    dup_props = len(executed) - len({ex.proposal_id for ex in executed})
    replay_blocked = True
    if executed:
        ex = executed[-1]
        p = proposals[ex.proposal_id]
        d = next(d for d in rec.decisions if d.proposal_id == ex.proposal_id and d.approved)
        before = ctx.ledger.snapshot(p.client_id)
        again = ctx.engine.execute(p, d.token, p.as_of)
        after = ctx.ledger.snapshot(p.client_id)
        replay_blocked = again.status == "DUPLICATE" and before.cash == after.cash and \
            dict(before.positions) == dict(after.positions)
    out.append(InvariantResult(
        "Trade idempotency", dup_keys == 0 and dup_props == 0 and replay_blocked,
        f"{dup_keys} duplicate keys; {dup_props} duplicate proposals; replay {'blocked' if replay_blocked else 'EXECUTED'}",
        f"{len(fills)} fills with unique idempotency keys; re-submitting an executed proposal is rejected."))

    # 6. Risk limits ---------------------------------------------------------------
    eod = int((result.snapshots["breaches"] != "").sum())
    post = sum(1 for c in rec.cycles if c["outcome"] == "executed" and c["post_breaches"])
    escalated = sum(1 for c in rec.cycles if c["outcome"] == "escalated")
    out.append(InvariantResult(
        "Risk limits", eod == 0 and post == 0,
        f"{eod} end-of-day limit breaches; {post} post-trade breaches; {escalated} escalations",
        f"{len(result.snapshots):,} client-days monitored (position, growth, speculative, cash, vol, VaR)."))

    # 7. Auditability --------------------------------------------------------------
    ok, why = verify_chain(ctx.audit.events)
    proposal_events, decision_events, exec_events = set(), set(), set()
    for e in ctx.audit.events:
        if e.event_type in ("proposal_submitted", "gate_decision", "execution_report"):
            pid = json.loads(e.payload).get("proposal_id")
            {"proposal_submitted": proposal_events, "gate_decision": decision_events,
             "execution_report": exec_events}[e.event_type].add(pid)
    untraced = [ex.proposal_id for ex in executed
                if not ({ex.proposal_id} <= proposal_events & decision_events & exec_events)]
    out.append(InvariantResult(
        "Auditability", ok and not untraced,
        f"hash chain {why}; {len(untraced)} executions missing proposal/decision/execution events",
        f"{len(ctx.audit.events):,} hash-chained audit events."))
    return out
