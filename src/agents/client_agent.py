"""Client Profile Agent: loads the client's profile and derives the Investment Policy."""
from __future__ import annotations

import csv
from pathlib import Path

from src.agents.context import AegisContext
from src.config import CLIENTS_CSV
from src.core.policy import RISK_TIERS, derive_policy
from src.core.schemas import AgentMessage, ClientProfile

AGENT = "client_profile_agent"


def load_clients(path: Path = CLIENTS_CSV) -> dict[str, ClientProfile]:
    out: dict[str, ClientProfile] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            prof = ClientProfile(
                client_id=row["client_id"], name=row["name"], age=int(row["age"]),
                risk_tolerance=int(row["risk_tolerance"]), goal=row["goal"],
                horizon_years=int(row["horizon_years"]), initial_capital=float(row["initial_capital"]),
                esg_exclusion=row["esg_exclusion"].strip().lower() == "true",
                excluded_assets=tuple(a for a in (row.get("excluded_assets") or "").split("|") if a),
                liquidity_need_pct=float(row.get("liquidity_need_pct") or 0.0),
            )
            if prof.client_id in out:
                raise ValueError(f"duplicate client id {prof.client_id}")
            out[prof.client_id] = prof
    return out


def make_node(ctx: AegisContext):
    def client_profile_node(state: dict) -> dict:
        cid = state["client_id"]
        profile = ctx.registry[cid]
        policy = derive_policy(profile)
        ctx.audit.record(state["as_of"], cid, state["cycle_id"], AGENT, "policy_derived",
                         policy.model_dump())
        msg = AgentMessage(
            sender=AGENT, recipient="portfolio_optimization_agent", kind="investment_policy",
            summary=(f"{RISK_TIERS[profile.risk_tolerance].label} ({profile.goal}, {profile.horizon_years}y): "
                     f"growth<={policy.max_growth_pct:.0%}, vol<={policy.max_volatility:.1%}, "
                     f"{len(policy.allowed_assets)} eligible assets"),
            payload={"allowed_assets": list(policy.allowed_assets)})
        return {"profile": profile, "policy": policy, "messages": [msg]}

    return client_profile_node
