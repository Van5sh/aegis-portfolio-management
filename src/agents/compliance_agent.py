"""Compliance Agent: submits proposals to the independent Approval Gate.

The agent itself decides nothing; the deterministic gate does. The agent turns
the gate's rule results into feedback the optimizer can act on.
"""
from __future__ import annotations

from src.agents.context import AegisContext
from src.core.schemas import AgentMessage

AGENT = "compliance_agent"


def make_node(ctx: AegisContext):
    def approval_gate_node(state: dict) -> dict:
        proposal = state["proposal"]
        decision = ctx.gate.evaluate(proposal, current_date=state["as_of"])
        ctx.records.decisions.append(decision)
        fails = [f"{r.rule}: {r.detail}" for r in decision.failures]
        ctx.audit.record(state["as_of"], state["client_id"], state["cycle_id"], AGENT, "gate_decision",
                         {"decision_id": decision.decision_id, "proposal_id": proposal.proposal_id,
                          "approved": decision.approved, "rules_checked": len(decision.results),
                          "failures": fails, "proposal_hash": decision.proposal_hash})
        msg = AgentMessage(
            sender=AGENT, recipient="execution_agent" if decision.approved else "portfolio_optimization_agent",
            kind="approval" if decision.approved else "rejection",
            summary=(f"APPROVED {proposal.proposal_id} ({len(decision.results)} rules passed)"
                     if decision.approved else f"REJECTED: {'; '.join(fails[:3])}"),
            payload={"decision_id": decision.decision_id})
        return {"decision": decision, "feedback": fails, "messages": [msg]}

    return approval_gate_node
