"""Master Orchestrator: LangGraph workflow coordinating the agents for one client cycle.

    client_profile -> market_intelligence -> risk_assessment -> portfolio_optimization
          -> [proposal?] -> approval_gate -> [approved?] -> execution -> reporting
                 |                 |
                 |                 +-- rejected & retries left -> portfolio_optimization (with feedback)
                 +-- no proposal / rejected & no retries ---------------------> reporting

Each run is scoped to exactly one client_id; state never carries another
client's data, which is how client isolation is enforced at the workflow level.
"""
from __future__ import annotations

import operator
from datetime import date
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents import (client_agent, compliance_agent, execution_agent, market_agent,
                        optimizer_agent, risk_agent)
from src.agents.context import AegisContext
from src.agents.market_agent import MarketIntelligence
from src.config import MAX_PROPOSAL_ATTEMPTS
from src.core.schemas import AgentMessage

AGENT = "orchestrator"


class CycleState(TypedDict, total=False):
    client_id: str
    as_of: date
    cycle_id: str
    trigger: str                    # onboarding | scheduled | risk_breach | drift
    profile: Any
    policy: Any
    signals: Any
    risk: dict
    target: dict
    drift: float
    attempt: int
    proposal: Optional[Any]
    decision: Optional[Any]
    feedback: list[str]
    execution: Optional[Any]
    report: dict
    outcome: str
    messages: Annotated[list[AgentMessage], operator.add]


def _after_optimizer(state: CycleState) -> str:
    return "approval_gate" if state.get("proposal") is not None else "reporting"


def _after_gate(state: CycleState) -> str:
    if state["decision"].approved:
        return "execution"
    return "portfolio_optimization" if state.get("attempt", 1) < MAX_PROPOSAL_ATTEMPTS else "reporting"


class Orchestrator:
    def __init__(self, ctx: AegisContext):
        self.ctx = ctx
        self.intel = MarketIntelligence(ctx.market)
        g = StateGraph(CycleState)
        g.add_node("client_profile", client_agent.make_node(ctx))
        g.add_node("market_intelligence", market_agent.make_node(ctx, self.intel))
        g.add_node("risk_assessment", risk_agent.make_node(ctx))
        g.add_node("portfolio_optimization", optimizer_agent.make_node(ctx))
        g.add_node("approval_gate", compliance_agent.make_node(ctx))
        g.add_node("execution", execution_agent.make_execution_node(ctx))
        g.add_node("reporting", execution_agent.make_reporting_node(ctx))
        g.add_edge(START, "client_profile")
        g.add_edge("client_profile", "market_intelligence")
        g.add_edge("market_intelligence", "risk_assessment")
        g.add_edge("risk_assessment", "portfolio_optimization")
        g.add_conditional_edges("portfolio_optimization", _after_optimizer, ["approval_gate", "reporting"])
        g.add_conditional_edges("approval_gate", _after_gate, ["execution", "portfolio_optimization", "reporting"])
        g.add_edge("execution", "reporting")
        g.add_edge("reporting", END)
        self.graph = g.compile()

    def run_cycle(self, client_id: str, as_of: date, trigger: str) -> CycleState:
        if client_id not in self.ctx.registry:
            raise KeyError(f"unknown client {client_id}")
        cycle_id = f"{as_of.isoformat()}:{trigger}"
        self.ctx.audit.record(as_of, client_id, cycle_id, AGENT, "cycle_started", {"trigger": trigger})
        state: CycleState = {"client_id": client_id, "as_of": as_of, "cycle_id": cycle_id,
                             "trigger": trigger, "attempt": 0, "feedback": [], "messages": []}
        return self.graph.invoke(state, {"recursion_limit": 25})

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
