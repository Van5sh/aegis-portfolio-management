"""Execution & Reporting Agent: executes gate-approved proposals and reports the cycle."""
from __future__ import annotations

from src.agents.context import AegisContext
from src.agents.risk_agent import assess
from src.core.schemas import AgentMessage

EXEC_AGENT = "execution_agent"
REPORT_AGENT = "reporting_agent"


def make_execution_node(ctx: AegisContext):
    def execution_node(state: dict) -> dict:
        proposal, decision = state["proposal"], state["decision"]
        report = ctx.engine.execute(proposal, decision.token, state["as_of"])
        ctx.records.executions.append(report)
        ctx.audit.record(state["as_of"], state["client_id"], state["cycle_id"], EXEC_AGENT,
                         "execution_report",
                         {"proposal_id": proposal.proposal_id, "decision_id": decision.decision_id,
                          "status": report.status, "reason": report.reason,
                          "fills": [{"fill_id": f.fill_id, "asset": f.asset, "side": f.side.value,
                                     "qty": f.quantity, "price": f.fill_price, "cost": f.total_cost}
                                    for f in report.fills]})
        if report.status == "EXECUTED":
            ctx.last_target[state["client_id"]] = dict(proposal.target_weights)
        msg = AgentMessage(sender=EXEC_AGENT, recipient=REPORT_AGENT, kind="execution_report",
                           summary=f"{report.status}: {len(report.fills)} fills "
                                   f"(costs {sum(f.total_cost for f in report.fills):,.2f})",
                           payload={"status": report.status})
        return {"execution": report, "messages": [msg]}

    return execution_node


def make_reporting_node(ctx: AegisContext):
    def reporting_node(state: dict) -> dict:
        cid, as_of = state["client_id"], state["as_of"]
        policy = state["policy"]
        post = assess(ctx.ledger.snapshot(cid), ctx.market.prices_on(as_of), policy, ctx.risk_model,
                      as_of, ctx.high_water_mark.get(cid))
        execution = state.get("execution")
        decision = state.get("decision")
        proposal = state.get("proposal")
        if execution and execution.status == "EXECUTED":
            outcome = "executed"
        elif proposal is None:
            outcome = "no_action"
        else:
            outcome = "escalated" if decision is not None and not decision.approved else "not_executed"
        if cid not in ctx.last_target and outcome == "no_action":
            ctx.last_target[cid] = dict(state.get("target") or {})
        cycle = {
            "client_id": cid, "as_of": str(as_of), "cycle_id": state["cycle_id"], "trigger": state["trigger"],
            "regime": state["signals"].regime, "outcome": outcome, "attempts": state.get("attempt", 0),
            "pre_value": state["risk"]["value"], "pre_volatility": state["risk"]["volatility"],
            "pre_breaches": len(state["risk"]["breaches"]), "drift": state.get("drift", 0.0),
            "proposal_id": proposal.proposal_id if proposal else None,
            "decision_id": decision.decision_id if decision else None,
            "n_fills": len(execution.fills) if execution else 0,
            "costs": sum(f.total_cost for f in execution.fills) if execution else 0.0,
            "post_value": post["value"], "post_volatility": post["volatility"], "post_var_95": post["var_95"],
            "post_growth": post["exposures"]["growth"], "post_cash": post["exposures"]["cash"],
            "post_breaches": "; ".join(post["breaches"]),
        }
        ctx.records.cycles.append(cycle)
        for m in state.get("messages", []):
            ctx.records.messages.append({"client_id": cid, "cycle_id": state["cycle_id"], "as_of": str(as_of),
                                         **m.model_dump(exclude={"payload"})})
        ctx.audit.record(as_of, cid, state["cycle_id"], REPORT_AGENT, "cycle_report",
                         {k: v for k, v in cycle.items() if k not in ("client_id", "cycle_id")})
        return {"report": cycle, "outcome": outcome}

    return reporting_node
