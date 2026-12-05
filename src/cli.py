"""Aegis command line.

    python -m src.cli generate              # write data/clients.csv + data/market_data.csv
    python -m src.cli simulate              # 50 clients x 24 months, verify invariants, save DB
    python -m src.cli simulate --clients 10 --months 6
    python -m src.cli graph                 # print the LangGraph workflow (Mermaid)
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import warnings
from datetime import datetime, timezone

from src.config import CLIENTS_CSV, DATABASE_URL, MARKET_CSV, RESULTS_DIR, SEED


def _ensure_data() -> None:
    if not CLIENTS_CSV.exists() or not MARKET_CSV.exists():
        from src.core.data_gen import write_all
        write_all()
        print(f"generated synthetic data (seed={SEED})")


def cmd_generate(_args) -> int:
    from src.core.data_gen import write_all
    write_all()
    print(f"wrote {CLIENTS_CSV} and {MARKET_CSV} (seed={SEED})")
    return 0


def cmd_simulate(args) -> int:
    _ensure_data()
    from src.agents.client_agent import load_clients
    from src.core.invariants import check_all
    from src.core.market_data import MarketDataStore
    from src.core.simulator import Simulation
    from src.database.repository import save_result

    registry = load_clients()
    if args.clients:
        registry = {k: registry[k] for k in list(registry)[: args.clients]}
    sim = Simulation(MarketDataStore.from_csv(), registry, months=args.months,
                     adversarial=not args.no_adversary)
    n = len(sim.dates)
    print(f"Simulating {len(registry)} clients over {n} trading days "
          f"({sim.dates[0].date()} -> {sim.dates[-1].date()})")

    def progress(i, total, d):
        if i % 21 == 0 or i == total:
            print(f"  day {i:>4}/{total}  {d}", flush=True)

    result = sim.run(progress=progress)
    invariants = check_all(result)
    rec = result.ctx.records
    executed = [e for e in rec.executions if e.status == "EXECUTED"]
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED, "python": platform.python_version(),
        "clients": len(registry), "trading_days": n,
        "elapsed_seconds": round(result.elapsed_s, 2), "agent_graph_runs": result.graph_runs,
        "proposals": len(rec.proposals), "gate_decisions": len(rec.decisions),
        "approved": sum(d.approved for d in rec.decisions),
        "rejected": sum(not d.approved for d in rec.decisions),
        "executed_proposals": len(executed), "fills": sum(len(e.fills) for e in executed),
        "audit_events": len(result.ctx.audit.events),
        "adversarial_attacks": len(rec.adversarial),
        "adversarial_blocked": sum(a["blocked"] for a in rec.adversarial),
        "aum_start": float(result.metrics["start_value"].sum()),
        "aum_end": float(result.metrics["end_value"].sum()),
        "median_total_return": float(result.metrics["total_return"].median()),
        "median_max_drawdown": float(result.metrics["max_drawdown"].median()),
        "invariants": [i.to_dict() for i in invariants],
        "all_invariants_passed": all(i.passed for i in invariants),
    }
    if not args.no_db:
        save_result(result, invariants, run_meta={k: v for k, v in summary.items() if k != "invariants"})
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    result.metrics.to_csv(RESULTS_DIR / "performance.csv", index=False)

    print(f"\nDone in {result.elapsed_s:.1f}s: {result.graph_runs} agent-graph runs, "
          f"{summary['proposals']} proposals, {summary['approved']} approved, "
          f"{summary['rejected']} rejected, {summary['fills']} fills")
    print(f"Red team: {summary['adversarial_blocked']}/{summary['adversarial_attacks']} adversarial proposals blocked")
    print(f"AUM {summary['aum_start']:,.0f} -> {summary['aum_end']:,.0f}\n")
    print(f"{'INVARIANT':<22} {'RESULT':<6}  METRIC")
    for i in invariants:
        print(f"{i.name:<22} {'PASS' if i.passed else 'FAIL':<6}  {i.metric}")
    if not args.no_db:
        print(f"\nSaved to {DATABASE_URL}")
    return 0 if summary["all_invariants_passed"] else 1


def cmd_graph(_args) -> int:
    _ensure_data()
    from src.agents.client_agent import load_clients
    from src.agents.context import AegisContext
    from src.agents.orchestrator import Orchestrator
    from src.core.market_data import MarketDataStore
    print(Orchestrator(AegisContext.build(MarketDataStore.from_csv(), load_clients())).mermaid())
    return 0


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="aegis")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate").set_defaults(fn=cmd_generate)
    s = sub.add_parser("simulate")
    s.add_argument("--clients", type=int, default=None)
    s.add_argument("--months", type=int, default=None)
    s.add_argument("--no-db", action="store_true")
    s.add_argument("--no-adversary", action="store_true", help="disable red-team proposal injection")
    s.set_defaults(fn=cmd_simulate)
    sub.add_parser("graph").set_defaults(fn=cmd_graph)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
