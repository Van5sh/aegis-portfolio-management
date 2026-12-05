# Submission: Problem 5, Autonomous Portfolio Management System

**Project:** AEGIS, Autonomous Portfolio Intelligence & Risk Management Platform

## What was built

A working multi-agent system: LangGraph orchestration over six agents and an independent approval
gate. It manages **50 synthetic client portfolios over a 24-month simulated market** (522 trading
days covering bull, crisis and recovery). The system:

1. generates 50 clients with different goals, horizons, risk tolerances, exclusions and ESG screens;
2. generates 24 months (+12 months of estimation history) of correlated, regime-switching market data;
3. computes constrained allocations (CVXPY mean-variance, Black-Litterman returns, Ledoit-Wolf/EWMA risk);
4. detects drift and limit breaches every day and rebalances the same day when needed;
5. generates rebalancing proposals, sized net of costs and cash buffers;
6. runs every proposal through an independent, deterministic approval gate of ~25 rules;
7. executes only approved, HMAC-signed proposals, idempotently and atomically;
8. calculates performance, drawdowns, VaR/CVaR and benchmarks;
9. keeps a tamper-evident, hash-chained audit trail of every agent decision;
10. displays everything in a Streamlit dashboard and a FastAPI service.

## How to evaluate (about 2 minutes)

```bash
pip install -r requirements.txt
python -m src.cli simulate        # prints the invariant table; exit code 1 if any invariant fails
pytest                            # 43 tests
streamlit run src/dashboard/app.py
```

or `docker build -t aegis . && docker run -p 8501:8501 aegis`.

## Verified results (seed 42, Python 3.12.13)

```
Done in ~30s: 1419 agent-graph runs, 1175 proposals, 763 approved, 412 rejected, 3032 fills
Red team: 556/556 adversarial proposals blocked
AUM 14,898,703 -> 15,957,875

INVARIANT              RESULT  METRIC
Client isolation       PASS    0 cross-client orders/fills; 0 accounts failing own-fills replay
Suitability            PASS    0 unsuitable executed buys; 0 client-days holding unsuitable assets
Compliance             PASS    0 executions without valid approval; 0 failed rules on executed proposals; 556/556 adversarial proposals blocked
Capital conservation   PASS    max reconciliation error 4.66e-10
Trade idempotency      PASS    0 duplicate keys; 0 duplicate proposals; replay blocked
Risk limits            PASS    0 end-of-day limit breaches; 0 post-trade breaches; 0 escalations
Auditability           PASS    hash chain ok; 0 executions missing proposal/decision/execution events
```

All 412 rejections are red-team proposals. The real optimizer's 667 proposals were all approved
and executed, because its targets sit inside the hard limits by design.

## Key design decisions

* **Proposal ≠ execution.** The optimizer gets read-only snapshots. The gate re-derives limits from the
  client registry, prices from market data and holdings from the ledger, and trusts nothing in the
  proposal. Approval is an HMAC token bound to the proposal's content hash, and the execution engine is the
  only writer of accounts.
* **Deterministic financial core, no LLM in the decision path.** Every number that moves money
  is reproducible from the seed. Agents coordinate through typed messages in LangGraph state. An LLM
  could be added for client-facing narratives without touching the approval path.
* **Invariants are verified, not asserted.** `src/core/invariants.py` recomputes each property from
  primary records (fill replay, audit chain, re-derived policies) and also runs a live replay attack.
* **Adversarial testing inside the simulation**, not only in unit tests. Hypothesis property tests
  check that *any* proposal the gate approves leaves the portfolio suitable and within every limit.

## Deviations from the proposed stack (and why)

| Proposed | Used | Reason |
|---|---|---|
| PostgreSQL | SQLite via SQLAlchemy | Zero-setup evaluation. Set `DATABASE_URL` to use Postgres; the dashboard and API use portable SQL. |
| VectorBT | pandas (vectorised) | The benchmark is a simple constant-mix series. VectorBT would add a heavy numba dependency for one calculation. |
| Python 3.12 | 3.12.13 | Matches. |
| Locust | `scripts/locustfile.py` (in `requirements-dev.txt`) | Provided. Not part of the default image. |

## Known limitations / next steps

* Performance trails a cost-free, limit-free benchmark: about +8–9% vs +13% over 24 months for
  tiers 1–3, with smaller drawdowns. The main levers are better return views (BL views from signals)
  and a smarter re-risking rule after crises. Aggressive clients underperform most (crypto −34%).
* Cash earns 0%. Positions are fractional. Fills happen at the close with fixed slippage, with no
  market impact or partial fills.
* Synthetic data only. `MarketDataStore` takes any price DataFrame, so historical data drops in.
* The dashboard reads the latest run; there is no multi-run comparison.
* The gate's HMAC key is configured by environment variable. In production it would live in a KMS/HSM.
