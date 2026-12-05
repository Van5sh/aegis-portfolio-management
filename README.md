# AEGIS: Autonomous Portfolio Intelligence & Risk Management

A multi-agent portfolio management system that runs **50 synthetic client accounts through
24 months of simulated markets** (bull, then crisis, then recovery). It rebalances them automatically and
is built so the agent that *proposes* trades can never *execute* them.

```
50 clients · 522 trading days · 1,419 agent-graph runs · 3,032 executed fills · ~30 s end to end
7/7 engineering invariants verified · 556/556 red-team attacks blocked · 43 tests (incl. property-based)
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.cli simulate                 # generate data, run 50 x 24 months, verify invariants, write DB
streamlit run src/dashboard/app.py         # dashboard  -> http://localhost:8501
uvicorn src.api.main:app                   # REST API   -> http://localhost:8000/docs
pytest                                     # 43 tests
```

Docker (the image build runs the full simulation and **fails if any invariant fails**):

```bash
docker build -t aegis-portfolio .
docker run -p 8501:8501 aegis-portfolio              # dashboard
docker run -p 8000:8000 aegis-portfolio api          # API
docker run aegis-portfolio test                      # test suite
docker compose up                                    # both
```

Other CLI options: `simulate --clients 10 --months 6`, `simulate --no-adversary`, `generate`
(rewrite the CSVs), `graph` (print the LangGraph workflow as Mermaid).

## Architecture

```mermaid
graph TD
    START([cycle trigger: onboarding / month-end / risk breach / drift]) --> CP
    CP[Client Profile Agent<br/>profile → Investment Policy] --> MI
    MI[Market Intelligence Agent<br/>regime, Black-Litterman returns] --> RA
    RA[Risk Management Agent<br/>vol, VaR, CVaR, drawdown, breaches] --> PO
    PO[Portfolio Optimization Agent<br/>CVXPY mean-variance → proposal] -->|proposal| AG
    PO -->|no drift| RP
    AG{{Independent Approval Gate<br/>deterministic, ~25 rules, HMAC token}} -->|approved + signed token| EX
    AG -->|rejected, retry with feedback| PO
    AG -->|rejected twice → escalate| RP
    EX[Execution Engine<br/>verifies token, idempotent, atomic] --> RP
    RP[Reporting Agent<br/>post-trade risk, cycle report] --> END([audit chain])
```

The **Master Orchestrator** (`src/agents/orchestrator.py`) is a LangGraph `StateGraph`. Each run is
scoped to exactly one client. Agents exchange typed Pydantic `AgentMessage`s through the graph state,
and every node writes to a hash-chained audit log.

### The key design decision: propose ≠ execute

| Component | Can read | Can write | Trusts |
|---|---|---|---|
| Optimizer agent | read-only account snapshot, signals | a `TradeProposal` | nothing downstream |
| **Approval gate** | client registry, ledger, raw prices | a `GateDecision` (+ HMAC token if approved) | **nothing in the proposal**: it re-derives limits, prices, holdings and risk itself |
| Execution engine | the proposal + token | client account (the only writer) | only a valid token whose hash matches the exact proposal |

So a buggy or compromised optimizer cannot:
* loosen a limit (the gate derives the IPS from the registry, not from state),
* change a proposal after approval (content-hash mismatch),
* forge an approval (HMAC key it never sees),
* replay a trade (proposal-id and per-order idempotency keys),
* touch another client (order/client checks in gate, engine, and ledger).

The simulation proves this live: a **red-team injector** (`src/core/adversary.py`) fires 12 attack
types at the gate and engine every month (unsuitable asset, restricted list, cross-client order,
oversell, leverage, concentration, price manipulation, NaN/negative quantity, stale proposal, tamper
after approval, forged token, replay). Every one of them is blocked, and final AUM is identical with or without them.

## Quant engine

| Piece | Implementation |
|---|---|
| Market | 12 assets, correlated GBM with regime switching (normal history → 8-month bull → 3-month crisis with correlation spike and safe-haven rally → recovery). Drift is moment-matched per regime so the scenario is the same for every seed. |
| Risk model | 50/50 blend of Ledoit-Wolf shrinkage (stable) and EWMA (span 60, responsive) covariance via PyPortfolioOpt, PSD-projected. The optimizer and the gate use the same estimator. |
| Expected returns | Black-Litterman market-implied equilibrium returns from a reference market portfolio. Raw historical means were tried and rejected as too noisy (they caused momentum-chasing and turnover). |
| Regime | Equity-basket 63-day momentum, 21d/252d vol ratio and drawdown → risk-on / neutral / risk-off. Risk-off raises risk aversion ×1.5 and trims growth returns. |
| Optimizer | CVXPY + Clarabel: maximise μᵀw − λ/2·wᵀΣw − κ‖w − w₀‖₁ subject to the client's IPS (eligible assets, position cap, growth cap, speculative cap, min cash, **SOC volatility cap**). Targets sit inside the hard limits by buffers. If the gate rejects, the optimizer retries once with tightened limits, then escalates. |
| Suitability (IPS) | 5 risk tiers × horizon (short horizon → less growth, tighter vol) × goal (capital preservation → more cash) × client exclusions × ESG screen (`src/core/policy.py`). |
| Rebalancing | Monthly scheduled review; daily monitor triggers same-day out-of-cycle runs on any hard-limit breach, and on >4% drift (5-day cooldown). |
| Costs | 10 bps commission + 5 bps slippage, applied to every fill. |
| Benchmark | Per-client constant-mix US large cap / Treasuries at 75% of the client's growth cap, no costs and no limits. Computed vectorised in pandas. |

## Results (seed 42)

| Risk tier | Return (24m) | Volatility | Max drawdown | Benchmark return | Benchmark max DD |
|---|---|---|---|---|---|
| Conservative | +8.8% | 4.4% | **−3.3%** | +12.8% | −5.8% |
| Moderately conservative | +9.3% | 6.1% | **−5.7%** | +13.4% | −7.2% |
| Moderate | +8.8% | 7.7% | **−7.0%** | +13.8% | −9.1% |
| Growth | +7.7% | 11.5% | **−11.1%** | +14.1% | −12.3% |
| Aggressive | +2.3% | 15.2% | −18.4% | +14.0% | −14.7% |

Honest reading: the vol caps force de-risking during the crisis, so tiers 1–4 take **smaller
drawdowns** than their benchmarks but give up return in the V-shaped recovery, because the benchmark has
no risk limits and no trading costs. Aggressive clients do worst: they hold crypto, which falls 34%,
and they are pushed out of equities near the bottom by their vol limit. The system's goal is
*zero-tolerance compliance with sensible risk-adjusted behaviour*, not beating an unconstrained
benchmark. Better return forecasting is the obvious next lever (see SUBMISSION.md).

## Engineering invariants

Verified after every run by `src/core/invariants.py` from primary records (not agent counters),
shown on the dashboard, exposed at `GET /invariants`, and enforced in `pytest` and the Docker build.

| Invariant | How it is verified |
|---|---|
| Client isolation | Each account's final cash and positions are **replayed from that client's fills alone** and must match exactly; zero cross-client orders/fills. |
| Suitability | Every executed BUY is checked against an independently re-derived IPS; every client-day's holdings are checked too. |
| Compliance | Every execution has an approved decision with a valid HMAC token matching the proposal hash, and zero failed rules; all red-team attacks are blocked. |
| Capital conservation | value = initial + market P&L − commissions − slippage, and value = cash + holdings (max error ~5e-10). |
| Trade idempotency | Unique idempotency keys across all fills, plus a live replay of an executed proposal that must come back `DUPLICATE` with the ledger unchanged. |
| Risk limits | Zero end-of-day breaches over 26,100 client-days, and zero post-trade breaches. |
| Auditability | The SHA-256 hash chain verifies, and every execution has proposal, decision and execution events. Tests show tampering, deletion and reordering are all detected. |

## Repository layout

```
src/
  agents/      orchestrator (LangGraph), client, market, risk, optimizer, compliance, execution+reporting, context
  core/        approval_gate, execution_engine, portfolio (ledger), rebalancer, policy, simulator,
               invariants, adversary, audit, market_data, data_gen, schemas, universe
  risk/        var.py (covariance, VaR, CVaR), exposure.py (limits)
  database/    models.py (SQLAlchemy ORM), repository.py
  api/         main.py (FastAPI)
  dashboard/   app.py (Streamlit + Plotly)
  cli.py       generate | simulate | graph
data/          clients.csv, market_data.csv, market_regimes.csv (generated, seeded), aegis.db, results/
tests/         compliance, suitability, isolation, execution, invariants (+ Hypothesis property tests)
scripts/       entrypoint.sh, locustfile.py
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /summary`, `GET /invariants` | run metadata and invariant results |
| `GET /clients`, `GET /clients/{id}` | profiles, IPS, final account, performance |
| `GET /clients/{id}/snapshots · /trades · /decisions · /audit · /policy` | drill-downs |
| `GET /audit/verify` | re-verify the whole hash chain from the database |
| `POST /proposals/evaluate` | **dry-run any proposal through the approval gate** (never executes) |

```bash
curl -s localhost:8000/proposals/evaluate -H 'content-type: application/json' \
  -d '{"client_id":"C001","orders":[{"asset":"CRYPTO","side":"BUY","quantity":100}]}'
# -> approved: false; suitability.asset_risk_level, suitability.speculative_permitted
```

Load test: `pip install -r requirements-dev.txt && locust -f scripts/locustfile.py --host http://localhost:8000`.

## Configuration

All tunables are in `src/config.py`: seed, costs, drift threshold, optimizer buffers, gate tolerances.
`DATABASE_URL` switches SQLite to PostgreSQL, `AEGIS_GATE_SECRET` sets the HMAC key, and
`AEGIS_SEED` changes the synthetic universe.
