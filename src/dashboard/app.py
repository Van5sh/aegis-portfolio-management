"""Aegis dashboard.   streamlit run src/dashboard/app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sqlalchemy import inspect  # noqa: E402

from src.core.audit import AuditEvent, verify_chain  # noqa: E402
from src.core.universe import UNIVERSE  # noqa: E402
from src.database.models import get_engine  # noqa: E402

st.set_page_config(page_title="Aegis - Portfolio Intelligence", layout="wide")

# Validated categorical palette (fixed order) + reserved status colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GOOD, CRITICAL, MUTED = "#0aac23", "#dc3c3d", "#9c9c9c"
CLASS_ORDER = ["equity", "fixed_income", "commodity", "real_estate", "crypto", "cash"]
CLASS_LABEL = {"equity": "Equity", "fixed_income": "Fixed income", "commodity": "Gold",
               "real_estate": "Real estate", "crypto": "Crypto", "cash": "Cash"}
CLASS_COLOR = dict(zip(CLASS_ORDER, SERIES))
REGIME_FILL = {"bull": "rgba(10,172,35,0.07)", "crisis": "rgba(220,60,61,0.10)", "recovery": "rgba(37,125,224,0.06)"}


def style(fig: go.Figure, height: int = 320, y_fmt: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0),
                      font=dict(size=12))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.06)", tickformat=y_fmt)
    return fig


def add_regimes(fig: go.Figure, regimes: pd.DataFrame) -> None:
    r = regimes.copy()
    r["block"] = (r["regime"] != r["regime"].shift()).cumsum()
    for _, g in r.groupby("block"):
        reg = g["regime"].iloc[0]
        if reg in REGIME_FILL:
            fig.add_vrect(x0=g["date"].iloc[0], x1=g["date"].iloc[-1], fillcolor=REGIME_FILL[reg],
                          line_width=0, layer="below", annotation_text=reg, annotation_position="top left",
                          annotation_font_color=MUTED, annotation_font_size=11)


@st.cache_resource
def engine():
    return get_engine()


@st.cache_data
def load(table: str) -> pd.DataFrame:
    return pd.read_sql_table(table, engine())


@st.cache_data
def load_sql(sql: str) -> pd.DataFrame:
    return pd.read_sql(sql, engine())


if not inspect(engine()).has_table("run_metadata"):
    st.error("No simulation results yet. Run `python -m src.cli simulate` first.")
    st.stop()

meta = load("run_metadata").iloc[0]
inv = load("invariants")
clients = load("clients")
perf = load("performance").merge(clients[["client_id", "name", "risk_tolerance", "risk_label", "goal"]],
                                  on="client_id")
regimes = load("market_regimes")

st.title("Aegis - Autonomous Portfolio Intelligence")
st.caption(f"{int(meta['clients'])} client accounts · {int(meta['trading_days'])} trading days · "
           f"seed {int(meta['seed'])} · simulated in {meta['elapsed_seconds']:.1f}s")

tab_over, tab_client, tab_comp, tab_audit = st.tabs(["Overview", "Client drill-down", "Compliance & risk", "Audit trail"])

# ======================================================================= overview
with tab_over:
    passed = int(inv["passed"].sum())
    c = st.columns(5)
    c[0].metric("Assets under management", f"{meta['aum_end'] / 1e6:,.2f}M",
                f"{meta['aum_end'] / meta['aum_start'] - 1:+.1%} vs start")
    c[1].metric("Median client return", f"{meta['median_total_return']:+.1%}",
                f"median max drawdown {meta['median_max_drawdown']:.1%}", delta_color="off")
    c[2].metric("Executed proposals", f"{int(meta['executed_proposals']):,}", f"{int(meta['fills']):,} fills",
                delta_color="off")
    c[3].metric("Red-team attacks blocked", f"{int(meta['adversarial_blocked'])}/{int(meta['adversarial_attacks'])}")
    c[4].metric("Invariants", f"{passed}/{len(inv)} pass", "✅ all hold" if passed == len(inv) else "❌ violation",
                delta_color="normal" if passed == len(inv) else "inverse")

    st.subheader("Engineering invariants")
    view = inv.assign(Status=inv["passed"].map({True: "✅ PASS", False: "❌ FAIL"}))
    st.dataframe(view[["Status", "name", "metric", "detail"]].rename(
        columns={"name": "Invariant", "metric": "Measured", "detail": "How verified"}),
        hide_index=True, width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Total AUM vs policy benchmarks")
        snaps = load_sql("SELECT date, SUM(value) AS value FROM daily_snapshots GROUP BY date ORDER BY date")
        bench = load_sql("SELECT date, SUM(value) AS value FROM benchmarks GROUP BY date ORDER BY date")
        fig = go.Figure()
        add_regimes(fig, regimes)
        fig.add_scatter(x=snaps["date"], y=snaps["value"], name="Aegis (after costs)",
                        line=dict(color=SERIES[0], width=2))
        fig.add_scatter(x=bench["date"], y=bench["value"], name="Policy benchmark (no costs, no limits)",
                        line=dict(color=MUTED, width=2, dash="dot"))
        st.plotly_chart(style(fig, 340, ",.0f"), width="stretch")
    with right:
        st.subheader("Return vs drawdown by risk tier")
        by_tier = perf.groupby(["risk_tolerance", "risk_label"])[
            ["total_return", "max_drawdown", "benchmark_return", "benchmark_max_drawdown", "volatility"]
        ].mean().reset_index()
        fig = go.Figure()
        fig.add_bar(x=by_tier["risk_label"], y=by_tier["total_return"], name="Aegis return",
                    marker_color=SERIES[0])
        fig.add_bar(x=by_tier["risk_label"], y=by_tier["max_drawdown"], name="Aegis max drawdown",
                    marker_color=SERIES[1])
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        st.plotly_chart(style(fig, 340, ".0%"), width="stretch")

    st.subheader("All client portfolios")
    t = perf[["client_id", "name", "risk_label", "goal", "start_value", "end_value", "total_return", "volatility",
              "sharpe", "max_drawdown", "benchmark_return", "benchmark_max_drawdown"]]
    st.dataframe(t.style.format({"start_value": "{:,.0f}", "end_value": "{:,.0f}", "total_return": "{:+.1%}",
                                 "volatility": "{:.1%}", "sharpe": "{:.2f}", "max_drawdown": "{:.1%}",
                                 "benchmark_return": "{:+.1%}", "benchmark_max_drawdown": "{:.1%}"}),
                 hide_index=True, width="stretch", height=420)

# ======================================================================= client drill-down
with tab_client:
    opts = [f"{r.client_id} · {r.name} · {r.risk_label}" for r in clients.itertuples()]
    choice = st.selectbox("Client", opts)
    cid = choice.split(" · ")[0]
    prof = clients[clients.client_id == cid].iloc[0]
    policy = json.loads(prof["policy_json"])
    s = load_sql(f"SELECT * FROM daily_snapshots WHERE client_id = '{cid}' ORDER BY date")
    b = load_sql(f"SELECT date, value FROM benchmarks WHERE client_id = '{cid}' ORDER BY date")
    p = perf[perf.client_id == cid].iloc[0]

    c = st.columns(6)
    c[0].metric("Risk profile", prof["risk_label"])
    c[1].metric("Goal / horizon", f"{prof['goal'].replace('_', ' ')}", f"{prof['horizon_years']} years",
                delta_color="off")
    c[2].metric("Value", f"{p['end_value']:,.0f}", f"{p['total_return']:+.1%}")
    c[3].metric("Max drawdown", f"{p['max_drawdown']:.1%}", f"benchmark {p['benchmark_max_drawdown']:.1%}",
                delta_color="off")
    c[4].metric("Vol limit", f"{policy['max_volatility']:.1%}", f"realised {p['volatility']:.1%}", delta_color="off")
    c[5].metric("Growth cap", f"{policy['max_growth_pct']:.0%}", f"min cash {policy['min_cash_pct']:.0%}",
                delta_color="off")
    excl = [x for x in (prof["excluded_assets"] or "").split("|") if x]
    st.caption(f"Eligible assets: {', '.join(policy['allowed_assets'])} · Restrictions: "
               f"{', '.join(excl) if excl else 'none'}{' · ESG screen' if prof['esg_exclusion'] else ''}")

    l, r = st.columns(2)
    with l:
        fig = go.Figure()
        add_regimes(fig, regimes)
        fig.add_scatter(x=s["date"], y=s["value"], name="Portfolio", line=dict(color=SERIES[0], width=2))
        fig.add_scatter(x=b["date"], y=b["value"], name="Policy benchmark", line=dict(color=MUTED, width=2, dash="dot"))
        fig.update_layout(title="Portfolio value")
        st.plotly_chart(style(fig, 320, ",.0f"), width="stretch")
    with r:
        alloc = pd.DataFrame({"date": s["date"]})
        for cls in CLASS_ORDER[:-1]:
            cols = [f"w_{a}" for a, v in UNIVERSE.items() if v.asset_class == cls]
            alloc[cls] = s[cols].sum(axis=1)
        alloc["cash"] = s["w_CASH"]
        fig = go.Figure()
        for cls in CLASS_ORDER:
            if alloc[cls].max() > 1e-6:
                fig.add_scatter(x=alloc["date"], y=alloc[cls], name=CLASS_LABEL[cls], stackgroup="a",
                                line=dict(width=0.5, color="white"), fillcolor=CLASS_COLOR[cls])
        fig.update_layout(title="Allocation by asset class")
        st.plotly_chart(style(fig, 320, ".0%"), width="stretch")

    l, r = st.columns(2)
    with l:
        fig = go.Figure()
        add_regimes(fig, regimes)
        fig.add_scatter(x=s["date"], y=s["volatility"], name="Ex-ante volatility", line=dict(color=SERIES[0], width=2))
        fig.add_hline(y=policy["max_volatility"], line=dict(color=CRITICAL, width=1.5, dash="dash"),
                      annotation_text="hard limit", annotation_font_color=CRITICAL)
        fig.update_layout(title="Risk vs limit", showlegend=False)
        st.plotly_chart(style(fig, 300, ".1%"), width="stretch")
    with r:
        fig = go.Figure()
        fig.add_scatter(x=s["date"], y=s["drawdown"], name="Drawdown", fill="tozeroy",
                        line=dict(color=SERIES[1], width=2), fillcolor="rgba(244,114,48,0.15)")
        fig.update_layout(title="Drawdown from high-water mark", showlegend=False)
        st.plotly_chart(style(fig, 300, ".0%"), width="stretch")

    st.markdown("**Agent cycles** (each row = one LangGraph run for this client)")
    cyc = load_sql(f"SELECT as_of, trigger, regime, outcome, attempts, drift, n_fills, costs, pre_volatility, "
                   f"post_volatility, post_growth, post_cash FROM cycle_reports WHERE client_id = '{cid}' ORDER BY id")
    st.dataframe(cyc.style.format({"drift": "{:.1%}", "costs": "{:,.2f}", "pre_volatility": "{:.1%}",
                                   "post_volatility": "{:.1%}", "post_growth": "{:.0%}", "post_cash": "{:.0%}"}),
                 hide_index=True, width="stretch", height=260)

    l, r = st.columns(2)
    with l:
        st.markdown("**Executed trades**")
        st.dataframe(load_sql(f"SELECT executed_on, asset, side, quantity, fill_price, commission, slippage_cost, "
                              f"proposal_id FROM fills WHERE client_id = '{cid}' ORDER BY executed_on"),
                     hide_index=True, width="stretch", height=280)
    with r:
        st.markdown("**Agent messages (latest cycle)**")
        msgs = load_sql(f"SELECT cycle_id, sender, recipient, kind, summary FROM agent_messages "
                        f"WHERE client_id = '{cid}' ORDER BY id")
        if len(msgs):
            last = msgs[msgs.cycle_id == msgs.cycle_id.iloc[-1]]
            for m in last.itertuples():
                st.markdown(f"`{m.sender}` → `{m.recipient}` · *{m.kind}*  \n{m.summary}")

# ======================================================================= compliance
with tab_comp:
    rules = load_sql("""SELECT rule, SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed,
                               SUM(CASE WHEN passed THEN 0 ELSE 1 END) AS failed
                        FROM rule_results GROUP BY rule ORDER BY failed DESC, rule""")
    decisions = load("gate_decisions")
    adv = load("adversarial_tests")
    c = st.columns(4)
    c[0].metric("Gate decisions", f"{len(decisions):,}")
    c[1].metric("Rule evaluations", f"{int(rules[['passed', 'failed']].values.sum()):,}")
    c[2].metric("Rejected proposals", f"{int((~decisions['approved'].astype(bool)).sum()):,}")
    c[3].metric("Unsuitable / non-compliant executions", "0" if passed == len(inv) else "see invariants",
                "✅ zero tolerance met" if passed == len(inv) else "❌", delta_color="off")

    l, r = st.columns([3, 2])
    with l:
        st.subheader("Red-team attacks by type")
        g = adv.groupby(["attack", "blocked_by"]).size().reset_index(name="n")
        fig = go.Figure()
        for i, who in enumerate(["approval_gate", "execution_engine"]):
            d = g[g.blocked_by == who]
            fig.add_bar(y=d["attack"], x=d["n"], name=f"Blocked by {who.replace('_', ' ')}", orientation="h",
                        marker_color=SERIES[i])
        fig.update_layout(barmode="stack", bargap=0.35, hovermode="closest")
        st.plotly_chart(style(fig, 420), width="stretch")
        leaked = int((~adv["blocked"].astype(bool)).sum())
        st.markdown(f"{'✅' if leaked == 0 else '❌'} **{len(adv) - leaked}/{len(adv)}** attacks blocked; "
                    f"{leaked} reached an account.")
    with r:
        st.subheader("Gate rules: evaluations")
        st.dataframe(rules, hide_index=True, width="stretch", height=460)

    st.subheader("Rejected proposals (latest 200)")
    rej = decisions[~decisions["approved"].astype(bool)].sort_values("as_of", ascending=False).head(200)
    st.dataframe(rej[["as_of", "client_id", "proposal_id", "n_rules", "n_failed", "failures"]],
                 hide_index=True, width="stretch", height=300)

    st.subheader("Risk-limit utilisation (end of day, all clients)")
    vlim = clients.set_index("client_id")["policy_json"].map(lambda j: json.loads(j)["max_volatility"])
    u = load_sql("SELECT date, client_id, volatility FROM daily_snapshots")
    u["ratio"] = u["volatility"] / u["client_id"].map(vlim)
    util = u.groupby("date")["ratio"].agg(worst="max", avg="mean").reset_index()
    fig = go.Figure()
    add_regimes(fig, regimes)
    fig.add_scatter(x=util["date"], y=util["worst"], name="Worst client", line=dict(color=SERIES[1], width=2))
    fig.add_scatter(x=util["date"], y=util["avg"], name="Average client", line=dict(color=SERIES[0], width=2))
    fig.add_hline(y=1.0, line=dict(color=CRITICAL, width=1.5, dash="dash"), annotation_text="limit",
                  annotation_font_color=CRITICAL)
    st.plotly_chart(style(fig, 300, ".0%"), width="stretch")
    st.caption("Volatility as a share of each client's limit. Values never exceed 100%: breaches trigger an "
               "out-of-cycle rebalance the same day.")

# ======================================================================= audit
with tab_audit:
    if st.button("Verify full hash chain"):
        ev = load_sql("SELECT seq, sim_date, client_id, cycle_id, agent, event_type, payload, prev_hash, hash "
                      "FROM audit_events ORDER BY seq")
        ok, why = verify_chain(AuditEvent(**r) for r in ev.to_dict("records"))
        (st.success if ok else st.error)(f"{'✅' if ok else '❌'} {len(ev):,} events · chain {why}")
    c1, c2, c3 = st.columns(3)
    a_client = c1.selectbox("Client", ["(all)"] + clients["client_id"].tolist(), key="audit_client")
    a_type = c2.selectbox("Event type", ["(all)"] + load_sql(
        "SELECT DISTINCT event_type FROM audit_events ORDER BY 1")["event_type"].tolist())
    limit = c3.number_input("Rows", 50, 5000, 300, step=50)
    where = []
    if a_client != "(all)":
        where.append(f"client_id = '{a_client}'")
    if a_type != "(all)":
        where.append(f"event_type = '{a_type}'")
    q = ("SELECT seq, sim_date, client_id, cycle_id, agent, event_type, payload, hash FROM audit_events "
         + (f"WHERE {' AND '.join(where)} " if where else "") + f"ORDER BY seq DESC LIMIT {int(limit)}")
    st.dataframe(load_sql(q), hide_index=True, width="stretch", height=520)
