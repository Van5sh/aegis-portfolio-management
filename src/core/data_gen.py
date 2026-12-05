"""Synthetic data: 50 client profiles and a regime-switching, correlated market.

Market: 12 months of pre-simulation history + 24 simulated months, daily
business days. Regimes (bull -> crisis -> recovery) stress the risk engine.
Everything is seeded, so a given seed always yields identical CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (CLIENTS_CSV, DATA_DIR, HISTORY_DAYS, MARKET_CSV, N_CLIENTS,
                        REGIMES_CSV, SEED, SIM_MONTHS, SIM_START, TRADING_DAYS_PER_YEAR)
from src.core.universe import SYMBOLS, UNIVERSE

GOALS = ["retirement", "wealth_growth", "income", "capital_preservation", "education"]
FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Ananya", "Vikram", "Isha", "Arjun",
         "Priya", "Neel", "Sara", "Dev", "Tara", "Kiran", "Zoya", "Aditya", "Riya", "Omar", "Leela"]
LAST = ["Sharma", "Iyer", "Khan", "Patel", "Reddy", "Menon", "Gupta", "Das", "Nair", "Singh"]


# ----------------------------------------------------------------------------- clients
def generate_clients(n: int = N_CLIENTS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        risk = int((i % 5) + 1)  # balanced across all 5 tiers
        age = int(rng.integers(24, 76))
        goal = GOALS[int(rng.integers(len(GOALS)))]
        if age > 65 and risk >= 4:
            goal = "income"
        horizon = int(max(1, min(40, 67 - age + rng.integers(-5, 6)))) if goal == "retirement" \
            else int(rng.integers(1, 21))
        excluded: list[str] = []
        if rng.random() < 0.25:
            excluded.append("TECH")
        if rng.random() < 0.20:
            excluded.append("CRYPTO")
        if rng.random() < 0.15:
            excluded.append("EM_EQ")
        rows.append({
            "client_id": f"C{i + 1:03d}",
            "name": f"{FIRST[int(rng.integers(len(FIRST)))]} {LAST[int(rng.integers(len(LAST)))]}",
            "age": age,
            "risk_tolerance": risk,
            "goal": goal,
            "horizon_years": horizon,
            "initial_capital": float(round(rng.choice([50_000, 100_000, 250_000, 500_000, 1_000_000])
                                     * rng.uniform(0.8, 1.2), 2)),
            "esg_exclusion": bool(rng.random() < 0.30),
            "excluded_assets": "|".join(excluded),
            "liquidity_need_pct": float(round(rng.choice([0.0, 0.0, 0.0, 0.05, 0.10]), 2)),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- market
def _base_correlation() -> np.ndarray:
    groups = {s: UNIVERSE[s].asset_class for s in SYMBOLS}
    n = len(SYMBOLS)
    c = np.eye(n)
    pair = {
        ("equity", "equity"): 0.75, ("equity", "real_estate"): 0.65, ("equity", "crypto"): 0.35,
        ("equity", "fixed_income"): 0.05, ("equity", "commodity"): 0.05,
        ("fixed_income", "fixed_income"): 0.60, ("fixed_income", "commodity"): 0.20,
        ("fixed_income", "real_estate"): 0.25, ("fixed_income", "crypto"): 0.0,
        ("real_estate", "crypto"): 0.25, ("commodity", "real_estate"): 0.10,
        ("commodity", "crypto"): 0.15,
    }
    for i, a in enumerate(SYMBOLS):
        for j, b in enumerate(SYMBOLS):
            if i == j:
                continue
            ca, cb = groups[a], groups[b]
            rho = pair.get((ca, cb), pair.get((cb, ca), 0.0))
            # Treasuries diversify equities; high yield behaves like credit-equity.
            if "GOV_BOND" in (a, b) and "equity" in (ca, cb):
                rho = -0.25
            if "HY_BOND" in (a, b) and "equity" in (ca, cb):
                rho = 0.55
            c[i, j] = rho
    return _nearest_psd(c)


def _nearest_psd(c: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh((c + c.T) / 2)
    c = vecs @ np.diag(np.clip(vals, 1e-6, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


# regime -> (growth drift multiplier/override, vol multiplier, correlation boost)
REGIMES = {
    "normal": dict(mu_scale=1.0, mu_shift=0.0, vol_scale=1.0, corr_boost=0.0),
    "bull": dict(mu_scale=1.4, mu_shift=0.02, vol_scale=0.85, corr_boost=0.0),
    "crisis": dict(mu_scale=1.0, mu_shift=-0.55, vol_scale=2.2, corr_boost=0.15),
    "recovery": dict(mu_scale=1.3, mu_shift=0.06, vol_scale=1.15, corr_boost=0.05),
}


def _regime_schedule(n_hist: int, sim_dates: pd.DatetimeIndex) -> list[str]:
    months = (sim_dates.year - sim_dates[0].year) * 12 + (sim_dates.month - sim_dates[0].month)
    sched = ["normal"] * n_hist
    for m in months:
        if m < 8:
            sched.append("bull")
        elif m < 11:
            sched.append("crisis")
        else:
            sched.append("recovery")
    return sched


def generate_market(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed + 1)
    sim_start = pd.Timestamp(SIM_START)
    sim_end = sim_start + pd.DateOffset(months=SIM_MONTHS) - pd.Timedelta(days=1)
    sim_dates = pd.bdate_range(sim_start, sim_end)
    hist_dates = pd.bdate_range(end=sim_start - pd.Timedelta(days=1), periods=HISTORY_DAYS)
    dates = hist_dates.append(sim_dates)
    regimes = _regime_schedule(len(hist_dates), sim_dates)

    base_corr = _base_correlation()
    mu = np.array([UNIVERSE[s].annual_mu for s in SYMBOLS])
    vol = np.array([UNIVERSE[s].annual_vol for s in SYMBOLS])
    growth = np.array([UNIVERSE[s].is_growth for s in SYMBOLS], dtype=float)
    # Safe havens rally in a crisis; growth assets sell off.
    haven = np.array([1.0 if s in ("GOV_BOND", "GOLD") else 0.0 for s in SYMBOLS])

    chol = {}
    for name, r in REGIMES.items():
        c = base_corr.copy()
        if r["corr_boost"]:
            g = np.outer(growth, growth).astype(bool) & ~np.eye(len(SYMBOLS), dtype=bool)
            c[g] = np.clip(c[g] + r["corr_boost"], -0.95, 0.95)
            c = _nearest_psd(c)
        chol[name] = np.linalg.cholesky(c)

    dt = 1.0 / TRADING_DAYS_PER_YEAR
    log_ret = np.empty((len(dates), len(SYMBOLS)))
    for t, name in enumerate(regimes):
        r = REGIMES[name]
        mu_t = mu * r["mu_scale"] + r["mu_shift"] * growth * (1 + (vol / 0.2 - 1) * 0.5)
        if name == "crisis":
            mu_t = mu_t + haven * 0.12
        vol_t = vol * (r["vol_scale"] if name != "crisis" else np.where(haven > 0, 1.3, r["vol_scale"]))
        z = chol[name] @ rng.standard_normal(len(SYMBOLS))
        log_ret[t] = (mu_t - 0.5 * vol_t**2) * dt + vol_t * np.sqrt(dt) * z
    log_ret[0] = 0.0

    # Moment matching: remove sampling noise from each regime's *drift* (keeping its
    # volatility and correlation) so the scenario narrative is the same for every seed.
    regimes_arr = np.array(regimes)
    for name in REGIMES:
        mask = regimes_arr == name
        if mask.any():
            r = REGIMES[name]
            mu_t = mu * r["mu_scale"] + r["mu_shift"] * growth * (1 + (vol / 0.2 - 1) * 0.5)
            if name == "crisis":
                mu_t = mu_t + haven * 0.12
            vol_t = vol * (r["vol_scale"] if name != "crisis" else np.where(haven > 0, 1.3, r["vol_scale"]))
            target = (mu_t - 0.5 * vol_t**2) * dt
            log_ret[mask] += target - log_ret[mask].mean(axis=0)
    log_ret[0] = 0.0
    prices = 100.0 * np.exp(np.cumsum(log_ret, axis=0))

    market = pd.DataFrame(np.round(prices, 6), index=dates, columns=SYMBOLS)
    market.index.name = "date"
    regime_df = pd.DataFrame({"regime": regimes}, index=dates)
    regime_df.index.name = "date"
    return market, regime_df


def write_all(seed: int = SEED) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    generate_clients(seed=seed).to_csv(CLIENTS_CSV, index=False)
    market, regimes = generate_market(seed=seed)
    market.to_csv(MARKET_CSV)
    regimes.to_csv(REGIMES_CSV)


if __name__ == "__main__":
    write_all()
    print(f"wrote {CLIENTS_CSV}, {MARKET_CSV}, {REGIMES_CSV}")
