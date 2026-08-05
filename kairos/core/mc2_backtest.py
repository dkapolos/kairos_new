"""MC-2 — Monte Carlo crisis backtest with ADAPTIVE simulation count.

Question answered: "How well does the forecasting/early-warning pipeline perform
around crises, and how certain are we about that performance?"

For each simulation we (a) block-bootstrap each cell's growth dynamics into a
synthetic history that preserves autocorrelation, (b) inject the observed crisis
shocks, (c) walk-forward the light forecaster and the early-warning z-score,
refitting BOTH at every evaluated year using only data strictly before it — so
each of the 2009/2012/2020 crises is scored with a model that only ever saw its
own pre-crisis history, not one shared pre-2008 cutoff for all three — (d) score:

    rmse_crisis     forecast RMSE in crisis years
    rmse_calm       forecast RMSE in calm years
    detection_rate  share of crises flagged by the z-score early-warning rule
    fp_rate         share of calm years falsely flagged
    brier           calibration of the implied crisis probability

There is no magic number of simulations: Monte Carlo precision scales as 1/sqrt(N).
So instead of a fixed N, we run in batches and STOP when the standard error of the
key metrics falls below `tol` (default 0.002 ≈ ±0.4% at 95% confidence), up to
`max_sims`. The achieved precision is reported — that is the honest "best number".

Vectorised numpy; thousands of sims per batch, but the per-year walk-forward
refit means this now takes tens of seconds (not fractions of a second) at
max_sims — still fast enough for interactive use.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

CRISIS_YEARS = (2009, 2012, 2020)


def _panel_growth(sector: str) -> pd.DataFrame:
    """country x year growth matrix of real VA from the annual panel."""
    from ..data.loader import load_panel
    df = load_panel(sector=sector)
    va = df.pivot_table(index="year", columns="country", values="VA_Q")
    g = va.sort_index().pct_change()
    g = g.replace([np.inf, -np.inf], np.nan)
    return g.dropna(how="all")


def mc2_crisis_backtest(sector: str = "C", tol: float = 0.002,
                        max_sims: int = 20000, batch: int = 500,
                        seed: int = 0) -> dict:
    g = _panel_growth(sector)
    years = g.index.to_numpy()
    G = g.to_numpy(float)                       # (T, C)
    T, C = G.shape
    if T < 12:
        return {"error": "panel too short for MC-2"}
    crisis_mask = np.isin(years, CRISIS_YEARS)
    calm_mask = ~crisis_mask
    col_mean = np.nanmean(G, axis=0)
    Gf = np.where(np.isnan(G), col_mean, G)     # fill gaps with cell means

    # AR(1) per cell on the REAL data: rho, resid pool, shock sizes at crises
    rho = np.zeros(C); sig = np.zeros(C)
    resid = np.zeros((T - 1, C))
    for c in range(C):
        x = Gf[:, c]
        x0, x1 = x[:-1], x[1:]
        denom = float(np.dot(x0 - x0.mean(), x0 - x0.mean())) or 1e-9
        rho[c] = float(np.clip(np.dot(x0 - x0.mean(), x1 - x1.mean()) / denom, -0.95, 0.95))
        r = x1 - rho[c] * x0
        resid[:, c] = r - r.mean()
        sig[c] = max(float(r.std()), 1e-4)
    crisis_shock = np.nanmean(Gf[crisis_mask], axis=0) - np.nanmean(Gf[calm_mask], axis=0)

    rng = np.random.default_rng(seed)
    block = max(2, int(round((T - 1) ** (1 / 3))))
    # Minimum history before we trust an AR(1) refit / z-score normalization.
    # Below this floor there's too little pre-period data to fit anything
    # meaningful, so those early years are simply never evaluated (not
    # padded with a look-ahead-biased fit).
    t_min = min(8, T - 1)
    metrics = {k: [] for k in ("rmse_crisis", "rmse_calm", "detection_rate",
                               "fp_rate", "brier")}

    def batch_run(n: int) -> None:
        for _ in range(n):
            # circular block bootstrap of residuals -> synthetic path
            idx = []
            while len(idx) < T - 1:
                s0 = rng.integers(0, T - 1)
                idx.extend([(s0 + j) % (T - 1) for j in range(block)])
            e = resid[np.array(idx[:T - 1])]
            sim = np.empty_like(Gf)
            sim[0] = Gf[0]
            for t in range(1, T):
                sim[t] = rho * sim[t - 1] + e[t - 1]
            sim[crisis_mask] += crisis_shock     # inject crisis shocks

            # TRUE walk-forward: refit the AR(1) forecaster AND the z-score
            # early-warning normalization at EVERY evaluated year using only
            # data strictly before it (expanding window), instead of one
            # shared pre-2008 cutoff applied to all three crisis years. Each
            # of 2009/2012/2020 is now forecast/detected using a model fit
            # only on data that predates THAT crisis specifically — no
            # look-ahead anywhere in the loop, matching the module's own
            # "no look-ahead" claim for real.
            err = np.full((T, C), np.nan)
            z = np.full((T, C), np.nan)
            for t in range(t_min, T):
                tr = sim[:t]
                m0, m1 = tr[:-1], tr[1:]
                den = np.einsum("tc,tc->c", m0 - m0.mean(0), m0 - m0.mean(0)) + 1e-9
                rho_h = np.clip(np.einsum("tc,tc->c", m0 - m0.mean(0), m1 - m1.mean(0)) / den,
                                -0.95, 0.95)
                err[t] = sim[t] - rho_h * sim[t - 1]
                hist = sim[:t]
                z[t] = (sim[t] - hist.mean(0)) / (hist.std(0) + 1e-9)

            valid = ~np.isnan(err[:, 0])
            cm, km = crisis_mask & valid, calm_mask & valid
            metrics["rmse_crisis"].append(
                float(np.sqrt(np.nanmean(err[cm] ** 2))) if cm.any() else np.nan)
            metrics["rmse_calm"].append(
                float(np.sqrt(np.nanmean(err[km] ** 2))) if km.any() else np.nan)
            # early warning: z-score of growth vs EXPANDING pre-t history;
            # alert if z<-1.5 (>30% of cells deeply negative)
            z_safe = np.nan_to_num(z, nan=0.0)
            alert = ((z_safe < -1.5).mean(1) > 0.3) & valid
            metrics["detection_rate"].append(
                float(alert[cm].mean()) if cm.any() else np.nan)
            metrics["fp_rate"].append(
                float(alert[km].mean()) if km.any() else np.nan)
            # calibration: logistic-ish prob from mean z; Brier vs actual crisis flag
            p = 1 / (1 + np.exp(2.0 * z_safe.mean(1)))
            metrics["brier"].append(
                float(np.mean((p[valid] - crisis_mask[valid].astype(float)) ** 2))
                if valid.any() else np.nan)

    n_done = 0
    se = {k: np.inf for k in metrics}
    while n_done < max_sims:
        batch_run(batch)
        n_done += batch
        se = {k: float(np.nanstd(v) / np.sqrt(np.sum(~np.isnan(v))))
              for k, v in metrics.items()}
        if max(se["rmse_crisis"], se["detection_rate"], se["fp_rate"]) < tol:
            break

    def summ(v):
        a = np.array(v)
        return {"mean": round(float(np.nanmean(a)), 4), "sd": round(float(np.nanstd(a)), 4),
                "q05": round(float(np.nanquantile(a, 0.05)), 4),
                "q95": round(float(np.nanquantile(a, 0.95)), 4)}

    converged = max(se["rmse_crisis"], se["detection_rate"], se["fp_rate"]) < tol
    return {
        "sector": sector, "n_sims": int(n_done), "converged": bool(converged),
        "tolerance": tol,
        "achieved_se": {k: round(v, 5) for k, v in se.items()},
        "n_cells": int(C), "n_years": int(T), "crisis_years": list(CRISIS_YEARS),
        "metrics": {k: summ(v) for k, v in metrics.items()},
        "interpretation": (
            f"Across {n_done} simulations (MC standard error "
            f"{max(se['rmse_crisis'], se['detection_rate']):.4f} "
            f"{'< tol — converged' if converged else '— hit max_sims cap'}), "
            f"crisis-year RMSE is "
            f"{np.nanmean(metrics['rmse_crisis']) / max(np.nanmean(metrics['rmse_calm']), 1e-9):.1f}x "
            f"calm-year RMSE; early-warning detects "
            f"{np.nanmean(metrics['detection_rate']) * 100:.0f}% of crises with "
            f"{np.nanmean(metrics['fp_rate']) * 100:.0f}% false positives."),
    }
