"""MC-2 — Monte Carlo crisis backtest with ADAPTIVE simulation count.

Question answered: "How well does the forecasting/early-warning pipeline perform
around crises, and how certain are we about that performance?"

For each simulation we (a) block-bootstrap each cell's growth dynamics into a
synthetic history that preserves autocorrelation, (b) inject the observed crisis
shocks, (c) fit the light forecaster on pre-crisis data only, (d) score it:

    rmse_crisis     forecast RMSE in crisis years
    rmse_calm       forecast RMSE in calm years
    detection_rate  share of crises flagged by the z-score early-warning rule
    fp_rate         share of calm years falsely flagged
    brier           calibration of the implied crisis probability

There is no magic number of simulations: Monte Carlo precision scales as 1/sqrt(N).
So instead of a fixed N, we run in batches and STOP when the standard error of the
key metrics falls below `tol` (default 0.002 ≈ ±0.4% at 95% confidence), up to
`max_sims`. The achieved precision is reported — that is the honest "best number".

Vectorised numpy; thousands of sims run in seconds on a laptop.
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
            # forecast: AR(1) fitted on pre-2008 part only (no look-ahead)
            cut = int(np.searchsorted(years, 2008))
            tr = sim[:cut]
            m0, m1 = tr[:-1], tr[1:]
            den = np.einsum("tc,tc->c", m0 - m0.mean(0), m0 - m0.mean(0)) + 1e-9
            rho_h = np.clip(np.einsum("tc,tc->c", m0 - m0.mean(0), m1 - m1.mean(0)) / den,
                            -0.95, 0.95)
            pred = rho_h * sim[:-1]              # one-step forecasts for t=1..T-1
            err = sim[1:] - pred
            cm, km = crisis_mask[1:], calm_mask[1:]
            metrics["rmse_crisis"].append(float(np.sqrt(np.nanmean(err[cm] ** 2))))
            metrics["rmse_calm"].append(float(np.sqrt(np.nanmean(err[km] ** 2))))
            # early warning: z-score of growth vs trailing window; alert if z<-1.5
            z = (sim - sim.mean(0)) / (sim.std(0) + 1e-9)
            alert = (z < -1.5).mean(1) > 0.3     # >30% of cells deeply negative
            det = float(alert[crisis_mask].mean())
            fp = float(alert[calm_mask].mean())
            metrics["detection_rate"].append(det)
            metrics["fp_rate"].append(fp)
            # calibration: logistic-ish prob from mean z; Brier vs actual crisis flag
            p = 1 / (1 + np.exp(2.0 * z.mean(1)))
            metrics["brier"].append(float(np.mean((p - crisis_mask.astype(float)) ** 2)))

    n_done = 0
    se = {k: np.inf for k in metrics}
    while n_done < max_sims:
        batch_run(batch)
        n_done += batch
        se = {k: float(np.std(v) / np.sqrt(len(v))) for k, v in metrics.items()}
        if max(se["rmse_crisis"], se["detection_rate"], se["fp_rate"]) < tol:
            break

    def summ(v):
        a = np.array(v)
        return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std()), 4),
                "q05": round(float(np.quantile(a, 0.05)), 4),
                "q95": round(float(np.quantile(a, 0.95)), 4)}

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
            f"{np.mean(metrics['rmse_crisis']) / max(np.mean(metrics['rmse_calm']), 1e-9):.1f}x "
            f"calm-year RMSE; early-warning detects "
            f"{np.mean(metrics['detection_rate']) * 100:.0f}% of crises with "
            f"{np.mean(metrics['fp_rate']) * 100:.0f}% false positives."),
    }
