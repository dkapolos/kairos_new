"""Real forecasting (Agent 3).

Replaces the proxy "multiply nowcast by 4" with an actual time-series forecast
of ln(VA_Q) growth per country, then conditions it on the nowcast crisis signal.

Method per country:
  1. Fit an AR(p) on Δln(VA_Q) (statsmodels AutoReg), choosing p by AIC up to 3.
  2. Forecast h steps ahead; aggregate to an annualized growth figure.
  3. Apply a crisis haircut from the nowcast crisis probability (the foresight
     overlay): expected growth is reduced when crisis_prob is high.

Falls back to a simple historical-mean drift if a series is too short to fit.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _safe_log(x):
    return np.log(np.clip(x, 1e-6, None))


def _ar_forecast(dlog: np.ndarray, h: int = 4) -> float:
    """Return the mean forecast growth over h steps from an AR model."""
    from statsmodels.tsa.ar_model import AutoReg
    series = dlog[~np.isnan(dlog)]
    if len(series) < 8:
        return float(np.nanmean(series)) if len(series) else 0.0
    best_p, best_aic, best_res = 1, np.inf, None
    for p in range(1, 4):
        try:
            res = AutoReg(series, lags=p, old_names=False).fit()
            if res.aic < best_aic:
                best_aic, best_p, best_res = res.aic, p, res
        except Exception:  # noqa: BLE001
            continue
    if best_res is None:
        return float(np.nanmean(series))
    fc = best_res.forecast(steps=h)
    return float(np.mean(fc))


def forecast_panel(panel_ts: pd.DataFrame, nowcast: dict | None = None,
                   horizon_years: int = 1) -> dict:
    """Per-country annualized VA_Q growth forecast with crisis overlay.

    panel_ts: long panel (country, year, VA_Q, ...).
    nowcast:  the Agent 1.5 nowcast dict (uses per-cell crisis_prob).
    """
    crisis_prob = (nowcast or {}).get("crisis_prob", {})
    out = {}
    for c, sub in panel_ts.sort_values("year").groupby("country"):
        dlog = _safe_log(sub["VA_Q"].to_numpy())
        dlog = np.diff(dlog)                      # Δln ≈ ANNUAL growth rate (panel_ts is
                                                    # one row per country-YEAR; VA_Q's "_Q"
                                                    # suffix means chain-linked volume, not
                                                    # quarterly — see data/variables.py)
        base_growth = _ar_forecast(dlog, h=4 * max(1, horizon_years))  # mean of the next horizon_years' growth
        annual = base_growth                      # already annual — no compounding needed
        cp = float(crisis_prob.get(c, 0.0))
        # crisis overlay: haircut up to 12 pp at crisis_prob = 1
        adjusted = annual - 0.12 * cp
        out[c] = {
            "base_annual_growth": round(float(annual), 4),
            "crisis_prob": round(cp, 3),
            "adjusted_growth": round(float(np.clip(adjusted, -0.6, 0.4)), 4),
        }
    return out
