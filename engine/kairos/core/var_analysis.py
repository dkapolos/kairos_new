"""Econometric analysis on ANY workbook variable (or pair), per sector.

One variable  → descriptives, per-country CAGR, trend, ADF stationarity.
Two variables → pooled & growth correlations, fixed-effects panel elasticity
                (log-log, country-demeaned), Granger causality both ways on the
                EU aggregate.
Honest by construction: reports n, flags short samples, never extrapolates.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..data.variables import load_variable, describe_variable


def _clean(x: float | None) -> float | None:
    """None out NaN/Inf so it never lands in a formatted sentence as the
    literal string "nan" (np.corrcoef/np.polyfit return NaN for degenerate
    inputs like a zero-variance variable — a real, if rare, occurrence for
    some workbook variable pairs)."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _adf_pvalue(series: pd.Series) -> float | None:
    try:
        from statsmodels.tsa.stattools import adfuller
        s = series.dropna()
        if len(s) < 10:
            return None
        return float(adfuller(s, autolag="AIC")[1])
    except Exception:  # noqa: BLE001
        return None


def _single(var: str, df: pd.DataFrame) -> dict:
    piv = df.pivot_table(index="year", columns="country", values="value").sort_index()
    last = piv.dropna(how="all").iloc[-1].dropna().sort_values(ascending=False)
    first_yr, last_yr = int(piv.index.min()), int(piv.index.max())
    yrs = max(last_yr - first_yr, 1)
    cagr = ((piv.iloc[-1] / piv.iloc[0]) ** (1 / yrs) - 1).replace(
        [np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
    eu = piv.mean(axis=1)
    adf_p = _clean(_adf_pvalue(eu))
    eu_trend_cagr = _clean((eu.iloc[-1] / eu.iloc[0]) ** (1 / yrs) - 1)
    return {
        "variable": var, "description": describe_variable(var),
        "years": f"{first_yr}-{last_yr}", "n_countries": int(piv.shape[1]),
        "latest_top5": {k: round(float(v), 2) for k, v in last.head(5).items()},
        "latest_bottom5": {k: round(float(v), 2) for k, v in last.tail(5).items()},
        "cagr_top5": {k: round(float(v), 4) for k, v in cagr.head(5).items()},
        "cagr_bottom5": {k: round(float(v), 4) for k, v in cagr.tail(5).items()},
        "eu_trend_cagr": round(eu_trend_cagr, 4) if eu_trend_cagr is not None else None,
        "adf_pvalue_eu": round(adf_p, 4) if adf_p is not None else None,
        "stationary": (adf_p < 0.05) if adf_p is not None else None,
    }


def _pair(v1: str, d1: pd.DataFrame, v2: str, d2: pd.DataFrame) -> dict:
    m = d1.merge(d2, on=["country", "year"], suffixes=("_1", "_2")).dropna()
    if len(m) < 30:
        return {"error": f"only {len(m)} overlapping observations"}
    # pooled level & growth correlations. np.corrcoef/np.polyfit return NaN for
    # a zero-variance input (a constant variable over the merged sample) —
    # _clean() catches that so a NaN never lands in the answer text as the
    # literal string "nan".
    lvl_corr = _clean(float(np.corrcoef(m["value_1"], m["value_2"])[0, 1]))
    g = m.sort_values(["country", "year"]).groupby("country")[["value_1", "value_2"]].pct_change()
    g = g.replace([np.inf, -np.inf], np.nan).dropna()
    gr_corr = _clean(float(np.corrcoef(g["value_1"], g["value_2"])[0, 1])) if len(g) > 20 else None
    # fixed-effects log-log elasticity (country-demeaned OLS)
    pos = m[(m["value_1"] > 0) & (m["value_2"] > 0)].copy()
    pos["ly"], pos["lx"] = np.log(pos["value_1"]), np.log(pos["value_2"])
    pos["ly_d"] = pos["ly"] - pos.groupby("country")["ly"].transform("mean")
    pos["lx_d"] = pos["lx"] - pos.groupby("country")["lx"].transform("mean")
    beta = _clean(float(np.polyfit(pos["lx_d"], pos["ly_d"], 1)[0])) if len(pos) > 30 else None
    r2 = (_clean(float(np.corrcoef(pos["lx_d"], pos["ly_d"])[0, 1] ** 2))
          if len(pos) > 30 else None)
    # Granger on EU aggregates (both directions)
    granger = {}
    try:
        from statsmodels.tsa.stattools import grangercausalitytests
        eu = (m.groupby("year")[["value_1", "value_2"]].mean()
                .pct_change().dropna())
        if len(eu) >= 12:
            for a, label in ((["value_2", "value_1"], f"{v1}→{v2}"),
                             (["value_1", "value_2"], f"{v2}→{v1}")):
                res = grangercausalitytests(eu[a], maxlag=2, verbose=False)
                p = min(res[l][0]["ssr_ftest"][1] for l in res)
                granger[label] = round(float(p), 4)
    except Exception:  # noqa: BLE001
        pass
    return {
        "pair": f"{v1} vs {v2}",
        "descriptions": {v1: describe_variable(v1), v2: describe_variable(v2)},
        "n_obs": int(len(m)), "n_countries": int(m["country"].nunique()),
        "years": f"{int(m['year'].min())}-{int(m['year'].max())}",
        "n_loglog": int(len(pos)),                 # the elasticity leaves out values that are not positive
        "level_correlation": round(lvl_corr, 3) if lvl_corr is not None else None,
        "growth_correlation": round(gr_corr, 3) if gr_corr is not None else None,
        "fe_loglog_elasticity": round(beta, 3) if beta is not None else None,
        "fe_within_r2": round(r2, 3) if r2 is not None else None,
        "granger_pvalues": granger,
        "note": ("Elasticity: % change in the first variable per 1% change in the "
                 "second, within-country (fixed effects). Granger on EU-aggregate "
                 "growth, max lag 2 — predictive precedence, not proof of causality."),
    }


def analyze_variables(variables: list[str], sector: str = "C") -> dict:
    """Entry point: one variable → profile; two → relationship analysis."""
    if not variables:
        from ..data.variables import list_variables
        return {"error": "no variable specified",
                "available": list_variables()}
    loaded = []
    for v in variables[:2]:
        df = load_variable(v, sector)
        if df is None or df.empty:
            return {"error": f"variable '{v}' not found for sector {sector}"}
        loaded.append((v, df))
    if len(loaded) == 1:
        out = _single(*loaded[0])
    else:
        out = _pair(loaded[0][0], loaded[0][1], loaded[1][0], loaded[1][1])
        if "error" not in out:
            out["profiles"] = {v: _single(v, d) for v, d in loaded}
    out["sector"] = sector
    return out
