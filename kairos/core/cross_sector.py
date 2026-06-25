"""Cross-sector spillover analysis (thesis Ch. 3.B).

Computes, for ANY set of sectors the user asks about (not just M→J→K→C):
  - a cross-sector correlation matrix of log VA_Q (pooled across countries), and
  - pairwise Granger causality (does sector A's productivity help predict B's?),
  - OLS spillover elasticities  lnVA_target ~ lnVA_source  (+ per-VoC if asked).

It reads each requested sector's panel via the loader's sheet-per-sector reader,
aligns them on (country, year), and works on the common sample.
"""
from __future__ import annotations
import warnings
import itertools
import numpy as np
import pandas as pd

from ..data.loader import load_panel

warnings.filterwarnings("ignore")


def _safe_log(x):
    return np.log(np.clip(x, 1e-6, None))


def _sector_va(sector: str) -> pd.DataFrame:
    """Return a (country, year, lnVA) frame for one sector."""
    p = load_panel(sector=sector)
    p = p[["country", "year", "VA_Q", "voc"]].copy()
    p["lnVA"] = _safe_log(p["VA_Q"])
    p = p.rename(columns={"lnVA": f"lnVA_{sector}"})
    return p[["country", "year", "voc", f"lnVA_{sector}"]]


def _aligned(sectors: list[str]) -> pd.DataFrame:
    """Merge sectors on (country, year); keep the common sample."""
    base = None
    for sec in sectors:
        f = _sector_va(sec)
        keep = ["country", "year", f"lnVA_{sec}"] + (["voc"] if base is None else [])
        f = f[keep]
        base = f if base is None else base.merge(f, on=["country", "year"], how="inner")
    return base.dropna()


def correlation_matrix(sectors: list[str]) -> dict:
    df = _aligned(sectors)
    cols = [f"lnVA_{s}" for s in sectors]
    corr = df[cols].corr()
    corr.index = sectors; corr.columns = sectors
    return {"sectors": sectors, "n_obs": int(len(df)),
            "matrix": {a: {b: round(float(corr.loc[a, b]), 3) for b in sectors}
                       for a in sectors}}


def granger_pairwise(sectors: list[str], maxlag: int = 2) -> list[dict]:
    """For each ordered pair (A→B), test whether A Granger-causes B (panel-pooled,
    using first differences). Returns the min p-value across lags."""
    from statsmodels.tsa.stattools import grangercausalitytests
    df = _aligned(sectors).sort_values(["country", "year"])
    results = []
    for a, b in itertools.permutations(sectors, 2):
        # build stacked first-differsenced series across countries
        rows = []
        for _, sub in df.groupby("country"):
            da = np.diff(sub[f"lnVA_{a}"].to_numpy())
            db = np.diff(sub[f"lnVA_{b}"].to_numpy())
            if len(da) > maxlag + 2:
                rows.append(np.column_stack([db, da]))  # [target, source]
        if not rows:
            continue
        data = np.vstack(rows)
        try:
            res = grangercausalitytests(data, maxlag=maxlag, verbose=False)
            pvals = [res[l][0]["ssr_ftest"][1] for l in range(1, maxlag + 1)]
            pmin = float(min(pvals))
            results.append({"cause": a, "effect": b, "p_value": round(pmin, 4),
                            "significant": bool(pmin < 0.05)})
        except Exception:  # noqa: BLE001
            continue
    return results


def spillover_elasticities(sectors: list[str], target: str | None = None) -> dict:
    """OLS spillover: lnVA_target ~ sum(lnVA_source) for the chosen target sector.
    If target is None, use the last sector. Also reports per-VoC betas."""
    import statsmodels.formula.api as smf
    df = _aligned(sectors).copy()
    target = target or sectors[-1]
    sources = [s for s in sectors if s != target]
    if not sources:
        return {"error": "need >=2 sectors"}
    # rename to safe formula tokens
    ren = {f"lnVA_{s}": f"v_{s}" for s in sectors}
    df = df.rename(columns=ren)
    formula = f"v_{target} ~ " + " + ".join(f"v_{s}" for s in sources)

    def fit(sub):
        m = smf.ols(formula, data=sub).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        return {"n": int(m.nobs), "r2": round(float(m.rsquared), 3),
                "betas": {s: round(float(m.params.get(f"v_{s}", np.nan)), 3) for s in sources},
                "p": {s: round(float(m.pvalues.get(f"v_{s}", np.nan)), 4) for s in sources}}

    out = {"target": target, "sources": sources, "overall": fit(df)}
    for voc in ["CME", "MME", "DME"]:
        sub = df[df["voc"] == voc]
        if len(sub) > 15:
            out[voc] = fit(sub)
    return out


def cross_sector_analysis(sectors: list[str], target: str | None = None) -> dict:
    """Full cross-sector report for the requested sectors."""
    sectors = [s.upper() for s in sectors]
    if len(sectors) < 2:
        return {"error": "cross-sector analysis needs at least 2 sectors"}
    return {
        "sectors": sectors,
        "correlation": correlation_matrix(sectors),
        "granger": granger_pairwise(sectors),
        "spillover": spillover_elasticities(sectors, target),
    }
