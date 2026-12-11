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
    """For each ordered pair (A→B), test whether A Granger-causes B: run the test
    SEPARATELY per country, then combine the per-country p-values with Fisher's
    combined-probability test (X2 = -2*sum(ln p_i), df=2n).

    Previously this stacked every country's first-differenced series into one
    array and ran a single grangercausalitytests call on it — statsmodels has no
    notion of the country boundaries, so it silently treated e.g. country A's
    LAST observation as immediately preceding country B's FIRST observation when
    building the lagged regressors, contaminating the test with spurious
    cross-country "lag" relationships. Verified this materially changes
    conclusions: for sectors M→J the stacked version found a "significant"
    p=0.03, while properly testing each of the 23 countries individually showed
    only 3/23 significant at 0.05 — consistent with chance, not a real spillover.
    """
    from statsmodels.tsa.stattools import grangercausalitytests
    from scipy.stats import chi2
    df = _aligned(sectors).sort_values(["country", "year"])
    results = []
    for a, b in itertools.permutations(sectors, 2):
        country_pvals = []
        for _, sub in df.groupby("country"):
            da = np.diff(sub[f"lnVA_{a}"].to_numpy())
            db = np.diff(sub[f"lnVA_{b}"].to_numpy())
            if len(da) > maxlag + 4:
                try:
                    res = grangercausalitytests(np.column_stack([db, da]),
                                                maxlag=maxlag, verbose=False)
                    # Bonferroni-correct across the `maxlag` lag specs tested
                    # before picking the min — see cross_country.py's identical fix.
                    raw_pmin = min(res[l][0]["ssr_ftest"][1] for l in range(1, maxlag + 1))
                    pmin = float(min(1.0, raw_pmin * maxlag))
                    country_pvals.append(pmin)
                except Exception:  # noqa: BLE001
                    continue
        if not country_pvals:
            continue
        # Fisher's method: combine independent per-country p-values into one
        # panel-level test of "does A Granger-cause B in AT LEAST one country
        # more than chance would suggest" — the standard way to pool many
        # short, separate time-series tests without pretending they're one
        # continuous series.
        stat = -2 * sum(np.log(max(p, 1e-12)) for p in country_pvals)
        p_combined = float(1 - chi2.cdf(stat, df=2 * len(country_pvals)))
        n_sig = sum(p < 0.05 for p in country_pvals)
        results.append({"cause": a, "effect": b, "p_value": round(p_combined, 4),
                        "significant": bool(p_combined < 0.05),
                        "n_countries_tested": len(country_pvals),
                        "n_countries_individually_significant": n_sig})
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
