"""Convergence test — is fast recovery just catch-up growth, not institutions?

The recovery results showed DME (Eastern Europe) recovering fastest — opposite to
VoC theory. The obvious non-institutional explanation is CONVERGENCE: poorer
economies grow faster structurally (lower base, capital inflows, flexible labour),
so they regain their pre-crisis peak sooner, mechanically.

Test: regress recovery speed on log initial GDP per capita (PPP, year 2000, World
Bank NY.GDP.PCAP.PP.KD) and run a horse race against VoC:

    r2_gdp        log(GDPpc_2000) alone
    r2_voc        VoC dummies alone
    delta_r2_voc  what VoC adds ON TOP of GDPpc (≈0 → institutions add nothing)

If r2_gdp > r2_voc and delta_r2_voc ≈ 0, the honest conclusion is
"convergence, not institutions, explains recovery speed".
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .live_cache import cached_fetch

GDP_INDICATOR = "NY.GDP.PCAP.PP.KD"          # GDP per capita, PPP, constant intl $
ISO3 = ["AUT", "BEL", "BGR", "CZE", "DEU", "DNK", "EST", "GRC", "ESP", "FIN",
        "FRA", "HRV", "HUN", "ITA", "LTU", "LVA", "NLD", "POL", "PRT", "ROU",
        "SWE", "SVN", "SVK"]


@cached_fetch()
def fetch_gdp_per_capita(year: int = 2000) -> pd.Series | None:
    """Initial GDP per capita (PPP) per country from the World Bank API."""
    import requests
    url = (f"https://api.worldbank.org/v2/country/all/indicator/{GDP_INDICATOR}"
           f"?date={year}&format=json&per_page=500")
    try:
        data = requests.get(url, timeout=30).json()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, list) or len(data) < 2 or not data[1]:
        return None
    vals = {}
    for row in data[1]:
        iso = row.get("countryiso3code") or ""
        v = row.get("value")
        if iso in ISO3 and v is not None:
            try:
                vals[iso] = float(v)
            except (TypeError, ValueError):
                pass
    return pd.Series(vals, name="gdp_pc") if vals else None


def convergence_test(sector: str = "C", base_year: int = 2000) -> dict:
    """Horse race: initial GDP per capita vs VoC institutions for recovery speed."""
    from sklearn.linear_model import LinearRegression
    from .quarterly_resilience import quarterly_recovery
    from ..data.loader import VOC

    q = quarterly_recovery(sector)
    if "error" in q:
        return q
    res = pd.DataFrame(q["table"])[["country", "recovery_score", "mean_recovery_q"]]
    gdp = fetch_gdp_per_capita(base_year)
    if gdp is None:
        return {"error": "World Bank GDP fetch failed — needs internet.",
                "tried": GDP_INDICATOR, "sector": sector}
    d = res.merge(gdp.rename_axis("country").reset_index(), on="country").dropna()
    if len(d) < 10:
        return {"error": "too few merged cells", "sector": sector}
    d["log_gdp"] = np.log(d["gdp_pc"])
    d["voc"] = d["country"].map(lambda c: VOC.get(c, "MME"))

    y = d["recovery_score"].to_numpy(float)
    Xg = d[["log_gdp"]].to_numpy(float)
    Xv = pd.get_dummies(d["voc"]).to_numpy(float)
    Xgv = np.column_stack([Xg, Xv])

    r2_gdp = LinearRegression().fit(Xg, y).score(Xg, y)
    r2_voc = LinearRegression().fit(Xv, y).score(Xv, y)
    r2_both = LinearRegression().fit(Xgv, y).score(Xgv, y)
    corr = float(np.corrcoef(d["log_gdp"], y)[0, 1])

    # bootstrap CI on r2_gdp
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(LinearRegression().fit(Xg[idx], y[idx]).score(Xg[idx], y[idx]))

    delta_voc = max(0.0, r2_both - r2_gdp)
    direction = ("poorer (lower initial GDP/capita) → FASTER recovery — consistent "
                 "with convergence/catch-up" if corr < -0.1 else
                 "richer → faster recovery" if corr > 0.1 else "no clear link")
    winner = ("convergence (GDP per capita) beats institutions"
              if r2_gdp > r2_voc and delta_voc < 0.05 else
              "institutions add signal beyond convergence"
              if delta_voc >= 0.05 else "neither explains much")
    return {"sector": sector, "base_year": base_year, "n_cells": int(len(d)),
            "r2_gdp": round(float(r2_gdp), 3),
            "r2_gdp_ci_low": round(float(np.quantile(boots, 0.025)), 3) if boots else None,
            "r2_gdp_ci_high": round(float(np.quantile(boots, 0.975)), 3) if boots else None,
            "r2_voc": round(float(r2_voc), 3),
            "r2_both": round(float(r2_both), 3),
            "delta_r2_voc_beyond_gdp": round(float(delta_voc), 3),
            "gdp_corr": round(corr, 3),
            "direction": direction, "verdict": winner,
            "table": d[["country", "voc", "gdp_pc", "mean_recovery_q",
                        "recovery_score"]].round(2).to_dict("records")}
