"""Continuous institutional test — WGI governance indicators vs crisis resilience.

The 3-way VoC typology (CME/MME/DME) is coarse and didn't survive the larger
quarterly sample. Here we test richer, CONTINUOUS institutional measures from the
World Bank Worldwide Governance Indicators (WGI), fetched live:

  GOV_WGI_RL.EST  Rule of Law
  GOV_WGI_GE.EST  Government Effectiveness
  GOV_WGI_RQ.EST  Regulatory Quality
  GOV_WGI_CC.EST  Control of Corruption
  GOV_WGI_VA.EST  Voice & Accountability
  GOV_WGI_PV.EST  Political Stability
(World Bank source id 3 — the bare "RL.EST"-style codes under source 75 were
retired; see the WGI dict below.)

And — crucially — we separate two outcomes the VoC literature conflates:
  * drawdown  (depth of the fall)         — severity of the shock
  * recovery  (quarters back to pre-peak) — the resilience VoC really predicts

If governance explains recovery speed even when it doesn't explain drawdown depth,
that's a more honest and defensible version of the institutional story.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .live_cache import cached_fetch

WGI = {
    # World Bank reorganized their source catalog: source=75 used to be
    # "Worldwide Governance Indicators" but now points to an unrelated "ESG
    # Data" source, and the bare "RL.EST"-style indicator codes were retired
    # in favour of "GOV_WGI_"-prefixed ones under the new source=3. Verified
    # live against api.worldbank.org — the old codes/source now 404 (or return
    # "Invalid value"/"indicator not found") for every single indicator.
    "GOV_WGI_RL.EST": "rule_of_law",
    "GOV_WGI_GE.EST": "govt_effectiveness",
    "GOV_WGI_RQ.EST": "regulatory_quality",
    "GOV_WGI_CC.EST": "control_of_corruption",
    "GOV_WGI_VA.EST": "voice_accountability",
    "GOV_WGI_PV.EST": "political_stability",
}
WGI_SOURCE = 3  # "Worldwide Governance Indicators" (was 75, now repurposed)

# our ISO3 -> World Bank ISO3 (same for EU, but keep a hook)
ISO3 = ["AUT", "BEL", "BGR", "CZE", "DEU", "DNK", "EST", "GRC", "ESP", "FIN",
        "FRA", "HRV", "HUN", "ITA", "LTU", "LVA", "NLD", "POL", "PRT", "ROU",
        "SWE", "SVN", "SVK"]


@cached_fetch()
def fetch_wgi(year: int = 2019) -> pd.DataFrame | None:
    """Fetch the 6 WGI governance estimates for EU countries for a given year
    from the World Bank API. Returns [country, <6 indicators>] or None."""
    import requests
    out = {}
    for code, name in WGI.items():
        vals = {}
        urls = [
            f"https://api.worldbank.org/v2/country/all/indicator/{code}"
            f"?date={year}&format=json&per_page=500&source={WGI_SOURCE}",
            f"https://api.worldbank.org/v2/country/all/indicator/{code}"
            f"?date={year}&format=json&per_page=500",
        ]
        for url in urls:
            try:
                r = requests.get(url, timeout=30)
                data = r.json()
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(data, list) or len(data) < 2 or not data[1]:
                continue
            for row in data[1]:
                iso = row.get("countryiso3code") or ""
                v = row.get("value")
                if iso in ISO3 and v is not None:
                    try:
                        vals[iso] = float(v)
                    except (TypeError, ValueError):
                        pass
            if vals:
                break
        if vals:
            out[name] = vals
    if not out:
        return None
    df = pd.DataFrame(out)
    df.index.name = "country"
    return df.reset_index()


def governance_resilience(sector: str = "K", year: int = 2019) -> dict:
    """Regress quarterly crisis resilience on CONTINUOUS WGI governance indicators
    (and a PCA 'governance quality' index), reporting R² + bootstrap CI. Compares
    against the coarse VoC R² so you can see whether richer institutions explain
    more."""
    from sklearn.linear_model import LinearRegression
    from sklearn.decomposition import PCA
    from .quarterly_resilience import quarterly_resilience

    qr = quarterly_resilience(sector)
    if "error" in qr:
        return qr
    res = pd.DataFrame(qr["table"])[["country", "resilience_score", "mean_drawdown"]]
    wgi = fetch_wgi(year)
    if wgi is None:
        return {"error": "WGI fetch failed — World Bank API returned no rows. "
                "Check internet, or the indicator codes/source may have changed.",
                "sector": sector,
                "tried_url": f"https://api.worldbank.org/v2/country/all/indicator/"
                             f"GOV_WGI_RL.EST?date={year}&format=json&source={WGI_SOURCE}"}
    d = res.merge(wgi, on="country", how="inner").dropna()
    if len(d) < 10:
        return {"error": "too few merged cells", "sector": sector, "n": len(d)}
    feat = [c for c in WGI.values() if c in d.columns]
    X = d[feat].to_numpy(float)
    y = d["resilience_score"].to_numpy(float)
    # single governance-quality index (1st PC) for an interpretable coefficient
    pc = PCA(n_components=1).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-9)).ravel()
    r2_full = LinearRegression().fit(X, y).score(X, y)
    r2_pc = LinearRegression().fit(pc.reshape(-1, 1), y).score(pc.reshape(-1, 1), y)
    # correlation of governance index with resilience (sign tells direction)
    corr = float(np.corrcoef(pc, y)[0, 1])
    # bootstrap CI on the PC R²
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(LinearRegression().fit(pc[idx].reshape(-1, 1), y[idx])
                     .score(pc[idx].reshape(-1, 1), y[idx]))
    return {
        "sector": sector, "year": year, "n_cells": int(len(d)),
        "indicators": feat,
        "r2_all_six": round(float(r2_full), 3),
        "r2_governance_index": round(float(r2_pc), 3),
        "governance_index_corr": round(corr, 3),
        "r2_pc_ci_low": round(float(np.quantile(boots, 0.025)), 3) if boots else None,
        "r2_pc_ci_high": round(float(np.quantile(boots, 0.975)), 3) if boots else None,
        "direction": ("higher governance → more resilient" if corr > 0.1 else
                      "higher governance → LESS resilient" if corr < -0.1 else
                      "no clear direction"),
        "note": "Continuous WGI governance vs coarse VoC dummies; PC1 = overall "
                "governance quality. Sign of corr shows whether better institutions "
                "actually helped.",
    }


def governance_recovery(sector: str = "K", year: int = 2019) -> dict:
    """WGI governance index vs RECOVERY SPEED (not drawdown depth)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.decomposition import PCA
    from .quarterly_resilience import quarterly_recovery
    q = quarterly_recovery(sector)
    if "error" in q:
        return q
    res = pd.DataFrame(q["table"])[["country", "recovery_score", "mean_recovery_q"]]
    wgi = fetch_wgi(year)
    if wgi is None:
        return {"error": "WGI fetch failed", "sector": sector}
    d = res.merge(wgi, on="country", how="inner").dropna()
    if len(d) < 10:
        return {"error": "too few merged cells", "sector": sector}
    feat = [c for c in WGI.values() if c in d.columns]
    X = d[feat].to_numpy(float)
    y = d["recovery_score"].to_numpy(float)
    pc = PCA(n_components=1).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-9)).ravel()
    r2_pc = LinearRegression().fit(pc.reshape(-1, 1), y).score(pc.reshape(-1, 1), y)
    corr = float(np.corrcoef(pc, y)[0, 1])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(LinearRegression().fit(pc[idx].reshape(-1, 1), y[idx])
                     .score(pc[idx].reshape(-1, 1), y[idx]))
    return {"sector": sector, "year": year, "n_cells": int(len(d)),
            "r2_governance_index": round(float(r2_pc), 3),
            "r2_ci_low": round(float(np.quantile(boots, 0.025)), 3) if boots else None,
            "r2_ci_high": round(float(np.quantile(boots, 0.975)), 3) if boots else None,
            "governance_index_corr": round(corr, 3),
            "direction": ("better governance → faster recovery" if corr > 0.1 else
                          "better governance → SLOWER recovery" if corr < -0.1 else
                          "no clear direction")}
