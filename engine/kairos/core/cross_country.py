"""Cross-COUNTRY spillover analysis — EU productivity network (thesis Ch. 3.C).

The cross-sector module asks "does sector A spill into sector B within a country".
This module asks the network question the title promises: within ONE sector, does
one country's productivity lead another's across the EU?

The danger is spurious correlation from the common European cycle: every economy
rises and falls together, so raw lnVA correlations are ~0.99 for trend reasons,
not transmission. We neutralise this by DEMEANING each year across countries —
i.e. we work with each country's deviation from the EU average that year. A link
that survives demeaning is a genuine bilateral relationship, not the shared cycle.

Outputs, for a chosen sector and set of countries:
  - demeaned cross-country correlation matrix (level deviations + growth),
  - pairwise Granger causality on growth (does country A lead country B?),
  - a simple "network centrality": who leads the most others (out-degree of
    significant Granger links).
"""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from .cross_sector import _safe_log
from ..data.loader import load_panel


def _country_panel(sector: str, countries: list[str] | None) -> pd.DataFrame:
    """Wide (year x country) lnVA for one sector, EU-year-demeaned."""
    p = load_panel(sector=sector)[["country", "year", "VA_Q"]].copy()
    p["lnVA"] = _safe_log(p["VA_Q"])
    w = p.pivot_table(index="year", columns="country", values="lnVA").sort_index()
    if countries:
        cu = [c.upper() for c in countries]
        keep = [c for c in w.columns if c.upper() in cu
                or any(c.upper().startswith(x) for x in cu)]
        if len(keep) >= 2:
            w = w[keep]
    w = w.dropna(how="all").dropna(axis=1, thresh=int(0.7 * len(w)))
    # DEMEAN each year across countries: remove the common EU level that year
    demeaned = w.sub(w.mean(axis=1), axis=0)
    return demeaned


def news_sentiment_comovement(countries: list[str], min_months: int = 6) -> dict:
    """Correlation of monthly news sentiment between country pairs, from the
    persisted news_aggregator.py store — a much weaker-power, purely
    exploratory companion to the VA_Q Granger analysis above, not a
    replacement for it.

    Deliberately NOT Granger causality: LLM-tagged per-country article volume
    is far too sparse (most queries are sector/institution-scoped, not
    country-scoped — see news_aggregator.fetch_country_news_signal's
    docstring) to support a lag structure. Reporting plain correlation with
    an explicit sample size, and honestly listing which countries have no
    signal yet, keeps this from being dressed up as more rigorous than the
    data supports — same "honest None over a fabricated signal" convention
    used throughout nowcasting.py.
    """
    from .news_aggregator import fetch_country_news_signal
    series = {}
    for c in countries:
        s = fetch_country_news_signal(c, min_months=min_months)
        if s is not None:
            series[c.upper()] = s
    pairs = []
    for a, b in itertools.combinations(sorted(series.keys()), 2):
        joined = pd.concat([series[a], series[b]], axis=1, join="inner").dropna()
        if len(joined) < min_months:
            continue
        corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
        pairs.append({"a": a, "b": b, "corr": round(corr, 3), "n_months": int(len(joined))})
    pairs.sort(key=lambda p: abs(p["corr"]), reverse=True)
    missing = sorted(set(c.upper() for c in countries) - set(series.keys()))
    return {
        "countries_with_signal": sorted(series.keys()),
        "countries_missing": missing,
        "pairs": pairs,
        "note": (f"Correlational only (not Granger — too little text volume for a lag "
                f"structure); each pair needs >={min_months} overlapping months of "
                f"country-tagged news. Missing: {', '.join(missing) or 'none'}."),
    }


def cross_country_spillovers(sector: str = "C",
                             countries: list[str] | None = None,
                             maxlag: int = 2) -> dict:
    dm = _country_panel(sector, countries)
    if dm.shape[1] < 2 or len(dm) < 10:
        return {"error": "need >=2 countries with enough overlapping years",
                "sector": sector}
    cols = list(dm.columns)
    # correlation on demeaned levels and on growth (year-on-year diff of demeaned)
    lvl_corr = dm.corr().round(3)
    growth = dm.diff().dropna()
    gr_corr = growth.corr().round(3) if len(growth) > 6 else None

    # pairwise Granger on demeaned growth: does A lead B?
    links = []
    out_degree = {c: 0 for c in cols}
    try:
        from statsmodels.tsa.stattools import grangercausalitytests
        g = growth.dropna()
        for a, b in itertools.permutations(cols, 2):
            sub = g[[b, a]].dropna()                 # [target, source]
            if len(sub) < maxlag + 4:
                continue
            try:
                res = grangercausalitytests(sub.to_numpy(), maxlag=maxlag,
                                            verbose=False)
                # Bonferroni-correct for testing `maxlag` lag specifications
                # and reporting whichever comes out most significant — taking
                # the raw min p-value across lags without correction inflates
                # the false-positive rate for "significant" links.
                raw_pmin = min(res[l][0]["ssr_ftest"][1] for l in range(1, maxlag + 1))
                pmin = float(min(1.0, raw_pmin * maxlag))
            except Exception:  # noqa: BLE001
                continue
            sig = pmin < 0.05
            if sig:
                out_degree[a] += 1
            links.append({"cause": a, "effect": b, "p_value": round(pmin, 4),
                          "significant": bool(sig)})
    except Exception:  # noqa: BLE001
        pass

    leaders = sorted(out_degree.items(), key=lambda kv: kv[1], reverse=True)
    sig_links = [l for l in links if l["significant"]]
    # strongest demeaned bilateral correlations (off-diagonal)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append((a, b, float(lvl_corr.loc[a, b])))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    # news_sentiment_comovement() is a local-file read (news_aggregator's
    # persisted store), never a live call, but wrapped anyway so a fresh
    # install with no store yet (or one mid-refresh) can't take down the
    # real, VA_Q-based spillover result above.
    try:
        news_comovement = news_sentiment_comovement(cols)
    except Exception:  # noqa: BLE001
        news_comovement = {"countries_with_signal": [], "countries_missing": cols,
                           "pairs": [], "note": "unavailable"}

    return {
        "analysis": "cross_country", "sector": sector,
        "countries": cols, "n_years": int(len(dm)),
        "demeaned": True,
        "level_corr_matrix": lvl_corr.to_dict(),
        "growth_corr_matrix": gr_corr.to_dict() if gr_corr is not None else None,
        "_level_df": lvl_corr,
        "top_bilateral": [{"a": a, "b": b, "corr": round(c, 3)}
                          for a, b, c in pairs[:5]],
        "granger_links": sig_links,
        "n_significant_links": len(sig_links),
        "network_leaders": [{"country": c, "leads_n": n} for c, n in leaders if n > 0],
        "news_sentiment": news_comovement,
        "interpretation": (
            f"Cross-country spillovers in sector {sector} across {len(cols)} "
            f"countries, after removing the common EU trend each year. "
            + (f"Strongest demeaned co-movement: {pairs[0][0]}–{pairs[0][1]} "
               f"(r={pairs[0][2]:.2f}). " if pairs else "")
            + (f"Network leader (Granger-leads the most others): "
               f"{leaders[0][0]} (leads {leaders[0][1]}). " if leaders and leaders[0][1]
               else "No country significantly Granger-leads others after demeaning — "
               "co-movement is mostly the shared cycle. ")
            + "Demeaning guards against spurious links from the common European cycle."),
    }
