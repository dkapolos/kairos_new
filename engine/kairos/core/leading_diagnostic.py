"""Test which leading indicators actually LEAD crises (separation test per signal).

For each candidate indicator we build a crisis-direction signal and measure how
elevated it is in the 6 months BEFORE each known crisis vs calm months. Unlike
the production nowcast (which proved coincident), a true leading indicator should
show positive separation. We report per-indicator so you can see, empirically,
which ones to keep — rather than assuming.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .leading_indicators import LEADING_FETCHERS

CRISES = {"2008 GFC": "2008-09", "2020 COVID": "2020-03", "2022 Energy": "2022-02"}

# Every indicator currently in LEADING_FETCHERS is pro-cyclical (high = healthy
# economy), so needs negating to read "high = crisis". This is a real per-name
# lookup (not a blanket negate) so a future indicator with the OPPOSITE polarity
# (e.g. an already-inverted "recession probability" series, or unemployment,
# which is already high = bad) doesn't get silently flipped the wrong way with
# no warning — add it here explicitly rather than assuming.
# NewsSentiment (news_aggregator.fetch_news_signal) is also pro-cyclical: it's
# -1 (very negative for the economy) to +1 (very positive), so high = healthy
# same as the others.
_PRO_CYCLICAL = {"OECD_CLI", "yield_curve", "ESI", "NewsSentiment"}


def _crisis_direction(name: str, s: pd.Series) -> pd.Series:
    """Orient a raw indicator so that HIGHER = more crisis risk."""
    s = s.resample("ME").mean().dropna()
    z = (s - s.mean()) / (s.std() + 1e-9)
    if name not in _PRO_CYCLICAL:
        raise ValueError(f"'{name}' has no known crisis-direction polarity — add it "
                         f"to _PRO_CYCLICAL (if high=healthy) or handle it explicitly "
                         f"here (if it's already high=crisis) before using it.")
    return -z


def evaluate_indicator(name: str, s: pd.Series) -> dict:
    sig = _crisis_direction(name, s)
    # convert to a 0-1 probability via logistic for comparability
    prob = pd.Series(1 / (1 + np.exp(-sig)), index=sig.index)
    covered, pre_all, per = set(), [], []
    for cname, onset_str in CRISES.items():
        onset = pd.Timestamp(onset_str)
        pre = prob[(prob.index >= onset - pd.DateOffset(months=6)) & (prob.index < onset)]
        covered.update(pre.index)
        if pre.empty:
            per.append({"crisis": cname, "in_sample": False})
            continue
        pre_all.extend(pre.values.tolist())
        per.append({"crisis": cname, "in_sample": True,
                    "mean_before": round(float(pre.mean()), 3),
                    "max_before": round(float(pre.max()), 3)})
    calm = prob[~prob.index.isin(covered)]
    if not pre_all or len(calm) < 3:
        return {"indicator": name, "usable": False, "per_crisis": per}
    pre_mean, calm_mean = float(np.mean(pre_all)), float(calm.mean())
    sep = round((pre_mean - calm_mean) / (calm.std() + 1e-9), 2)
    verdict = ("LEADS (elevated pre-crisis)" if sep > 0.5 else
               "weak lead" if sep > 0.15 else
               "no lead" if sep > -0.15 else "INVERTED (lower pre-crisis)")
    return {"indicator": name, "usable": True,
            "n_months": int(len(prob)),
            "data_start": str(prob.index.min().date()),
            "data_end": str(prob.index.max().date()),
            "calm_mean": round(calm_mean, 3),
            "pre_crisis_mean": round(pre_mean, 3),
            "separation_sd": sep, "verdict": verdict, "per_crisis": per}


def _with_scope(r: dict, geography: str | None, sector: str | None) -> dict:
    """What one indicator's result is about: area, sector (None for an aggregate), sample and period. The area comes from the
    series itself; one that does not carry it stays None, and is reported as not stated."""
    if not r.get("usable"):
        return r
    return {**r, "scope": {"geography": geography, "sector": sector, "aggregation_level": "sector" if sector else "aggregate" if geography else None,
                           "months": r["n_months"], "period": [r["data_start"], r["data_end"]],
                           "crises": [p["crisis"] for p in r["per_crisis"] if p["in_sample"]]}}


def overall_scope(results: list[dict]) -> dict:
    """The scope of the whole diagnostic: "aggregate" when every usable indicator covers a group of countries, "sector" when each
    concerns a sector, "mixed" when both occur, None when one of them does not say."""
    scopes = [r.get("scope") or {} for r in results if r.get("usable")]
    levels = {s.get("aggregation_level") for s in scopes}
    return {"aggregation_level": None if not levels or None in levels else levels.pop() if len(levels) == 1 else "mixed",
            "geographies": list(dict.fromkeys(s["geography"] for s in scopes if s.get("geography"))),
            "sectors": list(dict.fromkeys(s["sector"] for s in scopes if s.get("sector")))}


GEO_EN = {"EU27_2020": "EU-27", "EA20": "euro area", "EA19": "euro area", "EA": "euro area", "G7": "G7 countries", "OECD": "OECD countries",
          "GBR": "United Kingdom", "USA": "United States"}
NO_SCOPE_EN = "scope not stated"


def scope_text(r: dict) -> str:
    """The scope of a finished diagnostic in English, from its record only. greek_text.leading_diagnostic says the same in Greek."""
    sc = r.get("scope") or {}
    areas = " and ".join(dict.fromkeys(GEO_EN.get(g, g) for g in sc.get("geographies") or []))
    secs = ", ".join(sc.get("sectors") or [])
    head = {"aggregate": f"Scope: groups of countries ({areas}), not a sector.", "sector": f"Scope: sector {secs}.",
            "mixed": f"Scope: some indicators cover groups of countries ({areas}) and others sector {secs}, as stated for each."}.get(
        sc.get("aggregation_level") or "", "Scope: the result does not state for every indicator which area or sector it covers.")
    return head


def indicator_scope(x: dict) -> str:
    sc = x.get("scope") or {}
    where = f"sector {sc['sector']}" if sc.get("sector") else GEO_EN.get(sc["geography"], sc["geography"]) if sc.get("geography") else NO_SCOPE_EN
    return where + (f", {sc['period'][0][:7]} to {sc['period'][1][:7]}, {sc['months']} months" if sc.get("period") and sc.get("months") else "")


def diagnose_leading(country_oecd: str = "EA20", geo_eurostat: str = "EU27_2020",
                     news_sector: str | None = "M") -> dict:
    """Fetch each leading indicator and test its predictive separation. The indicators are aggregates of countries, except the
    news sentiment, which is read for one sector: ``scope`` says which is which. With no ``news_sector`` it is left out."""
    results = []
    for name, fetch in LEADING_FETCHERS.items():
        try:
            if name == "OECD_CLI":
                s = fetch(country_oecd)
            elif name == "ESI":
                s = fetch(geo_eurostat)
            else:
                s = fetch()
        except Exception:  # noqa: BLE001
            s = None
        if s is None or len(s) < 12:
            results.append({"indicator": name, "usable": False,
                            "note": "not available / too short"})
            continue
        results.append(_with_scope(evaluate_indicator(name, s), getattr(s, "attrs", {}).get("geography"), None))

    # NewsSentiment (news_aggregator.py) is sector-scoped, not a single
    # EU-wide/OECD series like the fetchers above, so it doesn't fit
    # LEADING_FETCHERS' no-arg/single-geo-arg calling convention and is
    # fetched separately here. Same "honest None" contract as every other
    # fetcher: a fresh install (or one whose refresh_news.command hasn't run
    # long enough to accumulate 12 calendar months) just reports unusable
    # rather than fabricating a signal from a short/noisy series.
    try:
        from .news_aggregator import fetch_news_signal
        ns = fetch_news_signal(news_sector) if news_sector else None
    except Exception:  # noqa: BLE001
        ns = None
    if ns is None or len(ns) < 12:
        results.append({"indicator": "NewsSentiment", "usable": False,
                        "note": "not available / too short (needs >=12 months of "
                                "accumulated refresh_news.command history)"})
    else:
        results.append(_with_scope(evaluate_indicator("NewsSentiment", ns), None, news_sector))
    # rank usable indicators by separation
    usable = [r for r in results if r.get("usable")]
    usable.sort(key=lambda r: r.get("separation_sd", -9), reverse=True)
    best = usable[0] if usable else None
    return {"results": results, "scope": overall_scope(results),
            "best_indicator": best["indicator"] if best else None,
            "best_separation": best["separation_sd"] if best else None,
            "summary": ("At least one leading indicator separates pre-crisis from calm."
                        if best and best["separation_sd"] > 0.15
                        else "No fetched indicator shows a clear lead — try other sources.")}
