"""Quarterly resilience — larger sample via quarterly data + more crisis episodes.

The annual EU KLEMS panel gives only 23 cells x 3 crises. Two upgrades here:

  1. Quarterly value added per NACE sector & country from Eurostat namq_10_a10
     (chain-linked volumes, calendar-adjusted) — ~4x the time resolution and a
     precise quarter-level drawdown around each crisis.
  2. A richer crisis set with quarter-dated troughs:
       2001 Dotcom, 2008-09 GFC, 2011-12 EuroDebt, 2020 COVID, 2022 Energy.

Quarterly drawdown = peak-to-trough fall in seasonally-comparable VA in the
window around each crisis. Resilience = 100 * (1 - normalized drawdown). This
yields cells x crises observations large enough for a more credible VoC test.

Live Eurostat only (no offline synthetic for this module — it's an evidence tool,
so if the fetch fails it says so rather than fabricating).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import eurostat_io
from .live_cache import cached_fetch

# NACE A*10 sector code in namq_10_a10 -> our sector letter
# Eurostat namq_10_a10 publishes the A*10 breakdown; single NACE letters map to
# their A*10 group (an approximation where the group aggregates several letters).
NACE_A10 = {
    "A": "A",
    "B": "B-E", "D": "B-E", "E": "B-E",
    "C": "C",            # Manufacturing (published separately)
    "F": "F",
    "G": "G-I", "H": "G-I", "I": "G-I",
    "J": "J",
    "K": "K",
    "L": "L",
    "M": "M_N", "N": "M_N",
    "O": "O-Q", "P": "O-Q", "Q": "O-Q",
    "R": "R-U", "S": "R-U", "U": "R-U",
}

# crisis episodes with quarter-dated troughs (quarter where activity bottomed)
CRISIS_QUARTERS = {
    "2001 Dotcom": "2001Q4",
    "2008 GFC": "2009Q1",
    "2012 EuroDebt": "2012Q4",
    "2020 COVID": "2020Q2",
    "2022 Energy": "2022Q4",
}

EUROSTAT_GEO = [
    "AT", "BE", "BG", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR",
    "HU", "IT", "LT", "LV", "NL", "PL", "PT", "RO", "SE", "SI", "SK",
]
GEO_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CZ": "CZE", "DE": "DEU", "DK": "DNK",
    "EE": "EST", "EL": "GRC", "ES": "ESP", "FI": "FIN", "FR": "FRA", "HR": "HRV",
    "HU": "HUN", "IT": "ITA", "LT": "LTU", "LV": "LVA", "NL": "NLD", "PL": "POL",
    "PT": "PRT", "RO": "ROU", "SE": "SWE", "SI": "SVN", "SK": "SVK",
}


@cached_fetch()
def fetch_quarterly_va(sector: str = "C") -> pd.DataFrame | None:
    """Quarterly gross value added (chain-linked volume, calendar-adjusted) per
    country for one sector, from Eurostat namq_10_a10. Returns a tidy frame
    [country, quarter(Timestamp), va] or None if unavailable."""
    try:
        import eurostat
    except Exception:  # noqa: BLE001
        return None
    nace = NACE_A10.get(sector, sector)
    try:
        # explicit timeout: the eurostat package defaults to 120s per call
        # when none is given, which would let one slow/unresponsive endpoint
        # stall this fetcher for minutes with no user-visible progress.
        df = eurostat_io.get_data_df(eurostat, "namq_10_a10")
    except Exception:  # noqa: BLE001
        return None
    if df is None or df.empty:
        return None

    def col(*pats):
        for p in pats:
            for c in df.columns:
                if p in str(c).lower():
                    return c
        return None
    nace_col = col("nace_r2")
    item_col = col("na_item")
    unit_col = col("unit")
    adj_col = col("s_adj")
    geo_col = col("geo")
    if not all([nace_col, item_col, unit_col, geo_col]):
        return None
    d = df.copy()
    d = d[d[nace_col].astype(str) == nace]
    d = d[d[item_col].astype(str) == "B1G"]               # gross value added
    # chain-linked volume only (consistent units across countries). Prefer the
    # most common CLV unit so every country is on the same basis.
    clv_units = [u for u in d[unit_col].astype(str).unique() if "CLV" in u]
    if not clv_units:
        return None
    # pick the single CLV unit with the widest country coverage
    best_unit = max(clv_units, key=lambda u: d[d[unit_col].astype(str) == u][geo_col].nunique())
    d = d[d[unit_col].astype(str) == best_unit]
    # seasonally+calendar adjusted if available, else one consistent adjustment
    if adj_col is not None:
        adj_vals = d[adj_col].astype(str).unique()
        pick = "SCA" if "SCA" in adj_vals else ("CA" if "CA" in adj_vals else adj_vals[0])
        d = d[d[adj_col].astype(str) == pick]
    d = d[d[geo_col].astype(str).isin(EUROSTAT_GEO)]
    if d.empty:
        return None
    time_cols = [c for c in d.columns if str(c)[:4].isdigit() and "Q" in str(c)]
    if not time_cols:
        return None
    long = d.melt(id_vars=[geo_col], value_vars=time_cols,
                  var_name="q", value_name="va").dropna(subset=["va"])
    long["country"] = long[geo_col].map(GEO_TO_ISO3)
    long = long.dropna(subset=["country"])
    long["quarter"] = pd.PeriodIndex(long["q"].str.replace("-", ""), freq="Q").to_timestamp()
    long["va"] = pd.to_numeric(long["va"], errors="coerce")
    long = long.dropna(subset=["va"])
    long = long[long["va"] > 0]                           # CLV volumes are positive
    # one row per country-quarter (guard against any residual duplicates)
    long = (long.sort_values(["country", "quarter"])
                .drop_duplicates(["country", "quarter"], keep="first"))
    return long[["country", "quarter", "va"]].sort_values(["country", "quarter"])


def _quarter_drawdown(g: pd.DataFrame, trough_q: str, pre: int = 4, post: int = 4) -> float | None:
    """Peak-to-trough fractional fall in VA in a window around the crisis quarter.

    Robust to bad inputs: requires strictly positive VA (chain-linked volumes are
    always > 0; zeros/negatives are missing-data artifacts), and the drawdown is
    bounded in [0, 1] by construction. Returns None if the window is unusable.
    """
    tp = pd.Period(trough_q, freq="Q")
    # Period-based arithmetic, NOT pd.offsets.QuarterBegin: QuarterBegin's default
    # anchor is the Mar/Jun/Sep/Dec grid, one+ months off the Jan/Apr/Jul/Oct grid
    # `g["quarter"]`/`tp` actually live on — it silently truncated the intended
    # window by up to a full quarter on each end (verified: for trough_q="2009Q1",
    # `t - QuarterBegin(4)` lands on 2008-03-01, not the intended 2008-01-01).
    window_start = (tp - pre).to_timestamp()
    window_end = (tp + post).to_timestamp()
    win = g[(g["quarter"] >= window_start) &
            (g["quarter"] <= window_end)].copy()
    win = win[win["va"] > 0]                          # drop zero/negative artifacts
    if len(win) < 3:
        return None
    win = win.sort_values("quarter")
    v = win["va"].to_numpy(float)
    # peak BEFORE each point (running max), then largest subsequent fractional drop
    peak = np.maximum.accumulate(v)
    drops = (peak - v) / peak                          # in [0,1) by construction
    dd = float(np.nanmax(drops))
    if not np.isfinite(dd) or dd < 0 or dd > 1:
        return None
    return dd


def quarterly_resilience(sector: str = "C") -> dict:
    """Per-cell resilience using quarterly data and the 5-crisis set. Returns a
    frame plus the cells x crises observation count (the sample-size upgrade)."""
    qdf = fetch_quarterly_va(sector)
    if qdf is None or qdf.empty:
        return {"error": "Eurostat quarterly data unavailable (need live fetch).",
                "sector": sector}
    rows = []
    n_obs = 0
    for country, g in qdf.groupby("country"):
        g = g.sort_values("quarter")
        dds = {}
        for cname, tq in CRISIS_QUARTERS.items():
            dd = _quarter_drawdown(g, tq)
            if dd is not None:
                dds[cname] = dd
                n_obs += 1
        if dds:
            mean_dd = float(np.mean(list(dds.values())))
            rows.append({"country": country, "n_crises": len(dds),
                         "mean_drawdown": round(mean_dd, 4), **{
                             f"dd_{k.split()[0]}": round(v, 4) for k, v in dds.items()}})
    if not rows:
        return {"error": "no usable cells", "sector": sector}
    res = pd.DataFrame(rows)
    # resilience 0-100 (lower drawdown = higher resilience)
    dmin, dmax = res["mean_drawdown"].min(), res["mean_drawdown"].max()
    res["resilience_score"] = (100 * (1 - (res["mean_drawdown"] - dmin) /
                                      (dmax - dmin + 1e-9))).round(1)
    res = res.sort_values("resilience_score", ascending=False)
    return {"sector": sector, "n_cells": int(len(res)),
            "n_crises": len(CRISIS_QUARTERS),
            "n_observations": int(n_obs),
            "crises": list(CRISIS_QUARTERS),
            "table": res.to_dict("records")}


def quarterly_voc_test(sector: str = "C") -> dict:
    """Institutional-resilience R² on the LARGER quarterly sample: regress each
    cell's resilience on its VoC type and report R² + bootstrap CI. More cells x
    crises observations than the annual version, so a more credible test."""
    from sklearn.linear_model import LinearRegression
    from ..data.loader import VOC
    q = quarterly_resilience(sector)
    if "error" in q:
        return q
    res = pd.DataFrame(q["table"])
    res["voc"] = res["country"].map(lambda c: VOC.get(c, "MME"))
    X = pd.get_dummies(res["voc"]).to_numpy(float)
    y = res["resilience_score"].to_numpy(float)
    m = LinearRegression().fit(X, y)
    r2 = float(m.score(X, y))
    # cross-sectional bootstrap CI on R²
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(LinearRegression().fit(X[idx], y[idx]).score(X[idx], y[idx]))
    by_voc = {v: round(float(res.loc[res["voc"] == v, "resilience_score"].mean()), 1)
              for v in res["voc"].unique()}
    return {"sector": sector, "n_cells": q["n_cells"],
            "n_observations": q["n_observations"],
            "n_crises": q["n_crises"], "crises": q["crises"],
            "r2": round(r2, 3),
            "r2_ci_low": round(float(np.quantile(boots, 0.025)), 3) if boots else None,
            "r2_ci_high": round(float(np.quantile(boots, 0.975)), 3) if boots else None,
            "resilience_by_voc": by_voc,
            "table": q["table"]}


# ----------------------------------------------------------------------
# Recovery speed — the outcome VoC theory actually predicts
# ----------------------------------------------------------------------
def _recovery_quarters(g: pd.DataFrame, trough_q: str, pre: int = 4,
                       post: int = 16) -> dict | None:
    """Quarters from the crisis quarter until VA regains its pre-crisis peak.

    pre_peak = max VA in the `pre` quarters strictly before the crisis quarter.
    Recovery time = first quarter >= crisis quarter where VA >= pre_peak.
    If not recovered within `post` quarters (or data ends), the observation is
    CENSORED at the observed horizon — reported, not hidden.
    """
    tp = pd.Period(trough_q, freq="Q")
    t = tp.to_timestamp()
    g = g[g["va"] > 0].sort_values("quarter")
    # Period-based arithmetic — see the identical note in _quarter_drawdown above.
    pre_win = g[(g["quarter"] >= (tp - pre).to_timestamp()) & (g["quarter"] < t)]
    post_win = g[(g["quarter"] >= t) & (g["quarter"] <= (tp + post).to_timestamp())]
    if len(pre_win) < 2 or len(post_win) < 3:
        return None
    pre_peak = float(pre_win["va"].max())
    rec = post_win[post_win["va"] >= pre_peak]
    horizon = (post_win["quarter"].iloc[-1].to_period("Q")
               - pd.Period(trough_q, freq="Q")).n
    if rec.empty:
        return {"quarters": float(horizon), "censored": True}
    dq = (rec["quarter"].iloc[0].to_period("Q") - pd.Period(trough_q, freq="Q")).n
    return {"quarters": float(max(dq, 0)), "censored": False}


def quarterly_recovery(sector: str = "C") -> dict:
    """Per-cell recovery speed across the 5 crises (quarters back to pre-peak)."""
    qdf = fetch_quarterly_va(sector)
    if qdf is None or qdf.empty:
        return {"error": "Eurostat quarterly data unavailable (need live fetch).",
                "sector": sector}
    rows, n_obs, n_cens = [], 0, 0
    for country, g in qdf.groupby("country"):
        recs, cens = {}, 0
        for cname, tq in CRISIS_QUARTERS.items():
            r = _recovery_quarters(g, tq)
            if r is None:
                continue
            recs[cname] = r["quarters"]
            cens += int(r["censored"])
            n_obs += 1
        if recs:
            n_cens += cens
            rows.append({"country": country, "n_crises": len(recs),
                         "n_censored": cens,
                         "mean_recovery_q": round(float(np.mean(list(recs.values()))), 2),
                         **{f"rec_{k.split()[0]}": v for k, v in recs.items()}})
    if not rows:
        return {"error": "no usable cells", "sector": sector}
    res = pd.DataFrame(rows)
    rmin, rmax = res["mean_recovery_q"].min(), res["mean_recovery_q"].max()
    res["recovery_score"] = (100 * (1 - (res["mean_recovery_q"] - rmin) /
                                    (rmax - rmin + 1e-9))).round(1)   # faster = higher
    res = res.sort_values("recovery_score", ascending=False)
    return {"sector": sector, "n_cells": int(len(res)),
            "n_observations": int(n_obs), "n_censored": int(n_cens),
            "censored_share": round(n_cens / max(n_obs, 1), 3),
            "crises": list(CRISIS_QUARTERS), "table": res.to_dict("records")}


def recovery_voc_test(sector: str = "C") -> dict:
    """Does VoC type explain RECOVERY SPEED (the outcome the theory predicts)?"""
    from sklearn.linear_model import LinearRegression
    from ..data.loader import VOC
    q = quarterly_recovery(sector)
    if "error" in q:
        return q
    res = pd.DataFrame(q["table"])
    res["voc"] = res["country"].map(lambda c: VOC.get(c, "MME"))
    X = pd.get_dummies(res["voc"]).to_numpy(float)
    y = res["recovery_score"].to_numpy(float)
    m = LinearRegression().fit(X, y)
    r2 = float(m.score(X, y))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(LinearRegression().fit(X[idx], y[idx]).score(X[idx], y[idx]))
    by_voc_score = {v: round(float(res.loc[res["voc"] == v, "recovery_score"].mean()), 1)
                    for v in res["voc"].unique()}
    by_voc_q = {v: round(float(res.loc[res["voc"] == v, "mean_recovery_q"].mean()), 2)
                for v in res["voc"].unique()}
    return {"sector": sector, "n_cells": q["n_cells"],
            "n_observations": q["n_observations"],
            "censored_share": q["censored_share"],
            "r2": round(r2, 3),
            "r2_ci_low": round(float(np.quantile(boots, 0.025)), 3) if boots else None,
            "r2_ci_high": round(float(np.quantile(boots, 0.975)), 3) if boots else None,
            "recovery_score_by_voc": by_voc_score,
            "mean_recovery_quarters_by_voc": by_voc_q,
            "theory_prediction": "CME fastest recovery (highest score, fewest quarters)",
            "table": q["table"]}
