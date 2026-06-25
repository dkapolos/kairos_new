"""Real nowcasting (thesis Agent 1.5).

Pulls high-frequency indicators and extracts a common factor (a small Dynamic
Factor Model via statsmodels) to nowcast current-quarter activity and a crisis
probability — months before annual data would reveal it.

Data sources (all free, fetched live when running on your machine):
  - Eurostat monthly indicators (via the eurostat package or REST API)
  - Google Trends (via pytrends)
  - GDELT daily tone (via the GDELT 2.0 doc API CSV endpoint)

IMPORTANT: network fetches are wrapped so that if a source is unreachable
(offline, rate-limited, API change) the module falls back to a synthetic
high-frequency series and still returns a nowcast. Install extras with:
    pip install -e ".[nowcast]"
"""
from __future__ import annotations
import warnings
import io
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ----------------------------- fetchers -----------------------------
# Eurostat monthly production datasets per NACE sector.
# Services use sts_sepr_m (Index of Services Production); industry/manufacturing
# uses sts_inpr_m (Industrial Production Index). Both filter on the nace_r2 dim.
SECTOR_DATASETS = {
    # sector_letter: (eurostat_dataset, nace_r2_code, human label)
    "M": ("sts_sepr_m", "M",       "Professional/scientific/technical (KIBS)"),
    "J": ("sts_sepr_m", "J",       "Information & communication"),
    "K": ("sts_sepr_m", "K",       "Financial & insurance"),
    "G": ("sts_sepr_m", "G",       "Wholesale & retail trade"),
    "C": ("sts_inpr_m", "C",       "Manufacturing"),
    "F": ("sts_inpr_m", "F",       "Construction"),
    "B-D": ("sts_inpr_m", "B-D",   "Industry (total)"),
}


def fetch_eurostat_sector(sector: str = "M", geo: str = "EU27_2020") -> pd.Series | None:
    """Monthly production index for a given NACE sector and geo.

    Tries the right Eurostat dataset (services vs industry) for the sector, with
    fallbacks, filters on the nace_r2 code, and returns a monthly Series. Returns
    None quietly if offline or the series is unavailable (caller falls back).
    """
    ds, nace, _ = SECTOR_DATASETS.get(sector, SECTOR_DATASETS["M"])
    # candidate dataset codes in priority order (Eurostat renames/retires codes)
    # candidate dataset codes in priority order. Eurostat codes are UPPERCASE and
    # case-sensitive in the package. Confirmed live: STS_SEPR_M (services),
    # STS_INPR_M (industry). Older/alt codes kept as fallbacks.
    services = ["STS_SEPR_M", "STS_SERV_M", "EI_ISEN_M"]
    industry = ["STS_INPR_M", "STS_INPRGR_M", "EI_ISIN_M"]
    candidates = industry if ds.lower().startswith("sts_inpr") else services
    try:
        import eurostat
    except Exception:  # noqa: BLE001
        return None
    df = None
    for code in candidates:
        try:
            df = eurostat.get_data_df(code)
            if df is not None and not df.empty:
                break
        except Exception:  # noqa: BLE001
            df = None
            continue
    if df is None or df.empty:
        return None
    try:
        # locate dimension columns (names vary slightly across releases)
        def col(*pats):
            for p in pats:
                for c in df.columns:
                    if p in str(c).lower():
                        return c
            return None
        geo_col = col("geo")
        nace_col = col("nace")
        # filters: this sector, this geo, volume index, calendar-adjusted if present
        if nace_col is not None:
            df = df[df[nace_col].astype(str).str.upper() == nace.upper()]
        if geo_col is not None:
            df = df[df[geo_col].astype(str).str.contains(geo, na=False)]
        # prefer calendar-adjusted volume index rows if an s_adj/unit column exists
        sadj = col("s_adj")
        if sadj is not None and (df[sadj].astype(str) == "CA").any():
            df = df[df[sadj].astype(str) == "CA"]
        unit = col("unit")
        if unit is not None and (df[unit].astype(str).str.contains("I", na=False)).any():
            df = df[df[unit].astype(str).str.contains("I", na=False)]
        time_cols = [c for c in df.columns if str(c)[:4].isdigit()]
        if not time_cols:
            return None
        s = df[time_cols].mean(numeric_only=True)
        s.index = pd.to_datetime([str(t).replace("M", "-") for t in s.index],
                                 errors="coerce")
        return s.dropna().sort_index()
    except Exception:  # noqa: BLE001
        return None


def fetch_eurostat_monthly(indicator: str = "EI_BSIN_M_R2",
                           geo: str = "EU27_2020") -> pd.Series | None:
    """Eurostat monthly business/industry sentiment. Returns a monthly Series.
    Requires the `eurostat` package; returns None if unavailable/offline."""
    try:
        import eurostat
        df = eurostat.get_data_df(indicator)
        # eurostat frames are wide (time columns). Best-effort melt + filter.
        geo_col = next((c for c in df.columns if "geo" in str(c).lower()), None)
        if geo_col is not None:
            df = df[df[geo_col].astype(str).str.contains(geo, na=False)]
        time_cols = [c for c in df.columns if str(c)[:4].isdigit()]
        if not time_cols:
            return None
        s = df[time_cols].mean(numeric_only=True)
        s.index = pd.to_datetime(s.index, errors="coerce")
        return s.dropna().sort_index()
    except Exception:  # noqa: BLE001
        return None


def fetch_google_trends(terms: list[str] | None = None,
                        geo: str = "") -> pd.Series | None:
    """Google Trends interest for crisis-related terms. Requires pytrends."""
    terms = terms or ["recession", "layoffs", "supply shortage"]
    try:
        from pytrends.request import TrendReq
        py = TrendReq(hl="en-US", tz=0)
        py.build_payload(terms, timeframe="today 5-y", geo=geo)
        df = py.interest_over_time()
        if df is None or df.empty:
            return None
        return df[terms].mean(axis=1)
    except Exception:  # noqa: BLE001
        return None


def fetch_unemployment(geo: str = "EU27_2020") -> pd.Series | None:
    """Monthly unemployment rate (SA, total) from Eurostat UNE_RT_M.
    A true high-frequency crisis signal: rises sharply in downturns."""
    try:
        import eurostat
        df = eurostat.get_data_df("UNE_RT_M")
    except Exception:  # noqa: BLE001
        return None
    if df is None or df.empty:
        return None

    def col(p):
        for c in df.columns:
            if p in str(c).lower():
                return c
        return None
    geo_c, adj_c, age_c, sex_c, unit_c = (col("geo"), col("s_adj"),
                                          col("age"), col("sex"), col("unit"))
    d = df
    if geo_c: d = d[d[geo_c].astype(str) == geo]
    if adj_c: d = d[d[adj_c].astype(str) == "SA"]
    if age_c: d = d[d[age_c].astype(str) == "TOTAL"]
    if sex_c: d = d[d[sex_c].astype(str) == "T"]
    if unit_c and (d[unit_c].astype(str) == "PC_ACT").any():
        d = d[d[unit_c].astype(str) == "PC_ACT"]
    if d.empty:
        return None
    tcols = [c for c in d.columns if str(c)[:4].isdigit()]
    if not tcols:
        return None
    row = d.iloc[0][tcols]
    out = pd.Series(pd.to_numeric(row.values, errors="coerce"),
                    index=pd.to_datetime([str(c).replace("M", "-") for c in tcols],
                                         errors="coerce"))
    out = out[~out.index.isna()].dropna().sort_index()
    return out if len(out) >= 24 else None


def fetch_retail_trade(geo: str = "EU27_2020") -> pd.Series | None:
    """Monthly retail trade volume (SA) from Eurostat STS_TRTU_M — a real-economy
    demand signal. Higher = healthier (already activity-aligned)."""
    try:
        import eurostat
        df = eurostat.get_data_df("STS_TRTU_M")
    except Exception:  # noqa: BLE001
        return None
    if df is None or df.empty:
        return None
    def col(p):
        return next((c for c in df.columns if p in str(c).lower()), None)
    geo_c, adj_c, ind_c, unit_c = col("geo"), col("s_adj"), col("indic_bt"), col("unit")
    d = df
    if geo_c: d = d[d[geo_c].astype(str) == geo]
    if adj_c and (d[adj_c].astype(str) == "SCA").any(): d = d[d[adj_c].astype(str) == "SCA"]
    if ind_c and (d[ind_c].astype(str) == "TOVV").any(): d = d[d[ind_c].astype(str) == "TOVV"]
    if unit_c and (d[unit_c].astype(str) == "I21").any(): d = d[d[unit_c].astype(str) == "I21"]
    elif unit_c and (d[unit_c].astype(str) == "I15").any(): d = d[d[unit_c].astype(str) == "I15"]
    if d.empty:
        return None
    tcols = [c for c in d.columns if str(c)[:4].isdigit()]
    if not tcols:
        return None
    row = d.iloc[0][tcols]
    out = pd.Series(pd.to_numeric(row.values, errors="coerce"),
                    index=pd.to_datetime([str(c).replace("M", "-") for c in tcols],
                                         errors="coerce"))
    out = out[~out.index.isna()].dropna().sort_index()
    return out if len(out) >= 24 else None


def fetch_credit_spread() -> pd.Series | None:
    """Euro-area credit-risk proxy: the spread between the 10Y yield curve for ALL
    euro-area government issuers and the AAA-only curve. This gap widens when
    markets price more credit/sovereign risk, so it rises before stress. Inverted
    on return (higher = healthier, i.e. tighter spread). Uses the ECB data-api YC
    flow — the same endpoint the working yield-curve fetcher uses."""
    import requests
    series = {
        "all": "YC.B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y",   # all issuers, 10y spot
        "aaa": "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y",   # AAA-rated only, 10y spot
    }
    out = {}
    for label, key in series.items():
        try:
            url = (f"https://data-api.ecb.europa.eu/service/data/YC/{key.split('.', 1)[1]}"
                   f"?format=csvdata")
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                continue
            df = pd.read_csv(io.BytesIO(r.content))
            tcol = next((c for c in df.columns if "TIME_PERIOD" in str(c).upper()), None)
            vcol = next((c for c in df.columns if "OBS_VALUE" in str(c).upper()), None)
            if not (tcol and vcol):
                continue
            s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(),
                          index=pd.to_datetime(df[tcol].astype(str), errors="coerce"))
            out[label] = s.dropna().sort_index().resample("ME").mean()
        except Exception:  # noqa: BLE001
            continue
    if "all" in out and "aaa" in out:
        spread = (out["all"] - out["aaa"]).dropna()
        if len(spread) >= 24:
            return -spread                               # inverted: higher = healthier
    return None


def fetch_policy_uncertainty() -> pd.Series | None:
    """European Economic Policy Uncertainty index (policyuncertainty.com).
    Inverted so higher = healthier (lower uncertainty)."""
    try:
        import requests, io
        url = "https://www.policyuncertainty.com/media/Europe_Policy_Uncertainty_Data.csv"
        r = requests.get(url, timeout=30)
        if r.status_code != 200 or not r.text:
            return None
        df = pd.read_csv(io.StringIO(r.text))
        df = df.dropna(subset=[c for c in df.columns if "Year" in c or "Month" in c],
                       how="any")
        ycol = next((c for c in df.columns if "Year" in c), None)
        mcol = next((c for c in df.columns if "Month" in c), None)
        vcol = next((c for c in df.columns if "European" in c or "EU" in c or "Index" in c), None)
        if not all([ycol, mcol, vcol]):
            return None
        idx = pd.to_datetime(dict(year=pd.to_numeric(df[ycol], errors="coerce"),
                                  month=pd.to_numeric(df[mcol], errors="coerce"),
                                  day=1), errors="coerce")
        s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").values, index=idx)
        s = s[~s.index.isna()].dropna().resample("ME").mean()
        return (-s) if len(s) >= 24 else None        # inverted: higher = healthier
    except Exception:  # noqa: BLE001
        return None


def fetch_gdelt_tone(query: str = "economy crisis", months: int = 60) -> pd.Series | None:
    """GDELT 2.0 average tone timeline (daily → monthly). Uses the public CSV
    timeline endpoint; returns None if unreachable."""
    try:
        import requests
        url = ("https://api.gdeltproject.org/api/v2/doc/doc"
               f"?query={query.replace(' ', '%20')}&mode=timelinetone"
               "&format=csv&timespan=60m")
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(r.text))
        dcol = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
        vcol = next((c for c in df.columns if "tone" in c.lower() or "value" in c.lower()),
                    df.columns[-1])
        df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
        s = df.dropna(subset=[dcol]).set_index(dcol)[vcol].astype(float)
        return s.resample("MS").mean()
    except Exception:  # noqa: BLE001
        return None


def _synthetic_hf(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """Fallback high-frequency panel with an embedded crisis dip."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n, freq="MS")
    t = np.arange(n)
    crisis = np.exp(-((t - 14) ** 2) / (2 * 4 ** 2))  # COVID-like dip ~2020-03
    sentiment = 100 - 40 * crisis + rng.normal(0, 3, n)
    trends = 20 + 60 * crisis + rng.normal(0, 4, n)
    tone = 1.0 - 4 * crisis + rng.normal(0, 0.4, n)
    return pd.DataFrame({"sentiment": sentiment, "trends": trends, "tone": tone}, index=idx)


# ----------------------------- model -----------------------------
# Sector-specific Google Trends terms (the crisis vocabulary differs by sector)
SECTOR_TERMS = {
    "M": ["consulting layoffs", "business services", "recession"],
    "J": ["tech layoffs", "IT spending cut", "recession"],
    "K": ["banking crisis", "financial crisis", "credit crunch"],
    "G": ["retail sales drop", "consumer spending", "recession"],
    "C": ["factory orders", "manufacturing slowdown", "supply shortage"],
}


def _assemble(live: bool, sector: str = "M") -> tuple[pd.DataFrame, list[str]]:
    cols = {}
    sources_used = []
    if live:
        es = fetch_eurostat_sector(sector)          # sector-specific production
        if es is None:
            es = fetch_eurostat_monthly()           # fallback: aggregate sentiment
        gt = fetch_google_trends(SECTOR_TERMS.get(sector))
        gd = fetch_gdelt_tone()
        if es is not None: cols["activity"] = es;  sources_used.append(f"Eurostat[{sector}]")
        if gt is not None: cols["trends"] = gt;    sources_used.append("GoogleTrends")
        if gd is not None: cols["tone"] = gd;      sources_used.append("GDELT")
        # Leading indicators (the diagnostic showed yield curve genuinely LEADS
        # crises; production/sentiment are coincident). Pull them in so the factor
        # is anchored on a signal with real predictive value, not just lagging ones.
        try:
            from .leading_indicators import fetch_yield_curve
            yc = fetch_yield_curve()
            if yc is not None:
                cols["yield_curve"] = yc; sources_used.append("YieldCurve")
            # OECD_CLI removed: two independent diagnostics (source-contribution
            # corr-with-factor ≈ 0.00, and the leading-indicator diagnostic at
            # -0.33 INVERTED) show it adds no usable signal for this panel.
            un = fetch_unemployment()
            if un is not None:
                # inverted so that, like 'activity', higher = healthier economy
                cols["unemployment_inv"] = -un
                sources_used.append("Unemployment")
            rt = fetch_retail_trade()
            if rt is not None:
                cols["retail"] = rt; sources_used.append("RetailTrade")
            cs = fetch_credit_spread()
            if cs is not None:
                cols["credit_spread_inv"] = cs; sources_used.append("CreditSpread")
            epu = fetch_policy_uncertainty()
            if epu is not None:
                cols["epu_inv"] = epu; sources_used.append("PolicyUncertainty")
        except Exception:  # noqa: BLE001
            pass
    if not cols:
        df = _synthetic_hf()
        return df, ["synthetic"]
    # Align sources that may have different date ranges/frequencies. Resample each
    # to month-end. Rather than requiring ALL sources to overlap (which throws away
    # a long Eurostat series just because Trends/GDELT are short), we:
    #   1) resample every source to monthly,
    #   2) keep only sources with enough of their own history (>= 12 months),
    #   3) build the panel on their UNION, light-fill short gaps,
    #   4) trim to rows where at least the primary (Eurostat 'activity') is present.
    # An Eurostat-only signal is far better than synthetic, so we prefer it.
    aligned = {}
    for name, s in cols.items():
        s = s.copy()
        try:
            s.index = pd.to_datetime(s.index, errors="coerce")
            s = s[~s.index.isna()]
            s = s.resample("ME").mean().dropna()
        except Exception:  # noqa: BLE001
            pass
        if len(s) >= 12:                       # source must have its own history
            aligned[name] = s
    if not aligned:
        syn = _synthetic_hf()
        return syn, (sources_used + ["synthetic(no-usable-history)"]) if sources_used \
            else ["synthetic"]
    df = pd.concat(aligned, axis=1).sort_index()
    # light-fill short gaps so short auxiliary series don't punch holes
    df = df.ffill(limit=3).bfill(limit=3)
    # anchor on the primary activity series if present, else require >=1 column
    anchor = "activity" if "activity" in df.columns else None
    if anchor:
        df = df[df[anchor].notna()]
    df = df.dropna(how="all")
    # keep only columns that are still mostly populated over the anchored window
    keep = [c for c in df.columns if df[c].notna().mean() >= 0.6]
    df = df[keep].dropna()
    if len(df) < 12 or df.shape[1] == 0:
        syn = _synthetic_hf()
        return syn, (sources_used + ["synthetic(insufficient-overlap)"])
    # report exactly the sources whose column survived into the final panel
    col_to_source = {"activity": next((s for s in sources_used
                                       if s.lower().startswith("eurostat")), "Eurostat"),
                     "trends": "GoogleTrends", "tone": "GDELT",
                     "yield_curve": "YieldCurve", "oecd_cli": "OECD_CLI",
                     "unemployment_inv": "Unemployment", "retail": "RetailTrade",
                     "credit_spread_inv": "CreditSpread", "epu_inv": "PolicyUncertainty"}
    final_sources = [col_to_source.get(c, c) for c in df.columns]
    return df, final_sources


def nowcast(live: bool = True, sector: str = "M") -> dict:
    """Return a nowcast dict for a given sector: common factor, activity, crisis prob."""
    df, sources = _assemble(live, sector)
    # standardize
    z = (df - df.mean()) / (df.std() + 1e-9)
    z = z.dropna(axis=1, how="all")            # drop any all-NaN columns
    factor = None

    # If we somehow have too few rows or no columns, bail to a synthetic factor
    # rather than crashing the factor model.
    if z.shape[0] < 6 or z.shape[1] == 0:
        syn = _synthetic_hf()
        zz = (syn - syn.mean()) / (syn.std() + 1e-9)
        u, sgl, vt = np.linalg.svd(zz.fillna(0).to_numpy(), full_matrices=False)
        factor = pd.Series(u[:, 0] * sgl[0], index=zz.index)
        z = zz
        if "synthetic" not in " ".join(sources):
            sources = sources + ["synthetic(fallback)"]
    elif z.shape[1] == 1:
        # single source: the factor is just that standardized series
        factor = z.iloc[:, 0].copy()
    else:
        try:
            from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
            model = DynamicFactor(z, k_factors=1, factor_order=1)
            res = model.fit(disp=False, maxiter=200)
            factor = pd.Series(res.factors.filtered[0], index=z.index)
        except Exception:  # noqa: BLE001
            # fallback: first principal component via SVD (guarded)
            arr = z.fillna(0).to_numpy()
            if arr.size == 0 or arr.shape[1] == 0:
                factor = pd.Series(np.zeros(len(z)), index=z.index)
            else:
                u, sgl, vt = np.linalg.svd(arr, full_matrices=False)
                factor = pd.Series(u[:, 0] * sgl[0], index=z.index)

    # orient factor so that higher = worse (crisis).
    def _safe_corr(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        if a.std() < 1e-9 or b.std() < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    for good in ("activity", "sentiment"):
        if good in z.columns and _safe_corr(factor, z[good]) > 0:
            factor = -factor
            break
    else:
        if "tone" in z.columns and _safe_corr(factor, z["tone"]) > 0:
            factor = -factor
    f = (factor - factor.mean()) / (factor.std() + 1e-9)
    latest = float(f.iloc[-1])
    crisis_prob = float(1 / (1 + np.exp(-latest)))         # logistic squash
    activity = float(1.0 - 0.3 * crisis_prob)
    return {
        "sector": sector,
        "sources": sources,
        "n_months": int(len(f)),
        "latest_factor_z": round(latest, 3),
        "crisis_probability": round(crisis_prob, 3),
        "activity_index": round(activity, 3),
        "alert": bool(crisis_prob > 0.6),
        "factor_series": [round(x, 3) for x in f.tolist()[-12:]],
    }


def backtest_lead_time(live: bool = False, sector: str = "M",
                       threshold: float | None = None,
                       calibrate_pct: float = 0.85,
                       persistence: int = 2) -> dict:
    """Evaluate the crisis signal against KNOWN historical crises.

    Two noise controls (both reported so their effect is transparent):
      - threshold: if None, calibrated per-sector to the `calibrate_pct` quantile
        of that sector's own crisis-probability distribution (a fixed 0.6 fires
        constantly for noisy sectors). Pass a float to override.
      - persistence: an alarm requires the signal to stay above threshold for this
        many CONSECUTIVE months, killing one-month spikes that inflate false
        positives.

    For each known crisis we check whether a *persistent* alarm fired in the 12
    months before onset (true early warning) and the lead time. Also counts
    persistent false alarms in calm windows. This measures predictive value, not
    just "did it ever cross a line".
    """
    df, sources = _assemble(live, sector)
    z = (df - df.mean()) / (df.std() + 1e-9)
    comp = z.copy()
    # Pro-cyclical signals (high = healthy economy) get negated so the factor reads
    # high = crisis. yield_curve is the proven LEADING signal; activity
    # (production) and sentiment are coincident; tone is GDELT news negativity.
    for good in ("activity", "sentiment", "yield_curve"):
        if good in comp:
            comp[good] = -comp[good]
    if "tone" in comp:
        comp["tone"] = -comp["tone"]
    # weight the leading indicators more — they carry the predictive value
    weights = {c: (2.0 if c == "yield_curve" else 1.0) for c in comp.columns}
    wsum = sum(weights.values())
    f = sum(comp[c] * weights[c] for c in comp.columns) / wsum
    prob = pd.Series(1 / (1 + np.exp(-((f - f.mean()) / (f.std() + 1e-9)))),
                     index=df.index)

    # per-sector calibrated threshold (unless overridden)
    if threshold is None:
        threshold = float(np.quantile(prob.values, calibrate_pct))
    calibrated = threshold

    # persistent alarm = signal above threshold for `persistence` consecutive months
    above = (prob > threshold).astype(int)
    run = above * (above.groupby((above != above.shift()).cumsum()).cumcount() + 1)
    persistent_alarm = (run >= persistence)

    crises = {"2008 GFC": "2008-09", "2020 COVID": "2020-03",
              "2022 Energy": "2022-02"}
    results = []
    covered_months = set()
    for name, onset_str in crises.items():
        onset = pd.Timestamp(onset_str)
        window_start = onset - pd.DateOffset(months=12)
        win_mask = (prob.index >= window_start) & (prob.index <= onset)
        in_window = persistent_alarm[win_mask]
        if in_window.empty:
            results.append({"crisis": name, "in_sample": False,
                            "detected": None, "lead_months": None})
            continue
        covered_months.update(prob.index[win_mask])
        fired = in_window[in_window]
        if len(fired):
            first = fired.index[0]
            lead = (onset.to_period("M") - first.to_period("M")).n
            results.append({"crisis": name, "in_sample": True, "detected": True,
                            "first_alert": str(first.date()),
                            "lead_months": int(lead)})
        else:
            results.append({"crisis": name, "in_sample": True, "detected": False,
                            "lead_months": 0})

    # false positives: PERSISTENT alarms outside any crisis lead window
    calm_mask = ~prob.index.isin(covered_months)
    calm_alarms = persistent_alarm[calm_mask]
    fp = int(calm_alarms.sum())
    fp_rate = round(fp / int(calm_mask.sum()), 3) if calm_mask.sum() else None

    in_sample = [r for r in results if r.get("in_sample")]
    hits = [r for r in in_sample if r.get("detected")]
    leads = [r["lead_months"] for r in hits if r.get("lead_months")]
    return {
        "sector": sector, "sources": sources,
        "threshold": round(calibrated, 3),
        "threshold_mode": "calibrated" if threshold == calibrated else "fixed",
        "calibrate_pct": calibrate_pct, "persistence_months": persistence,
        "n_months": int(len(prob)),
        "data_start": str(prob.index.min().date()) if len(prob) else None,
        "data_end": str(prob.index.max().date()) if len(prob) else None,
        "per_crisis": results,
        "crises_in_sample": len(in_sample),
        "crises_detected": len(hits),
        "detection_rate": round(len(hits) / len(in_sample), 3) if in_sample else None,
        "avg_lead_months": round(float(np.mean(leads)), 1) if leads else None,
        "false_positive_months": fp,
        "false_positive_rate": fp_rate,
        "caveat": ("Synthetic data → illustrative only." if "synthetic" in " ".join(sources)
                   else "Live Eurostat/Trends/GDELT signal."),
    }


def _crisis_prob_series(live: bool, sector: str) -> tuple["pd.Series", list[str]]:
    """Internal: build the monthly crisis-probability series (shared by backtest
    and diagnostics) so both use the exact same signal construction."""
    df, sources = _assemble(live, sector)
    z = (df - df.mean()) / (df.std() + 1e-9)
    comp = z.copy()
    for good in ("activity", "sentiment", "yield_curve"):
        if good in comp:
            comp[good] = -comp[good]
    if "tone" in comp:
        comp["tone"] = -comp["tone"]
    weights = {c: (2.0 if c == "yield_curve" else 1.0) for c in comp.columns}
    wsum = sum(weights.values())
    f = sum(comp[c] * weights[c] for c in comp.columns) / wsum
    prob = pd.Series(1 / (1 + np.exp(-((f - f.mean()) / (f.std() + 1e-9)))),
                     index=df.index)
    return prob, sources


def diagnose_signal(live: bool = False, sector: str = "M") -> dict:
    """Does the crisis signal actually rise BEFORE crises — even below any
    threshold? This is the honest 'is there a signal at all' test.

    For each known crisis we report the mean crisis-probability in the 6 months
    BEFORE onset vs the long-run baseline (calm months). A leading signal should
    be clearly elevated pre-crisis. We also run a simple difference check across
    all crises pooled, so you can see whether pre-crisis months differ from calm
    months at all — not just whether they cross 0.6.
    """
    prob, sources = _crisis_prob_series(live, sector)
    crises = {"2008 GFC": "2008-09", "2020 COVID": "2020-03",
              "2022 Energy": "2022-02"}
    baseline = float(prob.mean())
    pre_all = []
    per = []
    covered = set()
    for name, onset_str in crises.items():
        onset = pd.Timestamp(onset_str)
        pre = prob[(prob.index >= onset - pd.DateOffset(months=6)) &
                   (prob.index < onset)]
        post = prob[(prob.index >= onset) &
                    (prob.index <= onset + pd.DateOffset(months=3))]
        covered.update(pre.index); covered.update(post.index)
        if pre.empty:
            per.append({"crisis": name, "in_sample": False})
            continue
        pre_all.extend(pre.values.tolist())
        per.append({
            "crisis": name, "in_sample": True,
            "mean_prob_6mo_before": round(float(pre.mean()), 3),
            "max_prob_6mo_before": round(float(pre.max()), 3),
            "mean_prob_after": round(float(post.mean()), 3) if len(post) else None,
            "peak_month_before": str(pre.idxmax().date()) if len(pre) else None,
        })
    calm = prob[~prob.index.isin(covered)]
    calm_mean = float(calm.mean()) if len(calm) else None
    pre_mean = float(np.mean(pre_all)) if pre_all else None
    # simple separation: how many std-devs is pre-crisis above calm?
    sep = None
    if pre_all and len(calm) > 2:
        sep = round((pre_mean - calm_mean) / (calm.std() + 1e-9), 2)
    verdict = "no signal"
    if sep is not None:
        if sep > 0.5:
            verdict = "signal present (pre-crisis clearly elevated)"
        elif sep > 0.15:
            verdict = "weak signal (slightly elevated pre-crisis)"
        else:
            verdict = "no leading signal (pre-crisis ≈ calm)"
    return {
        "sector": sector, "sources": sources,
        "baseline_mean_prob": round(baseline, 3),
        "calm_mean_prob": round(calm_mean, 3) if calm_mean is not None else None,
        "pre_crisis_mean_prob": round(pre_mean, 3) if pre_mean is not None else None,
        "separation_sd": sep,
        "verdict": verdict,
        "per_crisis": per,
        "n_months": int(len(prob)),
        "data_start": str(prob.index.min().date()) if len(prob) else None,
        "data_end": str(prob.index.max().date()) if len(prob) else None,
    }
