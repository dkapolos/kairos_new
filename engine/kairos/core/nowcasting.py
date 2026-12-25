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

from .live_cache import cached_fetch, collect_reuse

warnings.filterwarnings("ignore")

# A source that does not answer keeps its last download for up to a day (every series here is monthly or slower), and
# the answer names it. Which sources are in the panel changes the index, so dropping one moved the forecast by itself.
REUSE_S = 86400.0


# ----------------------------- fetchers -----------------------------
# Eurostat monthly production datasets per NACE sector.
# Services use sts_sepr_m (Index of Services Production); industry/manufacturing
# uses sts_inpr_m (Industrial Production Index). Both filter on the nace_r2 dim.
#
# IMPORTANT: STS_SEPR_M does NOT publish a bare "M" nace_r2 code — the KIBS
# aggregate is coded "M_STS" (confirmed against the live dataset; the bare
# letter only appears broken down into M69/M69_M702/M70/M702/M71/M73/M74).
# Using "M" here previously matched zero rows, so sector M — the default
# sector used everywhere in this codebase — silently got NO sector-specific
# live activity signal, only ever falling back to fetch_eurostat_monthly()'s
# generic EU aggregate. Also: STS_SEPR_M has no NACE K (financial & insurance
# activity isn't tracked by Eurostat's short-term-statistics programme at
# all — it's genuinely not there, not a wrong code) and no bare NACE F in
# STS_INPR_M (construction only has building-permits data elsewhere, a
# different concept from production). Both K and F correctly fall back to
# fetch_eurostat_monthly() below; that's accepted, not a bug to route around.
SECTOR_DATASETS = {
    # sector_letter: (eurostat_dataset, nace_r2_code, human label)
    "M": ("sts_sepr_m", "M_STS",   "Professional/scientific/technical (KIBS)"),
    "J": ("sts_sepr_m", "J",       "Information & communication"),
    "K": ("sts_sepr_m", "K",       "Financial & insurance (no STS coverage — falls back)"),
    "G": ("sts_sepr_m", "G",       "Wholesale & retail trade (no bare-G code — see fetch_eurostat_sector)"),
    "C": ("sts_inpr_m", "C",       "Manufacturing"),
    "F": ("sts_inpr_m", "F",       "Construction (no bare-F code — falls back)"),
    "B-D": ("sts_inpr_m", "B-D",   "Industry (total)"),
}

# Friendly labels for each _assemble() column key. Single source of truth,
# shared with source_diagnostic.py, so the two never drift out of sync (a
# previous version had a second hand-maintained copy there that fell behind
# every time a source was added here). 'activity' is deliberately excluded —
# its label is dynamic (which Eurostat variant actually matched), filled in
# by each caller from that run's `sources_used`.
SOURCE_LABELS = {
    "trends": "GoogleTrends", "tone": "GDELT",
    "yield_curve": "YieldCurve", "oecd_cli": "OECD_CLI",
    "unemployment_inv": "Unemployment", "retail": "RetailTrade",
    "credit_spread_inv": "CreditSpread", "epu_inv": "PolicyUncertainty",
    "ciss_inv": "ECB_CISS", "imf_gdp_growth": "IMF_WEO",
    "equity_vol_inv": "YahooVolatility", "news_sentiment": "NewsAggregator",
}


@cached_fetch(reuse_s=REUSE_S)
def fetch_eurostat_sector(sector: str = "M", geo: str = "EU27_2020") -> pd.Series | None:
    """Monthly production index for a given NACE sector and geo.

    Tries the right Eurostat dataset (services vs industry) for the sector, with
    fallbacks, filters on the nace_r2 code, and returns a monthly Series. Returns
    None quietly if offline or the series is unavailable (caller falls back).
    """
    if sector == "G":
        # NACE G (wholesale & retail trade) has no bare-G code in STS_SEPR_M;
        # STS_TRTU_M (retail trade volume) is the accurate, validated
        # sector-relevant dataset already used by fetch_retail_trade() — reuse
        # it here directly instead of matching zero rows against a code that
        # doesn't exist.
        return fetch_retail_trade(geo)
    entry = SECTOR_DATASETS.get(sector)
    if entry is None:
        # No known Eurostat STS mapping for this sector (12 of 19 NACE letters
        # aren't in SECTOR_DATASETS at all: A, D, E, H, I, L, N, O, P, Q, R, S).
        # This used to silently fall back to `SECTOR_DATASETS["M"]` — i.e. it
        # would fetch and return sector M's REAL data while _assemble() labels
        # it f"Eurostat[{sector}]", claiming to be that other sector's data.
        # Return None so the caller falls back to fetch_eurostat_monthly()'s
        # generic EU aggregate instead, same as sectors K/F correctly do.
        return None
    ds, nace, _ = entry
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
            # NOTE: eurostat==1.1.1's get_data()/get_data_df() only accept
            # filter_pars/verbose/reverse_time kwargs — a `timeout` kwarg
            # (this used to pass one) raises AssertionError, silently caught
            # below, so this fetcher returned None on every call. No timeout
            # kwarg exists in this package version; none is passed.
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


@cached_fetch(reuse_s=REUSE_S)
def fetch_eurostat_monthly(indicator: str = "EI_BSIN_M_R2",
                           geo: str = "EU27_2020") -> pd.Series | None:
    """Eurostat monthly business/industry sentiment. Returns a monthly Series.
    Requires the `eurostat` package; returns None if unavailable/offline."""
    try:
        import eurostat
        df = eurostat.get_data_df(indicator)  # see fetch_eurostat_sector's comment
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


@cached_fetch(reuse_s=REUSE_S)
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


@cached_fetch(reuse_s=REUSE_S)
def fetch_unemployment(geo: str = "EU27_2020") -> pd.Series | None:
    """Monthly unemployment rate (SA, total) from Eurostat UNE_RT_M.
    A true high-frequency crisis signal: rises sharply in downturns."""
    try:
        import eurostat
        df = eurostat.get_data_df("UNE_RT_M")  # see fetch_eurostat_sector's comment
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


@cached_fetch(reuse_s=REUSE_S)
def fetch_retail_trade(geo: str = "EU27_2020") -> pd.Series | None:
    """Monthly retail trade volume (SA) from Eurostat STS_TRTU_M — a real-economy
    demand signal. Higher = healthier (already activity-aligned)."""
    try:
        import eurostat
        df = eurostat.get_data_df("STS_TRTU_M")  # see fetch_eurostat_sector's comment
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


@cached_fetch(reuse_s=REUSE_S)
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


@cached_fetch(reuse_s=REUSE_S)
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


@cached_fetch(reuse_s=REUSE_S)
def fetch_ecb_ciss() -> pd.Series | None:
    """ECB Composite Indicator of Systemic Stress (CISS), euro area. A
    purpose-built, ECB-maintained systemic-stress index (not a hand-rolled
    proxy). Daily series, resampled to monthly; inverted so higher = healthier
    (consistent with every other column fed into the factor model)."""
    import requests
    try:
        url = ("https://data-api.ecb.europa.eu/service/data/CISS/"
               "D.U2.Z0Z.4F.EC.SS_CIN.IDX?format=csvdata")
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        df = pd.read_csv(io.BytesIO(r.content))
        tcol = next((c for c in df.columns if "TIME_PERIOD" in str(c).upper()), None)
        vcol = next((c for c in df.columns if "OBS_VALUE" in str(c).upper()), None)
        if not (tcol and vcol):
            return None
        s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(),
                      index=pd.to_datetime(df[tcol].astype(str), errors="coerce"))
        s = s.dropna().sort_index().resample("ME").mean()
        return -s if len(s) >= 12 else None       # inverted: higher = healthier
    except Exception:  # noqa: BLE001
        return None


@cached_fetch(reuse_s=REUSE_S)
def fetch_imf_gdp_growth(area: str = "EU") -> pd.Series | None:
    """IMF World Economic Outlook real GDP growth (NGDP_RPCH), EU aggregate.
    Annual, and — unlike every other source here — includes IMF's own
    forward-looking forecasts a few years out, not just history."""
    import requests
    try:
        url = "https://www.imf.org/external/datamapper/api/v1/NGDP_RPCH"
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        data = r.json().get("values", {}).get("NGDP_RPCH", {}).get(area)
        if not data:
            return None
        idx = pd.to_datetime([f"{y}-01-01" for y in data.keys()], errors="coerce")
        s = pd.Series(list(data.values()), index=idx).dropna().sort_index()
        return s if len(s) >= 12 else None
    except Exception:  # noqa: BLE001
        return None


@cached_fetch(reuse_s=REUSE_S)
def fetch_yahoo_volatility(ticker: str = "^STOXX50E", window: int = 21) -> pd.Series | None:
    """Rolling annualized realized volatility of a EU equity index (Euro Stoxx
    50) — a classic market-based stress signal that tends to spike ahead of
    real-economy downturns. Inverted so higher = healthier."""
    try:
        import yfinance as yf
        df = yf.download(ticker, period="10y", interval="1d",
                         progress=False, auto_adjust=True)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            # yfinance has used both (field, ticker) and (ticker, field)
            # column-level orderings across versions — search either level
            # for "close" rather than assuming one.
            close_cols = [c for c in df.columns
                         if "close" in str(c).lower() and "adj" not in str(c).lower()]
            if not close_cols:
                return None
            close = df[close_cols[0]]
        else:
            if "Close" not in df.columns:
                return None
            close = df["Close"]
        ret = np.log(close / close.shift(1)).dropna()
        vol = ret.rolling(window).std() * np.sqrt(252)
        s = vol.dropna().resample("ME").mean()
        return -s if len(s) >= 12 else None        # inverted: higher = healthier
    except Exception:  # noqa: BLE001
        return None


@cached_fetch(reuse_s=REUSE_S)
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


def _parse_quarter(q: str | None) -> pd.Timestamp | None:
    """"2022Q1" -> the last instant of that quarter (2022-03-31 23:59:59...),
    used as an as-of cutoff. None (or any unparseable string) means "no
    cutoff" — never raises, matching the rest of this module's
    never-crash-on-bad-input convention."""
    if not q:
        return None
    try:
        return pd.Period(q, freq="Q").end_time
    except Exception:  # noqa: BLE001
        return None


_FETCHER_SOURCE = {
    "fetch_eurostat_sector": "Eurostat", "fetch_eurostat_monthly": "Eurostat", "fetch_google_trends": "GoogleTrends",
    "fetch_gdelt_tone": "GDELT", "fetch_yield_curve": "YieldCurve", "fetch_unemployment": "Unemployment",
    "fetch_retail_trade": "RetailTrade", "fetch_credit_spread": "CreditSpread", "fetch_policy_uncertainty": "PolicyUncertainty",
    "fetch_ecb_ciss": "ECB_CISS", "fetch_imf_gdp_growth": "IMF_WEO", "fetch_yahoo_volatility": "YahooVolatility",
}


def _assemble(live: bool, sector: str = "M",
              as_of: pd.Timestamp | None = None) -> tuple[pd.DataFrame, list[str]]:
    """The monthly panel and the sources in it. ``attrs["delivered"]`` lists the sources that answered, in the panel or
    not, and ``attrs["reused"]`` those among them that are an earlier download."""
    delivered: list[str] = []
    with collect_reuse() as events:
        df, sources = _build_panel(live, sector, as_of, delivered)
    df.attrs["delivered"] = list(delivered)
    df.attrs["reused"] = [{"source": _FETCHER_SOURCE.get(e["fetcher"], e["fetcher"]), "downloaded_at": e["downloaded_at"]} for e in events]
    return df, sources


def _build_panel(live: bool, sector: str, as_of: pd.Timestamp | None,
                 sources_used: list[str]) -> tuple[pd.DataFrame, list[str]]:
    cols = {}
    if live:
        es = fetch_eurostat_sector(sector)          # sector-specific production
        es_is_sector_specific = es is not None
        if es is None:
            es = fetch_eurostat_monthly()           # fallback: aggregate sentiment
        gt = fetch_google_trends(SECTOR_TERMS.get(sector))
        gd = fetch_gdelt_tone()
        if es is not None:
            cols["activity"] = es
            # 13 of 19 NACE letters have no dedicated Eurostat STS series (see
            # fetch_eurostat_sector) and silently fall back to the generic EU
            # aggregate here — this used to still be labeled f"Eurostat[{sector}]"
            # regardless, claiming sector-specific data when it was actually the
            # SAME generic series shared by every unmapped sector (verified live:
            # 13 different sectors all reported the identical crisis_probability
            # 0.822, each mislabeled with its own sector code). Label it honestly.
            sources_used.append(f"Eurostat[{sector}]" if es_is_sector_specific
                                else "Eurostat[generic EU aggregate]")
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
            ciss = fetch_ecb_ciss()
            if ciss is not None:
                cols["ciss_inv"] = ciss; sources_used.append("ECB_CISS")
            imf = fetch_imf_gdp_growth()
            if imf is not None:
                cols["imf_gdp_growth"] = imf; sources_used.append("IMF_WEO")
            vol = fetch_yahoo_volatility()
            if vol is not None:
                cols["equity_vol_inv"] = vol; sources_used.append("YahooVolatility")
            # Reads the persisted article store built by news_aggregator.py's
            # batch refresh() — never a live network call itself, so this is
            # cheap even though it's inside the same try as the live fetches
            # above. Returns None (silently skipped) until enough calendar
            # months of periodic refreshes have accumulated; see
            # fetch_news_signal()'s docstring for why.
            from .news_aggregator import fetch_news_signal
            ns = fetch_news_signal(sector)
            if ns is not None:
                cols["news_sentiment"] = ns; sources_used.append("NewsAggregator")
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
    #   4) trim to rows where every ANCHOR column (see below) is present.
    # An Eurostat-only signal is far better than synthetic, so we prefer it.
    aligned = {}
    for name, s in cols.items():
        s = s.copy()
        try:
            s.index = pd.to_datetime(s.index, errors="coerce")
            s = s[~s.index.isna()]
            s = s.resample("ME").mean().dropna()
            if as_of is not None:
                # min(as_of, now): as_of alone is the right cut for a PAST
                # quarter, but for a FUTURE one it would let a source whose
                # index date is the FORECASTED PERIOD rather than a real
                # observation date (fetch_imf_gdp_growth's own forward-
                # looking WEO projections, e.g. an entry dated "2027-01-01"
                # that IMF published today, not something observed in 2027)
                # leak through as if it were known data "as of" that future
                # date. Nothing genuinely observed can postdate real "now"
                # regardless of what quarter was requested.
                s = s[s.index <= min(as_of, pd.Timestamp.now())]
        except Exception:  # noqa: BLE001
            pass
        if len(s) >= 12:                       # source must have its own history
            aligned[name] = s
    raw = dict(aligned)                        # before any gap filling: what each source really delivered
    if not aligned:
        syn = _synthetic_hf()
        return syn, (sources_used + ["synthetic(no-usable-history)"]) if sources_used \
            else ["synthetic"]
    df = pd.concat(aligned, axis=1).sort_index()
    # light-fill short gaps so short auxiliary series don't punch holes
    df = df.ffill(limit=3).bfill(limit=3)
    df = df.dropna(how="all")

    # Coverage must be measured against each column's OWN span (its first-to-
    # last real value), not the full union range: a genuinely complete but
    # recent source (e.g. Google Trends, live only since ~2021, or a sector's
    # Eurostat series that only starts ~2015) used to be checked against a
    # union stretching back to the 1980s and was silently dropped even with
    # zero real gaps within its own life. Verified live: this was the reason
    # _assemble() only ever kept 3 of up to 9 successfully-fetched sources.
    def _own_span_coverage(c: str) -> float:
        col = df[c]
        fv, lv = col.first_valid_index(), col.last_valid_index()
        if fv is None or lv is None:
            return 0.0
        span = col.loc[fv:lv]
        return float(span.notna().mean()) if len(span) else 0.0

    keep = [c for c in df.columns if _own_span_coverage(c) >= 0.6]
    if not keep:
        syn = _synthetic_hf()
        return syn, (sources_used + ["synthetic(insufficient-overlap)"])
    df = df[keep]

    # ANCHOR columns are the ones whose own history starts early enough to
    # cover the earliest known crisis (2008-09, needs data from >=12 months
    # prior, plus buffer for z-score stability) — only THEY gate the panel's
    # row range via a strict dropna(). Without this split, a short-but-real
    # recent source (sector 'activity' for services often only starts
    # ~2015; Yahoo vol ~2016) would force the WHOLE panel to truncate to its
    # own start via a row-wise dropna() over ALL columns — silently deleting
    # 2008 (and sometimes 2020) from every consumer of this panel (nowcast,
    # backtest_lead_time, every RL agent that reads _assemble). That is
    # worse than not adding the short source at all.
    # 1995-01: comfortably after yield_curve/EPU/CISS's own starts (1994/1987/
    # 1980) but before unemployment's (2000) and credit_spread's (2004) —
    # those two stay auxiliary (mean-imputed pre-start) rather than anchors,
    # so they add real signal from their own start onward WITHOUT dragging
    # the anchor intersection's start date later than it needs to be. Picking
    # this cutoff too late (originally 2006-01, before credit_spread's 2004
    # start) shrank the anchor intersection from 1994 to 2004 — 10 years of
    # otherwise-available calm history lost for one moderately-early source;
    # verified live this changed the 2008 GFC lead time (11mo -> 5mo) for the
    # worse, which is why the cutoff sits before ALL but the longest sources.
    ANCHOR_CUTOFF = pd.Timestamp("1995-01-01")
    anchor_cols = [c for c in keep if df[c].first_valid_index() is not None
                  and df[c].first_valid_index() <= ANCHOR_CUTOFF]
    aux_cols = [c for c in keep if c not in anchor_cols]

    if anchor_cols:
        df = df[df[anchor_cols].notna().all(axis=1)]
    else:
        # no source goes back far enough to anchor on — fall back to the
        # previous, stricter behavior (every kept column must be present).
        df = df.dropna(subset=keep)
    if len(df) < 12:
        syn = _synthetic_hf()
        return syn, (sources_used + ["synthetic(insufficient-overlap)"])

    # Auxiliary (short-history) columns keep their real values where known;
    # months before they existed (or occasional remaining gaps) are filled
    # with that column's OWN mean over its real values — neutral in raw
    # units, and exactly 0 after every consumer's own z-scoring downstream,
    # i.e. "no information" for that month rather than a fabricated trend.
    for c in aux_cols:
        df[c] = df[c].fillna(df[c].mean())

    if df.shape[1] == 0:
        syn = _synthetic_hf()
        return syn, (sources_used + ["synthetic(insufficient-overlap)"])
    # report exactly the sources whose column survived into the final panel
    col_to_source = {"activity": next((s for s in sources_used
                                       if s.lower().startswith("eurostat")), "Eurostat"),
                     **SOURCE_LABELS}
    final_sources = [col_to_source.get(c, c) for c in df.columns]
    df.attrs["inputs"] = _describe_inputs(raw, list(df.columns), col_to_source)
    return df, final_sources


# sources asked for on every live run. One that is missing from the panel either did not answer, or answered with a
# series that cannot enter it (too short, or too sparse: IMF_WEO is annual); the two are reported apart. OECD_CLI is not fetched by design and NewsAggregator joins only once enough months have accumulated.
_EXPECTED_LIVE = ("GoogleTrends", "GDELT", "YieldCurve", "Unemployment", "RetailTrade", "CreditSpread",
                  "PolicyUncertainty", "ECB_CISS", "IMF_WEO", "YahooVolatility")


def _describe_inputs(raw: dict, columns: list[str], labels: dict[str, str]) -> list[dict]:
    """One record per live series in the panel: which source, its last observation, and a hash of its values as
    delivered (before gap filling). Records only; no value is changed."""
    from .provenance import sha_series
    return [{"column": c, "source": labels.get(c, c), "last_observation": str(raw[c].index.max().date()),
             "n_months": int(len(raw[c])), "sha256": sha_series(raw[c])} for c in columns if c in raw]


def _source_status(sources: list[str], delivered: list[str], reused: list[dict]) -> dict[str, list]:
    """What happened to every source of a live run that is not simply "fresh and in the panel"."""
    def has(name: str, names: list[str]) -> bool:
        return any(n == name or n.startswith(name + "[") for n in names)

    synthetic = any(s.lower().startswith("synthetic") for s in sources)
    expected = ("Eurostat", *_EXPECTED_LIVE)
    return {"unavailable_sources": [s for s in expected if not has(s, delivered)],
            "excluded_sources": [s for s in expected if has(s, delivered) and (synthetic or not has(s, sources))],
            "reused_sources": [e for e in reused if synthetic or has(e["source"], sources)]}


def nowcast(live: bool = True, sector: str = "M", as_of: pd.Timestamp | None = None) -> dict:
    """Return a nowcast dict for a given sector: common factor, activity, crisis prob.

    `as_of`, if given, truncates every source to data available at or before
    that date — a real point-in-time nowcast (e.g. "what would we have said
    in 2021Q2") rather than always using the latest live data."""
    df, sources = _assemble(live, sector, as_of=as_of)
    inputs = list(df.attrs.pop("inputs", []))
    status = _source_status(sources, df.attrs.pop("delivered", []), df.attrs.pop("reused", [])) if live else \
        {"unavailable_sources": [], "excluded_sources": [], "reused_sources": []}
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
    anchor = next((c for c in ("activity", "sentiment") if c in z.columns), None)
    if anchor is None:
        anchor = "tone" if "tone" in z.columns else None
    if anchor is not None and _safe_corr(factor, z[anchor]) > 0:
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
        # transparency: is this "latest" or a truncated historical snapshot,
        # and what's the actual last data point it's based on.
        "as_of_requested": str(as_of.date()) if as_of is not None else None,
        "data_through": str(f.index[-1].date()),
        # provenance of the live inputs (core/provenance.py)
        "inputs": inputs,
        **status,
    }


def _orient_to_crisis(z: pd.DataFrame) -> pd.DataFrame:
    """Flip every column so the composite reads "higher = more crisis". Every
    column _assemble() produces is "higher = healthier" EXCEPT 'trends'
    (Google Trends interest in crisis search terms like "recession"/
    "layoffs", which is already higher = more crisis) — so negate everything
    but that one column, rather than hardcoding an allowlist of "good"
    columns to flip that has to be kept in sync by hand every time a source
    is added to _assemble() (a previous version of this function did exactly
    that and silently missed unemployment_inv/retail/credit_spread_inv/
    epu_inv and the 3 newest sources, pulling the composite in the wrong
    direction during real crises)."""
    comp = z.copy()
    for c in comp.columns:
        if c != "trends":
            comp[c] = -comp[c]
    return comp


# Historical crisis onsets used throughout the codebase for backtesting/
# diagnostics (same 3 dates as backtest_lead_time/diagnose_signal below).
_CRISIS_ONSETS = {"2008 GFC": "2008-09", "2020 COVID": "2020-03", "2022 Energy": "2022-02"}


def _lead_weight(col: pd.Series, exclude_crisis: str | None = None) -> float:
    """Empirically weight an already crisis-oriented column (higher = more
    crisis) by how elevated it actually is in the 6 months before known
    crises vs calm months — the exact same 'prove it, don't assume' test
    already used to justify removing OECD_CLI from the live nowcast and
    downgrading ESI (see leading_diagnostic.py's evaluate_indicator). Applied
    here too instead of a hardcoded weight table, because a hardcoded table
    is exactly what went stale and caused the sign-orientation bug this
    function's sibling (_orient_to_crisis) replaced — and because equal
    weight isn't harmless for a lagging series: unemployment/credit-spread/
    realized-volatility all test as LOWER (not higher) in the 6 months before
    a crisis in this panel, i.e. they're lagging, not coincident, in that
    window, so equal weight would actively pull the early-warning composite
    in the wrong direction rather than just diluting it. Sources without
    enough history to judge get a neutral weight rather than being excluded.

    `exclude_crisis`: leave that crisis's own pre/post window out of the
    weight calculation. backtest_lead_time() uses this so the weights used to
    "detect" a given crisis were never tuned using that same crisis's own
    elevation pattern — otherwise the backtest is grading a composite that
    was partly built by looking at the answer.
    """
    covered, pre_all = set(), []
    for name, onset_str in _CRISIS_ONSETS.items():
        if name == exclude_crisis:
            continue
        onset = pd.Timestamp(onset_str)
        pre = col[(col.index >= onset - pd.DateOffset(months=6)) & (col.index < onset)]
        # exclude the crisis/aftermath months from "calm" too, matching
        # diagnose_signal's convention (evaluate_indicator/diagnose_signal both
        # do this) — otherwise "calm" silently includes genuinely bad-economy
        # months right after onset, contaminating the baseline this compares
        # pre-crisis elevation against.
        post = col[(col.index >= onset) & (col.index < onset + pd.DateOffset(months=3))]
        covered.update(pre.index)
        covered.update(post.index)
        pre_all.extend(pre.dropna().values.tolist())
    calm = col[~col.index.isin(covered)].dropna()
    if len(pre_all) < 3 or len(calm) < 3:
        return 1.0                              # not enough history to judge — neutral
    sep = (float(np.mean(pre_all)) - float(calm.mean())) / (float(calm.std()) + 1e-9)
    if sep > 0.5:
        return 2.0                              # LEADS
    if sep > 0.15:
        return 1.0                              # weak lead
    return 0.0                                  # no lead / inverted — exclude, don't dilute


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

    Leave-one-crisis-out: the source weights (_lead_weight) used to score a
    given crisis are recomputed with THAT crisis's own pre/post window
    excluded from the weighting calculation. Without this, the composite
    "detecting" e.g. 2008 was itself partly tuned by knowing 2008 was
    elevated — grading a model on the answer it was fit to. Each crisis is
    therefore evaluated by a composite built only from the OTHER known
    crises' lead/lag behavior (plus general history for z-scoring/threshold,
    which is a much weaker form of leakage than tuning weights on the
    specific event being scored).
    """
    df, sources = _assemble(live, sector)
    z = (df - df.mean()) / (df.std() + 1e-9)
    comp = _orient_to_crisis(z)

    def _composite(exclude_crisis: str | None):
        # weight each source by how much it EMPIRICALLY leads known crises (see
        # _lead_weight) rather than a hardcoded "yield_curve=2.0, everything else
        # equal" rule — several sources test as lagging, not coincident, in the
        # pre-crisis window, so equal weight would fight the real signal.
        weights = {c: _lead_weight(comp[c], exclude_crisis=exclude_crisis) for c in comp.columns}
        wsum = sum(weights.values())
        if wsum <= 0:                          # nothing scored positively — fall back to equal weight
            weights = {c: 1.0 for c in comp.columns}
            wsum = len(comp.columns)
        f = sum(comp[c] * weights[c] for c in comp.columns) / wsum
        return pd.Series(1 / (1 + np.exp(-((f - f.mean()) / (f.std() + 1e-9)))),
                         index=df.index)

    crises = {"2008 GFC": "2008-09", "2020 COVID": "2020-03",
              "2022 Energy": "2022-02"}

    # false positives use the full model (all crises informing the weights) —
    # a "deployed system" composite, evaluated outside any crisis window.
    prob_full = _composite(exclude_crisis=None)
    was_calibrated = threshold is None
    threshold_full = threshold if threshold is not None else \
        float(np.quantile(prob_full.values, calibrate_pct))
    above = (prob_full > threshold_full).astype(int)
    run = above * (above.groupby((above != above.shift()).cumsum()).cumcount() + 1)
    persistent_alarm_full = (run >= persistence)

    results = []
    covered_months = set()
    for name, onset_str in crises.items():
        onset = pd.Timestamp(onset_str)
        # this crisis's own window never informed these weights/threshold
        prob = _composite(exclude_crisis=name)
        crisis_threshold = threshold if threshold is not None else \
            float(np.quantile(prob.values, calibrate_pct))
        above_c = (prob > crisis_threshold).astype(int)
        run_c = above_c * (above_c.groupby((above_c != above_c.shift()).cumsum()).cumcount() + 1)
        persistent_alarm = (run_c >= persistence)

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

    # false positives: PERSISTENT alarms (full model) outside any crisis lead window
    calm_mask = ~prob_full.index.isin(covered_months)
    calm_alarms = persistent_alarm_full[calm_mask]
    fp = int(calm_alarms.sum())
    fp_rate = round(fp / int(calm_mask.sum()), 3) if calm_mask.sum() else None

    in_sample = [r for r in results if r.get("in_sample")]
    hits = [r for r in in_sample if r.get("detected")]
    leads = [r["lead_months"] for r in hits if r.get("lead_months")]
    return {
        "sector": sector, "sources": sources,
        "threshold": round(threshold_full, 3),
        "threshold_mode": "calibrated" if was_calibrated else "fixed",
        "calibrate_pct": calibrate_pct, "persistence_months": persistence,
        "n_months": int(len(prob_full)),
        "data_start": str(prob_full.index.min().date()) if len(prob_full) else None,
        "data_end": str(prob_full.index.max().date()) if len(prob_full) else None,
        "per_crisis": results,
        "crises_in_sample": len(in_sample),
        "crises_detected": len(hits),
        "detection_rate": round(len(hits) / len(in_sample), 3) if in_sample else None,
        "avg_lead_months": round(float(np.mean(leads)), 1) if leads else None,
        "false_positive_months": fp,
        "false_positive_rate": fp_rate,
        "caveat": ("Synthetic data → illustrative only." if "synthetic" in " ".join(sources)
                   else "Live Eurostat/Trends/GDELT signal.") +
                  " Per-crisis detection uses leave-one-crisis-out source weighting "
                  "(each crisis's own window is excluded when tuning the weights used "
                  "to score it); false-positive rate uses the full model.",
    }


def _crisis_prob_series(live: bool, sector: str) -> tuple["pd.Series", list[str]]:
    """Internal: build the monthly crisis-probability series (shared by backtest
    and diagnostics) so both use the exact same signal construction."""
    df, sources = _assemble(live, sector)
    z = (df - df.mean()) / (df.std() + 1e-9)
    comp = _orient_to_crisis(z)
    weights = {c: _lead_weight(comp[c]) for c in comp.columns}
    wsum = sum(weights.values())
    if wsum <= 0:
        weights = {c: 1.0 for c in comp.columns}
        wsum = len(comp.columns)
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
