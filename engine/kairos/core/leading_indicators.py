"""Leading economic indicators — fetchers for signals that move BEFORE the cycle.

The production-index nowcast turned out to be coincident/lagging (it rises only
after a crisis starts). These indicators are designed or known to LEAD:

  - OECD Composite Leading Indicator (CLI): purpose-built to lead turning points
    by 6-9 months; per country.
  - Yield-curve spread (10y - 3m): the single most reliable recession predictor
    in the literature; inverts 6-18 months before downturns.
  - Eurostat Economic Sentiment Indicator (ESI, ei_bssi_m_r2): composite business
    + consumer confidence. (Note: ESI is closer to coincident; included for
    comparison so we can measure, not assume.)

Each fetcher returns a monthly pd.Series or None (offline / unavailable). They are
deliberately defensive: a failed fetch never raises, it returns None so callers
fall back. Nothing here is assumed to work until the diagnostic proves a signal.
"""
from __future__ import annotations
import io
import numpy as np
import pandas as pd

from . import eurostat_io
from .live_cache import cached_fetch


def _covers(s: pd.Series, geography: str) -> pd.Series:
    """The series with the area it covers written on it, so that an answer never has to assume it. No value changes."""
    s.attrs["geography"] = geography
    return s


@cached_fetch()
def fetch_eurostat_esi(geo: str = "EU27_2020") -> pd.Series | None:
    """Eurostat Economic Sentiment Indicator (monthly). Code ei_bssi_m_r2,
    indicator BS-ESI-I. Returns a monthly Series or None."""
    try:
        import eurostat
    except Exception:  # noqa: BLE001
        return None
    for code in ("EI_BSSI_M_R2", "ei_bssi_m_r2"):
        try:
            # Uses the eurostat package's own request timeout (see eurostat_io:
            # eurostat 1.x takes no per-call timeout, and changing the shared
            # setting from concurrent threads is not safe).
            df = eurostat_io.get_data_df(eurostat, code)
            if df is None or df.empty:
                continue

            def col(*pats):
                for p in pats:
                    for c in df.columns:
                        if p in str(c).lower():
                            return c
                return None
            geo_col = col("geo")
            ind_col = col("indic", "bs")
            sadj = col("s_adj")
            if geo_col is not None:
                df = df[df[geo_col].astype(str).str.contains(geo, na=False)]
            # ESI sentiment indicator code is 'BS-ESI-I'
            if ind_col is not None:
                mask = df[ind_col].astype(str).str.upper().str.contains("ESI", na=False)
                if mask.any():
                    df = df[mask]
            if sadj is not None and (df[sadj].astype(str) == "SA").any():
                df = df[df[sadj].astype(str) == "SA"]
            time_cols = [c for c in df.columns if str(c)[:4].isdigit()]
            if not time_cols:
                continue
            s = df[time_cols].mean(numeric_only=True)
            s.index = pd.to_datetime([str(t).replace("M", "-") for t in s.index],
                                     errors="coerce")
            s = s.dropna().sort_index()
            if len(s) >= 12:
                return _covers(s, geo)
        except Exception:  # noqa: BLE001
            continue
    return None


@cached_fetch()
def fetch_oecd_cli(country_iso3: str = "EA20") -> pd.Series | None:
    """OECD Composite Leading Indicator (amplitude-adjusted), monthly.

    Uses the OECD SDMX REST endpoint with the CSV accept header (confirmed
    working format). Country uses OECD codes (DEU, FRA, ITA, EA20 for euro area,
    G7, OECD). Returns monthly Series or None.
    """
    import requests
    # Confirmed query shape: DSD_STES@DF_CLI / {country}.M.LI...AA...H
    # MEASURE=LI (leading indicator), ADJUSTMENT=AA (amplitude adjusted).
    candidates = [country_iso3, "EA20", "EA19", "G7", "OECD"]
    headers = {"User-Agent": "Mozilla/5.0",
               "Accept": "application/vnd.sdmx.data+csv; charset=utf-8"}
    for ctry in candidates:
        url = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI/"
               f"{ctry}.M.LI...AA...H?startPeriod=1990-01"
               "&dimensionAtObservation=AllDimensions&format=csvfilewithlabels")
        try:
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code != 200 or not r.text.strip():
                continue
            df = pd.read_csv(io.StringIO(r.text))
            tcol = next((c for c in df.columns
                         if str(c).upper() in ("TIME_PERIOD", "TIME")), None)
            vcol = next((c for c in df.columns
                         if str(c).upper() in ("OBS_VALUE", "VALUE")), None)
            if not (tcol and vcol):
                continue
            s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(),
                          index=pd.to_datetime(df[tcol].astype(str), errors="coerce"))
            s = s.dropna().sort_index()
            # collapse any duplicate months
            s = s.groupby(s.index).mean()
            if len(s) >= 12:
                return _covers(s, ctry)               # the area that answered, which can be a later candidate than the one asked for
        except Exception:  # noqa: BLE001
            continue
    # FRED fallback: OECD CLI normalized per country (more reliable than OECD API
    # which rate-limits at 20 req/hr). e.g. DEULOLITONOSTSAM.
    fred_map = {"DEU": "DEULOLITONOSTSAM", "FRA": "FRALOLITONOSTSAM",
                "ITA": "ITALOLITONOSTSAM", "GBR": "GBRLOLITONOSTSAM",
                "USA": "USALOLITONOSTSAM", "EA20": "EA19LOLITONOSTSAM",
                "EA19": "EA19LOLITONOSTSAM"}
    code = fred_map.get(country_iso3, "EA19LOLITONOSTSAM")
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        r = requests.get(url, timeout=30)
        if r.status_code == 200 and r.text.strip():
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [str(c).strip().lower() for c in df.columns]
            tcol, vcol = df.columns[0], df.columns[-1]
            s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(),
                          index=pd.to_datetime(df[tcol], errors="coerce"))
            s = s.dropna().sort_index()
            if len(s) >= 12:
                return _covers(s, country_iso3 if country_iso3 in fred_map and not country_iso3.startswith("EA") else "EA19")
    except Exception:  # noqa: BLE001
        pass
    return None


@cached_fetch(reuse_s=86400.0)            # one of the crisis index's sources: see nowcasting.REUSE_S
def fetch_yield_curve(country: str = "EA") -> pd.Series | None:
    """Term spread (10y minus short rate), monthly. Inversion (negative) is the
    classic recession leading signal. Uses ECB SDW for the euro area.

    Returns the SPREAD series (10y - 3m), monthly, or None.
    """
    import requests
    # ECB Statistical Data Warehouse — euro area government benchmark yields.
    # 10y: FM.M.U2.EUR.4F.BB.U2_10Y.YLD ; 3m proxy via money market.
    series = {
        "10y": "FM.M.U2.EUR.4F.BB.U2_10Y.YLD",
        "3m": "FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA",
    }
    out = {}
    for label, key in series.items():
        try:
            url = (f"https://data-api.ecb.europa.eu/service/data/FM/{key.split('.',1)[1]}"
                   f"?format=csvdata")
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                continue
            df = pd.read_csv(io.BytesIO(r.content))
            tcol = next((c for c in df.columns if "TIME_PERIOD" in str(c).upper()), None)
            vcol = next((c for c in df.columns if "OBS_VALUE" in str(c).upper()), None)
            if not (tcol and vcol):
                continue
            s = pd.Series(df[vcol].to_numpy(),
                          index=pd.to_datetime(df[tcol].astype(str), errors="coerce"))
            out[label] = s.dropna().sort_index()
        except Exception:  # noqa: BLE001
            continue
    if "10y" in out and "3m" in out:
        spread = (out["10y"].resample("ME").mean()
                  - out["3m"].resample("ME").mean()).dropna()
        if len(spread) >= 12:
            return _covers(spread, "EA")
    return None


# registry so the diagnostic can iterate over candidate leading signals
LEADING_FETCHERS = {
    "OECD_CLI": fetch_oecd_cli,
    "yield_curve": fetch_yield_curve,
    "ESI": fetch_eurostat_esi,
}
