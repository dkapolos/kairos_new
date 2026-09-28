"""FDI flows by sector (thesis: is capital actually flowing INTO this
country/sector, and how fast) — OECD's BMD4 "FDI flows by economic activity"
series, the real live counterpart to comparative_advantage.py's RCA (stock
of specialization) and target_markets.py's trade partners (who buys the
output). Together the three answer: where is the sector concentrated (RCA),
who is it selling to (target_markets), and is foreign capital backing it
(this module).

Honesty note: this gives real, live, country x NACE-section-letter x year net
FDI inward flow (OECD dataflow `DF_FDI_FLOW_IND`) — but NOT a greenfield vs
M&A split. No free/public API publishes that split; it exists only in
UNCTAD's annual World Investment Report annex tables (PDF/Excel, not a live
query) or commercial trackers (fDi Markets, Refinitiv). So "is FDI flowing
in, growing, and in which sector" is answerable here; "is that FDI new
capacity or an acquisition of an existing firm" is not — say so rather than
guess.

Same query pattern as leading_indicators.py's fetch_oecd_cli (OECD SDMX REST,
CSV format) and the same "OECD rate-limits at ~20 req/hr" constraint that
comment documents — with ~20-30 countries per sector this can burn through
that budget in one pipeline run, so results are cached to DISK (not just the
in-process `cached_fetch` TTL other fetchers use), keyed by
(country, activity), refreshed only after 30 days — annual data has no
reason to be re-fetched more often, and a disk cache survives process
restarts where an in-memory one would force a re-fetch straight into the
rate limit.
"""
from __future__ import annotations
import io
import json
import time
from pathlib import Path
import pandas as pd

from .config import CFG

_CACHE_DIR = CFG.out_dir / "fdi_cache"
_CACHE_TTL_S = 30 * 24 * 3600  # 30 days — annual data, and protects the OECD rate limit

# OECD's BMD4 FDI-by-activity series uses ISIC Rev.4 section letters, which
# match NACE Rev.2 section letters 1:1 at this level — no crosswalk needed.
_FIXED = dict(measure="T_FA_F", unit="USD_EXC", principle="DI",
             entry="NET_FDI", entity="ALL", comp="D", sector="S1",
             counterpart="W", level="IMC", freq="A", collection="CTRY_IND")


def _cache_path(country_iso3: str, activity: str) -> Path:
    return _CACHE_DIR / f"{country_iso3}_{activity}.json"


def _load_disk_cache(country_iso3: str, activity: str) -> pd.Series | None:
    p = _cache_path(country_iso3, activity)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text())
        if time.time() - payload["fetched_at"] > _CACHE_TTL_S:
            return None
        return pd.Series(payload["values"], index=[int(y) for y in payload["years"]]).sort_index()
    except Exception:  # noqa: BLE001
        return None


def _save_disk_cache(country_iso3: str, activity: str, s: pd.Series) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(country_iso3, activity).write_text(json.dumps(
            {"fetched_at": time.time(), "years": [int(y) for y in s.index],
             "values": [float(v) for v in s.to_numpy()]}))
    except Exception:  # noqa: BLE001
        pass  # a failed cache write must never break the fetch itself


def fetch_fdi_flow_series(country_iso3: str, activity: str = "_T") -> pd.Series | None:
    """Net inward FDI financial flow (USD million) for one country x ISIC/
    NACE section letter, indexed by year. `activity="_T"` for the whole
    economy. Returns None (never a fabricated series) if OECD has no data
    for this combination or the request fails/rate-limits."""
    cached = _load_disk_cache(country_iso3, activity)
    if cached is not None:
        return cached.copy()

    key = (f"{country_iso3}.{_FIXED['measure']}.{_FIXED['unit']}.{_FIXED['principle']}."
          f"{_FIXED['entry']}.{_FIXED['entity']}.{_FIXED['comp']}.{_FIXED['sector']}."
          f"{_FIXED['counterpart']}.{_FIXED['level']}.{activity}.{_FIXED['freq']}."
          f"{_FIXED['collection']}")
    url = (f"https://sdmx.oecd.org/public/rest/data/OECD.DAF.INV,DSD_FDI@DF_FDI_FLOW_IND,1.0/"
          f"{key}?format=csvfilewithlabels")
    headers = {"User-Agent": "Mozilla/5.0",
              "Accept": "application/vnd.sdmx.data+csv; charset=utf-8"}
    try:
        import requests
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code != 200 or not r.text.strip():
            return None
        df = pd.read_csv(io.StringIO(r.text))
        if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
            return None
        df = df[["TIME_PERIOD", "OBS_VALUE"]].dropna()
        if df.empty:
            return None
        s = pd.Series(df["OBS_VALUE"].to_numpy(), index=df["TIME_PERIOD"].astype(int).to_numpy())
        s = s.groupby(s.index).mean().sort_index()
    except Exception:  # noqa: BLE001
        return None
    _save_disk_cache(country_iso3, activity, s)
    return s.copy()


def fdi_flow_by_country(sector: str, countries: list[str],
                        as_of_year: int | None = None) -> dict[str, dict]:
    """{country: {"net_inflow_usd_m", "year", "yoy_growth_pct"}} — latest-year
    (or, with `as_of_year`, latest year AT OR BEFORE it — a point-in-time
    reconstruction for a past quarter, twin.py) snapshot per country for
    KAIROS's single-NACE-letter `sector`, for narrative use (mirrors
    comparative_advantage.rca_by_country / target_markets.top_target_markets
    — informational context, not folded into the NPV/RCA ranking, since flow
    direction doesn't determine location choice the way specialization does)."""
    out = {}
    for c in countries:
        s = fetch_fdi_flow_series(c.upper(), sector.upper())
        if s is None or s.empty:
            continue
        if as_of_year is not None:
            s = s[s.index <= as_of_year]
            if s.empty:
                continue
        latest_year = int(s.index[-1])
        entry = {"net_inflow_usd_m": round(float(s.iloc[-1]), 1), "year": latest_year}
        if len(s) > 1 and s.iloc[-2] != 0:
            entry["yoy_growth_pct"] = round(
                float(100 * (s.iloc[-1] - s.iloc[-2]) / abs(s.iloc[-2])), 1)
        out[c.upper()] = entry
    return out
