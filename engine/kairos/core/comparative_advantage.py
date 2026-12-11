"""Sector-specific comparative advantage — the missing "why THIS country for
THIS sector" layer (thesis: international division of labour / location
factors).

KAIROS's country ranking (agent_output's top_cell, via NPV/XAI in decision.py)
is driven only by macro forecast/crisis/supply-chain signals, which
structurally favour the same large economy for every sector. That misses the
real reason a Greek yoghurt producer, an Italian parmesan maker, a Dutch/
German mid-market cheese maker and a French luxury-goods house each pick a
different country: sector-specific specialization and reputation, not
country size. This module adds that missing layer from two independent,
live Eurostat sources — fetched with `eurostat.get_data_df()`, the exact
package/pattern live_cache.py's other fetchers already use (see
`fetch_eurostat_sector`), so it shares the same caching and "never crash the
pipeline" conventions.

  - Structural Business Statistics (`sbs_na_ind_r2`, industry NACE B-E, down
    to 4-digit classes — e.g. "C1051" dairy, "C1013" meat/poultry products,
    "C1102" wine) -> value added at factor cost (indicator V12150) per
    country. Compared against each country's total non-financial-business-
    economy VA (`sbs_na_sca_r2`, aggregate "B-N_S95_X_K"), this gives a
    Balassa-style Revealed Comparative Advantage (RCA) index:

        RCA_c = (VA_sector,c / VA_total,c) / (VA_sector,basket / VA_total,basket)

    where "basket" sums the countries actually being compared (see note
    below). RCA > 1 means the country is MORE concentrated in this sector
    than its overall economic weight would predict — real specialization,
    not just absolute size. This is the same variable family (value added)
    the rest of KAIROS is built on (cross_country.py, cross_sector.py), so
    it slots in as a consistent additional signal rather than a new metric.

  - Business demography (`bd_size`) -> enterprise birth/death rate for the
    sector in the country, at the coarser 2-digit NACE grouping this
    dataset supports (e.g. "C10-C12" for food/beverage/tobacco). A high
    birth rate with a low death rate signals an actively forming cluster;
    the reverse signals a maturing or declining one — independent
    information from the RCA level (a sector can be highly specialized AND
    declining, e.g. a mature cluster living off legacy reputation).

Honesty notes (same convention as cross_country.py's demeaning / xai.py's
counterfactual):
  - No official EU27 aggregate is reliably published at fine NACE
    granularity, so the RCA "basket" is the sum across the countries the
    caller actually asked to compare — an explicit, documented
    approximation, not the true EU27 figure.
  - Each series uses its own latest available year independently (SBS and
    business demography publish on different lags/schedules) — a same-year
    match isn't guaranteed. Structural specialization ratios move slowly,
    so a 1-2 year mismatch is a minor caveat, not a validity problem, but it
    is surfaced in the result rather than hidden.
  - A country/sector cell with no data returns `None` fields rather than a
    fabricated number (same "honest None over a fabricated signal"
    convention as nowcasting.py and cross_country.py's news_sentiment).
"""
from __future__ import annotations
import datetime as _dt
import json
import logging
import re
import time

import numpy as np
import pandas as pd

from .live_cache import cached_fetch

log = logging.getLogger("kairos.rca")
# Last fetch error per source, filled by the fetchers below. They still return None (their many callers rely
# on that), but a failure is no longer silent: it is logged here and surfaced by rca_panel().
FETCH_ERRORS: dict[str, str] = {}


def _note_failure(source: str, detail: str, exc: Exception | None) -> None:
    msg = f"{source} {detail}: " + (f"{type(exc).__name__}: {str(exc)[:120]}" if exc else "empty result")
    FETCH_ERRORS[source] = msg
    log.warning("RCA fetch problem — %s", msg)
from ..data.loader import _EUROSTAT2_TO_ISO3

# Reverse of loader.py's geo->ISO3 map. dict insertion order keeps the FIRST
# geo code seen as the canonical one where two collapse to the same ISO3
# (EL before GR -> GRC uses "EL"; UK before GB -> GBR uses "UK"), matching
# Eurostat's own preferred spelling.
_ISO3_TO_GEO: dict[str, str] = {}
for _geo, _iso3 in _EUROSTAT2_TO_ISO3.items():
    _ISO3_TO_GEO.setdefault(_iso3, _geo)

_YEARS = [str(y) for y in range(2005, 2026)]
_TOTAL_ECONOMY_NACE = "B-N_S95_X_K"  # non-financial business economy aggregate

# Eurostat splits Structural Business Statistics across separate tables by
# NACE section — there is no single "all sectors" SBS table. K (financial/
# insurance) and everything outside B-N,S95 (A, O-U: agriculture, public
# admin, education, health, arts, households) simply have no SBS coverage —
# RCA is honestly undefined there (see module docstring), not a bug.
_SBS_TABLE_BY_SECTION = {
    **{c: "sbs_na_ind_r2" for c in "BCDE"},
    "F": "sbs_na_con_r2",
    "G": "sbs_na_dt_r2",
    **{c: "sbs_na_1a_se_r2" for c in "HIJLMN"},
}


_BAND = re.compile(r"^([A-Z])(\d{2})-([A-Z])(\d{2})$")


def _band_codes(nace_class: str) -> list[str] | None:
    """'C10-C12' -> ['C10','C11','C12'], 'J62-J63' -> ['J62','J63'] (same section, <= 10 divisions).
    SBS has no range codes but does publish each 2-digit division, so a band's value added is the SUM of its
    divisions. Anything else hyphenated (D-E, M-N, O-Q, R-S) has no division decomposition -> None."""
    m = _BAND.match(nace_class or "")
    if m and m.group(1) == m.group(3) and 0 < int(m.group(4)) - int(m.group(2)) <= 10:
        return [f"{m.group(1)}{i:02d}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
    return None


def _sbs_table_for(nace_class: str) -> str | None:
    # A hyphenated EU KLEMS sub-sector BAND ("C10-C12", "J62-J63"...) is not
    # a real Eurostat SBS nace_r2 codelist value — SBS wants a section letter
    # or a specific 2/3/4-digit class (e.g. "C20", "C1051"), never a range.
    # Sending one anyway doesn't fail fast: the live eurostat package's
    # provider-fallback + retry logic can take 20-45+ MINUTES to surface the
    # resulting INVALID_QUERY_DIMENSION_VALUE fault (observed live). Treat it
    # the same as "no SBS coverage" (RCA honestly undefined) up front instead
    # — router.extract_sectors() can hand this module a band directly
    # (router.py's _SUBSECTOR_WORDS), so this guard must live here, not just
    # at the caller.
    if "-" in nace_class:
        return _SBS_TABLE_BY_SECTION.get(nace_class[0].upper()) if _band_codes(nace_class) else None
    return _SBS_TABLE_BY_SECTION.get(nace_class[0].upper())


def _to_geo(countries: list[str]) -> list[str]:
    return [_ISO3_TO_GEO.get(c.upper(), c.upper()[:2]) for c in countries]


def _latest_by_geo(df: pd.DataFrame | None, as_of_year: int | None = None,
                   n_codes: int = 1) -> dict[str, tuple[float, str]]:
    """{geo: (value, year)} using each row's most recent non-null year AT OR
    BEFORE `as_of_year` (default: no cut, truly latest) — the point-in-time
    read a caller reconstructing a past quarter needs, instead of always
    "whatever is newest today" regardless of which quarter was requested."""
    if df is None or df.empty:
        return {}
    geo_col = next((c for c in df.columns if "geo" in c.lower()), None)
    if geo_col is None:
        return {}
    years = [y for y in _YEARS if as_of_year is None or int(y) <= as_of_year]
    out = {}
    if n_codes > 1:       # a band: sum its divisions, in the latest year where every division is published
        for g, sub in df.groupby(geo_col):
            for y in reversed(years):
                if y in df.columns and len(sub) >= n_codes and sub[y].notna().all():
                    out[str(g)] = (float(sub[y].astype(float).sum()), y)
                    break
        return out
    for _, row in df.iterrows():
        for y in reversed(years):
            if y not in df.columns:
                continue
            v = row.get(y)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                out[str(row[geo_col])] = (float(v), y)
                break
    return out


@cached_fetch(ttl_seconds=6 * 3600)  # annual data — cache for hours, not minutes
def _fetch_sbs(countries: tuple[str, ...], nace: str, table: str) -> pd.DataFrame | None:
    import eurostat
    try:
        df = eurostat.get_data_df(
            table,
            filter_pars={"geo": list(countries), "nace_r2": nace.split(","), "indic_sb": ["V12150"]},
        )
    except Exception as e:  # noqa: BLE001
        _note_failure("sbs_sector", f"{table}/{nace}", e)
        return None
    if df is None or df.empty:
        _note_failure("sbs_sector", f"{table}/{nace}", None)
        return None
    return df


@cached_fetch(ttl_seconds=6 * 3600)
def _fetch_sbs_total_economy(countries: tuple[str, ...]) -> pd.DataFrame | None:
    import eurostat
    try:
        df = eurostat.get_data_df(
            "sbs_na_sca_r2",
            filter_pars={"geo": list(countries), "nace_r2": [_TOTAL_ECONOMY_NACE],
                         "indic_sb": ["V12150"]},
        )
    except Exception as e:  # noqa: BLE001
        _note_failure("sbs_total", "sbs_na_sca_r2", e)
        return None
    if df is None or df.empty:
        _note_failure("sbs_total", "sbs_na_sca_r2", None)
        return None
    return df


@cached_fetch(ttl_seconds=6 * 3600)
def _fetch_business_demography(countries: tuple[str, ...], nace: str) -> pd.DataFrame | None:
    import eurostat
    try:
        df = eurostat.get_data_df(
            "bd_size",
            filter_pars={"geo": list(countries), "nace_r2": [nace],
                         "indic_sbs": ["ENT_BRTHR_PC", "ENT_DTHR_PC"],
                         "sizeclas": ["TOTAL"], "age": ["TOTAL"]},
        )
    except Exception:  # noqa: BLE001
        return None
    return df if df is not None and not df.empty else None


def sector_specialization(countries: list[str], nace_class: str,
                          nace_group: str | None = None,
                          as_of_year: int | None = None) -> dict:
    """Comparative-advantage read for one NACE class across a set of countries.

    `nace_class`: fine-grained SBS code for the RCA calc (e.g. "C1051" dairy,
    "C1013" meat products, "C1102" wine, or a bare section letter like "C"
    if no finer read is needed).
    `nace_group`: coarser bd_size code for the demography calc (e.g.
    "C10-C12"); defaults to `nace_class`'s section letter if not given,
    since bd_size doesn't publish at 4-digit granularity.
    `as_of_year`: only use data published for this year or earlier (default
    None: truly latest) — a point-in-time reconstruction for a caller
    rebuilding a past quarter (twin.py), instead of always today's newest
    figures regardless of which quarter was asked for.
    """
    countries = [c.upper() for c in countries]
    geos = tuple(_to_geo(countries))
    group = nace_group or nace_class[0]
    table = _sbs_table_for(nace_class)

    codes = _band_codes(nace_class)
    sector_va = (_latest_by_geo(_fetch_sbs(geos, ",".join(codes) if codes else nace_class, table), as_of_year,
                                len(codes) if codes else 1) if table else {})
    total_va = _latest_by_geo(_fetch_sbs_total_economy(geos), as_of_year)
    demog = _fetch_business_demography(geos, group)
    demog_years = [y for y in _YEARS if as_of_year is None or int(y) <= as_of_year]

    # RCA basket totals: sum across whichever countries actually returned
    # both series (see module docstring — this is an explicit approximation
    # of the "EU share" denominator, not the official EU27 aggregate).
    common = [g for g in geos if g in sector_va and g in total_va]
    basket_sector = sum(sector_va[g][0] for g in common)
    basket_total = sum(total_va[g][0] for g in common)
    basket_share = basket_sector / basket_total if basket_total else None

    by_country = {}
    for c, g in zip(countries, geos):
        entry: dict = {}
        if g in sector_va:
            entry["sector_va_eur_m"] = round(sector_va[g][0], 1)
            entry["sector_va_year"] = sector_va[g][1]
        if g in total_va:
            entry["total_business_va_eur_m"] = round(total_va[g][0], 1)
            entry["total_business_va_year"] = total_va[g][1]
        if g in sector_va and g in total_va and basket_share:
            own_share = sector_va[g][0] / total_va[g][0] if total_va[g][0] else None
            entry["rca"] = round(own_share / basket_share, 2) if own_share else None
        else:
            entry["rca"] = None

        if demog is not None:
            geo_col = next((col for col in demog.columns if "geo" in col.lower()), None)
            sub = demog[demog[geo_col] == g] if geo_col else demog.iloc[0:0]
            for _, row in sub.iterrows():
                val = None
                yr = None
                for y in reversed(demog_years):
                    if y in demog.columns and row.get(y) is not None and not (
                            isinstance(row.get(y), float) and np.isnan(row.get(y))):
                        val, yr = float(row[y]), y
                        break
                if row.get("indic_sbs") == "ENT_BRTHR_PC" and val is not None:
                    entry["birth_rate_pct"] = round(val, 2)
                    entry["birth_rate_year"] = yr
                elif row.get("indic_sbs") == "ENT_DTHR_PC" and val is not None:
                    entry["death_rate_pct"] = round(val, 2)
                    entry["death_rate_year"] = yr
        by_country[c] = entry

    ranked = sorted(
        (c for c in countries if by_country[c].get("rca") is not None),
        key=lambda c: by_country[c]["rca"], reverse=True,
    )
    return {
        "nace_class": nace_class, "nace_group": group, "sbs_table": table,
        "basket_countries": countries, "basket_sector_share": (
            round(basket_share, 4) if basket_share else None),
        "by_country": by_country,
        "ranked_by_rca": ranked,
        "interpretation": (
            (f"Section {nace_class[0]} has no Eurostat SBS coverage (agriculture, "
             f"public admin/education/health/arts, or financial services are "
             f"outside the 'business economy' SBS covers) — RCA undefined. "
             if not table else
             f"RCA basket = {', '.join(countries)}. "
             + (f"Most specialized: {ranked[0]} (RCA={by_country[ranked[0]]['rca']}) — "
                f"over-represented in {nace_class} relative to its overall economic "
                f"weight in this basket. " if ranked else
                "No country had both sector and total-economy VA data for an RCA read. ")
             + "RCA is a location-quotient proxy against the basket of countries "
               "compared, not the official EU27 aggregate — see module docstring.")
        ),
    }


def rca_by_country(sector: str, countries: list[str],
                   as_of_year: int | None = None,
                   product_class: str | None = None) -> dict[str, float]:
    """Thin convenience wrapper for callers (agent_xai) that just want
    {country: rca} for KAIROS's `sector` state field (a section letter or an
    EU KLEMS sub-sector band, e.g. "C10-C12"), with no per-country entry at
    all where RCA is undefined (no data / no SBS coverage for that section)
    — a bare dict a caller can `.get(c)` safely.
    `product_class`: optionally a FINER product-level SBS code than
    `sector` (e.g. sector="C10-C12", product_class="C1051" for dairy
    specifically — see sector_specialization()'s nace_class/nace_group
    split, where this becomes nace_class and `sector` becomes nace_group).
    When omitted, `sector` is used for both (as before).
    `as_of_year`: see sector_specialization()."""
    out = sector_specialization(countries, nace_class=product_class or sector,
                                nace_group=sector, as_of_year=as_of_year)
    return {c: v["rca"] for c, v in out["by_country"].items() if v.get("rca") is not None}


# --------------------------------------------------------------------------
# RCA panel with loud failures, retry, last-good cache and a coverage sanity check
# --------------------------------------------------------------------------
def _cache_path(key: str):
    from .config import CFG
    return CFG.out_dir / "rca_cache" / (re.sub(r"[^A-Za-z0-9_.-]", "_", key) + ".json")


def _load_rca_cache(key: str) -> dict | None:
    try:
        return json.loads(_cache_path(key).read_text())
    except Exception:  # noqa: BLE001
        return None


def _save_rca_cache(key: str, rca: dict, total: int) -> None:
    try:
        p = _cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"rca": rca, "coverage": len(rca), "total": total,
                                 "saved": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}))
    except Exception:  # noqa: BLE001
        log.warning("could not write the RCA last-good cache", exc_info=True)


def rca_panel(sector: str, countries: list[str], product_class: str | None = None,
              as_of_year: int | None = None, attempts: int = 3, sleep=time.sleep) -> tuple[dict, dict]:
    """(rca {country: value}, status) — what agent_xai uses instead of a bare try/except.

    status = {state, coverage, total, attempts, source, message, errors, previous_coverage}
      state "ok"                    live data, coverage as expected
      state "unavailable_by_design" no Eurostat SBS table/decomposition exists for this code (NOT an error)
      state "degraded"              live fetch gave nothing/much less than a previous run -> cached values used
      state "failed"                live fetch gave nothing and there is no cache -> allocation-only, flagged
    A live 0/N after a previous run had coverage is a DATA-PIPELINE ERROR, never a quiet "allocation only"."""
    total = len(countries)
    code = product_class or sector
    key = f"{sector}__{product_class or '-'}"
    st = {"state": "ok", "coverage": 0, "total": total, "attempts": 0, "source": "live", "errors": [],
          "previous_coverage": None, "message": "", "nace": code}
    if _sbs_table_for(code) is None:
        st.update(state="unavailable_by_design",
                  message=f"RCA is undefined for {code}: Eurostat SBS has no table or division breakdown for it "
                          f"(a property of the classification, not a fetch error).")
        return {}, st
    prev = _load_rca_cache(key)
    st["previous_coverage"] = prev["coverage"] if prev else None
    rca: dict = {}
    for i in range(1, attempts + 1):
        FETCH_ERRORS.clear()
        try:
            rca = rca_by_country(sector, countries, as_of_year, product_class)
        except Exception as e:  # noqa: BLE001
            FETCH_ERRORS["exception"] = f"{type(e).__name__}: {str(e)[:120]}"
            rca = {}
        st["attempts"] = i
        if rca:
            break
        st["errors"] = list(FETCH_ERRORS.values()) or ["empty result"]
        log.warning("RCA %s attempt %d/%d returned no data (%s)%s", code, i, attempts, "; ".join(st["errors"]),
                    " — retrying" if i < attempts else "")
        if i < attempts:
            sleep(1.5 * i)
    cov = len(rca)
    st["coverage"] = cov
    if cov:
        _save_rca_cache(key, rca, total)
        st["message"] = f"RCA data: {cov}/{total} countries (live, {st['attempts']} attempt{'s' if st['attempts'] > 1 else ''})."
        if prev and prev["coverage"] >= 4 and cov < prev["coverage"] / 2:
            st.update(state="degraded",
                      message=f"WARNING: RCA coverage fell to {cov}/{total} from {prev['coverage']}/{total} in the "
                              f"previous run ({prev['saved']}) — possible partial Eurostat failure.")
        return rca, st
    err = "; ".join(st["errors"]) or "empty result"
    if prev and prev["coverage"] > 0:
        st.update(state="degraded", source="cache", coverage=prev["coverage"],
                  message=f"DATA-PIPELINE ERROR: RCA coverage fell from {prev['coverage']}/{total} (previous run, "
                          f"{prev['saved']}) to 0/{total} live after {st['attempts']} attempts ({err}). Using the cached "
                          f"values from {prev['saved']} — treat this analysis as degraded.")
        return prev["rca"], st
    st.update(state="failed",
              message=f"WARNING: RCA fetch failed after {st['attempts']} attempts ({err}) and no earlier values are "
                      f"cached — RCA is missing for this run (allocation only). This is a data-fetch problem, not a "
                      f"property of the sector.")
    return {}, st


def business_demography_by_country(sector: str, countries: list[str],
                                   as_of_year: int | None = None,
                                   product_class: str | None = None) -> dict[str, dict]:
    """{country: {"birth_rate_pct", "death_rate_pct"}} — enterprise dynamism
    context alongside RCA (see module docstring), for KAIROS's `sector`
    state field. Piggybacks on sector_specialization()'s cached fetches
    (same TTL cache as rca_by_country — calling both costs one live fetch,
    not two, as long as `as_of_year`/`product_class` match), and drops a
    country entirely if neither rate is available rather than reporting a
    fabricated 0. `product_class`: see rca_by_country(). `as_of_year`: see
    sector_specialization()."""
    out = sector_specialization(countries, nace_class=product_class or sector,
                                nace_group=sector, as_of_year=as_of_year)
    result = {}
    for c, v in out["by_country"].items():
        d = {k: v[k] for k in ("birth_rate_pct", "death_rate_pct") if v.get(k) is not None}
        if d:
            result[c] = d
    return result
