"""Where does this country's sector actually SELL? (thesis: value-chain
integration / proximity to target markets — e.g. Dromeas, a Greek furniture
maker, selling mainly to the German public sector: scale and buyer identity
matter as much as macro fundamentals).

Eurostat's `EXT_TEC03` ("Trade by partner country and NACE Rev. 2 activity")
gives real bilateral EXPORT/IMPORT values, by REPORTING country x PARTNER
country x broad sector group, live and current through the latest year —
the closest EU-wide, live data to an actual "who do we sell to" answer.

Honesty note (same convention as comparative_advantage.py / cross_country.py):
Eurostat only publishes this partner breakdown for THREE broad groups —
"B-E" (goods-producing industry), "G" (wholesale/retail), and a residual
"A_F_H-U" catch-all for everything else (agriculture, construction, most
services). It cannot isolate furniture (C31) or dairy (C1051) specifically —
only whichever of those three buckets a KAIROS single-letter sector falls
into. That is a real limit of the published series, not a shortcut taken
here. For a specific case (Dromeas -> the German government), treat this
module's numbers as the macro backdrop (does Greek industry as a whole lean
toward Germany as an export market, and is that growing or shrinking) and
the specific buyer identity / contract terms as a qualitative case-study
anchor no Eurostat series captures at that granularity.
"""
from __future__ import annotations
import pandas as pd

from .live_cache import cached_fetch
from ..data.loader import _EUROSTAT2_TO_ISO3

_ISO3_TO_GEO: dict[str, str] = {}
for _geo, _iso3 in _EUROSTAT2_TO_ISO3.items():
    _ISO3_TO_GEO.setdefault(_iso3, _geo)

# The only 3 groups Eurostat publishes this partner breakdown for.
_NACE_GROUP_FOR = {**{c: "B-E" for c in "BCDE"}, "G": "G"}
_RESIDUAL_GROUP = "A_F_H-U"

# Eurostat EXT_TEC03 "partner" values that are REGION AGGREGATES, not a real
# bilateral trading partner (e.g. "EXT_EU" = all non-EU countries combined,
# "WORLD" = everyone) — excluded so "top markets" lists actual countries.
_AGGREGATE_PARTNERS = {
    "INT_EU", "INT_EU_NAL", "EXT_EU", "EXT_EU_NAL", "EUR_OTH", "AFR_N",
    "AFR_OTH", "AME_N", "AME_C_CRB", "AME_S", "ASI_NME", "ASI_OTH",
    "OCE_PLR", "WORLD",
}


def _group_for(sector_letter: str) -> str:
    # First character only: `sector` may be an EU KLEMS sub-sector band
    # ("C10-C12", "G45") rather than a bare section letter — Eurostat's
    # EXT_TEC03 partner breakdown is section-level regardless, so a band
    # still belongs to its section's group (e.g. "C10-C12" -> "B-E").
    return _NACE_GROUP_FOR.get(sector_letter[0].upper(), _RESIDUAL_GROUP)


@cached_fetch(ttl_seconds=6 * 3600)
def _fetch_trade(geo: str, group: str, flow: str) -> pd.DataFrame | None:
    import eurostat
    try:
        df = eurostat.get_data_df("EXT_TEC03", filter_pars={
            "geo": [geo], "nace_r2": [group], "stk_flow": [flow], "unit": ["THS_EUR"],
        })
    except Exception:  # noqa: BLE001
        return None
    return df if df is not None and not df.empty else None


def top_target_markets(sector: str, country: str, top_n: int = 5,
                       flow: str = "EXP", as_of_year: int | None = None) -> dict:
    """Top `flow` ("EXP" or "IMP") partner countries for `country`'s broad
    sector group, from the latest 2 years of Eurostat EXT_TEC03 — value plus
    year-on-year growth. Purely informational context (not folded into the
    NPV/RCA ranking — "who you sell to" doesn't determine "where to locate"
    the same way specialization does; same "color, not a ranking input"
    convention as supply_chain.py's recent_events).

    `as_of_year`: restrict to years at or before this one (default None:
    truly latest) — a point-in-time reconstruction for a past quarter
    (twin.py), instead of always today's newest figures."""
    geo = _ISO3_TO_GEO.get(country.upper(), country.upper()[:2])
    group = _group_for(sector)
    df = _fetch_trade(geo, group, flow)
    if df is None:
        return {"sector": sector, "country": country, "flow": flow,
                "sector_group": group, "top_markets": [],
                "note": "No live Eurostat EXT_TEC03 data for this country/group."}

    year_cols = sorted((c.strip() for c in df.columns if c.strip().isdigit()), key=int)
    if as_of_year is not None:
        year_cols = [y for y in year_cols if int(y) <= as_of_year]
    if not year_cols:
        return {"sector": sector, "country": country, "flow": flow,
                "sector_group": group, "top_markets": [], "note": "No year columns returned."}
    latest = year_cols[-1]
    prev = year_cols[-2] if len(year_cols) > 1 else None

    rows = []
    for _, r in df.iterrows():
        p = str(r.get("partner", "")).strip()
        if not p or p in _AGGREGATE_PARTNERS:
            continue
        v = r.get(latest)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        v = float(v)
        growth = None
        pv = r.get(prev) if prev else None
        if pv is not None and not (isinstance(pv, float) and pd.isna(pv)) and float(pv) != 0:
            growth = round(100 * (v - float(pv)) / float(pv), 1)
        rows.append({"partner": p, "export_value_th_eur" if flow == "EXP" else
                     "import_value_th_eur": round(v, 1), "yoy_growth_pct": growth})
    rows.sort(key=lambda x: x.get("export_value_th_eur", x.get("import_value_th_eur", 0)),
             reverse=True)

    return {
        "sector": sector, "sector_group": group, "country": country,
        "flow": flow, "year": latest, "top_markets": rows[:top_n],
        "interpretation": (
            f"{country}'s top {flow.lower()} market for sector group {group} "
            f"({latest}): {rows[0]['partner']}" if rows else "No partner data."
        ),
        "note": ("Eurostat EXT_TEC03 only publishes this partner breakdown for 3 broad "
                "groups (B-E industry / G trade / A_F_H-U residual), not per NACE "
                "class — coarse but live and current through the latest year."),
    }
