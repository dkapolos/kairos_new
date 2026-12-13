"""All-sectors institutional-resilience analysis and cross-sector synthesis.

The single-sector workflow (``resilience.resilience_ranking`` +
``resilience.voc_explains_resilience``) answers for ONE sector. This module runs that
same, unchanged analysis once per supported sector and returns

  * one structured, comparable result per sector (status, metric, crises, R², sample,
    model specification, uncertainty, the complete country/VoC table, extremes, warnings),
  * a cross-sector comparison and a deterministic interpretation generated ONLY from
    those structured results,
  * a conceptual explanatory diagram,
  * ``check_consistency``: every sector number and label in a narrative is validated
    against the structured results.

Nothing here changes a calculation, a resilience definition, a regression specification
or a VoC classification: the per-sector numbers are exactly what the existing functions
return. This module adds orchestration, restructuring and wording around them.

Three different things are kept apart throughout, because they are routinely confused:

  resilience LEVEL   how far value added fell around the crises (``mean_drawdown``, a
                     fraction, comparable across sectors; smaller = more resilient). The
                     0-100 ``resilience_score`` is min-max normalised WITHIN a sector's
                     panel, so it ranks countries inside one sector and is never compared
                     across sectors.
  R²                 how much of the cross-country variation in that sector's score the
                     in-sample model (CPI, ECI, VoC dummies) accounts for. A measure of
                     fit. Not resilience, not an effect size, not causal evidence.
  UNCERTAINTY        what the existing analysis reports about estimation noise (p-values
                     of the coefficients). Absent when the analysis does not provide it.
"""
from __future__ import annotations

import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from . import nace
from .cancel import JobCancelled
from .obs import fields, get_logger

_log = get_logger("resilience_all")

MAX_WORKERS_CAP = 4              # hard ceiling whatever the configuration says
DEFAULT_WORKERS = 1              # sequential unless explicitly raised
DEFAULT_TABLE_TOP = 3            # countries listed as most / least resilient

METRIC = {
    "name": "resilience_score",
    "level_measure": "mean_drawdown",
    "definition": ("Per country, the peak-to-trough fall in real value added (VA_Q) around each "
                   "crisis (peak = the year before, trough = the minimum over the crisis year and "
                   "the next two), averaged over the crises; the 0-100 resilience_score is a "
                   "min-max normalisation of that mean within the sector's panel (100 = smallest "
                   "drawdown, 0 = largest). mean_drawdown is the underlying fraction and is the "
                   "quantity that is comparable across sectors."),
    "scale": "resilience_score is relative to the sector's own panel; mean_drawdown is absolute",
}

_AGGREGATE_CAVEAT = ("The 0-100 resilience score is normalised within each sector, so only "
                     "mean drawdown is compared across sectors.")

# ----------------------------------------------------------------- registry
_ALL_SECTORS_RE = re.compile(
    r"\b(all|every|each|across)\s+(the\s+)?(nace\s+)?(sectors?|industries|industry sectors)\b"
    r"|\b(multi|cross)[- ]sectors?\b|\ball[- ]sectors?\b|\bsector[- ]by[- ]sector\b"
    r"|όλ(ους|οι|ων|α)\s+(τ(ους|ων|α|οι)\s+)?(τομε(ίς|ις|ίς|α|ων|ις)|κλάδ)|κάθε\s+(τομέα|κλάδο)"
    r"|σε\s+όλους\s+τους\s+(τομείς|κλάδους)|όλων\s+των\s+(τομέων|κλάδων)", re.I)


def wants_all_sectors(question: str) -> bool:
    """True when the question asks about every sector rather than one."""
    return bool(_ALL_SECTORS_RE.search(question or ""))


def supported_sectors() -> list[str]:
    """The supported top-level sectors, from the system's own NACE registry (nace.SECTIONS,
    asserted equal to data.loader.NACE_SECTORS in tests) — never a second hard-coded list."""
    return list(nace.SECTIONS)


def _subsector_codes() -> set[str]:
    from .router import _SUBSECTOR_CODES        # the router's sub-sector whitelist (lazy: avoids a cycle)
    return set(_SUBSECTOR_CODES)


def sector_name(code: str) -> str:
    return nace.SECTIONS.get(code) or nace.describe(code)


def resolve_requested(sectors: list[str] | None = None) -> list[str]:
    """``None`` -> every supported sector. An explicit list is validated against the registry
    (sections plus the known sub-sector bands); unknown codes are an error, never ignored."""
    if sectors is None:
        return supported_sectors()
    allowed = set(nace.SECTIONS) | _subsector_codes()
    out: list[str] = []
    unknown: list[str] = []
    for s in sectors:
        code = str(s).strip().upper()
        if code not in allowed:
            unknown.append(code)
        elif code not in out:
            out.append(code)
    if unknown or not out:
        raise ValueError("unsupported sector code(s): " + ", ".join(unknown or ["<none>"]))
    return out


# --------------------------------------------------------------- per-sector run
class SectorAnalysisError(Exception):
    """A sector could not be analysed for a reason whose text is safe to show to the caller."""


def _has_source_data(sector: str) -> tuple[bool, int, int]:
    """(usable, countries_with_source_rows, countries_in_panel). The panel loader substitutes
    synthetic values for anything it cannot find, so a sector with no source rows would otherwise
    be 'analysed' on invented data. Fail such a sector rather than report that."""
    from ..data.loader import DEFAULT_COUNTRIES, _klems_sector_frame
    from .config import CFG
    frame = _klems_sector_frame(CFG.data_dir / "national_accounts_by_sector.xlsx", sector)
    if frame is None or "VA_Q" not in frame.columns:
        return False, 0, len(DEFAULT_COUNTRIES)
    have = frame.loc[frame["VA_Q"].notna(), "country"].nunique()
    return have > 0, int(have), len(DEFAULT_COUNTRIES)


def _default_analyze(sector: str) -> dict[str, Any]:
    """The existing single-sector institutional-resilience analysis, unchanged."""
    from .resilience import cell_resilience, resilience_ranking, voc_explains_resilience
    table = cell_resilience(sector)
    return {"ranking": resilience_ranking(sector),
            "voc": voc_explains_resilience(sector),
            "table": table.to_dict("records")}


def _num(v: Any) -> Any:
    """JSON-safe scalar: NaN/inf -> None, numpy scalars -> Python."""
    if v is None:
        return None
    try:
        if hasattr(v, "item"):
            v = v.item()
    except Exception:  # noqa: BLE001
        pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _row(rec: dict) -> dict:
    return {k: _num(v) for k, v in rec.items()}


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def _structure(sector: str, raw: dict[str, Any], probe: tuple[bool, int, int] | None) -> dict[str, Any]:
    """Restructure one sector's raw analysis output. Values are copied, never recomputed,
    except the plain summary statistics of the existing mean_drawdown column."""
    from .resilience import CRISIS_YEARS
    voc = raw.get("voc") or {}
    ranking = raw.get("ranking") or {}
    if "error" in voc:
        # the existing analysis' own, fixed message ("too few cells with data")
        raise SectorAnalysisError(str(voc["error"])[:120])
    table = [_row(r) for r in (raw.get("table") or [])]
    if not table:
        raise SectorAnalysisError("no countries with data")
    warnings: list[str] = []
    if probe is not None and probe[1] < probe[2]:
        warnings.append(f"source value-added rows exist for {probe[1]} of {probe[2]} panel countries; "
                        "the existing loader fills the others with synthetic values")

    reg = voc.get("regression") or {}
    r2 = reg.get("r2")
    terms = [k for k in (reg.get("coefficients") or {}) if k != "const"]
    if "error" in reg:
        warnings.append("the VoC regression could not be estimated for this sector")
    elif r2 is None:
        warnings.append("VoC regression not estimable: fewer than 8 countries with CPI and ECI")
    explanatory = {
        "r2": r2,
        "r2_kind": "in-sample R² of the VoC/CPI/ECI regression on the sector's resilience score",
        "n_regression": reg.get("n"),
        "n_countries": len(table),
        "specification": {
            "model": "OLS", "dependent": "resilience_score", "terms": terms, "intercept": True,
            "formula": ("resilience_score ~ " + " + ".join(terms)) if terms else None,
            "voc_baseline": "CME (the VoC type without a dummy)" if any(t.startswith("voc_") for t in terms) else None,
        },
        "coefficients": reg.get("coefficients"),
    }
    pvalues = reg.get("pvalues")
    uncertainty = {
        "available": bool(pvalues),
        "pvalues": pvalues or None,
        "r2_confidence_interval": None,
        "note": ("coefficient p-values from the existing regression; the single-sector analysis "
                 "reports no confidence interval for R²"),
    }
    if not pvalues:
        warnings.append("no uncertainty measures available for this sector")

    dd = [r["mean_drawdown"] for r in table if r.get("mean_drawdown") is not None]
    if len(dd) < len(table):
        warnings.append(f"{len(table) - len(dd)} countries have no drawdown")
    level = {
        "measure": "mean_drawdown (fraction of value added; smaller = more resilient)",
        "mean_drawdown": _mean(dd), "median_drawdown": _median(dd),
        "min_drawdown": min(dd) if dd else None, "max_drawdown": max(dd) if dd else None,
        "n_countries": len(dd),
    }
    crises = []
    for name, year in CRISIS_YEARS.items():
        n = sum(1 for r in table if r.get(f"drawdown_{year}") is not None)
        crises.append({"name": name, "year": year, "window": [year, year + 2],
                       "n_countries": n, "covered": n > 0})
    if any(not c["covered"] for c in crises):
        warnings.append("not every crisis is covered: " + ", ".join(c["name"] for c in crises if not c["covered"]))

    def pick(rows: list[dict]) -> list[dict]:
        return [{k: _num(r.get(k)) for k in ("country", "voc", "resilience_score", "mean_drawdown")} for r in rows]

    most = pick((ranking.get("most_resilient") or [])[:DEFAULT_TABLE_TOP])
    least = pick(list(reversed(ranking.get("least_resilient") or []))[:DEFAULT_TABLE_TOP])
    return {
        "sector": sector, "name": sector_name(sector), "status": "completed", "error": None,
        "metric": METRIC,
        "resilience_level": level,
        "explanatory_power": explanatory,
        "uncertainty": uncertainty,
        "crises": crises,
        "sample": {"n_countries": len(table), "n_regression": reg.get("n"),
                   "n_crises_covered": sum(1 for c in crises if c["covered"])},
        "country_table": table,
        "most_resilient_countries": most,
        "least_resilient_countries": least,
        "voc_groups": {"mean_resilience_score": voc.get("voc_means"),
                       "most_resilient": voc.get("most_resilient_voc"),
                       "least_resilient": voc.get("least_resilient_voc")},
        "warnings": warnings,
    }


def _failed(sector: str, reason: str) -> dict[str, Any]:
    return {"sector": sector, "name": sector_name(sector), "status": "failed", "error": reason,
            "metric": METRIC, "resilience_level": None, "explanatory_power": None,
            "uncertainty": None, "crises": [], "sample": None, "country_table": [],
            "most_resilient_countries": [], "least_resilient_countries": [],
            "voc_groups": None, "warnings": [reason]}


def _run_one(sector: str, analyze: Callable[[str], dict], probe: Callable[[str], tuple[bool, int, int]] | None) -> dict:
    """One sector, isolated: any failure becomes a failed sector result with a SANITIZED reason
    (never ``str(exception)``, which can carry paths or credentials). Cancellation propagates."""
    try:
        info = None
        if probe is not None:
            info = probe(sector)
            if not info[0]:
                raise SectorAnalysisError("no source data for this sector")
        return _structure(sector, analyze(sector), info)
    except JobCancelled:
        raise
    except SectorAnalysisError as e:
        reason = str(e)
    except Exception as e:  # noqa: BLE001
        _log.warning("sector analysis failed", extra=fields(sector=sector, error_type=type(e).__name__))
        reason = f"analysis error ({type(e).__name__})"
    return _failed(sector, reason)


def _workers(requested: int | None) -> int:
    if requested is None:
        try:
            requested = int(os.getenv("KAIROS_ALLSECTORS_WORKERS", DEFAULT_WORKERS))
        except ValueError:
            requested = DEFAULT_WORKERS
    return max(1, min(int(requested), MAX_WORKERS_CAP))


def run_all_sectors(sectors: list[str] | None = None, *, analyze: Callable[[str], dict] | None = None,
                    probe: Callable[[str], tuple[bool, int, int]] | None | bool = True,
                    max_workers: int | None = None,
                    on_progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Run the existing per-sector analysis exactly once for each requested sector.

    ``sectors=None`` means every supported sector (never a default sector). Sequential by
    default; ``max_workers`` (or KAIROS_ALLSECTORS_WORKERS) allows a small bounded pool, capped at
    ``MAX_WORKERS_CAP``. ``on_progress(done, total, name)`` is called from the calling thread and may
    raise ``JobCancelled`` to stop the run (pending sectors are not started). A failing sector never
    aborts the others; the response is then ``status="partial"``."""
    requested = resolve_requested(sectors)
    analyze_fn = analyze or _default_analyze
    probe_fn = _has_source_data if probe is True else (probe or None)
    workers = _workers(max_workers)
    total = len(requested)
    results: dict[str, dict] = {}

    def tick(done: int, name: str) -> None:
        if on_progress is not None:
            on_progress(done, total, name)

    if workers == 1:
        for i, code in enumerate(requested):
            tick(i, f"sector {code}")                 # also the cancellation check before each sector
            results[code] = _run_one(code, analyze_fn, probe_fn)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kairos-allsectors") as pool:
            futs = {pool.submit(_run_one, code, analyze_fn, probe_fn): code for code in requested}
            try:
                for n, fut in enumerate(as_completed(futs), start=1):
                    results[futs[fut]] = fut.result()
                    tick(n, f"sector {futs[fut]}")
            except BaseException:
                for f in futs:
                    f.cancel()                          # sectors not yet started are never started
                raise
    ordered = [results[c] for c in requested]
    return assemble(requested, ordered, workers=workers)


# ------------------------------------------------------------ cross-sector result
def assemble(requested: list[str], sector_results: list[dict], *, workers: int = 1) -> dict[str, Any]:
    done = [s for s in sector_results if s["status"] == "completed"]
    failed = [{"sector": s["sector"], "name": s["name"], "reason": s["error"]}
              for s in sector_results if s["status"] == "failed"]
    status = "complete" if len(done) == len(requested) else ("partial" if done else "failed")
    out: dict[str, Any] = {
        "mode": "all_sectors", "status": status, "complete": status == "complete",
        "requested_sectors": list(requested),
        "completed_sectors": [s["sector"] for s in done],
        "failed_sectors": failed,
        "execution": {"max_workers": workers, "sectors_run": len(sector_results)},
        "metric": METRIC,
        "sectors": sector_results,
        "comparison": compare(done),
    }
    out["diagram"] = explanatory_diagram()
    out["synthesis"] = {"text": synthesize(out), "method": "deterministic, generated only from the structured results"}
    return out


def compare(done: list[dict]) -> dict[str, Any]:
    """Side by side, with the three concepts in separate fields."""
    rows = []
    for s in done:
        ex, lv = s["explanatory_power"], s["resilience_level"]
        rows.append({"sector": s["sector"], "name": s["name"],
                     "mean_drawdown": lv["mean_drawdown"], "median_drawdown": lv["median_drawdown"],
                     "r2": ex["r2"], "n_countries": s["sample"]["n_countries"],
                     "n_regression": ex["n_regression"],
                     "n_crises_covered": s["sample"]["n_crises_covered"],
                     "specification": ex["specification"]["formula"],
                     "uncertainty_available": s["uncertainty"]["available"]})
    by_level = sorted((r for r in rows if r["mean_drawdown"] is not None), key=lambda r: r["mean_drawdown"])
    by_r2 = sorted((r for r in rows if r["r2"] is not None), key=lambda r: -r["r2"])
    specs = sorted({r["specification"] for r in rows if r["specification"]})
    ns = [r["n_regression"] for r in rows if r["n_regression"] is not None]
    cov = sorted({r["n_crises_covered"] for r in rows})
    return {
        "table": rows,
        "ranked_by_resilience_level": [{"sector": r["sector"], "mean_drawdown": r["mean_drawdown"]} for r in by_level],
        "ranked_by_r2": [{"sector": r["sector"], "r2": r["r2"]} for r in by_r2],
        "ranked_by_r2_note": "ordering by fit only; R² is not a resilience ranking",
        "heterogeneity": {
            "specifications": specs, "same_specification": len(specs) <= 1,
            "n_regression_range": [min(ns), max(ns)] if ns else None,
            "n_crises_covered_values": cov, "same_crisis_coverage": len(cov) <= 1,
        },
    }


# ------------------------------------------------------------------- diagram
def explanatory_diagram() -> dict[str, Any]:
    nodes = [
        {"id": "structure", "label": "Sector structure & crisis type"},
        {"id": "shock", "label": "Shock exposure / transmission"},
        {"id": "capacity", "label": "Adaptive capacity"},
        {"id": "resilience", "label": "Observed resilience (drawdown-based)"},
        {"id": "institutions", "label": "VoC / institutions"},
    ]
    edges = [
        {"from": "structure", "to": "shock", "kind": "leads_to"},
        {"from": "shock", "to": "capacity", "kind": "leads_to"},
        {"from": "capacity", "to": "resilience", "kind": "leads_to"},
        {"from": "institutions", "to": "capacity", "kind": "affects"},
        {"from": "institutions", "to": "shock", "kind": "may_moderate"},
    ]
    mermaid = "\n".join([
        "flowchart LR",
        '  structure["Sector structure & crisis type"] --> shock["Shock exposure / transmission"]',
        '  shock --> capacity["Adaptive capacity"]',
        '  capacity --> resilience["Observed resilience (drawdown-based)"]',
        '  institutions["VoC / institutions"] -->|affects| capacity',
        '  institutions -. may moderate .-> shock',
    ])
    ascii_ = "\n".join([
        "Sector structure & crisis type",
        "   -> Shock exposure / transmission",
        "   -> Adaptive capacity",
        "   -> Observed resilience (drawdown-based)",
        "",
        "VoC / institutions: affect adaptive capacity, and may moderate shock transmission",
    ])
    return {"type": "conceptual", "title": "How sector, crisis and institutions relate to observed resilience",
            "nodes": nodes, "edges": edges, "mermaid": mermaid, "ascii": ascii_,
            "note": ("Conceptual framework only. The analysis measures drawdowns and the fit of a VoC/CPI/ECI "
                     "regression; it does not estimate shock transmission, adaptive capacity or any moderation.")}


# ----------------------------------------------------------------- synthesis
def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _r2(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def synthesize(res: dict[str, Any]) -> str:
    """The interpretation, written ONLY from the structured results in ``res``."""
    done = [s for s in res["sectors"] if s["status"] == "completed"]
    req = res["requested_sectors"]
    L: list[str] = []
    if res["status"] == "complete":
        L.append(f"Cross-sector institutional resilience: all {len(req)} requested sectors completed.")
    elif res["status"] == "partial":
        bad = ", ".join(f"sector {f['sector']} ({f['reason']})" for f in res["failed_sectors"])
        L.append(f"PARTIAL result: {len(done)} of {len(req)} requested sectors completed. "
                 f"Not analysed: {bad}. This is not a complete all-sector analysis.")
    else:
        bad = ", ".join(f"sector {f['sector']} ({f['reason']})" for f in res["failed_sectors"])
        L.append(f"No requested sector could be analysed ({bad}). No cross-sector comparison is available.")
        return "\n".join(L)

    cmp_ = res["comparison"]
    by = {s["sector"]: s for s in done}
    L += ["", "Resilience levels (how far value added fell around the crises, smaller drawdown = more resilient)."]
    lv = cmp_["ranked_by_resilience_level"]
    if lv:
        a, z = lv[0], lv[-1]
        L.append(f"The smallest mean drawdown is in sector {a['sector']} ({by[a['sector']]['name']}) at "
                 f"mean drawdown {_pct(a['mean_drawdown'])} and the largest in sector {z['sector']} "
                 f"({by[z['sector']]['name']}) at mean drawdown {_pct(z['mean_drawdown'])}. " + _AGGREGATE_CAVEAT)

    L += ["", "Explanatory power (R²). R² is the share of cross-country variation in a sector's resilience score "
              "accounted for by the in-sample model of CPI, ECI and VoC dummies. It measures fit. It is not a "
              "resilience level, not a percentage increase and not causal evidence, so a higher R² does not mean a "
              "more resilient sector."]
    r2s = cmp_["ranked_by_r2"]
    if len(r2s) >= 2:
        h, l = r2s[0], r2s[-1]
        L.append(f"The fit is highest in sector {h['sector']} (R²={_r2(h['r2'])}) and lowest in sector {l['sector']} "
                 f"(R²={_r2(l['r2'])}), i.e. institutions account for more of the cross-country variation in the "
                 f"former, within each sector's own sample.")
    elif len(r2s) == 1:
        L.append(f"Only sector {r2s[0]['sector']} has an estimable R² (R²={_r2(r2s[0]['r2'])}).")
    missing = [s["sector"] for s in done if s["explanatory_power"]["r2"] is None]
    if missing:
        L.append("No R² is available for sector " + ", sector ".join(missing) + ".")

    het = cmp_["heterogeneity"]
    L += ["", "Samples, crisis coverage and specifications."]
    if het["n_regression_range"]:
        lo, hi = het["n_regression_range"]
        L.append("The regressions use " + (f"{lo} countries in every sector" if lo == hi
                                           else f"between {lo} and {hi} countries depending on the sector")
                 + ", so R² values rest on small and unequal samples.")
    L.append("All sectors share one model specification." if het["same_specification"] and het["specifications"]
             else "The model specifications differ between sectors, so R² values are less directly comparable.")
    L.append("Every sector covers the same number of crises." if het["same_crisis_coverage"]
             else "Crisis coverage differs between sectors.")

    L += ["", "Per sector:"]
    for s in done:
        ex, lv_ = s["explanatory_power"], s["resilience_level"]
        most = s["most_resilient_countries"][:1]
        least = s["least_resilient_countries"][:1]
        bits = [f"- sector {s['sector']} ({s['name']}): mean drawdown {_pct(lv_['mean_drawdown'])}, "
                f"R²={_r2(ex['r2'])}"]
        if ex["n_regression"] is not None:
            bits.append(f"regression n={ex['n_regression']}")
        bits.append(f"{s['sample']['n_countries']} countries")
        if most:
            bits.append(f"most resilient {most[0]['country']} ({most[0]['voc']})")
        if least:
            bits.append(f"least resilient {least[0]['country']} ({least[0]['voc']})")
        L.append(", ".join(bits) + ".")
    no_unc = [s["sector"] for s in done if not s["uncertainty"]["available"]]
    L += ["", "Uncertainty. The existing analysis reports coefficient p-values only and no confidence interval for R²."
          + (" No uncertainty measures are available for sector " + ", sector ".join(no_unc) + "." if no_unc else "")]
    L += ["", "How to read this (conceptual diagram, not an estimated model):", "```", res["diagram"]["ascii"], "```",
          "These are descriptive, in-sample results from a small number of countries and crises. "
          "They do not establish causal mechanisms between institutions and resilience."]
    return "\n".join(L)


# --------------------------------------------------------------- consistency
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_R2_VAL = re.compile(r"R\s*(?:²|2|-squared| squared)\s*(?:[=:≈]|of|is|was)?\s*(-?\d*\.\d+)", re.I)
_DD_VAL = re.compile(r"mean drawdown\s*(?:of|is|was|[=:])?\s*(\d+(?:\.\d+)?)\s*%", re.I)
_N_VAL = re.compile(r"regression n\s*=\s*(\d+)", re.I)
_CTRY_VAL = re.compile(r"\b(\d+)\s+countries\b", re.I)
_SEC_REF = re.compile(r"\b(?:[Ss]ector|[Ss]ection|NACE)\s+([A-Z][0-9A-Z]*(?:-[0-9A-Z]+)?)\b")
_CAUSAL_R2 = re.compile(r"R\s*(?:²|2)[^\n]{0,80}\b(causes?|caused|drives?|leads? to|results? in)\b"
                        r"|\b(percent(age)?\s+(increase|rise|gain))[^\n]{0,40}R\s*(?:²|2)"
                        r"|R\s*(?:²|2)[^\n]{0,40}\b(percent(age)?\s+(increase|rise|gain))", re.I)
_R2_AS_LEVEL = re.compile(r"\b(highest|largest|greatest|higher|lowest|smallest|lower)\s+R\s*(?:²|2)\b[^\n]{0,70}"
                          r"\b(most|more|least|less)\s+resilien", re.I)
_COMPLETE_CLAIM = re.compile(r"\ball\s+(?:\d+\s+)?(?:requested\s+|supported\s+)?sectors?\s+(?:were\s+|was\s+|are\s+|have been\s+)?"
                             r"(?:successfully\s+)?(?:completed|analy[sz]ed|covered)"
                             r"|(?<!not a )(?<!not an )\bcomplete (?:all-sector|cross-sector) analysis", re.I)


_NEG = re.compile(r"\b(not|never|no|cannot|isn't|doesn't|does not|do not)\b", re.I)


def _negated(sent: str, m: re.Match) -> bool:
    """The claim is being denied ("R² is not a percentage increase"), which is what the text should say."""
    return bool(_NEG.search(sent[max(0, m.start() - 40):m.end()]))


def check_consistency(text: str, res: dict[str, Any]) -> list[str]:
    """Violations in a cross-sector narrative, validated against the structured results.

    Every R², mean drawdown, sample size and country count is checked against the sector it
    is attached to (the nearest preceding sector reference in the sentence); a sector that is
    not in the results, a label that belongs to another sector, R² used as resilience or as a
    cause, and any claim of completeness for a partial result are all rejected."""
    out: list[str] = []
    by = {s["sector"]: s for s in res.get("sectors", [])}
    # every registry sector (not only those in this result) so a label borrowed from ANY other sector is caught
    names = {c: n.lower() for c, n in nace.SECTIONS.items()} | {c: s["name"].lower() for c, s in by.items()}
    all_r2 = {s["explanatory_power"]["r2"] for s in by.values()
              if s["status"] == "completed" and s["explanatory_power"]["r2"] is not None}
    for sent in _SENT.split(text or ""):
        if not sent.strip():
            continue
        refs = [(m.start(), m.group(1)) for m in _SEC_REF.finditer(sent)]
        for _, code in refs:
            if code not in by:
                out.append(f"references sector {code}, which is not in the structured results: “{sent.strip()[:120]}”")
        # a label belonging to another sector placed next to this sector's code
        for m in re.finditer(r"\b(?:[Ss]ector|[Ss]ection)\s+([A-Z][0-9A-Z]*(?:-[0-9A-Z]+)?)\s*[\(—–:-]\s*([^)\n,;:.]{3,70})", sent):
            code, label = m.group(1), m.group(2).strip().lower()
            for other, nm in names.items():
                if other != code and nm and label.startswith(nm[:25]) and not (code in names and label.startswith(names[code][:25])):
                    out.append(f"labels sector {code} with the name of sector {other} ({nace.SECTIONS.get(other, other)}): “{sent.strip()[:120]}”")

        def owner(pos: int) -> str | None:
            before = [c for p, c in refs if p <= pos and c in by]
            if before:
                return before[-1]
            after = [c for p, c in refs if p > pos and c in by]
            return after[0] if after else None

        for m in _R2_VAL.finditer(sent):
            val = float(m.group(1))
            o = owner(m.start())
            if o is None:
                if not any(abs(val - r) < 5e-4 for r in all_r2):
                    out.append(f"R²={val} matches no sector in the structured results: “{sent.strip()[:120]}”")
                continue
            exp = by[o]["explanatory_power"]["r2"] if by[o]["status"] == "completed" else None
            if exp is None:
                out.append(f"gives R²={val} for sector {o}, which has no R² in the structured results")
            elif abs(val - exp) > 5e-4:
                out.append(f"wrong R² for sector {o}: text says {val}, structured result is {exp}")
        for m in _DD_VAL.finditer(sent):
            o = owner(m.start())
            if o and by[o]["status"] == "completed":
                exp = by[o]["resilience_level"]["mean_drawdown"]
                if exp is None or abs(float(m.group(1)) - exp * 100) > 0.051:
                    out.append(f"wrong mean drawdown for sector {o}: text says {m.group(1)}%, "
                               f"structured result is {None if exp is None else round(exp * 100, 1)}%")
        for m in _N_VAL.finditer(sent):
            o = owner(m.start())
            if o and by[o]["status"] == "completed" and int(m.group(1)) != by[o]["explanatory_power"]["n_regression"]:
                out.append(f"wrong regression n for sector {o}: text says {m.group(1)}, "
                           f"structured result is {by[o]['explanatory_power']['n_regression']}")
        for m in _CTRY_VAL.finditer(sent):
            o = owner(m.start())
            if o and by[o]["status"] == "completed" and int(m.group(1)) != by[o]["sample"]["n_countries"]:
                out.append(f"wrong country count for sector {o}: text says {m.group(1)}, "
                           f"structured result is {by[o]['sample']['n_countries']}")
        m = _CAUSAL_R2.search(sent)
        if m and not _negated(sent, m):
            out.append(f"treats R² as causal or as a percentage increase: “{sent.strip()[:120]}”")
        m = _R2_AS_LEVEL.search(sent)
        if m and not _negated(sent, m):
            out.append(f"treats a higher or lower R² as a more or less resilient sector: “{sent.strip()[:120]}”")
        if res.get("status") != "complete" and _COMPLETE_CLAIM.search(sent):
            out.append(f"claims the all-sector analysis is complete although the result is {res.get('status')}: "
                       f"“{sent.strip()[:120]}”")
    if res.get("status") != "complete" and text and not re.search(r"\b(partial|not analy[sz]ed|no requested sector)\b", text, re.I):
        out.append("does not state that the result is partial although sectors failed")
    return out[:12]
