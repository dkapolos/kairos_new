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

from . import data_coverage as DC
from . import nace
from .cancel import JobCancelled
from .obs import fields, get_logger

_log = get_logger("resilience_all")

MAX_WORKERS_CAP = 4              # hard ceiling whatever the configuration says
DEFAULT_WORKERS = 1              # sequential unless explicitly raised
DEFAULT_TABLE_TOP = 3            # countries listed as most / least resilient
MAX_OVERLAPS_LISTED = 6          # longer overlap lists stay in the structured result, not the narrative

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
_QUALIFIER = r"(?:(?:supported|available|remaining|other|υποστηριζόμεν\w*|διαθέσιμ\w*|υπόλοιπ\w*)\s+)?"
_EVERY_SECTOR_RE = re.compile(
    rf"\b(all|every|each|across)\s+(the\s+)?{_QUALIFIER}(nace\s+)?(sectors?|industries|industry sectors)\b"
    r"|\ball[- ]sectors?\b|\bsector[- ]by[- ]sector\b"
    rf"|όλ(ους|οι|ων|α)\s+((τ(ους|ων|α|οι)|οι)\s+)?{_QUALIFIER}(τομε(ίς|ις|ίς|α|ων|ις)|κλάδ)|κάθε\s+(τομέα|κλάδο)"
    rf"|σε\s+όλους\s+τους\s+{_QUALIFIER}(τομείς|κλάδους)|όλων\s+των\s+{_QUALIFIER}(τομέων|κλάδων)", re.I)
_CROSS_SECTOR_RE = re.compile(r"\b(multi|cross)[- ]sectors?\b", re.I)
_NOT_ALL_RE = re.compile(r"\b(?:μην|όχι|not|don'?t)\b(?![^.;!?\n]*\b(?:μόνο|μονάχα|only|just)\b)[^.;!?\n]{0,40}$", re.I)


def names_every_sector(question: str) -> bool:
    """True when the question explicitly asks about every sector ("across all sectors", "όλους τους κλάδους")
    and not when it rules that out ("μην αναλύσεις όλους τους κλάδους")."""
    q = question or ""
    return any(not _NOT_ALL_RE.search(q[:m.start()]) for m in _EVERY_SECTOR_RE.finditer(q))


def wants_all_sectors(question: str) -> bool:
    """True when a resilience question is about every sector rather than one ("cross-sector resilience" included)."""
    return names_every_sector(question) or bool(_CROSS_SECTOR_RE.search(question or ""))


def supported_sectors() -> list[str]:
    """The supported top-level sectors, from the system's own NACE registry (nace.SECTIONS,
    asserted equal to data.loader.NACE_SECTORS in tests) — never a second hard-coded list."""
    return list(nace.SECTIONS)


def _subsector_codes() -> set[str]:
    from .router import _SUBSECTOR_CODES        # the router's sub-sector whitelist (lazy: avoids a cycle)
    return set(_SUBSECTOR_CODES)


def supported_bands() -> list[str]:
    """The EU KLEMS sub-sector bands the engine supports as separate analytical units (C10-C12,
    R-S, ...), from the router's whitelist. Whether a band has source rows in the workbook is
    decided per run (and reported), not assumed here."""
    return sorted(_subsector_codes())


SCOPES = ("sections", "bands", "all")
_CODE_OK = re.compile(r"^[A-Z0-9-]{1,12}$")
_COVERS = re.compile(r"^([A-Z])\d*[A-Z]?(?:-([A-Z])?\d*[A-Z]?)?$")


def level_of(code: str) -> str:
    return "section" if code in nace.SECTIONS else ("band" if code in _subsector_codes() else "unsupported")


def covered_sections(code: str) -> list[str]:
    """The top-level sections a code spans: C10-C12 -> [C], R-S -> [R, S], O-Q -> [O, P, Q], M -> [M]."""
    m = _COVERS.match(code)
    if not m:
        return []
    a, b = m.group(1), m.group(2) or m.group(1)
    return [chr(c) for c in range(ord(a), ord(b) + 1)]


def sector_name(code: str) -> str:
    if code in nace.SECTIONS:
        return nace.SECTIONS[code]
    if code in _subsector_codes() and code[:1] in nace.SECTIONS:
        return nace.describe(code)
    return "unsupported sector code"


def resolve_requested(sectors: list[str] | None = None, scope: str = "sections") -> tuple[list[str], list[str]]:
    """-> (requested codes in order, the subset that is unsupported).

    ``sectors=None`` selects by ``scope``: ``sections`` = the 19 top-level NACE sections (default),
    ``bands`` = every supported sub-sector band, ``all`` = sections then bands. An explicit list is
    validated against the registry and the band whitelist; unknown codes are kept and REPORTED as
    unsupported (never dropped, never replaced by a neighbouring sector)."""
    if scope not in SCOPES:
        raise ValueError("sector_scope must be one of: " + ", ".join(SCOPES))
    if sectors is None:
        base = (list(nace.SECTIONS) if scope == "sections" else supported_bands() if scope == "bands"
                else list(nace.SECTIONS) + supported_bands())
        return base, []
    allowed = set(nace.SECTIONS) | _subsector_codes()
    requested: list[str] = []
    for s in sectors:
        code = str(s).strip().upper()
        code = code if _CODE_OK.match(code) else "<invalid>"
        if code not in requested:
            requested.append(code)
    if not requested:
        raise ValueError("no sectors requested")
    return requested, [c for c in requested if c not in allowed]


# --------------------------------------------------------------- per-sector run
class SectorAnalysisError(Exception):
    """A sector could not be analysed for a reason whose text is safe to show to the caller."""


def _default_probe() -> Callable[[str], dict[str, Any]]:
    """Per-sector data-coverage function (see data_coverage.py); replaced in tests."""
    return DC.make_probe()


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


def _structure(sector: str, raw: dict[str, Any], cov: dict[str, Any] | None) -> dict[str, Any]:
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
    klass, why = DC.classify(cov)
    if cov is not None and (cov["synthetic_rows"] or why):
        warnings.append(f"partly synthetic data: {cov['source_rows']} of {cov['panel_rows']} panel value-added rows "
                        f"are real source rows ({cov['synthetic_rows']} synthetic-filled by the loader), "
                        f"{cov['countries_with_source']} of {cov['countries_in_panel']} countries have source rows")
    warnings += [f"exploratory: {w}" for w in why]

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
        "sector": sector, "name": sector_name(sector), "level": level_of(sector),
        "covers_sections": covered_sections(sector),
        "status": "completed", "error": None, "failure_kind": None,
        "data_coverage": cov, "evidence_class": klass, "evidence_reasons": why,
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


def _failed(sector: str, reason: str, kind: str = "analysis_error", cov: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"sector": sector, "name": sector_name(sector), "level": level_of(sector),
            "covers_sections": covered_sections(sector), "status": "failed", "error": reason,
            "failure_kind": kind, "data_coverage": cov, "evidence_class": None, "evidence_reasons": [],
            "metric": METRIC, "resilience_level": None, "explanatory_power": None,
            "uncertainty": None, "crises": [], "sample": None, "country_table": [],
            "most_resilient_countries": [], "least_resilient_countries": [],
            "voc_groups": None, "warnings": [reason]}


def _run_one(sector: str, analyze: Callable[[str], dict], probe: Callable[[str], dict] | None) -> dict:
    """One sector, isolated: any failure becomes a failed sector result with a SANITIZED reason
    (never ``str(exception)``, which can carry paths or credentials). Cancellation propagates."""
    cov = None
    kind = "analysis_error"
    try:
        if probe is not None:
            cov = probe(sector)
            if cov["source_rows"] == 0:
                kind = "no_source_data"
                raise SectorAnalysisError("no source data for this sector (the loader would substitute synthetic values)")
        kind = "insufficient_data"
        return _structure(sector, analyze(sector), cov)
    except JobCancelled:
        raise
    except SectorAnalysisError as e:
        reason = str(e)
    except Exception as e:  # noqa: BLE001
        _log.warning("sector analysis failed", extra=fields(sector=sector, error_type=type(e).__name__))
        reason, kind = f"analysis error ({type(e).__name__})", "analysis_error"
    return _failed(sector, reason, kind, cov)


def _workers(requested: int | None) -> int:
    if requested is None:
        try:
            requested = int(os.getenv("KAIROS_ALLSECTORS_WORKERS", DEFAULT_WORKERS))
        except ValueError:
            requested = DEFAULT_WORKERS
    return max(1, min(int(requested), MAX_WORKERS_CAP))


def run_all_sectors(sectors: list[str] | None = None, *, scope: str = "sections",
                    analyze: Callable[[str], dict] | None = None,
                    probe: Callable[[str], dict] | None | bool = True,
                    max_workers: int | None = None,
                    on_progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Run the existing per-sector analysis exactly once for each requested, supported sector.

    ``sectors=None`` selects by ``scope`` (``sections`` = the 19 top-level sections, ``bands`` = the
    supported sub-sector bands, ``all`` = both) and is never a default sector. An explicit ``sectors`` list
    may name sections and bands (e.g. C10-C12, R-S, M); an unsupported code is reported as failed, not
    analysed and not replaced. Sequential by default; ``max_workers`` (or KAIROS_ALLSECTORS_WORKERS)
    allows a small bounded pool, capped at ``MAX_WORKERS_CAP``. ``on_progress(done, total, name)`` is called
    from the calling thread and may raise ``JobCancelled`` to stop the run (pending sectors are not
    started). A failing sector never aborts the others; the response is then ``status="partial"``."""
    requested, unsupported = resolve_requested(sectors, scope)
    analyze_fn = analyze or _default_analyze
    probe_fn = _default_probe() if probe is True else (probe or None)
    workers = _workers(max_workers)
    total = len(requested)
    results: dict[str, dict] = {}
    for code in unsupported:
        results[code] = _failed(code, "unsupported sector code: not a supported NACE section or sub-sector band",
                                "unsupported_code")
    runnable = [c for c in requested if c not in unsupported]

    def tick(done: int, name: str) -> None:
        if on_progress is not None:
            on_progress(done, total, name)

    if workers == 1:
        for i, code in enumerate(requested):
            tick(i, f"sector {code}")                 # also the cancellation check before each sector
            if code not in results:
                results[code] = _run_one(code, analyze_fn, probe_fn)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kairos-allsectors") as pool:
            futs = {pool.submit(_run_one, code, analyze_fn, probe_fn): code for code in runnable}
            try:
                for n, fut in enumerate(as_completed(futs), start=1):
                    results[futs[fut]] = fut.result()
                    tick(n, f"sector {futs[fut]}")
            except BaseException:
                for f in futs:
                    f.cancel()                          # sectors not yet started are never started
                raise
    ordered = [results[c] for c in requested]
    return assemble(requested, ordered, workers=workers, scope=scope if sectors is None else "explicit")


# ------------------------------------------------------------ cross-sector result
def assemble(requested: list[str], sector_results: list[dict], *, workers: int = 1,
             scope: str = "sections") -> dict[str, Any]:
    done = [s for s in sector_results if s["status"] == "completed"]
    observed = [s for s in done if s["evidence_class"] == "observed"]
    exploratory = [s for s in done if s["evidence_class"] != "observed"]
    failed = [{"sector": s["sector"], "name": s["name"], "reason": s["error"], "kind": s["failure_kind"]}
              for s in sector_results if s["status"] == "failed"]
    status = "complete" if len(done) == len(requested) else ("partial" if done else "failed")
    out: dict[str, Any] = {
        "mode": "all_sectors", "status": status, "complete": status == "complete",
        "scope": scope,
        "requested_sectors": list(requested),
        "sector_coverage": {
            "sections": [c for c in requested if level_of(c) == "section"],
            "bands": [c for c in requested if level_of(c) == "band"],
            "unsupported": [c for c in requested if level_of(c) == "unsupported"],
            "executed": [s["sector"] for s in sector_results if s["failure_kind"] != "unsupported_code"],
        },
        "completed_sectors": [s["sector"] for s in done],
        "failed_sectors": failed,
        "unsupported_sectors": [f for f in failed if f["kind"] == "unsupported_code"],
        "evidence": {
            "observed": [s["sector"] for s in observed],
            "exploratory": [{"sector": s["sector"], "reasons": s["evidence_reasons"]} for s in exploratory],
            "rule": ("only sectors whose resilience level AND R² rest on real source observations enter the "
                     "comparison; sectors with synthetic-filled values entering their result are exploratory "
                     "and reported separately, never ranked or compared"),
        },
        "execution": {"max_workers": workers, "sectors_run": len(sector_results)},
        "metric": METRIC,
        "sectors": sector_results,
        "comparison": compare(observed),
        "exploratory_results": [{"sector": s["sector"], "mean_drawdown": s["resilience_level"]["mean_drawdown"],
                                 "r2": s["explanatory_power"]["r2"], "reasons": s["evidence_reasons"]}
                                for s in exploratory],
    }
    out["diagram"] = explanatory_diagram()
    out["synthesis"] = {"text": synthesize(out), "method": "deterministic, generated only from the structured results"}
    return out


def _overlaps(codes: list[str]) -> list[list[str]]:
    """Pairs of requested sectors whose coverage overlaps (a band and a section inside it, or two bands)."""
    out = []
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            if set(covered_sections(a)) & set(covered_sections(b)):
                out.append([a, b])
    return out


def _sample_size_sentences(obs: list[dict]) -> list[str]:
    """Describe the regression sample sizes exactly as the structured ``n_regression`` values give them.

    Nothing is inferred: no size threshold, no equality or inequality for missing sizes, and no claim that
    the countries are the same unless the sectors' country tables are verified to list the same countries
    and each regression uses every country in its table."""
    if not obs:
        return []
    ns = {s["sector"]: s["explanatory_power"]["n_regression"] for s in obs}
    known = {k: v for k, v in ns.items() if v is not None}
    missing = [k for k, v in ns.items() if v is None]
    no_ci = all(s["uncertainty"].get("r2_confidence_interval") is None for s in obs)
    ci = " No confidence intervals for R² are reported." if no_ci else ""
    if not known:
        return ["Regression sample sizes are not available for these sectors, so nothing is stated about whether "
                "they are equal." + ci]
    if missing:
        listed = ", ".join(f"sector {k} n = {v}" for k, v in known.items())
        return [f"Regression sample sizes are available only for some sectors ({listed}); they are not available for "
                "sector " + ", sector ".join(missing) + ", so no statement is made about whether they are equal." + ci]
    values = sorted(set(known.values()))
    if len(values) > 1:
        listed = ", ".join(f"{k} n = {v}" for k, v in known.items())
        return [f"Regression sample sizes differ between sectors ({listed}; range {values[0]} to {values[-1]})." + ci]
    out = f"All sector regressions have the same sample size (n = {values[0]})." + ci
    tables = [{r["country"] for r in s["country_table"]} for s in obs]
    if any(t != tables[0] for t in tables[1:]):
        out += (" The sectors' country tables list different countries, so equal sample sizes do not mean "
                "the same countries.")
    elif all(len(t) == values[0] for t in tables):
        out += " The sectors' country tables list the same countries."
    return [out]


def compare(done: list[dict]) -> dict[str, Any]:
    """Side by side, with the three concepts in separate fields. ``done`` must be the fully OBSERVED
    sectors only: nothing synthetic-filled is ever ranked here."""
    rows = []
    for s in done:
        ex, lv = s["explanatory_power"], s["resilience_level"]
        rows.append({"sector": s["sector"], "name": s["name"], "level": s["level"],
                     "mean_drawdown": lv["mean_drawdown"], "median_drawdown": lv["median_drawdown"],
                     "r2": ex["r2"], "n_countries": s["sample"]["n_countries"],
                     "n_regression": ex["n_regression"],
                     "n_crises_covered": s["sample"]["n_crises_covered"],
                     "specification": ex["specification"]["formula"],
                     "uncertainty_available": s["uncertainty"]["available"],
                     "source_rows": s["data_coverage"]["source_rows"] if s["data_coverage"] else None,
                     "panel_rows": s["data_coverage"]["panel_rows"] if s["data_coverage"] else None})
    by_level = sorted((r for r in rows if r["mean_drawdown"] is not None), key=lambda r: r["mean_drawdown"])
    by_r2 = sorted((r for r in rows if r["r2"] is not None), key=lambda r: -r["r2"])
    specs = sorted({r["specification"] for r in rows if r["specification"]})
    ns = [r["n_regression"] for r in rows if r["n_regression"] is not None]
    cov = sorted({r["n_crises_covered"] for r in rows})
    return {
        "basis": "fully observed sectors only",
        "table": rows,
        "ranked_by_resilience_level": [{"sector": r["sector"], "mean_drawdown": r["mean_drawdown"]} for r in by_level],
        "ranked_by_r2": [{"sector": r["sector"], "r2": r["r2"]} for r in by_r2],
        "ranked_by_r2_note": "ordering by fit only; R² is not a resilience ranking",
        "heterogeneity": {
            "specifications": specs, "same_specification": len(specs) <= 1,
            "n_regression_range": [min(ns), max(ns)] if ns else None,
            "n_crises_covered_values": cov, "same_crisis_coverage": len(cov) <= 1,
            "overlapping_sectors": _overlaps([r["sector"] for r in rows]),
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
    """The interpretation, written ONLY from the structured results in ``res``. Only fully observed
    sectors are compared; sectors with synthetic-filled values in their result are listed separately
    as exploratory and never ranked."""
    done = [s for s in res["sectors"] if s["status"] == "completed"]
    obs = [s for s in done if s["evidence_class"] == "observed"]
    exp = [s for s in done if s["evidence_class"] != "observed"]
    req = res["requested_sectors"]
    L: list[str] = []
    if res["status"] == "complete":
        L.append(f"Cross-sector institutional resilience: all {len(req)} requested sectors completed.")
    else:
        bad = ", ".join(f"sector {f['sector']} ({f['reason']})" for f in res["failed_sectors"])
        if res["status"] == "partial":
            L.append(f"PARTIAL result: {len(done)} of {len(req)} requested sectors completed. "
                     f"Not analysed: {bad}. This is not a complete all-sector analysis.")
        else:
            L.append(f"No requested sector could be analysed ({bad}). No cross-sector comparison is available.")
            return "\n".join(L)
    L.append(f"Data coverage: {len(obs)} sectors rest entirely on real source observations and {len(exp)} rest "
             f"partly on synthetic-filled values."
             + (" Only the fully observed sectors are compared below; the others are listed separately as "
                "exploratory." if exp else ""))

    cmp_ = res["comparison"]
    by = {s["sector"]: s for s in obs}
    if not obs:
        L += ["", "No sector rests entirely on observed data, so no comparative conclusion is drawn."]
    else:
        L += ["", "Resilience levels (how far value added fell around the crises, smaller drawdown = more resilient)."]
        lv = cmp_["ranked_by_resilience_level"]
        if len(lv) >= 2:
            a, z = lv[0], lv[-1]
            L.append(f"The smallest mean drawdown is in sector {a['sector']} ({by[a['sector']]['name']}) at "
                     f"mean drawdown {_pct(a['mean_drawdown'])} and the largest in sector {z['sector']} "
                     f"({by[z['sector']]['name']}) at mean drawdown {_pct(z['mean_drawdown'])}. " + _AGGREGATE_CAVEAT)
        elif lv:
            L.append(f"Only sector {lv[0]['sector']} is fully observed (mean drawdown {_pct(lv[0]['mean_drawdown'])}), "
                     "so no comparison between sectors is made. " + _AGGREGATE_CAVEAT)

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
        missing = [s["sector"] for s in obs if s["explanatory_power"]["r2"] is None]
        if missing:
            L.append("No R² is available for sector " + ", sector ".join(missing) + ".")

        het = cmp_["heterogeneity"]
        L += ["", "Samples, crisis coverage and specifications."]
        L += _sample_size_sentences(obs)
        L.append("All sectors share one model specification." if het["same_specification"] and het["specifications"]
                 else "The model specifications differ between sectors, so R² values are less directly comparable.")
        L.append("Every sector covers the same number of crises." if het["same_crisis_coverage"]
                 else "Crisis coverage differs between sectors.")
        ov = het["overlapping_sectors"]
        if 0 < len(ov) <= MAX_OVERLAPS_LISTED:
            L.append("Some sectors overlap and are not independent observations: "
                     + ", ".join(f"sector {a} and sector {b}" for a, b in ov) + ".")
        elif ov:
            # a scope that mixes sections and bands has dozens of pairs: state the fact, keep the list structured
            L.append(f"{len(ov)} pairs of the compared sectors overlap (a band lies within, or spans, a section or "
                     "another band), so they are not independent observations; the pairs are listed in the "
                     "structured comparison.")

        L += ["", "Per sector (fully observed):"]
        for s in obs:
            ex, lv_, cv = s["explanatory_power"], s["resilience_level"], s["data_coverage"]
            most = s["most_resilient_countries"][:1]
            least = s["least_resilient_countries"][:1]
            bits = [f"- sector {s['sector']} ({s['name']}): mean drawdown {_pct(lv_['mean_drawdown'])}, "
                    f"R²={_r2(ex['r2'])}"]
            if ex["n_regression"] is not None:
                bits.append(f"regression n={ex['n_regression']}")
            bits.append(f"table of {s['sample']['n_countries']} countries")
            if cv:
                bits.append(f"source rows {cv['source_rows']} of {cv['panel_rows']}")
            if most:
                bits.append(f"most resilient {most[0]['country']} ({most[0]['voc']})")
            if least:
                bits.append(f"least resilient {least[0]['country']} ({least[0]['voc']})")
            L.append(", ".join(bits) + ".")

    if exp:
        L += ["", "Exploratory results (synthetic-filled values enter these results, so they are excluded from every "
                  "comparison and ranking above and must not be compared with the fully observed sectors):"]
        for s in exp:
            ex, lv_, cv = s["explanatory_power"], s["resilience_level"], s["data_coverage"]
            line = (f"- sector {s['sector']} ({s['name']}), exploratory: mean drawdown {_pct(lv_['mean_drawdown'])}, "
                    f"R²={_r2(ex['r2'])}")
            if ex["n_regression"] is not None:
                line += f", regression n={ex['n_regression']}"
            line += f", table of {s['sample']['n_countries']} countries"
            if cv:
                line += f", source rows {cv['source_rows']} of {cv['panel_rows']}"
            L.append(line + ". Reason: " + "; ".join(s["evidence_reasons"]) + ".")
    no_unc = [s["sector"] for s in obs if not s["uncertainty"]["available"]]
    L += ["", "Uncertainty. The existing analysis reports coefficient p-values only and no confidence interval for R²."
          + (" No uncertainty measures are available for sector " + ", sector ".join(no_unc) + "." if no_unc else "")]
    L += ["", "How to read this (conceptual diagram, not an estimated model):", "```", res["diagram"]["ascii"], "```",
          "These are descriptive, in-sample results from a small number of countries and crises. "
          "They do not establish causal mechanisms between institutions and resilience."]
    return "\n".join(L)


# --------------------------------------------------------------- consistency
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
# each pattern reads the English text and the Greek one (core/greek_text.py), decimal comma included
_R2_VAL = re.compile(r"R\s*(?:²|2|-squared| squared)\s*(?:[=:≈]|of|is|was)?\s*(-?\d*[.,]\d+)", re.I)
_DD_VAL = re.compile(r"(?:mean drawdown|μέση πτώση)\s*(?:of|is|was|[=:])?\s*(\d+(?:[.,]\d+)?)\s*%", re.I)
_N_VAL = re.compile(r"(?:regression n|n παλινδρόμησης)\s*=\s*(\d+)", re.I)
_CTRY_VAL = re.compile(r"(?:table of (\d+) countries|πίνακας (\d+) χωρών)", re.I)
_SRC_VAL = re.compile(r"(?:source rows|παρατηρήσεις πηγής) (\d+) (?:of|από) (\d+)", re.I)
_SEC_REF = re.compile(r"\b(?:[Ss]ector|[Ss]ection|NACE|[Κκ]λάδο(?:ς|υ|ι|υς)?|[Κκ]λάδων)\s+([A-Z][0-9A-Z]*(?:-[0-9A-Z]+)?)\b")


def _float(tok: str) -> float:
    return float(tok.replace(",", "."))


_CAUSAL_R2 = re.compile(r"R\s*(?:²|2)[^\n]{0,80}\b(causes?|caused|drives?|leads? to|results? in)\b"
                        r"|\b(percent(age)?\s+(increase|rise|gain))[^\n]{0,40}R\s*(?:²|2)"
                        r"|R\s*(?:²|2)[^\n]{0,40}\b(percent(age)?\s+(increase|rise|gain))", re.I)
_R2_AS_LEVEL = re.compile(r"\b(highest|largest|greatest|higher|lowest|smallest|lower)\s+R\s*(?:²|2)\b[^\n]{0,70}"
                          r"\b(most|more|least|less)\s+resilien", re.I)
_COMPLETE_CLAIM = re.compile(r"\ball\s+(?:\d+\s+)?(?:requested\s+|supported\s+)?sectors?\s+(?:were\s+|was\s+|are\s+|have been\s+)?"
                             r"(?:successfully\s+)?(?:completed|analy[sz]ed|covered)"
                             r"|(?<!not a )(?<!not an )\bcomplete (?:all-sector|cross-sector) analysis", re.I)


_CMP_WORDS = re.compile(r"\b(highest|lowest|smallest|largest|most resilient|least resilient|more resilient|"
                        r"less resilient|ranks?|ranked|best|worst|μικρότερη|μεγαλύτερη|υψηλότερ\w+|χαμηλότερ\w+)\b", re.I)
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
    exp_codes = {c for c, s_ in by.items() if s_["status"] == "completed" and s_.get("evidence_class") != "observed"}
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
            val = _float(m.group(1))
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
                if exp is None or abs(_float(m.group(1)) - exp * 100) > 0.051:
                    out.append(f"wrong mean drawdown for sector {o}: text says {m.group(1)}%, "
                               f"structured result is {None if exp is None else round(exp * 100, 1)}%")
        for m in _N_VAL.finditer(sent):
            o = owner(m.start())
            if o and by[o]["status"] == "completed" and int(m.group(1)) != by[o]["explanatory_power"]["n_regression"]:
                out.append(f"wrong regression n for sector {o}: text says {m.group(1)}, "
                           f"structured result is {by[o]['explanatory_power']['n_regression']}")
        for m in _CTRY_VAL.finditer(sent):
            o = owner(m.start())
            n = m.group(1) or m.group(2)
            if o and by[o]["status"] == "completed" and int(n) != by[o]["sample"]["n_countries"]:
                out.append(f"wrong country count for sector {o}: text says {n}, "
                           f"structured result is {by[o]['sample']['n_countries']}")
        for m in _SRC_VAL.finditer(sent):
            o = owner(m.start())
            cv = by[o].get("data_coverage") if o and by[o]["status"] == "completed" else None
            if cv and (int(m.group(1)) != cv["source_rows"] or int(m.group(2)) != cv["panel_rows"]):
                out.append(f"wrong source-row count for sector {o}: text says {m.group(1)} of {m.group(2)}, "
                           f"structured result is {cv['source_rows']} of {cv['panel_rows']}")
        named_exp = [c for _, c in refs if c in exp_codes]
        if named_exp and _CMP_WORDS.search(sent) and not re.search(
                r"exploratory|excluded|synthetic|not (?:be )?compared|διερευνητικ|συνθετικ|έξω από", sent, re.I):
            out.append(f"uses exploratory sector {named_exp[0]} (synthetic-filled data) in a comparison or ranking: "
                       f"“{sent.strip()[:120]}”")
        m = _CAUSAL_R2.search(sent)
        if m and not _negated(sent, m):
            out.append(f"treats R² as causal or as a percentage increase: “{sent.strip()[:120]}”")
        m = _R2_AS_LEVEL.search(sent)
        if m and not _negated(sent, m):
            out.append(f"treats a higher or lower R² as a more or less resilient sector: “{sent.strip()[:120]}”")
        if res.get("status") != "complete" and _COMPLETE_CLAIM.search(sent):
            out.append(f"claims the all-sector analysis is complete although the result is {res.get('status')}: "
                       f"“{sent.strip()[:120]}”")
    if exp_codes and text and not (re.search(r"exploratory|διερευνητικ", text, re.I) and re.search(r"synthetic|συνθετικ", text, re.I)):
        out.append("does not disclose that some sectors rest on synthetic-filled data (exploratory)")
    if res.get("status") != "complete" and text and not re.search(r"\b(partial|not analy[sz]ed|no requested sector|μερικό|δεν αναλύθηκ\w+|κανένας ζητούμενος)\b", text, re.I):
        out.append("does not state that the result is partial although sectors failed")
    return out[:12]
