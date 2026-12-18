"""Discussion-only interpretation of structured resilience results that already exist.

A user who has just received the all-sector / multi-sector resilience result may ask for a deeper
discussion of it ("Do not rerun the analysis. Using only the structured results above ..."). That
request must NEVER recompute anything. This module therefore:

* recognises such a request (``is_discussion_request``),
* reads the structured results that are already in the conversation or request context
  (``normalise``), accepting either the full ``cross_sector`` object returned by the all-sector
  workflow or the compact digest this module produces (``digest``),
* writes a deterministic, publication-style interpretation from those values and nothing else
  (``discuss``), and
* validates any narrative against the same values (``check_discussion``).

It imports no computational resilience function, no data loader, no network client and no job
queue. Missing values stay missing: nothing is imputed, estimated or invented. Sector mechanisms
are *hypotheses* from a fixed library, each paired with an observable variable and a test; they are
never presented as findings.

Four things are kept apart throughout: the resilience LEVEL (mean drawdown), in-sample FIT (R²),
theoretical HYPOTHESES and EMPIRICAL findings.
"""
from __future__ import annotations

import re
from typing import Any

from . import nace
from . import resilience_all as RA                      # wording helpers + check_consistency only (no analysis is run)
from . import sector_request as SR

# ------------------------------------------------------------------ intent
_NO_RERUN = re.compile(
    r"\b(?:do\s*not|don'?t|dont|without|no need to|never|must not|should not|shouldn'?t)\s+"
    r"(?:re-?run(?:ning)?|re-?comput(?:e|ing)|re-?calculat(?:e|ing)|re-?execut(?:e|ing)|re-?analy[sz](?:e|ing)|"
    r"run(?:ning)?\s+(?:the\s+|any\s+|a\s+)?(?:new\s+|another\s+)?(?:analysis|analyses|workflow)?\s*again|"
    r"(?:run|start|launch|trigger)\s+(?:the\s+|any\s+|a\s+)?(?:new\s+|another\s+)?(?:analysis|analyses|workflow))"
    r"|\bno\s+re-?runs?\b|\bwithout\s+(?:a\s+)?(?:new|another)\s+(?:analysis|run)\b"
    r"|μην\s+(?:ξανα|ξανά)\s*τρέξ|χωρίς\s+νέα\s+ανάλυση", re.I)
_USING_ONLY = re.compile(r"\busing\s+only\s+(?:the\s+)?(?:structured\s+)?(?:results?|findings?|output|numbers)\b"
                         r"|\bonly\s+(?:the\s+)?structured\s+results?\b", re.I)
_REFERS_TO_EXISTING = re.compile(
    r"\b(?:existing|current|previous(?:ly)?|earlier|above|these|those|already\s+(?:returned|produced|shown|given)|"
    r"returned|supplied|provided)\b[^.?!\n]{0,45}\b(?:results?|findings?|output|analysis|r\s*(?:²|2)|numbers|estimates)\b"
    r"|\bfrom\s+(?:the\s+)?(?:current|existing|previous|above|these)\s+(?:results?|output|findings?)\b"
    r"|\b(?:results?|findings?|output)\s+(?:above|so far|already (?:returned|shown))\b", re.I)
_DISCUSSION_VERB = re.compile(r"\b(?:discuss(?:ion)?|interpret(?:ation)?|hypothes[ie]s|explain|write[- ]?up|write|"
                              r"propose|elaborate|commentary|reflect|mechanisms?)\b", re.I)


def is_discussion_request(question: str) -> bool:
    """True for a request to interpret / discuss results that already exist, rather than to compute.

    Either the user forbids re-running ("Do not rerun the analysis"), or they point at existing
    results ("from these results", "the current output", "the existing findings") AND ask for
    interpretation, discussion or hypotheses. A fresh analysis request ("compare resilience across all
    sectors") matches neither."""
    q = question or ""
    if _NO_RERUN.search(q):
        return True
    if _USING_ONLY.search(q) and _DISCUSSION_VERB.search(q):
        return True
    return bool(_REFERS_TO_EXISTING.search(q) and _DISCUSSION_VERB.search(q))


# ------------------------------------------------------- structured results
MAX_SECTORS = 80                # a digest never needs more than sections + bands
_MAX_COUNTRIES = 60


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf") else None


def _int(v: Any) -> int | None:
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _record(s: dict) -> dict[str, Any] | None:
    """One sector from either the full structured sector result or a digest row. Only values that are
    present are kept; everything else is None (never defaulted)."""
    if not isinstance(s, dict) or not isinstance(s.get("sector"), str):
        return None
    code = s["sector"].strip().upper()
    if not code or len(code) > 12:
        return None
    ex = s.get("explanatory_power") if isinstance(s.get("explanatory_power"), dict) else {}
    lv = s.get("resilience_level") if isinstance(s.get("resilience_level"), dict) else {}
    sample = s.get("sample") if isinstance(s.get("sample"), dict) else {}
    cov = s.get("data_coverage") if isinstance(s.get("data_coverage"), dict) else {}
    spec = ex.get("specification") if isinstance(ex.get("specification"), dict) else {}
    table = s.get("country_table") if isinstance(s.get("country_table"), list) else None
    countries = None
    if table:
        countries = sorted({str(r["country"]) for r in table if isinstance(r, dict) and r.get("country")})
    elif isinstance(s.get("countries"), list):
        countries = sorted({str(c) for c in s["countries"]})[:_MAX_COUNTRIES]
    terms = spec.get("terms") if isinstance(spec.get("terms"), list) else s.get("terms")
    status = s.get("status") if s.get("status") in ("completed", "failed") else None
    klass = s.get("evidence_class")
    pv = (s.get("uncertainty") or {}).get("available") if isinstance(s.get("uncertainty"), dict) else s.get("pvalues_available")
    return {
        "sector": code,
        "name": str(s.get("name") or nace.SECTIONS.get(code) or code)[:80],
        "status": status or ("completed" if (ex or lv or s.get("r2") is not None or s.get("mean_drawdown") is not None) else None),
        "evidence_class": klass if klass in ("observed", "exploratory", "partly_synthetic") else (klass and str(klass)[:20]),
        "r2": _num(ex.get("r2") if ex else s.get("r2")),
        "n_regression": _int(ex.get("n_regression") if ex else s.get("n_regression")),
        "mean_drawdown": _num(lv.get("mean_drawdown") if lv else s.get("mean_drawdown")),
        "min_drawdown": _num(lv.get("min_drawdown") if lv else s.get("min_drawdown")),
        "max_drawdown": _num(lv.get("max_drawdown") if lv else s.get("max_drawdown")),
        "n_countries": _int(sample.get("n_countries") if sample else s.get("n_countries")),
        "n_crises_covered": _int(sample.get("n_crises_covered") if sample else s.get("n_crises_covered")),
        "source_rows": _int(cov.get("source_rows") if cov else s.get("source_rows")),
        "panel_rows": _int(cov.get("panel_rows") if cov else s.get("panel_rows")),
        "countries": countries,
        "terms": [str(t) for t in terms][:12] if isinstance(terms, list) else None,
        "pvalues_available": bool(pv) if pv is not None else None,
        "error": (str(s.get("error"))[:120] if s.get("error") else None),
    }


def normalise(context: Any) -> dict[str, Any] | None:
    """The structured results in a request/conversation context -> {"status", "records"}, or None when
    nothing usable is there. Accepts the full ``cross_sector`` object (``sectors`` list), a digest, or
    a wrapper holding either under ``cross_sector`` / ``resilience_results``."""
    if isinstance(context, dict):
        for key in ("cross_sector", "resilience_results", "resilience_all"):
            if isinstance(context.get(key), dict):
                context = context[key]
                break
    if not isinstance(context, dict) or not isinstance(context.get("sectors"), list):
        return None
    records = [r for r in (_record(s) for s in context["sectors"][:MAX_SECTORS]) if r]
    usable = [r for r in records if r["status"] == "completed" and (r["r2"] is not None or r["mean_drawdown"] is not None)]
    if not usable:
        return None
    seen: set[str] = set()
    uniq = [r for r in records if not (r["sector"] in seen or seen.add(r["sector"]))]   # type: ignore[func-returns-value]
    status = context.get("status") if context.get("status") in ("complete", "partial", "failed") else None
    if status is None:
        status = "complete" if all(r["status"] == "completed" for r in uniq) else "partial"
    return {"status": status, "records": uniq}


def digest(cross_sector: dict | None) -> dict[str, Any] | None:
    """Compact, JSON-safe copy of an all-sector result for the conversation session: just the values a
    later discussion needs (no country tables, no narrative)."""
    norm = normalise(cross_sector)
    if not norm:
        return None
    keys = ("sector", "name", "status", "evidence_class", "r2", "n_regression", "mean_drawdown", "min_drawdown",
            "max_drawdown", "n_countries", "n_crises_covered", "source_rows", "panel_rows", "countries", "terms")
    rows = []
    for r in norm["records"]:
        row = {k: r[k] for k in keys if r.get(k) is not None}
        row["pvalues_available"] = r["pvalues_available"]
        if r.get("error"):
            row["error"] = r["error"]
        rows.append(row)
    return {"status": norm["status"], "sectors": rows}


def _like_result(norm: dict[str, Any]) -> dict[str, Any]:
    """The normalised records in the shape resilience_all.check_consistency validates against."""
    sectors = []
    for r in norm["records"]:
        done = r["status"] == "completed"
        sectors.append({
            "sector": r["sector"], "name": r["name"], "status": r["status"] or "failed",
            "evidence_class": r["evidence_class"] or "observed" if done else None,
            "explanatory_power": {"r2": r["r2"], "n_regression": r["n_regression"]} if done else None,
            "resilience_level": {"mean_drawdown": r["mean_drawdown"]} if done else None,
            "sample": {"n_countries": r["n_countries"]} if done else None,
            "data_coverage": ({"source_rows": r["source_rows"], "panel_rows": r["panel_rows"]}
                              if r["source_rows"] is not None and r["panel_rows"] is not None else None),
            "uncertainty": {"available": bool(r["pvalues_available"]), "r2_confidence_interval": None},
            "country_table": [], "error": r["error"],
        })
    return {"status": norm["status"], "sectors": sectors}


# ------------------------------------------------------- sector selection
def requested_codes(question: str) -> dict[str, list[str]]:
    """Sector codes the user typed (supported / unsupported). Words are not guessed into sectors."""
    return SR.parse_sector_mentions(question or "")


def _select(norm: dict[str, Any], question: str) -> tuple[list[dict], list[str], list[str]]:
    """-> (observed records to discuss, requested codes absent from the results, exploratory/failed notes)."""
    named = requested_codes(question)
    wanted = named["sectors"]
    by = {r["sector"]: r for r in norm["records"]}
    missing = [c for c in wanted if c not in by] + list(named["unsupported"])
    pool = [by[c] for c in wanted if c in by] if wanted else list(norm["records"])
    usable = [r for r in pool if r["status"] == "completed"]
    observed = [r for r in usable if r["evidence_class"] in (None, "observed")]
    excluded = [r for r in usable if r not in observed]
    notes = []
    for r in excluded:
        notes.append(f"sector {r['sector']} ({r['name']}) rests partly on synthetic-filled values (exploratory); "
                     "it is excluded from the interpretation and from every comparison")
    for r in pool:
        if r["status"] != "completed":
            notes.append(f"sector {r['sector']} ({r['name']}) has no result in the supplied structured results"
                         + (f" ({r['error']})" if r["error"] else ""))
    return observed, missing, notes


# ------------------------------------------------------- hypothesis library
# One entry per NACE section: up to two mechanisms, each with an observable and a test. These are
# hypotheses from the resilience / VoC / GVC literature's standard channels, NOT results of this system.
_H = lambda mech, var, test: {"mechanism": mech, "observable": var, "test": test}   # noqa: E731
HYPOTHESES: dict[str, list[dict[str, str]]] = {
    "A": [_H("demand essentiality: food demand is inelastic, which may limit output falls in downturns",
             "household food expenditure share, or the income elasticity of food demand",
             "interact the sector's drawdown with the food share across crises; reject if the interaction is zero"),
          _H("commodity exposure: output may track volatile agricultural prices rather than institutions",
             "agricultural commodity price volatility by country and crisis window",
             "add the price change in the crisis window as a regressor; reject if it absorbs the institutional terms")],
    "B": [_H("commodity exposure: extraction output may follow world commodity prices in each crisis",
             "price index of the main extracted commodity over the crisis window",
             "regress drawdown on the window price change; reject if the coefficient is not distinguishable from zero"),
          _H("capital intensity: high fixed costs may slow output adjustment",
             "capital stock per hour worked", "interact capital intensity with crisis severity")],
    "C": [_H("GVC and imported-input dependence: manufacturing output may fall with the collapse of trade flows",
             "imported-input share of gross output from input-output tables",
             "interact the imported-input share with crisis type (trade-collapse versus domestic-demand crises)"),
          _H("market structure and technological capabilities: complex producers may adjust better",
             "export complexity (ECI) or R&D intensity by country",
             "test whether complexity predicts smaller drawdowns beyond the institutional terms")],
    "D": [_H("demand essentiality: electricity and gas demand is inelastic in the short run",
             "price elasticity of demand or the regulated-tariff share", "interact elasticity with the crisis window"),
          _H("public ownership and regulation: regulated revenues may stabilise output",
             "public ownership share of utilities", "test whether the ownership share predicts smaller drawdowns")],
    "E": [_H("demand essentiality: water and waste services are needed regardless of the cycle",
             "household share of service demand", "interact the household share with crisis severity"),
          _H("public employment: municipal provision may act as an automatic stabiliser",
             "public share of sector employment", "test the public share against the drawdown")],
    "F": [_H("finance and patient capital: construction relies on credit, so credit conditions may drive output falls",
             "loans to the sector relative to value added, or bank-lending standards",
             "interact credit dependence with the financial-crisis window"),
          _H("public procurement: public works may offset private demand falls",
             "public-investment share of construction demand", "test whether the share predicts smaller drawdowns")],
    "G": [_H("contact intensity: shop closures may cut retail trade in lockdown crises",
             "share of non-essential goods in turnover, or the stringency of closures",
             "interact the non-essential share with the pandemic window"),
          _H("GVC and imported-input dependence: wholesale may follow import volumes",
             "import content of sales", "interact import content with the trade-collapse window")],
    "H": [_H("GVC and trade exposure: freight and logistics may follow trade volumes",
             "trade openness (trade relative to GDP)", "interact openness with the trade-collapse window"),
          _H("contact intensity and tourism: passenger transport may fall with mobility restrictions",
             "passenger-transport share of sector output", "interact the passenger share with the pandemic window")],
    "I": [_H("tourism and contact intensity: accommodation and food service may fall most when mobility is restricted",
             "tourism receipts relative to GDP, or an occupational contact-intensity index",
             "interact tourism dependence with the pandemic window; reject if the interaction is zero"),
          _H("labour-market buffers: job-retention schemes may limit output falls",
             "take-up of short-time work schemes", "test whether take-up predicts smaller drawdowns")],
    "J": [_H("digital capability and teleworkability: remote-capable activity may keep operating",
             "share of teleworkable jobs, or the broadband and cloud-adoption rate",
             "interact teleworkability with the pandemic window"),
          _H("market structure and technological capabilities: scale and R&D may support resilience",
             "business R&D intensity", "test whether R&D intensity predicts smaller drawdowns")],
    "K": [_H("finance and patient capital: capital buffers and funding structure may determine adjustment",
             "regulatory capital ratio and the share of stable funding", "interact the buffers with the financial-crisis window"),
          _H("crisis origin and public support: the sector may be the shock's source in one crisis",
             "size of public support to financial institutions", "estimate crisis-specific effects separately")],
    "L": [_H("demand essentiality: housing services are consumed continuously",
             "share of imputed and regulated rents in sector output", "test the share against the drawdown"),
          _H("finance and patient capital: credit-boom exposure may amplify downturns",
             "household mortgage debt relative to income before the crisis", "interact leverage with the financial-crisis window")],
    "M": [_H("digital capability and teleworkability: knowledge services may be delivered remotely",
             "share of teleworkable jobs", "interact teleworkability with the pandemic window"),
          _H("skills: a highly skilled workforce may adjust faster",
             "share of tertiary-educated employment", "test the skill share against the drawdown")],
    "N": [_H("labour-market flexibility: temporary-agency work may make employment and output adjust quickly",
             "temporary-agency employment share", "interact the share with crisis severity"),
          _H("skills and vocational training: lower-skilled activity may be more exposed",
             "share of low-skilled employment, or vocational-training participation", "test the skill share against the drawdown")],
    "O": [_H("public employment and automatic stabilisers: public administration output may be insulated from the cycle",
             "public employment share and the size of automatic stabilisers",
             "test whether the public share predicts smaller drawdowns; reject if the coefficient is zero")],
    "P": [_H("public employment: public education may be insulated from the cycle",
             "public share of education employment", "test the public share against the drawdown"),
          _H("digital capability: remote teaching may sustain activity in lockdowns",
             "share of teachers and pupils with remote-learning capacity", "interact capacity with the pandemic window")],
    "Q": [_H("demand essentiality: health care is needed throughout downturns",
             "health expenditure share of GDP", "interact the share with crisis severity"),
          _H("public employment and funding: public financing may stabilise output",
             "public share of health financing", "test the public share against the drawdown")],
    "R": [_H("tourism and contact intensity: live activity may stop under mobility restrictions",
             "tourism dependence, and an occupational contact-intensity index", "interact both with the pandemic window"),
          _H("digital substitution: streaming and online delivery may offset losses",
             "online-delivery share of revenue", "test whether the share predicts smaller drawdowns")],
    "S": [_H("contact intensity: personal services require physical proximity",
             "occupational contact-intensity index", "interact contact intensity with the pandemic window"),
          _H("firm size and self-employment: small units may have fewer buffers",
             "self-employment share", "test the share against the drawdown")],
}
MAX_MECHANISMS = 2


def mechanisms_for(code: str) -> tuple[list[dict[str, str]], str | None]:
    """At most two hypotheses for a sector code. A band (C10-C12, R-S, O-Q) takes its first section's
    hypotheses, or one from each of its first two sections when it spans several; the note says so."""
    secs = RA.covered_sections(code)
    if code == "C10-C12":
        base = HYPOTHESES["A"][:1] + HYPOTHESES["C"][:1]
        return base[:MAX_MECHANISMS], ("food manufacturing: a demand-essentiality hypothesis from the food sector and the "
                                       "GVC hypothesis from manufacturing")
    if not secs or secs[0] not in HYPOTHESES:
        return [], None
    if len(secs) == 1:
        note = None if code in nace.SECTIONS else f"sub-sector {code}: hypotheses inherited from section {secs[0]}"
        return HYPOTHESES[secs[0]][:MAX_MECHANISMS], note
    picked = [HYPOTHESES[s][0] for s in secs if s in HYPOTHESES][:MAX_MECHANISMS]
    return picked, f"band {code} spans sections {', '.join(secs)}: one hypothesis each from the first two sections"


# --------------------------------------------------------------- writing
def _sample_paragraph(obs: list[dict]) -> str:
    """Sample sizes exactly as the structured n_regression values give them; identity of countries is
    claimed only when the country lists are present and verified."""
    known = {r["sector"]: r["n_regression"] for r in obs if r["n_regression"] is not None}
    missing = [r["sector"] for r in obs if r["n_regression"] is None]
    if not known:
        return ("Regression sample sizes are not available in the supplied results, so nothing is stated about "
                "whether they are equal.")
    listed = ", ".join(f"sector {k} n = {v}" for k, v in known.items())
    values = sorted(set(known.values()))
    if missing:
        text = (f"Regression sample sizes are available only for some sectors ({listed}); they are not available for "
                "sector " + ", sector ".join(missing) + ", so no statement is made about whether they are equal.")
    elif len(values) > 1:
        text = f"Regression sample sizes differ between sectors ({listed}; range {values[0]} to {values[-1]})."
    else:
        text = f"All sector regressions have the same sample size (n = {values[0]})."
        lists = [r["countries"] for r in obs]
        if all(c is not None for c in lists):
            if all(c == lists[0] for c in lists[1:]):
                text += " The sectors' country lists in the supplied results are identical."
            else:
                text += " The sectors' country lists differ, so equal sample sizes do not mean the same countries."
        else:
            text += (" Country identities are not part of the supplied results, so equal sample sizes are not "
                     "taken to mean the same countries.")
    return text


def _variance_paragraph(obs: list[dict]) -> str:
    rng = [r for r in obs if r["min_drawdown"] is not None and r["max_drawdown"] is not None]
    base = ("Restricted outcome variance. A sector's R² depends on how much the resilience score varies across its "
            "countries; the score is min-max normalised within each sector, which stretches any spread to the same "
            "0 to 100 scale, so a narrow underlying range can still produce a wide score range.")
    if not rng:
        return base + " The supplied results contain no country-level drawdown range, so the spread cannot be assessed here."
    bits = "; ".join(f"sector {r['sector']} {RA._pct(r['min_drawdown'])} to {RA._pct(r['max_drawdown'])}" for r in rng)
    return base + f" The supplied drawdown ranges across countries are: {bits}."


def discuss(question: str, context: Any) -> dict[str, Any]:
    """The discussion-only answer. Uses ONLY ``context`` (the structured results already available).

    -> {"status": "completed", "text", "sectors", "excluded", "missing", ...} or, when no usable structured
    results are available, {"status": "needs_input", "text": <clarification>}. Never computes a sector."""
    norm = normalise(context)
    if norm is None:
        return {"status": "needs_input", "sectors": [], "text": no_results_text(), "used_structured_results": False}
    obs, missing, notes = _select(norm, question)
    L: list[str] = []
    partial = norm["status"] != "complete"
    L.append("Discussion of the existing resilience results (no analysis was rerun; only the structured results already "
             "in this conversation are used).")
    if partial:
        bad = [r for r in norm["records"] if r["status"] != "completed"]
        L.append("The structured results are PARTIAL: " + (", ".join(f"sector {r['sector']}" for r in bad) or "some sectors")
                 + " have no result, so those sectors are not analysed and not discussed.")
    if missing:
        L.append("Not in the structured results, so not discussed: " + ", ".join(f"sector {c}" for c in missing)
                 + ". I will not substitute another sector or estimate them; ask for those sectors to be analysed first.")
    for n in notes:
        L.append("Note: " + n + ".")
    if not obs:
        L.append("No requested sector has a fully observed result in the supplied structured results, so there is "
                 "nothing to interpret.")
        return {"status": "completed", "text": "\n".join(L), "sectors": [], "missing": missing, "used_structured_results": True}

    L += ["", "1. What the results contain. Resilience level, model fit, hypotheses and findings are different things here.",
          "- Resilience level is how far value added fell around the crises (mean drawdown; smaller = more resilient). "
          "It is an empirical finding.",
          "- R² is the in-sample share of cross-country variation in a sector's resilience score accounted for by the "
          "model of CPI, ECI and VoC dummies. It measures fit. It is not resilience, not causal importance and not a "
          "percentage improvement, so a higher R² does not mean a more resilient sector.",
          "- The mechanisms below are theoretical hypotheses. Nothing in the supplied results tests them."]

    L += ["", "2. Empirical findings in the supplied results (per sector)."]
    for r in obs:
        bits = [f"- sector {r['sector']} ({r['name']}): mean drawdown {RA._pct(r['mean_drawdown'])}, R²={RA._r2(r['r2'])}"]
        if r["n_regression"] is not None:
            bits.append(f"regression n={r['n_regression']}")
        if r["n_countries"] is not None:
            bits.append(f"table of {r['n_countries']} countries")
        if r["source_rows"] is not None and r["panel_rows"] is not None:
            bits.append(f"source rows {r['source_rows']} of {r['panel_rows']}")
        if r["r2"] is None:
            bits.append("no R² in the supplied results")
        L.append(", ".join(bits) + ".")
    if len(obs) >= 2:
        with_dd = sorted((r for r in obs if r["mean_drawdown"] is not None), key=lambda r: r["mean_drawdown"])
        with_r2 = sorted((r for r in obs if r["r2"] is not None), key=lambda r: -r["r2"])
        if len(with_dd) >= 2:
            a, z = with_dd[0], with_dd[-1]
            L.append(f"On resilience level, the smallest mean drawdown is in sector {a['sector']} "
                     f"(mean drawdown {RA._pct(a['mean_drawdown'])}) and the largest in sector {z['sector']} "
                     f"(mean drawdown {RA._pct(z['mean_drawdown'])}); only mean drawdown is comparable across sectors.")
        if len(with_r2) >= 2:
            h, l = with_r2[0], with_r2[-1]
            L.append(f"On fit, R² is highest in sector {h['sector']} (R²={RA._r2(h['r2'])}) and lowest in sector "
                     f"{l['sector']} (R²={RA._r2(l['r2'])}). This describes how well the institutional model fits each "
                     "sector's own small sample, not which sector is more resilient.")

    L += ["", "3. Hypotheses (theoretical, not evidence). Each is a candidate mechanism with an observable variable and a "
              "test that could support or reject it."]
    for r in obs:
        mechs, note = mechanisms_for(r["sector"])
        L.append(f"Sector {r['sector']} ({r['name']})" + (f" [{note}]" if note else "") + ":")
        if not mechs:
            L.append("- No hypothesis is proposed for this sector code.")
        for i, m in enumerate(mechs, start=1):
            L.append(f"- Hypothesis {r['sector']}.{i} (a hypothesis, not a finding): {m['mechanism']}. "
                     f"Observable: {m['observable']}. Test: {m['test']}.")

    L += ["", "4. Statistical limitations."]
    L.append(_sample_paragraph(obs))
    L.append(_variance_paragraph(obs))
    L.append("Outliers and leverage. With samples of this size one country can dominate a coefficient and R². The supplied "
             "results contain no leverage or influence diagnostics, so none are claimed; influence must be checked before "
             "any sector's R² is relied upon.")
    no_ci = "The supplied results report no confidence interval for R², so the precision of each R² is unknown."
    L.append(no_ci)
    cov = sorted({r["n_crises_covered"] for r in obs if r["n_crises_covered"] is not None})
    L.append("Crisis-specific effects. The resilience score averages drawdowns over several different crises, so it pools "
             "shocks with different transmission channels (financial, sovereign-debt, pandemic); a mechanism that matters in "
             "one crisis can be hidden in the average."
             + (f" The supplied results cover {cov[0]} crises in every sector." if len(cov) == 1 else
                (f" The number of crises covered differs between sectors ({', '.join(str(c) for c in cov)})." if cov else "")))
    L.append("Comparing in-sample R² across small samples is risky: in-sample R² never falls when predictors are added and "
             "its sampling variation is large for small n, so differences between sectors' R² can reflect sample "
             "composition and chance rather than a real difference in explanatory power. Adjusted or out-of-sample "
             "measures should be used before any ranking of R² is interpreted.")

    L += ["", "5. Extended empirical agenda. The items below are proposals to be tested with new data; none is a result.",
          "Three testable hypotheses:",
          "- H1 (demand essentiality): sectors with more essential, inelastic demand have smaller drawdowns in every crisis; "
          "rejected if the essentiality-by-crisis interaction is zero.",
          "- H2 (GVC exposure): imported-input dependence predicts larger drawdowns in trade-collapse crises but not in "
          "domestic-demand crises; rejected if the interaction does not differ by crisis type.",
          "- H3 (contact intensity and digital capability): contact-intensive sectors fall more, and teleworkable sectors "
          "less, in the pandemic crisis only; rejected if the effect also appears in the other crises.",
          "Proposed extended specification (country-sector-crisis panel): drawdown(i,s,c) = a + b1*essentiality(s)*crisis(c) "
          "+ b2*imported_input_share(s)*trade_collapse(c) + b3*contact_intensity(s)*pandemic(c) + g*institutions(i)*crisis(c) "
          "+ country effect(i) + sector effect(s) + crisis effect(c) + e(i,s,c), with standard errors clustered by country "
          "(and by sector where the sector count allows).",
          "Fixed effects and interactions: country, sector and crisis fixed effects absorb level differences; the "
          "interactions of sector characteristics with crisis type carry the hypotheses; sector-by-crisis effects can be "
          "added once enough sectors are pooled.",
          "Parsimony for small samples: estimate one hypothesis at a time, keep the number of regressors small relative to "
          "the sample, prefer pooled estimation across sectors to separate small regressions, and use shrinkage or "
          "pre-specified single-variable tests rather than searching over specifications.",
          "Sensitivity: leave-one-country-out re-estimation to identify leverage observations, and a country-level "
          "bootstrap (resampling countries) for confidence intervals on coefficients and on R².",
          "Explanatory measures: report adjusted R² and a leave-one-out or cross-validated out-of-sample R² alongside the "
          "in-sample R², and compare sectors on those rather than on in-sample R² alone."]
    return {"status": "completed", "text": "\n".join(L), "sectors": [r["sector"] for r in obs],
            "missing": missing, "excluded": notes, "used_structured_results": True,
            "structured_status": norm["status"]}


def no_results_text() -> str:
    return ("I can write that discussion, but there are no structured resilience results in this conversation to use, "
            "and you asked me not to rerun the analysis, so I have not run one. Please run the resilience analysis first "
            "(for example, “Compare crisis resilience across all sectors”), or send the structured results with your "
            "request, and then ask again.")


# ------------------------------------------------------------- validation
_EVIDENCE_CLAIM = re.compile(
    r"\b(?:proves?|proved|proven|demonstrates?|demonstrated|confirms?|confirmed|establishes?|established|"
    r"verif(?:y|ies|ied)|the evidence shows|evidence that)\b", re.I)
_CAUSAL_MECH = re.compile(r"\b(?:is|are|was|were)\s+(?:caused|driven|explained)\s+by\b|\bbecause of (?:its|their)\b", re.I)
_CITATION = re.compile(r"\([A-Z][A-Za-z-]+(?:\s+(?:et al\.?|and|&)\s*[A-Z]?[A-Za-z-]*)?,?\s+(?:19|20)\d{2}[a-z]?\)|https?://|\bEXERCISE\b")
_SAME_N = re.compile(r"(?:all|every)\s+sector\s+regressions\s+have\s+the\s+same\s+sample\s+size", re.I)
_DIFF_N = re.compile(r"sample\s+sizes\s+differ\b|unequal\s+sample", re.I)


def check_discussion(text: str, context: Any) -> list[str]:
    """Violations in a discussion text, validated against the structured results it was written from."""
    norm = normalise(context)
    if norm is None:
        return ["no structured results to validate against"]
    out = list(RA.check_consistency(text, _like_result(norm)))
    ns = {r["n_regression"] for r in norm["records"] if r["status"] == "completed" and r["n_regression"] is not None}
    for sent in re.split(r"(?<=[.!?;])\s+|\n+", text or ""):
        s = sent.strip()
        if not s:
            continue
        if _SAME_N.search(s) and len(ns) > 1:
            out.append(f"describes unequal sample sizes as equal: “{s[:100]}”")
        if _DIFF_N.search(s) and len(ns) == 1:
            out.append(f"describes equal sample sizes as unequal: “{s[:100]}”")
        if re.search(r"hypothes", s, re.I) is None and re.search(r"\bsector\s+[A-Z]", s) is None:
            pass
        if _CITATION.search(s):
            out.append(f"contains a citation, link or EXERCISE label that is not in the supplied results: “{s[:100]}”")
        is_hyp = re.match(r"\s*-?\s*Hypothesis\b", s)
        if is_hyp and "not a finding" not in s:
            out.append(f"hypothesis not labelled as a hypothesis rather than a finding: “{s[:100]}”")
        if (_EVIDENCE_CLAIM.search(s) or _CAUSAL_MECH.search(s)) and not re.search(r"\b(?:not|never|no|nothing|without|cannot)\b", s, re.I):
            out.append(f"presents a mechanism or result as established evidence: “{s[:100]}”")
    # every hypothesis the text names must be one this module can propose, i.e. none is invented
    allowed = {m["mechanism"] for ms in HYPOTHESES.values() for m in ms}
    for line in (text or "").splitlines():
        m = re.match(r"\s*-\s*Hypothesis\s+[A-Z0-9-]+\.\d \(a hypothesis, not a finding\):\s*(.*?)\.\s+Observable:", line)
        if m and m.group(1) not in allowed:
            out.append(f"proposes a mechanism that is not in the hypothesis library: “{m.group(1)[:100]}”")
    return out[:12]
