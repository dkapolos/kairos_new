"""The request plan: every output a larger question asks for, where its result is, and whether the answer shows it.

A workflow that ran is not yet an answer. "Run every workflow, including game theory and the Nash equilibrium" was once
answered with a showcase that computed the equilibrium and four robustness estimates and printed neither, while the coverage
contract listed both as executed. So one level below the workflows, each requested OUTPUT gets a row of its own:

    requested_output       stable id, e.g. "fixed_game_nash", "robustness_vecm", "scenario:energy_price"
    label                  its name in the language of the answer
    kind                   "result" | "scenario_input" | "method" | "report"
    required_capability    the workflow, or the kind of model, that it needs
    supporting_workflow    the executed workflow that holds the result, or None
    executed               whether a result exists in the structured record
    output_location        {"section", "line"}: the section of the answer and the first words of the line that shows it
    result                 the numbers behind the line, copied from the structured result
    unmet_reason           {"reason_code", "reason"} when there is no result
    narrative_disclosed    whether the final text really shows the line, or names the output and why it is missing. None until
                           there is a text to compare with

Everything is read by rule from the question and from the structured results. ``disclose`` compares the rows with the text
that is about to be sent; what is neither shown nor named goes back to the contract as unmet (core/coverage.py), so an
omission can never be called complete. Nothing here computes a result.
"""
from __future__ import annotations

import re
from typing import Any

# showcase step -> its outputs: (output id, the workflow it belongs to, (Greek name, English name))
STEP_OUTPUTS: dict[str, tuple[tuple[str, str, tuple[str, str]], ...]] = {
    "forecast": (("growth_forecast", "forecast_growth", ("πρόβλεψη ανάπτυξης ανά χώρα", "growth forecast by country")),),
    "nowcast": (("crisis_probability", "crisis_nowcast", ("πιθανότητα κρίσης ανά χώρα", "crisis probability by country")),),
    "supply_chain": (("supply_risk_index", "supply_chain_risk", ("δείκτης κινδύνου εφοδιασμού ανά χώρα", "supply-chain risk score by country")),),
    "cross_sector": (("sector_spillovers", "cross_sector", ("διάχυση μεταξύ κλάδων", "cross-sector spillovers")),),
    "valuation": (("expanded_npv", "valuation_npv", ("διευρυμένη NPV με πραγματικά δικαιώματα", "expanded NPV with real options")),),
    "competition": (("fixed_game_nash", "competition", ("ισορροπία Nash του σταθερού παιγνίου", "Nash equilibrium of the fixed game")),
                    ("rl_stance", "competition", ("στάση της πολιτικής RL στον ανταγωνισμό", "competitive stance of the RL policy"))),
    "robustness": tuple((f"robustness_{m}", "robustness", (f"έλεγχος robustness, {name}", f"robustness check, {name}"))
                        for m, name in (("fmols", "FMOLS"), ("vecm", "VECM"), ("gmm", "GMM"), ("hansen", "Hansen"))),
    "source_diagnostic": (("source_contribution", "source_diagnostic", ("συμβολή κάθε πηγής του nowcast", "contribution of each nowcast source")),),
    "resilience_annual": (("annual_resilience", "resilience", ("ετήσια θεσμική ανθεκτικότητα", "annual institutional resilience")),),
    "resilience_walkforward": (("walk_forward", "resilience", ("ανθεκτικότητα εκτός δείγματος", "out-of-sample resilience")),),
    "resilience_quarterly": (("quarterly_r2", "quarterly_resilience", ("τριμηνιαία ανθεκτικότητα", "quarterly resilience")),),
    "recovery": (("recovery_speed", "recovery", ("ταχύτητα ανάκαμψης", "recovery speed")),),
    "governance": (("governance_r2", "governance", ("διακυβέρνηση (WGI)", "governance (WGI)")),),
    "cross_country": (("country_network", "cross_country", ("διάχυση μεταξύ χωρών", "cross-country spillovers")),),
    "convergence": (("convergence_verdict", "convergence", ("έλεγχος σύγκλισης", "convergence test")),),
    "mc2_backtest": (("mc2_metrics", "mc2_backtest", ("backtest κρίσεων (MC-2)", "crisis backtest (MC-2)")),),
    "mc3_bootstrap": (("mc3_intervals", "bootstrap_mcs", ("διαστήματα bootstrap (MC-3)", "bootstrap intervals (MC-3)")),),
    "variable_analysis": (("variable_pair", "variable_analysis", ("σχέση μεταβλητών VA_Q και I_RD", "relation of VA_Q and I_RD")),),
}
OUTPUT_LABELS = {o: names for outs in STEP_OUTPUTS.values() for o, _, names in outs}
# single workflows of a plan whose section holds more than one output, and the words that show each
_SECTION_OUTPUTS: dict[str, tuple[tuple[str, tuple[str, str], str], ...]] = {
    "bootstrap_mcs": (("mc3_intervals", OUTPUT_LABELS["mc3_intervals"], r"\[-?\d"), ("model_confidence_set", ("Model Confidence Set (MC-3)", "Model Confidence Set (MC-3)"), r"Model Confidence Set|\bMCS\b")),
    "competition": (("fixed_game_nash", OUTPUT_LABELS["fixed_game_nash"], r"ισορροπί\w+ Nash|Nash equilibri"), ("rl_stance", OUTPUT_LABELS["rl_stance"], r"πολιτική ενισχυτικής μάθησης προτείνει|MADDPG agent")),
    "robustness": tuple((f"robustness_{m.lower()}", OUTPUT_LABELS[f"robustness_{m.lower()}"], rf"\b{m}\b") for m in ("FMOLS", "VECM", "GMM", "Hansen")),
}

# what a question can ask of the REPORT of a general request, not of one workflow
REPORTS: dict[str, tuple[re.Pattern, tuple[str, str]]] = {k: (re.compile(rx, re.I), names) for k, (rx, names) in {
    "report_data_parameters": (r"δεδομένα\s+και\s+(?:τις\s+)?παραμέτρους|data\s+and\s+(?:the\s+)?parameters", ("δεδομένα και παράμετροι ανά ροή", "data and parameters by workflow")),
    "report_evidence_kind": (r"\bobserved\b[^.;!?\n]{0,40}\bexploratory\b", ("είδος κάθε αποτελέσματος (observed, exploratory, scenario-based)", "kind of each result (observed, exploratory, scenario-based)")),
    "report_uncertainty": (r"αβεβαιότητα|\buncertainty\b", ("αβεβαιότητα και όρια ανά ροή", "uncertainty and limits by workflow")),
    "report_sector_summary": (r"σύνοψ\w+\s+ανά\s+κλάδο|summary\s+(?:by|per|for\s+each)\s+sector", ("συγκριτική σύνοψη ανά κλάδο", "comparative summary by sector")),
    "report_workflow_list": (r"κατάλογο\w*\s+(?:των\s+)?(?:workflows|ροών)|list\s+of\s+(?:the\s+)?workflows", ("κατάλογος των ροών που εκτελέστηκαν", "list of the workflows that ran")),
}.items()}
SUMMARY_EL, SUMMARY_EN = "## Συγκριτική σύνοψη ανά κλάδο", "## Comparative summary by sector"
FACTS_EL, FACTS_EN = "## Δεδομένα, παράμετροι και είδος αποτελέσματος ανά ροή", "## Data, parameters and kind of result by workflow"
_REPORT_SECTION = {"report_data_parameters": (FACTS_EL, FACTS_EN), "report_evidence_kind": (FACTS_EL, FACTS_EN), "report_uncertainty": (FACTS_EL, FACTS_EN),
                   "report_sector_summary": (SUMMARY_EL, SUMMARY_EN)}


def reports_asked(question: str) -> list[str]:
    from .workflow_plan import asks
    q = asks(question)
    return [k for k, (rx, _) in REPORTS.items() if rx.search(q)]


# ------------------------------------------------------------------ the numbers behind each output of a showcase step
def _extremes(by: Any) -> dict[str, Any] | None:
    if not isinstance(by, dict) or not by:
        return None
    top, low = max(by, key=by.get), min(by, key=by.get)
    return {"highest": {"country": top, "value": by[top]}, "lowest": {"country": low, "value": by[low]}, "countries": len(by)}


def _pick(r: Any, *keys: str) -> dict[str, Any] | None:
    """These keys of a record, or None when the first one, its main figure, is missing."""
    return {k: r[k] for k in keys if r.get(k) is not None} if isinstance(r, dict) and r.get(keys[0]) is not None else None


def _method(r: Any, *keys: str) -> dict[str, Any] | None:
    if isinstance(r, dict) and r.get("error"):
        return {"error": str(r["error"])}
    return _pick(r, *keys)


def step_values(step: str, result: Any) -> dict[str, dict[str, Any] | None]:
    """{output id: its numbers | {"error": the module's own message} | None}. None: the step returned nothing for it."""
    r = result if isinstance(result, dict) else {}
    outs = [o for o, _, _ in STEP_OUTPUTS.get(step, ())]
    if step == "forecast":
        v = [_extremes((r.get("forecast") or {}).get("annual_growth"))]
    elif step == "nowcast":
        cp = (r.get("nowcast") or {}).get("crisis_prob")
        vals = [float(x) for x in cp.values()] if isinstance(cp, dict) else []
        v = [{"mean": sum(vals) / len(vals), "countries": len(vals), "elevated": sum(x >= 0.4 for x in vals)} if vals else None]
    elif step == "supply_chain":
        v = [_extremes((r.get("supply_chain") or {}).get("risk_score"))]
    elif step == "cross_sector":
        cs = r.get("cross_sector") or {}
        overall = (cs.get("spillover") or {}).get("overall") or {}
        v = [{"error": cs["error"]} if cs.get("error") else
             {"r2": overall["r2"], "significant_granger_links": sum(bool(x.get("significant")) for x in cs.get("granger") or [])} if overall.get("r2") is not None else None]
    elif step == "valuation":
        npv = {c: d["expanded_npv"] for c, d in (r.get("npv") or {}).items() if isinstance(d, dict) and isinstance(d.get("expanded_npv"), (int, float))}
        v = [_extremes(npv)]
    elif step == "competition":
        gt, rl = r.get("game_theory") or {}, r.get("competitive_rl") or {}
        v = [{"crisis_level": gt.get("crisis_level"), "equilibria": [{"profile": list(n["profile"]), "payoff": list(n["payoff"])} for n in gt["nash_equilibria"]]}
             if isinstance(gt.get("nash_equilibria"), list) else None, _pick(rl, "recommended_competitive_stance", "trained")]
    elif step == "robustness":
        rb = r.get("robustness") or {}
        one = {"country": rb.get("country_for_timeseries")}
        v = [_method(rb.get("fmols"), "betas", "n", "r2"), _method(rb.get("vecm"), "cointegration_vector", "variables", "alpha_adjustment", "coint_rank", "n"),
             _method(rb.get("gmm"), "persistence_rho", "pvalues", "n"), _method(rb.get("hansen"), "gamma_star", "regime_low_slope", "regime_high_slope", "f_stat", "n")]
        v[:2] = [{**x, **one} if x and "error" not in x else x for x in v[:2]]
    elif step == "source_diagnostic":
        t = r.get("table")
        v = [{"n_sources": r.get("n_sources", len(t)), "keep": list(r.get("keep") or []),
              "unique_variance": {x["source"]: x["unique_variance"] for x in t}} if t else None]
    elif step == "resilience_annual":
        reg = r.get("regression") or {}
        v = [{"r2": reg["r2"], **(_pick(r, "most_resilient_voc") or {})} if reg.get("r2") is not None else None]
    elif step == "resilience_walkforward":
        v = [{"mean_spearman_rho": r["mean_spearman_rho"], "held_out_crises": len(r.get("folds") or []), "verdict": r.get("verdict")} if r.get("mean_spearman_rho") is not None else None]
    elif step == "resilience_quarterly":
        v = [_pick(r, "r2", "n_observations", "r2_ci_low", "r2_ci_high")]
    elif step == "recovery":
        v = [_pick(r, "r2")]
    elif step == "governance":
        v = [_pick(r, "r2_governance_index", "direction")]
    elif step == "cross_country":
        lead, top = (r.get("network_leaders") or [None])[0], (r.get("top_bilateral") or [None])[0]
        v = [{"countries": len(r.get("countries") or []), "n_significant_links": r["n_significant_links"], "leader": lead, "strongest_pair": top}
             if r.get("n_significant_links") is not None else None]
    elif step == "convergence":
        v = [_pick(r, "verdict", "r2_gdp", "delta_r2_voc_beyond_gdp")]
    elif step == "mc2_backtest":
        m = r.get("metrics") or {}
        v = [{"n_sims": r.get("n_sims"), "detection_rate": m["detection_rate"]["mean"], "fp_rate": m["fp_rate"]["mean"]} if {"detection_rate", "fp_rate"} <= set(m) else None]
    elif step == "mc3_bootstrap":
        v = [{"by_voc": {k: {x: d[x] for x in ("mean", "ci_low", "ci_high")} for k, d in r["by_voc"].items()}} if r.get("by_voc") else None]
    elif step == "variable_analysis":
        v = [_pick(r, "pair", "fe_loglog_elasticity", "level_correlation")]
    else:
        return {}
    return dict(zip(outs, v))


# ------------------------------------------------------------------ rows
def _row(output: str, label: str, kind: str, capability: str, workflow: str | None = None, executed: bool = False, section: str | None = None,
         line: str | None = None, result: Any = None, code: str | None = None, reason: str | None = None) -> dict[str, Any]:
    return {"requested_output": output, "label": label, "kind": kind, "required_capability": capability, "supporting_workflow": workflow, "executed": executed,
            "output_location": {"section": section, "line": line} if executed else None, "result": result,
            "unmet_reason": None if executed else {"reason_code": code, "reason": reason}, "narrative_disclosed": None}


def build(question: str, parts: list[dict[str, Any]], c: dict[str, Any], sectioned: bool = True) -> list[dict[str, Any]]:
    """The rows for a finished answer, from its contract ``c`` and its parts. No row takes anything from the answer's text.
    ``sectioned``: the answer has one section for each workflow; the text of a single workflow has none."""
    from . import coverage as COV
    from . import greek_text as G
    from . import investment as INV
    el = c["language"] == "el"
    i = 0 if el else 1
    title = lambda w: _title(COV.label(w, el)) if sectioned else None  # noqa: E731
    done = {p["skill_id"]: p for p in parts if p["skill_id"] in c["executed_workflows"]}
    missing = {m["workflow"]: m for m in c["not_executed"]}
    rows: list[dict[str, Any]] = []

    def unmet(m: dict[str, Any], capability: str | None = None) -> None:
        held = _held_by(m["workflow"]) if m["supported"] else None
        rows.append(_row(m["workflow"], m["label"], "result" if m["supported"] else "method", capability or held or m["workflow"].split(" [")[0], held, code=m["reason_code"], reason=m["reason"]))

    show = (done.get("showcase") or {}).get("showcase") or {}
    steps = {n: step_values(n, b.get("result")) for n, b in (show.get("blocks") or {}).items() if b.get("ok")}
    lines = dict(G.showcase_findings(show, skip_steps(c)) if el else english_findings(show, skip_steps(c))) if show else {}
    for wf in c["requested_workflows"]:
        if wf in done:
            flow = INV.result_of(done[wf])                           # annual real investment: one output for each sector and pair, found by its own line
            for r in flow.get("analyses") or []:                     # those without a result are listed further down, each with its reason
                if "error" not in r:
                    rows.append(_row(INV.key(r, flow), INV.label(r, flow, el), "result", wf, wf, True, title(wf), re.escape(INV.line(r, flow, el)), INV.values(r)))
            for output, names, shown in () if flow else _SECTION_OUTPUTS.get(wf, ((wf, COV.LABELS[wf], ""),)):
                gone = missing.get(output) or missing.get(f"{wf} [{output}]")
                if gone:
                    unmet(gone, wf)
                else:
                    rows.append(_row(output, names[i], "result", wf, wf, True, title(wf), shown or None))
            if flow and lines.get("variable_pair"):                  # the pair of the showcase is another one
                rows.append(_row("variable_pair", OUTPUT_LABELS["variable_pair"][i], "result", wf, "showcase", True, title("showcase"), lines["variable_pair"], steps["variable_analysis"]["variable_pair"]))
        elif wf in c["also_covered"]:
            inside = [(n, o, names) for n, outs in STEP_OUTPUTS.items() if n in steps for o, w, names in outs if w == wf]
            if not inside:                                   # part of another workflow's own answer, not of the showcase
                host = next((w for w in c["executed_workflows"] if w != wf and wf in _provides(w)), None)
                rows.append(_row(wf, COV.label(wf, el), "result", wf, host, True, title(host) if host else None, _INSIDE.get(wf)))
            for n, output, names in inside:
                gone = missing.get(f"{wf} [{output}]")
                if gone:
                    unmet(gone, wf)
                elif lines.get(output):
                    rows.append(_row(output, names[i], "result", wf, "showcase", True, title("showcase"), lines[output], steps[n][output]))
                else:                                        # its line was left out on purpose: another section of the answer has it
                    rows.append(_row(output, names[i], "result", wf, wf, True, title(wf), None, steps[n][output]))
        elif wf in missing:
            unmet(missing[wf])
    listed = {r["requested_output"] for r in rows}
    for k, m in missing.items():
        if k not in listed:
            unmet(m)
    for s in c["applied_scenario_inputs"]:
        rows.append(_row(f"scenario:{s['parameter']}", s["label"], "scenario_input", "a workflow that takes this parameter", s["workflows"][0], True, None, s["label"], {"value": s["value"], "unit": s["unit"]}))
    for s in c["unapplied_scenario_inputs"]:
        rows.append(_row(f"scenario:{s['parameter']}", s["label"], "scenario_input", "a workflow that takes this parameter", code=s["reason_code"], reason=s["reason"]))
    for k in c.get("reports") or []:
        rows.append(_row(k, REPORTS[k][1][i], "report", "the answer itself", "coverage", True, _REPORT_SECTION[k][i].removeprefix("## ") if k in _REPORT_SECTION else None, None))
    return rows


def _held_by(item: str) -> str | None:
    """Annual real investment is no workflow of its own: the workflow that has it."""
    return "variable_analysis" if item.startswith(("investment_", "variable_analysis [investment_")) else None


# a workflow inside another one's own answer: the words that show its figure there
_INSIDE = {"forecast_growth": r"ανάπτυξη|growth", "crisis_nowcast": r"κρίσης|crisis", "supply_chain_risk": r"εφοδι|προμηθευτ|suppl", "valuation_npv": r"NPV",
           "competition": r"ανταγωνισμ|παίγνι|compet|game", "institutions": r"μετάδοσ|transmission|institution"}


def _provides(workflow: str) -> set[str]:
    from .workflow_plan import provides
    return provides(workflow)


def _title(label: str) -> str:
    return label[:1].upper() + label[1:]


def skip_steps(c: dict[str, Any]) -> tuple[str, ...]:
    """Showcase steps whose line is left out, because the same answer has that workflow's own, fuller result."""
    ran = (c or {}).get("executed_workflows") or []
    return ("mc3_bootstrap",) if "bootstrap_mcs" in ran and "showcase" in ran else ()


def english_findings(show: dict[str, Any], skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    from .showcase import findings
    return [(o, t) for o, t in findings(show.get("blocks") or {}, show.get("verdict"), skip) if o]


# ------------------------------------------------------------------ the rows against the text
def _sections(text: str, titles: set[str]) -> dict[str, str]:
    """{title: body} for these titles. A workflow's own text may have headings of its own: they belong to its body."""
    out: dict[str, str] = {}
    at = None
    for chunk in re.split(r"(?m)^## ", text)[1:]:
        head, _, body = chunk.partition("\n")
        if head.strip() in titles:
            at = head.strip()
            out[at] = out.get(at, "") + body
        elif at is not None:
            out[at] += head + "\n" + body
    return out


# the message that stands in the place of a workflow's text when that text failed its checks
_WITHHELD = re.compile(r"^The (?:cross-sector narrative|capital–labour narrative|discussion) was withheld", re.M)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return {m.replace(",", ".") for m in _NUMBER.findall(text)}


def _shown(row: dict[str, Any], text: str, sections: dict[str | None, str], el: bool, rewritten: bool) -> bool:
    """``rewritten``: no line of the showcase is in the text as the record writes it, because the text was translated. Then a
    line counts as shown when all its numbers are there."""
    if not row["executed"]:
        if row["kind"] == "scenario_input":
            return row["label"] in text and ("δεν εφαρμόστηκε" if el else "was not applied") in text
        return f"• {row['label']} (" in text
    where = row["output_location"]
    if row["kind"] == "scenario_input":
        return row["label"] in text
    if row["kind"] == "report" and where["section"] is None:  # the list of what ran
        from . import coverage as COV
        return (COV.RAN_EL if el else COV.RAN_EN) in text
    body = sections.get(where["section"])
    if not (body or "").strip() or _WITHHELD.search(body):
        return False
    line = where["line"]
    if not line:
        return True
    if row["supporting_workflow"] == "showcase":
        return line in body or (rewritten and bool(_numbers(line)) and _numbers(line) <= _numbers(body))
    return bool(re.search(line, body, re.I))


def disclose(c: dict[str, Any], text: str) -> list[dict[str, Any]]:
    """Marks each row of ``c["request_plan"]`` against the final text and returns the rows it neither shows nor names."""
    from . import coverage as COV
    el, rows = c["language"] == "el", c.get("request_plan") or []
    ends = {h.removeprefix("## ") for h in (COV.RAN_EL, COV.RAN_EN, COV.NOT_RUN_EL, COV.NOT_RUN_EN, COV.LOST_EL, COV.LOST_EN, COV.DATA_EL, COV.DATA_EN, SUMMARY_EL, SUMMARY_EN, FACTS_EL, FACTS_EN)}
    titles = {r["output_location"]["section"] for r in rows if r["executed"]} - {None}
    sections: dict[str | None, str] = dict(_sections(text, titles | ends))
    main = text
    for own in (COV.opening(c, el), COV.closing(c, el)):      # a workflow that is only named there is not shown there
        main = main.replace(own, "") if own else main
    sections[None] = main
    lines = [(r["output_location"]["line"], sections.get(r["output_location"]["section"]) or "") for r in rows if r["executed"] and r["supporting_workflow"] == "showcase" and r["output_location"]["line"]]
    rewritten = bool(lines) and not any(line in body for line, body in lines)
    for r in rows:
        r["narrative_disclosed"] = _shown(r, text, sections, el, rewritten)
    return [r for r in rows if not r["narrative_disclosed"]]


def public(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """The rows as they are sent: where a result is shown is given by its first words, not by the pattern that finds it."""
    out = []
    for r in rows or []:
        where = r["output_location"]
        line = where and where["line"]
        shown = line if line and r["supporting_workflow"] == "showcase" else None
        if line and r["requested_output"].startswith("investment_"):       # one section holds many cells: the head of its own line, up to the first figure
            head = re.sub(r"\\(.)", r"\1", line).split("): ")[0] + ")"
            out.append({**r, "output_location": {"section": where["section"], "line": head}})
            continue
        out.append({**r, "output_location": where and {"section": where["section"], "line": shown and (shown if len(shown) <= 90 else shown[:87] + "…")}})
    return out if rows is not None else None
