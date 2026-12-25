"""The coverage contract: what was asked, what ran, what did not and why — as data, compared by code.

Every answer carries ``coverage``:

    requested_workflows / executed_workflows    workflow ids
    not_executed                                [{"workflow", "reason", "kind": "unsupported"|"skipped"|"failed"}]
    requested_sectors / analyzed_sectors / excluded_sectors / missing_sectors / added_sectors
    scenario_inputs / applied_scenario_inputs / unapplied_scenario_inputs
    countries                                   [{"country", "with_result", "without_result"}] for each country the question asks about
    substitutions                               a skill that ran in place of another one, with the reason
    coverage_status                             "complete" | "partial" | "failed"

``analyzed_sectors`` comes from the structured results only (never from the question's words), so the sector an
answer announces is by construction the sector it analysed. ``review`` turns the contract into the automatic
review shown to the user: "sound" needs complete coverage; a language model can lower that verdict, never raise it.

"complete" means that what was requested ran and returned a result. It is not a scientific validation.
"""
from __future__ import annotations

import re
from typing import Any

from . import country_request as CR
from . import greek_text as G
from . import nace
from . import scenario as SC
from . import workflow_plan as WP

# ------------------------------------------------------------------ names and reasons
LABELS = {
    "supply_chain_risk": ("κίνδυνος εφοδιαστικής αλυσίδας", "supply-chain risk"),
    "crisis_nowcast": ("ένδειξη κρίσης (nowcasting)", "crisis nowcast"),
    "forecast_growth": ("πρόβλεψη ανάπτυξης", "growth forecast"),
    "valuation_npv": ("αποτίμηση (NPV και πραγματικά δικαιώματα)", "valuation (NPV and real options)"),
    "startup_scaleup": ("σχέδιο επέκτασης επιχείρησης", "business scale-up plan"),
    "competition": ("ανταγωνισμός (σταθερό παίγνιο και πολιτική RL)", "competition (fixed game and RL policy)"),
    "institutions": ("μετάδοση κρίσης και θεσμοί", "crisis transmission and institutions"),
    "cross_country": ("διάχυση μεταξύ χωρών", "cross-country spillovers"),
    "cross_sector": ("διάχυση μεταξύ κλάδων", "cross-sector spillovers"),
    "robustness": ("δέσμη οικονομετρικών ελέγχων (FMOLS, VECM, GMM, Hansen)", "econometric robustness suite (FMOLS, VECM, GMM, Hansen)"),
    "dgp_benchmark": ("ακρίβεια επιλογής μοντέλου (MC-1)", "model-selection accuracy (MC-1)"),
    "dgp_novelty": ("έλεγχος σε άγνωστα δεδομένα (diffusion)", "novelty robustness (diffusion)"),
    "resilience": ("θεσμική ανθεκτικότητα ενός κλάδου", "institutional resilience of one sector"),
    "resilience_all": ("θεσμική ανθεκτικότητα ανά κλάδο", "institutional resilience by sector"),
    "resilience_discussion": ("συζήτηση υπαρχόντων αποτελεσμάτων", "discussion of existing results"),
    "capital_labour": ("κοινές κινήσεις κεφαλαίου και εργασίας", "capital–labour co-movement"),
    "user_game": ("το δικό σου παίγνιο 2×2", "your own 2x2 game"),
    "source_diagnostic": ("διάγνωση πηγών", "source diagnostic"),
    "leading_diagnostic": ("διάγνωση πρόδρομων δεικτών", "leading-indicator diagnostic"),
    "rl_evaluation": ("αξιολόγηση πολιτικής RL", "RL policy evaluation"),
    "showcase": ("επίδειξη πλαισίου σε έναν κλάδο", "framework showcase on one sector"),
    "news": ("ειδήσεις", "news"), "digital_twin": ("ψηφιακό δίδυμο", "digital twin"),
    "twin_montecarlo": ("προσομοίωση Monte Carlo στο δίδυμο", "Monte Carlo on the twin"),
    "data_sources": ("κατάλογος πηγών", "data sources"),
    "variable_analysis": ("οικονομετρική ανάλυση μεταβλητών", "econometric variable analysis"),
    "convergence": ("σύγκλιση", "convergence"), "stress_test": ("σενάριο πίεσης", "stress test"),
    "mc2_backtest": ("backtest κρίσεων (MC-2)", "crisis backtest (MC-2)"),
    "bootstrap_mcs": ("διαστήματα bootstrap (MC-3)", "bootstrap intervals (MC-3)"),
    "model_confidence_set": ("Model Confidence Set (MC-3)", "Model Confidence Set (MC-3)"),
    "quarterly_resilience": ("τριμηνιαία ανθεκτικότητα", "quarterly resilience"),
    "governance": ("διακυβέρνηση (WGI)", "governance (WGI)"), "recovery": ("ταχύτητα ανάκαμψης", "recovery speed"),
    "full_recommendation": ("συνολική σύσταση", "full recommendation"),
    # requested by name, not functions of the application
    "hc3_standard_errors": ("τυπικά σφάλματα HC3", "HC3 standard errors"),
    "leave_one_out": ("έλεγχοι leave-one-out", "leave-one-out checks"),
    "bootstrap_checks": ("έλεγχοι bootstrap του θεσμικού υποδείγματος", "bootstrap checks of the institutional model"),
    "upstream_exposure": ("άμεση και upstream έκθεση από πίνακες εισροών–εκροών", "direct and upstream exposure from input–output tables"),
    "cost_transmission_channels": ("κανάλια μετάδοσης κόστους", "cost transmission channels"),
    "adaptation_options": ("αξιολόγηση επιλογών προσαρμογής", "assessment of adaptation options"),
    "investment_flows": ("ετήσιες πραγματικές επενδύσεις", "annual real investment"),
    "subsector_comparison": ("σύγκριση επιμέρους υποκλάδων", "comparison of single sub-sectors"),
}
_NOT_A_FUNCTION = ("εκτός των λειτουργιών της τρέχουσας εφαρμογής", "is not a function of the current application")
REASONS = {
    "digital_twin": ("skipped", "μπορεί να συγχρονίσει και να αποθηκεύσει νέα κατάσταση· δεν εκτελείται μέσα σε γενικό αίτημα",
                     "it can synchronise and store new state, so it never runs inside a general request"),
    "twin_montecarlo": ("skipped", "στηρίζεται στο ψηφιακό δίδυμο, που μπορεί να συγχρονίσει νέα κατάσταση· δεν εκτελείται μέσα σε γενικό αίτημα",
                        "it rests on the digital twin, which can synchronise new state, so it never runs inside a general request"),
    "news": ("skipped", "η ανανέωση ειδήσεων γράφει στο κοινό αρχείο· δεν εκτελείται μέσα σε γενικό αίτημα",
             "a news refresh writes to the shared store, so it never runs inside a general request"),
    "stress_test": ("skipped", "δέχεται μόνο τρία προκαθορισμένα σενάρια, όχι τιμές του χρήστη· δεν εκτελέστηκε ως υποκατάστατο",
                    "it has three fixed presets and takes no user values, so it was not run as a substitute"),
    "dgp_benchmark": ("skipped", "εκατοντάδες κλήσεις μοντέλου· ζήτησέ τη ως χωριστή ερώτηση", "hundreds of model calls; ask for it as a separate question"),
    "dgp_novelty": ("skipped", "εκπαιδεύει νέο μοντέλο· ζήτησέ τον ως χωριστή ερώτηση", "it trains a new model; ask for it as a separate question"),
    "startup_scaleup": ("skipped", "αφορά συγκεκριμένη επιχείρηση και χώρα έδρας, που δεν δόθηκαν", "it needs a specific business and its home country, which were not given"),
    "hc3_standard_errors": ("unsupported", *_NOT_A_FUNCTION), "leave_one_out": ("unsupported", *_NOT_A_FUNCTION),
    "bootstrap_checks": ("unsupported", *_NOT_A_FUNCTION),
    "upstream_exposure": ("unsupported", "η εφαρμογή δεν έχει πίνακες εισροών–εκροών· δεν εκτιμήθηκε καμία έκθεση",
                          "the application has no input–output tables; no exposure was estimated"),
    "cost_transmission_channels": ("unsupported", "δεν υπάρχουν συντελεστές μετάδοσης προς κόστος, παραγωγή ή προστιθέμενη αξία",
                                   "there are no pass-through coefficients to cost, output or value added"),
    "adaptation_options": ("unsupported", "η ροή δεν αξιολογεί αναδιαπραγμάτευση, αποθέματα ή διαφοροποίηση· δεν προστέθηκαν γενικές συμβουλές",
                           "the workflow does not assess renegotiation, inventories or diversification; no generic advice was added"),
    "investment_flows": ("unsupported", "η ανάλυση χρησιμοποιεί το πραγματικό απόθεμα κεφαλαίου, όχι τις επενδύσεις κάθε έτους",
                         "the workflow uses the real capital stock, not the investment of each year"),
    "model_confidence_set": ("skipped", "η επίδειξη υπολογίζει μόνο τα διαστήματα bootstrap· ζήτησέ το ως χωριστή ερώτηση",
                             "the showcase computes only the bootstrap intervals; ask for it as a separate question"),
    "subsector_comparison": ("unsupported", "τα δεδομένα δίνουν μόνο την ενιαία ομάδα, όχι τους επιμέρους υποκλάδους",
                             "the data give only the combined group, not the single sub-sectors"),
}
_SEPARATE = ("skipped", "δεν συνδυάζεται με άλλες ροές σε μία απάντηση· ζήτησέ τη ως χωριστή ερώτηση",
             "it is not combined with other workflows in one answer; ask for it as a separate question")


def label(workflow: str, el: bool) -> str:
    pair = LABELS.get(workflow)
    return pair[0 if el else 1] if pair else workflow


def _missing(workflow: str, el: bool, reason: str | None = None, kind: str | None = None) -> dict[str, str]:
    k, r_el, r_en = REASONS.get(workflow, _SEPARATE)
    return {"workflow": workflow, "label": label(workflow, el), "reason": reason or (r_el if el else r_en), "kind": kind or k}


# ------------------------------------------------------------------ what a result really contains
_RESULT_KEYS = {
    "source_diagnostic": "source_diag", "leading_diagnostic": "leading_diag", "rl_evaluation": "rl_eval",
    "variable_analysis": "var_analysis", "twin_montecarlo": "twin_mc", "mc2_backtest": "mc2",
}


_INTERNAL = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+|[\w.+-]+@[\w-]+\.[\w.-]+|(?<![\w.])/(?:[\w.@-]+/)+[\w.@-]*|\bhost='[^']*'", re.I)


def public_message(text: Any) -> str:
    """A module's own message, without addresses, paths or accounts: the contract is shown to the user."""
    return _INTERNAL.sub("[…]", str(text))[:160]


def _error_of(result: dict[str, Any]) -> str | None:
    """The module's own "no result" message, when a workflow returned one instead of a result."""
    sid = result.get("skill_id")
    if sid in ("resilience_all", "capital_labour"):
        r = result.get(sid) or {}
        return "no requested sector could be analysed" if r.get("status") == "failed" else None
    if sid == "user_game":
        g = result.get("user_game") or {}
        return g.get("error") if g.get("status") != "solved" else None
    r = result.get(_RESULT_KEYS.get(sid, sid))
    if isinstance(r, dict) and r.get("error"):
        return public_message(r["error"])
    return None


def analyzed_sectors(result: dict[str, Any]) -> list[str]:
    """The sectors the structured result rests on. Nothing is inferred from the question."""
    sid = result.get("skill_id")
    if sid in ("resilience_all", "capital_labour"):
        return list((result.get(sid) or {}).get("completed_sectors") or [])
    if _error_of(result) or result.get("needs_clarification"):
        return []
    return [s for s in result.get("sectors_used") or [] if s]


def _block_problem(block: dict[str, Any]) -> str | None:
    if not block.get("ok"):
        return public_message(block.get("error") or "error")
    r = block.get("result")
    return public_message(r["error"]) if isinstance(r, dict) and r.get("error") else None


# ------------------------------------------------------------------ the contract
def build(question: str, result: dict[str, Any], el: bool, plan: dict[str, Any] | None = None,
          constraints: dict[str, Any] | None = None, requested_sectors: list[str] | None = None,
          notes: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """The contract for one finished answer. ``result`` is router.answer()'s dict; a multi-workflow answer has its
    parts in ``components``. ``requested_sectors`` overrides the question (explicit API field)."""
    from .sector_request import parse_constraints
    cons = constraints if constraints is not None else parse_constraints(question)
    parts = result.get("components") or [result]
    clarify = bool(result.get("needs_clarification"))
    executed: list[str] = []
    missing: list[dict[str, str]] = []
    covered: set[str] = set()
    analyzed: list[str] = []
    components: list[dict[str, Any]] = []

    def miss(entry: dict[str, str]) -> None:
        if entry["workflow"] not in [m["workflow"] for m in missing]:
            missing.append(entry)

    for part in [] if clarify else parts:
        sid = part["skill_id"]
        err = part.get("component_error") or _error_of(part)
        secs = analyzed_sectors(part)
        components.append({"workflow": sid, "label": label(sid, el), "sectors": secs, "status": "failed" if err else "completed"})
        if err:
            miss(_missing(sid, el, err, "failed"))
            continue
        executed.append(sid)
        analyzed += [s for s in secs if s not in analyzed]
        if sid == "showcase":
            blocks = (part.get("showcase") or {}).get("blocks") or {}
            for name, wf in WP.SHOWCASE_BLOCKS.items():
                if name not in blocks:
                    continue
                problem = _block_problem(blocks[name])
                if wf is None:
                    continue
                if problem is None:
                    covered.add(wf)
                else:
                    miss(_missing(wf, el, f"το βήμα {name} δεν έδωσε αποτέλεσμα («{problem.rstrip('. ')}»)" if el
                                  else f"step {name} gave no result (\"{problem.rstrip('. ')}\")", "failed"))
        else:
            covered |= WP.provides(sid)
        for f_ in (part.get(sid) or {}).get("failed_sectors") or [] if sid in ("resilience_all", "capital_labour") else []:
            miss({"workflow": f"{sid} [{f_['sector']}]", "label": f"{label(sid, el)}, {'κλάδος' if el else 'sector'} {f_['sector']}",
                  "reason": public_message(f_.get("reason") or "no result"), "kind": "failed"})

    for n in notes or []:                         # a reason specific to this run comes before the general one
        miss(n)
    named = plan["requested"] if plan else WP.requested_workflows(question)
    chosen = [p["skill_id"] for p in parts] if not clarify else [result.get("intended_skill")]
    order = [w for w in LABELS]
    requested = sorted({*named, *[c for c in chosen if c]}, key=lambda w: order.index(w) if w in order else 999)
    covered |= set(executed)
    # a resilience question answered by the single-sector workflow asked for one workflow, not for two
    if not plan and "resilience_all" in requested and "resilience_all" not in chosen and covered & {"resilience_all"}:
        requested.remove("resilience_all")
    for wf in requested:
        if wf not in covered:
            miss(_missing(wf, el, *(("αναμένεται διευκρίνιση" if el else "waiting for a clarification", "skipped") if clarify else (None, None))))
    if "bootstrap_mcs" in requested and "bootstrap_mcs" in covered and "bootstrap_mcs" not in executed:
        miss(_missing("model_confidence_set", el))        # the showcase runs the intervals of MC-3, not its second half
    also = sorted((covered & set(requested)) - set(executed), key=order.index)
    for wf in WP.unsupported_requests(question, executed):
        miss(_missing(wf, el))
    if cons["unsupported_components"] and not clarify:
        miss(_missing("subsector_comparison", el))

    # --- sectors
    explicit = requested_sectors is not None
    want = list(requested_sectors or []) if explicit else list(cons["requested_sectors"])
    if not explicit and not want and cons["all_sectors"]:
        from .sector_request import expand_all
        want = expand_all(cons["excluded_sectors"])
    if not want and result.get("requested_sector_words"):
        want = list(result["requested_sector_words"])
    gone = [s for s in want if s not in analyzed]
    added = [s for s in analyzed if want and s not in want]
    assumed = [s for s in result.get("assumed_sectors") or [] if s in analyzed]
    ran_on_excluded = [s for s in analyzed if s in cons["excluded_sectors"]]

    # --- scenario
    inputs = SC.parse(question)
    applied, unapplied = SC.split(inputs, executed, el)

    countries = [] if clarify else [{**c, "name": CR.name(c["country"], el)} for c in
                                     CR.results(question, [p for p in parts if p["skill_id"] in executed])]
    country_gap = any(c["without_result"] for c in countries)

    subs = [result["rerouted_from"]] if result.get("rerouted_from") else []
    sector_free = not analyzed and all(p["skill_id"] in _sector_agnostic() for p in parts)
    sector_gap = bool(gone and not sector_free) or bool(ran_on_excluded) or bool(cons["unsupported"] and not clarify)
    only_one = cons["forbid_single_sector"] and len(analyzed) == 1 and not (len(want) == 1)
    if clarify or not executed:
        status = "failed"
    elif missing or unapplied or sector_gap or only_one or country_gap:
        status = "partial"
    else:
        status = "complete"
    return {
        "countries": countries,
        "requested_workflows": requested, "executed_workflows": executed, "also_covered": also,
        "components": components, "not_executed": missing,
        "requested_sectors": want, "analyzed_sectors": analyzed, "excluded_sectors": cons["excluded_sectors"],
        "missing_sectors": [] if sector_free else gone, "added_sectors": added, "assumed_sectors": assumed,
        "unsupported_sectors": cons["unsupported"], "forbidden_only_sector": cons["forbidden_only_sector"],
        "all_sectors": cons["all_sectors"], "sector_scope": "explicit" if explicit else cons["sector_scope"],
        "scenario_inputs": inputs, "applied_scenario_inputs": applied, "unapplied_scenario_inputs": unapplied,
        "substitutions": [{"from": s.get("skill_id"), "to": executed[0] if executed else None, "reason": s.get("reasoning")} for s in subs],
        "awaiting_clarification": clarify, "coverage_status": status, "language": "el" if el else "en",
        "meaning": ("Η κάλυψη δείχνει τι εκτελέστηκε, όχι αν ένα αποτέλεσμα είναι επιστημονικά επικυρωμένο." if el
                    else "Coverage shows what ran, not whether a result is scientifically validated."),
    }


def _sector_agnostic() -> frozenset[str]:
    from .router import _SECTOR_AGNOSTIC_SKILLS
    return _SECTOR_AGNOSTIC_SKILLS


# ------------------------------------------------------------------ the automatic review
def _gaps(c: dict[str, Any], el: bool) -> list[str]:
    out = []
    if c["not_executed"]:
        n = len(c["not_executed"])
        first = sorted(c["not_executed"], key=lambda m: ("failed", "unsupported", "skipped").index(m["kind"]))[:3]
        names = ", ".join(m["label"] for m in first) + (" κ.ά." if n > 3 and el else ", ..." if n > 3 else "")
        out.append((f"{n} ζητούμενα δεν εκτελέστηκαν ({names})" if n > 1 else f"δεν εκτελέστηκε: {names}") if el
                   else f"{n} requested item{'s' if n > 1 else ''} did not run ({names})")
    if c["missing_sectors"]:
        s = ", ".join(c["missing_sectors"])
        out.append(f"δεν αναλύθηκαν οι κλάδοι {s}" if el else f"sectors not analysed: {s}")
    if c["unsupported_sectors"]:
        s = ", ".join(c["unsupported_sectors"])
        out.append(f"μη υποστηριζόμενοι κωδικοί: {s}" if el else f"unsupported sector codes: {s}")
    for x in c.get("countries") or []:
        if x["without_result"]:
            s, who = ", ".join(label(w, el) for w in x["without_result"]), CR.name(x["country"], el)
            out.append(f"χωρίς χωριστό αποτέλεσμα για τη χώρα της ερώτησης, {who}: {s}" if el else f"no separate result for the country in the question, {who}: {s}")
    if c["unapplied_scenario_inputs"]:
        s = "· ".join(SC.label(i, el) for i in c["unapplied_scenario_inputs"])
        out.append(f"δεν εφαρμόστηκαν οι παράμετροι του σεναρίου ({s})" if el else f"scenario inputs not applied ({s})")
    if not out and c["coverage_status"] == "partial":
        out.append("αναλύθηκε μόνο ένας κλάδος, αν και η ερώτηση το αποκλείει" if el else "only one sector was analysed although the question rules that out")
    return out


def review(c: dict[str, Any], model_review: dict[str, Any] | None, el: bool) -> dict[str, Any]:
    """The automatic review of an answer: decided by coverage; a model's doubt about the skill choice is kept."""
    mr = model_review or {"verdict": "not_evaluated", "reasoning": ""}
    base = {"basis": "deterministic_coverage", "coverage_status": c["coverage_status"], "skill_choice_review": mr}
    if c["awaiting_clarification"]:
        return {**mr, **base, "verdict": "not_evaluated",
                "reasoning": "αναμένεται διευκρίνιση" if el else "waiting for a clarification"}
    if c["coverage_status"] == "failed":
        return {**base, "verdict": "failed", "reasoning": ("Καμία ζητούμενη ροή δεν έδωσε αποτέλεσμα." if el else "No requested workflow returned a result.")}
    if c["coverage_status"] == "partial":
        return {**base, "verdict": "partial", "reasoning": ("Μερική κάλυψη: " if el else "Partial coverage: ") + "· ".join(_gaps(c, el)) + "."}
    if mr.get("verdict") == "questionable":
        return {**base, "verdict": "questionable", "reasoning": mr.get("reasoning", "")}
    return {**base, "verdict": "sound", "reasoning": (
        "Οι ζητούμενες ροές εκτελέστηκαν και οι κλάδοι συμφωνούν. Αφορά την κάλυψη, όχι επιστημονική επικύρωση." if el
        else "The requested workflows ran and the sectors agree. This is about coverage, not scientific validation.")}


# ------------------------------------------------------------------ text for the answer
def _sector_phrase(c: dict[str, Any], el: bool) -> str:
    secs = c["analyzed_sectors"]
    if not secs:
        return "καμία ανάλυση κλάδου" if el else "no sector analysis"
    if len(secs) == len(nace.SECTIONS) and set(secs) == set(nace.SECTIONS):
        return f"όλοι οι κλάδοι A–S ({len(secs)})" if el else f"all sectors A–S ({len(secs)})"
    if len(secs) == 1:
        return f"κλάδος {secs[0]} ({G.sector_name(secs[0])})" if el else f"sector {nace.describe(secs[0])}"
    return ("κλάδοι " if el else "sectors ") + ", ".join(secs)


def country_lines(c: dict[str, Any], el: bool) -> list[str]:
    """For each country the question asks about: which workflows have figures for it, and which have none."""
    L = []
    for x in c.get("countries") or []:
        who = CR.name(x["country"], el)
        yes, no = (", ".join(label(w, el) for w in x[k]) for k in ("with_result", "without_result"))
        bits = ([f"Τιμές για τη χώρα δίνουν: {yes}." if el else f"Figures for it come from: {yes}."] if yes else [])
        bits += [f"Χωρίς χωριστό αποτέλεσμα για τη χώρα: {no}." if el else f"No separate result for it: {no}."] if no else []
        if bits:
            L.append((f"Χώρα της ερώτησης: {who}. " if el else f"Country in the question: {who}. ") + " ".join(bits))
    return L


def opening(c: dict[str, Any], el: bool) -> str:
    """The first lines of a partial answer: what ran, on which sectors, and what was not applied."""
    if c["coverage_status"] != "partial":
        return ""
    ran = ", ".join(label(w, el) for w in c["executed_workflows"])
    one = len(c["executed_workflows"]) == 1
    L = [f"Μερική κάλυψη. {'Εκτελέστηκε' if one else 'Εκτελέστηκαν'}: {ran}. {'Αναλύθηκε' if len(c['analyzed_sectors']) == 1 else 'Αναλύθηκαν'}: {_sector_phrase(c, el)}." if el
         else f"Partial coverage. Ran: {ran}. Analysed: {_sector_phrase(c, el)}."]
    un = c["unapplied_scenario_inputs"]
    if un:
        s = "· ".join(SC.label(i, el) for i in un)
        L.append((f"Το σενάριο δεν εφαρμόστηκε ({s}). Καμία διαθέσιμη ροή δεν δέχεται αυτές τις παραμέτρους και κανένα αποτέλεσμα παρακάτω "
                  "δεν δείχνει την επίδρασή τους." if len(un) > 1 else
                  f"Το σενάριο δεν εφαρμόστηκε ({s}). Καμία διαθέσιμη ροή δεν δέχεται αυτή την παράμετρο και κανένα αποτέλεσμα παρακάτω δεν δείχνει "
                  "την επίδρασή της.") if el else
                 f"The scenario was not applied ({s}). No available workflow takes such an input and no result below shows its effect.")
    L += country_lines(c, el)
    if c["assumed_sectors"]:
        s = ", ".join(c["assumed_sectors"])
        L.append(f"Η επίδειξη πλαισίου τρέχει για έναν κλάδο κάθε φορά. Δεν όρισες ποιον, οπότε έτρεξε στον κλάδο αναφοράς {s}. Τα "
                 "αποτελέσματά της αφορούν μόνο αυτόν." if el else
                 f"The showcase runs on one sector at a time. You named none, so it ran on the reference sector {s}. Its results concern that sector only.")
    if c["missing_sectors"]:
        s = ", ".join(c["missing_sectors"])
        L.append(f"Δεν αναλύθηκαν: {s}." if el else f"Not analysed: {s}.")
    if c["unsupported_sectors"]:
        s = ", ".join(c["unsupported_sectors"])
        L.append(f"Οι κωδικοί {s} δεν υποστηρίζονται και δεν αντικαταστάθηκαν." if el else f"The codes {s} are not supported and were not replaced.")
    return "\n".join(L)


def closing(c: dict[str, Any], el: bool) -> str:
    """The list at the end of a partial answer: every item that ran, and every item that did not, with its reason."""
    if c["coverage_status"] != "partial" or not c["not_executed"]:
        return ""
    L: list[str] = []
    if len(c["executed_workflows"]) > 1 or c["also_covered"]:      # a single workflow is already named in the opening
        L += ["## Τι εκτελέστηκε" if el else "## What ran"] + [f"• {label(w, el)}" for w in c["executed_workflows"]]
        if c["also_covered"]:
            L.append(("• μέσα από αυτές: " if el else "• through these: ") + ", ".join(label(w, el) for w in c["also_covered"]))
        L.append("")
    L += ["## Τι δεν εκτελέστηκε" if el else "## What did not run"]
    L += [f"• {m['label']}: {m['reason'].rstrip('. ')}." for m in c["not_executed"]]
    return "\n".join(L)
