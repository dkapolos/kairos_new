"""The coverage contract: what was asked, what ran, what did not and why — as data, compared by code.

Every answer carries ``coverage``:

    requested_workflows / executed_workflows    workflow ids
    not_executed                                [{"workflow", "reason", "reason_code", "supported", "explicit", "kind"}]
    requested_sectors / analyzed_sectors / excluded_sectors / missing_sectors / added_sectors / sector_issues
    scenario_inputs / applied_scenario_inputs / unapplied_scenario_inputs
    countries                                   [{"country", "with_result", "without_result"}] for each country the question asks about
    unmet_requests                              every item above that was not met, in one list, with its reason code and whether it blocks completion
    data_limitations                            simulated or synthetic inputs behind the results
    substitutions                               a skill that ran in place of another one, with the reason
    request_plan                                one row for every single output that was asked for: which workflow supports it, whether a
                                                result exists, where the text shows it, or why it is missing (core/request_plan.py)
    scopes                                      what a result covers (area, sector, level, sample), read from the result itself
    coverage_status                             one of STATUSES

Reason codes (``CODES``) say why ONE item was not met; no code stands for several cases:

    ROUTING_ERROR            a supported workflow, or a sector, was asked for and another one was chosen
    EXECUTION_ERROR          it was started and failed
    MISSING_DATA             the data it needs do not exist or gave no result
    UNSUPPORTED_METHOD       the application has no such method
    UNAPPLIED_SCENARIO       a what-if value that no workflow takes as an input
    SIDE_EFFECT_BLOCKED      it writes shared state, so it is never started as part of a larger request
    CLARIFICATION_REQUIRED   it needs something the question does not say
    WORKFLOW_LIMIT           a workflow that exists but cannot do this inside this request

Inside a user's own 2x2 game the same codes hold for its single outputs (``outputs``): one that is supported, was asked for
and is not in the structured solution is an EXECUTION_ERROR; a method the solver does not have is an UNSUPPORTED_METHOD.
A table that cannot be read as it is written is a CLARIFICATION_REQUIRED, and a game of another size an UNSUPPORTED_METHOD.
Results that KAIROS's own fixed game does not give (mixed equilibria, dominance, Pareto) are listed the same way.

A workflow that ran is not enough: an output it computed and the answer does not show is unmet too ("undisclosed", an
EXECUTION_ERROR), because the user did not receive it.

Status: "incomplete_execution" when something the application supports was asked for and did not run, failed or is not shown;
"complete_with_disclosed_limitations" when everything supported ran and only unsupported items, or the declared limits of a
general "run every workflow", are left; "complete" when nothing is left. A workflow the user names one by one is never a
declared limit: if it did not run, the execution is incomplete.

``analyzed_sectors`` comes from the structured results only (never from the question's words), so the sector an
answer announces is by construction the sector it analysed. ``review`` turns the contract into the automatic
review shown to the user: "sound" needs "complete"; a language model can lower that verdict, never raise it.

"complete" means that what was requested ran and returned a result. It is not a scientific validation.
"""
from __future__ import annotations

import re
from typing import Any

from . import country_request as CR
from . import greek_text as G
from . import investment as INV
from . import nace
from . import scenario as SC
from . import workflow_plan as WP

CODES = ("ROUTING_ERROR", "EXECUTION_ERROR", "UNSUPPORTED_METHOD", "UNAPPLIED_SCENARIO", "MISSING_DATA", "SIDE_EFFECT_BLOCKED",
         "CLARIFICATION_REQUIRED", "WORKFLOW_LIMIT")
STATUSES = ("complete", "complete_with_disclosed_limitations", "incomplete_execution", "unsupported_request", "clarification_required")
FINISHED = STATUSES[:2]

# ------------------------------------------------------------------ names and reasons
CODE_LABELS = {
    "ROUTING_ERROR": ("σφάλμα δρομολόγησης", "routing error"), "EXECUTION_ERROR": ("σφάλμα εκτέλεσης", "execution error"),
    "UNSUPPORTED_METHOD": ("μη υποστηριζόμενη μέθοδος", "unsupported method"),
    "UNAPPLIED_SCENARIO": ("σενάριο που δεν εφαρμόστηκε", "scenario not applied"), "MISSING_DATA": ("έλλειψη δεδομένων", "missing data"),
    "SIDE_EFFECT_BLOCKED": ("θα έγραφε σε κοινά δεδομένα", "it would write shared state"),
    "CLARIFICATION_REQUIRED": ("χρειάζεται διευκρίνιση", "needs a clarification"), "WORKFLOW_LIMIT": ("όριο της ροής", "limit of the workflow"),
}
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
_ALONE = "ζήτησέ τη ως χωριστή ερώτηση", "ask for it as a separate question"
REASONS = {
    "digital_twin": ("SIDE_EFFECT_BLOCKED", "μπορεί να συγχρονίσει και να αποθηκεύσει νέα κατάσταση· δεν εκτελείται μαζί με άλλες ροές",
                     "it can synchronise and store new state, so it never runs together with other workflows"),
    "twin_montecarlo": ("SIDE_EFFECT_BLOCKED", "στηρίζεται στο ψηφιακό δίδυμο, που μπορεί να συγχρονίσει νέα κατάσταση· δεν εκτελείται μαζί με άλλες ροές",
                        "it rests on the digital twin, which can synchronise new state, so it never runs together with other workflows"),
    "news": ("SIDE_EFFECT_BLOCKED", "η ανανέωση ειδήσεων γράφει στο κοινό αρχείο· δεν εκτελείται μαζί με άλλες ροές",
             "a news refresh writes to the shared store, so it never runs together with other workflows"),
    "stress_test": ("UNAPPLIED_SCENARIO", "δέχεται μόνο τρία προκαθορισμένα σενάρια, όχι τιμές του χρήστη· δεν εκτελέστηκε ως υποκατάστατο",
                    "it has three fixed presets and takes no user values, so it was not run as a substitute"),
    "dgp_benchmark": ("WORKFLOW_LIMIT", f"εκατοντάδες κλήσεις μοντέλου· {_ALONE[0]}", f"hundreds of model calls; {_ALONE[1]}"),
    "dgp_novelty": ("WORKFLOW_LIMIT", "εκπαιδεύει νέο μοντέλο· ζήτησέ τον ως χωριστή ερώτηση", f"it trains a new model; {_ALONE[1]}"),
    "user_game": ("CLARIFICATION_REQUIRED", "λύνει παίγνιο με παίκτες, στρατηγικές και αποδοχές που δίνει ο χρήστης, και η ερώτηση δεν έδωσε· το σταθερό παίγνιο του KAIROS δεν το αντικαθιστά",
                  "it solves a game with the user's own players, strategies and payoffs, and the question gave none; KAIROS's fixed game does not stand in for it"),
    "startup_scaleup": ("CLARIFICATION_REQUIRED", "αφορά συγκεκριμένη επιχείρηση και χώρα έδρας, που δεν δόθηκαν",
                        "it needs a specific business and its home country, which were not given"),
    "hc3_standard_errors": ("UNSUPPORTED_METHOD", *_NOT_A_FUNCTION), "leave_one_out": ("UNSUPPORTED_METHOD", *_NOT_A_FUNCTION),
    "bootstrap_checks": ("UNSUPPORTED_METHOD", *_NOT_A_FUNCTION),
    "upstream_exposure": ("MISSING_DATA", "η εφαρμογή δεν έχει πίνακες εισροών–εκροών· δεν εκτιμήθηκε καμία έκθεση",
                          "the application has no input–output tables; no exposure was estimated"),
    "cost_transmission_channels": ("UNSUPPORTED_METHOD", "δεν υπάρχουν συντελεστές μετάδοσης προς κόστος, παραγωγή ή προστιθέμενη αξία",
                                   "there are no pass-through coefficients to cost, output or value added"),
    "adaptation_options": ("UNSUPPORTED_METHOD", "η ροή δεν αξιολογεί αναδιαπραγμάτευση, αποθέματα ή διαφοροποίηση· δεν προστέθηκαν γενικές συμβουλές",
                           "the workflow does not assess renegotiation, inventories or diversification; no generic advice was added"),
    "model_confidence_set": ("WORKFLOW_LIMIT", "η επίδειξη υπολογίζει μόνο τα διαστήματα bootstrap· ζήτησέ το ως χωριστή ερώτηση",
                             f"the showcase computes only the bootstrap intervals; {_ALONE[1]}"),
    "subsector_comparison": ("MISSING_DATA", "τα δεδομένα δίνουν μόνο την ενιαία ομάδα, όχι τους επιμέρους υποκλάδους",
                             "the data give only the combined group, not the single sub-sectors"),
}
# asked for, supported, and nothing else explains why it is missing: the choice of workflow left it out
_NOT_ROUTED = ("ROUTING_ERROR", f"ζητήθηκε και υποστηρίζεται, αλλά η δρομολόγηση δεν την εκτέλεσε· {_ALONE[0]}",
               f"it was asked for and is supported, but the routing did not run it; {_ALONE[1]}")
# what an unsupported item would need before it could be computed
NEEDS = {
    "hc3_standard_errors": ("επανεκτίμηση του υποδείγματος με διόρθωση HC3, που δεν έχει υλοποιηθεί", "a re-estimation of the model with the HC3 correction, which is not implemented"),
    "leave_one_out": ("επανεκτίμηση του υποδείγματος χωρίς κάθε χώρα με τη σειρά, που δεν έχει υλοποιηθεί", "a re-estimation of the model without each country in turn, which is not implemented"),
    "bootstrap_checks": ("επαναδειγματοληψία χωρών για το θεσμικό υπόδειγμα, που δεν έχει υλοποιηθεί", "a resampling of countries for the institutional model, which is not implemented"),
    "upstream_exposure": ("πίνακες εισροών–εκροών ανά κλάδο και χώρα", "input–output tables by sector and country"),
    "cost_transmission_channels": ("εκτιμημένοι συντελεστές μετάδοσης κόστους ανά κλάδο", "estimated cost pass-through coefficients by sector"),
    "adaptation_options": ("στοιχεία προμηθευτών, αποθεμάτων και συμβάσεων μιας επιχείρησης", "a firm's own data on suppliers, inventories and contracts"),
}
_SCENARIO_NEEDS = ("υπόδειγμα που δέχεται την παράμετρο ως είσοδο, με εκτιμημένους συντελεστές", "a model that takes this parameter as an input, with estimated coefficients")


def label(workflow: str, el: bool) -> str:
    pair = LABELS.get(workflow)
    return pair[0 if el else 1] if pair else workflow


def is_supported(workflow: str) -> bool:
    """Whether an item is something the application implements (an unsupported method has a label but no workflow)."""
    from .router import SKILL_BY_ID
    base = workflow.split(" [")[0]
    return base in SKILL_BY_ID or base in ("model_confidence_set", "investment_flows")      # parts of bootstrap_mcs and of variable_analysis


def _missing(workflow: str, el: bool, reason: str | None = None, code: str | None = None, explicit: bool = True) -> dict[str, Any]:
    known, r_el, r_en = REASONS.get(workflow, _NOT_ROUTED)
    code, supported = code or known, is_supported(workflow)
    kind = ("failed" if code in ("EXECUTION_ERROR", "ROUTING_ERROR") or (supported and code == "MISSING_DATA") else
            "unsupported" if code in ("UNSUPPORTED_METHOD", "MISSING_DATA") else "skipped")
    return {"workflow": workflow, "label": label(workflow, el), "reason": reason or (r_el if el else r_en), "reason_code": code,
            "supported": supported, "explicit": explicit, "kind": kind}


def _investment_across_sectors(n: int, ran: set[str], el: bool) -> str:
    """Why annual real investment is missing from a comparison of ``n`` sectors: ``variable_analysis`` relates it to employment or
    hours for one sector at a time. That is a limit of this request, not a method the application does not have."""
    parts = [(f"η ανάλυση ετήσιων πραγματικών επενδύσεων υποστηρίζεται για έναν κλάδο κάθε φορά· η σύγκριση των {n} κλάδων που ζητήθηκε "
              "δεν ολοκληρώθηκε στην ίδια υποβολή",
              f"the analysis of annual real investment is supported for one sector at a time; the comparison of the {n} sectors asked for "
              "was not completed in the same request"),
             ("η οικονομετρική ανάλυση μεταβλητών δεν εκτελέστηκε ως υποκατάστατο", "the econometric variable analysis was not run as a substitute"),
             ("οι κοινές κινήσεις της απάντησης χρησιμοποιούν το πραγματικό απόθεμα κεφαλαίου, όχι τις επενδύσεις κάθε έτους",
              "the co-movement in this answer uses the real capital stock, not the investment of each year")]
    said = [parts[0], *(parts[1:2] if "variable_analysis" not in ran else []), *(parts[2:] if "capital_labour" in ran else [])]
    return ("· " if el else "; ").join(p[0 if el else 1] for p in said)


# a module that says so itself: the data are not there, as opposed to a computation that broke
_NO_DATA = re.compile(r"unavailable|not available|too (?:few|short|small)|insufficient|not enough|returned no rows|need(?:s)? (?:>=|at least)"
                      r"|only \d+ overlapping|not found for sector|\bno (?:usable|countries|earlier|data|requested sector)", re.I)


def error_code(message: str | None, raised: bool = False) -> str:
    return "MISSING_DATA" if not raised and _NO_DATA.search(message or "") else "EXECUTION_ERROR"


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
    if sid == "leading_diagnostic":
        rows = (result.get("leading_diag") or {}).get("results") or []
        return "no usable indicator: the sources returned no series" if rows and not any(x.get("usable") for x in rows) else None
    r = result.get(_RESULT_KEYS.get(sid, sid))
    if sid == "bootstrap_mcs" and isinstance(r, dict):
        r = r.get("ci")
    if isinstance(r, dict) and r.get("error"):
        return public_message(r["error"])
    if sid == "robustness":                       # one problem per check: it failed as a whole only when all four did
        return step_problem(sid, {"ok": True, "result": {"robustness": r or {}}})
    return None


def analyzed_sectors(result: dict[str, Any]) -> list[str]:
    """The sectors the structured result rests on. Nothing is inferred from the question."""
    sid = result.get("skill_id")
    if sid in ("resilience_all", "capital_labour"):
        return list((result.get(sid) or {}).get("completed_sectors") or [])
    if _error_of(result) or result.get("needs_clarification"):
        return []
    return [s for s in result.get("sectors_used") or [] if s]


NO_RESULT = "the step finished without a result"


def step_problem(step: str, block: dict[str, Any]) -> str | None:
    """Why a showcase step gave nothing at all, or None when at least one of its outputs has a value."""
    if not block.get("ok"):
        return public_message(block.get("error") or "error")
    r = block.get("result")
    if isinstance(r, dict) and r.get("error"):
        return public_message(r["error"])
    values = list(request_plan().step_values(step, r).values())
    if not values or any(v is not None and "error" not in v for v in values):
        return None
    return next((public_message(v["error"]) for v in values if v), NO_RESULT)


def output_problems(step: str, block: dict[str, Any]) -> dict[str, str]:
    """{output id: reason} for the outputs of a step that has other outputs with a value: a robustness check that failed beside
    three that did not."""
    if step_problem(step, block) is not None:
        return {}
    return {o: public_message(v["error"]) if v else NO_RESULT for o, v in request_plan().step_values(step, block.get("result")).items() if v is None or "error" in v}


def request_plan() -> Any:
    from . import request_plan as RP
    return RP


# ------------------------------------------------------------------ the contract
def build(question: str, result: dict[str, Any], el: bool, plan: dict[str, Any] | None = None,
          constraints: dict[str, Any] | None = None, requested_sectors: list[str] | None = None,
          notes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The contract for one finished answer. ``result`` is router.answer()'s dict; a multi-workflow answer has its
    parts in ``components``. ``requested_sectors`` overrides the question (explicit API field)."""
    from .sector_request import parse_constraints
    cons = constraints if constraints is not None else parse_constraints(question)
    clarify = bool(result.get("needs_clarification"))
    refused = result.get("skill_id") == UNSUPPORTED           # nothing was started: the main request has no workflow
    unread = _unread_game(result)                             # a game of the user's own that could not be solved as it is written
    clarify, refused = clarify or unread.get("reason_code") == "CLARIFICATION_REQUIRED", refused or unread.get("reason_code") == "UNSUPPORTED_METHOD"
    parts = [] if clarify or refused else result.get("components") or [result]
    named = set(plan["named"] if plan else WP.named_workflows(question))
    executed: list[str] = []
    missing: list[dict[str, Any]] = []
    covered: set[str] = set()
    analyzed: list[str] = []
    components: list[dict[str, Any]] = []
    outputs: dict[str, Any] | None = None

    def miss(workflow: str, reason: str | None = None, code: str | None = None, explicit: bool | None = None, **extra: Any) -> None:
        if workflow not in [m["workflow"] for m in missing]:
            known = workflow in named or not is_supported(workflow) or not (plan and plan["mode"] == "all")
            missing.append({**_missing(workflow, el, reason, code, known if explicit is None else explicit), **extra})

    for part in parts:
        sid = part["skill_id"]
        crash = part.get("component_error")
        err = (f"{'η εκτέλεση διακόπηκε από σφάλμα' if el else 'the run stopped with an error'} ({crash})" if crash else _error_of(part))
        secs = analyzed_sectors(part)
        components.append({"workflow": sid, "label": label(sid, el), "sectors": secs, "status": "failed" if err else "completed"})
        unsolved = _unread_game(part) if part is not result else {}      # a game inside a larger request: a question to the user, not a failed run
        if unsolved:
            larger = unsolved["reason_code"] == "UNSUPPORTED_METHOD"
            miss("user_game", unsolved["error_el"] if el else unsolved["error"], unsolved["reason_code"], True,
                 **({"supported": False, "label": _LARGER[0 if el else 1], "kind": "unsupported"} if larger else {}))
            continue
        if err:
            miss(sid, err if crash or not el else f"η ροή δεν έδωσε αποτέλεσμα («{err.rstrip('. ')}»)", error_code(err, bool(crash)))
            continue
        executed.append(sid)
        analyzed += [s for s in secs if s not in analyzed]
        for p in INV.pairs(part) if sid == "variable_analysis" else []:       # one pair without a result beside one that has it
            if p.get("error"):
                why = public_message(p["error"])
                miss(f"{sid} [{p['output']}]", f"δεν έδωσε αποτέλεσμα («{why.rstrip('. ')}»)" if el else f"it gave no result (\"{why.rstrip('. ')}\")", error_code(why), label=INV.name(p, el))
        if sid == "user_game":
            outputs = _game_outputs(question, part["user_game"], el, miss)
        if sid == "competition":
            _fixed_game_outputs(question, el, miss)
        if sid in ("competition", "robustness"):
            _missing_outputs(sid, {"ok": True, "result": part.get("state") if sid == "competition" else part}, sid, el, miss)
        if sid == "showcase":
            blocks = (part.get("showcase") or {}).get("blocks") or {}
            for name, wf in WP.SHOWCASE_BLOCKS.items():
                if name not in blocks:
                    continue
                problem = step_problem(name, blocks[name])
                if problem is None:
                    covered |= {wf} - {None}
                    _missing_outputs(name, blocks[name], wf, el, miss)
                    if name == "competition" and not any(p["skill_id"] == "user_game" for p in parts):      # then the words are about the user's game
                        _fixed_game_outputs(question, el, miss)
                    continue
                why = (f"το βήμα {name} δεν έδωσε αποτέλεσμα («{problem.rstrip('. ')}»)" if el else f"step {name} gave no result (\"{problem.rstrip('. ')}\")")
                if wf is None:                    # a second output of a workflow that another step covers
                    output, host, names = request_plan().STEP_OUTPUTS[name][0]
                    miss(f"{host} [{output}]", why, error_code(problem, not blocks[name].get("ok")), label=names[0 if el else 1])
                else:
                    miss(wf, why, error_code(problem, not blocks[name].get("ok")))
        else:
            covered |= WP.provides(sid)
        second = ((part.get("bootstrap_mcs") or {}).get("mcs") or {}).get("error") if sid == "bootstrap_mcs" else None
        if second:
            miss("model_confidence_set", public_message(second), error_code(second))
        for f_ in (part.get(sid) or {}).get("failed_sectors") or [] if sid in WP.MULTI_SECTOR else []:
            why = public_message(f_.get("reason") or "no result")
            miss(f"{sid} [{f_['sector']}]", why, error_code(why), label=f"{label(sid, el)}, {'κλάδος' if el else 'sector'} {f_['sector']}")

    missing[:] = [m for m in missing if m["workflow"] not in executed]      # a step that failed, in a plan where the workflow itself ran
    for n in notes or []:                         # a reason specific to this run comes before the general one
        miss(n["workflow"], n["reason"], n["reason_code"], n["explicit"], label=n["label"])
    chosen = [p["skill_id"] for p in parts] if not (clarify or refused) else [result.get("intended_skill")]
    if unread:
        chosen = ["user_game"]
        miss("user_game", unread["error_el"] if el else unread["error"], unread["reason_code"], True,
             **({"supported": False, "label": _LARGER[0 if el else 1], "kind": "unsupported"} if refused else {}))
    order = [w for w in LABELS]
    requested = sorted({*(plan["requested"] if plan else WP.requested_workflows(question)), *[c for c in chosen if c in LABELS]},
                       key=lambda w: order.index(w) if w in order else 999)
    covered |= set(executed)
    # a resilience question answered by the single-sector workflow asked for one workflow, not for two
    if not plan and "resilience_all" in requested and "resilience_all" not in chosen and covered & {"resilience_all"}:
        requested.remove("resilience_all")
    inputs = SC.parse(question)
    for wf in requested:
        if wf in covered:
            continue
        if clarify:
            miss(wf, "αναμένεται διευκρίνιση" if el else "waiting for a clarification", "CLARIFICATION_REQUIRED")
        elif wf == "stress_test" and not inputs:   # it has its presets, so without a shock of the user's own nothing excuses it
            miss(wf, _NOT_ROUTED[1 if el else 2], _NOT_ROUTED[0])
        else:
            miss(wf)
    if "bootstrap_mcs" in requested and "bootstrap_mcs" in covered and "bootstrap_mcs" not in executed:
        miss("model_confidence_set", explicit="bootstrap_mcs" in named)      # the showcase runs the intervals of MC-3, not its second half
    also = sorted((covered & set(requested)) - set(executed), key=order.index)
    from .game_context import without_labels
    game = result if result.get("user_game") else next((p for p in parts if p.get("user_game")), {})
    own = without_labels(question, (game.get("user_game") or {}).get("labels") or {})      # a strategy's description asks for nothing
    compared = list(requested_sectors or cons["requested_sectors"]) or analyzed
    given_flow = any(INV.analysed(p) for p in parts) or any(m["workflow"] == "variable_analysis" for m in missing)      # it ran, or it is listed with its own reason
    for wf in WP.unsupported_requests(own, executed):
        if wf != "investment_flows":
            miss(wf)
        elif len(compared) > 1:
            miss(wf, _investment_across_sectors(len(compared), covered, el), "WORKFLOW_LIMIT", True)
        elif not given_flow:                      # one sector, and the routing left it out
            miss(wf, explicit=True)
    if cons["unsupported_components"] and not clarify:
        miss("subsector_comparison")

    presets = [{"workflow": "stress_test", "preset": (p.get("stress") or {}).get("preset")} for p in parts if p["skill_id"] == "stress_test" and "stress_test" in executed]
    leading = next((p for p in parts if p["skill_id"] == "leading_diagnostic" and "leading_diagnostic" in executed), None)
    scopes = {"leading_diagnostic": _leading_scope(leading)} if leading else {}

    # --- sectors
    given = requested_sectors is not None
    want = list(requested_sectors or []) if given else list(cons["requested_sectors"])
    if not given and not want and cons["all_sectors"]:
        from .sector_request import expand_all
        want = expand_all(cons["excluded_sectors"])
    if not want and result.get("requested_sector_words"):
        want = list(result["requested_sector_words"])
    if leading and want and not cons["all_sectors"] and set(want) - set(scopes["leading_diagnostic"]["sectors"]):
        secs = ", ".join(s for s in want if s not in scopes["leading_diagnostic"]["sectors"])      # asked for a sector, and the indicators have none
        miss("leading_diagnostic [sector]", f"οι δείκτες που έδωσαν αποτέλεσμα αφορούν σύνολα χωρών, όχι τον κλάδο {secs}" if el
             else f"the indicators with a result cover groups of countries, not sector {secs}", "UNSUPPORTED_METHOD", False,
             label="πρόδρομοι δείκτες ανά κλάδο" if el else "leading indicators by sector", supported=False, kind="unsupported")
    gone = [s for s in want if s not in analyzed]
    added = [s for s in analyzed if want and s not in want]
    assumed = [s for s in result.get("assumed_sectors") or [] if s in analyzed]
    sector_free = not analyzed and all(p["skill_id"] in _sector_agnostic() for p in parts)
    issues = [] if clarify or not executed else _sector_issues(cons, want, [] if sector_free else gone, analyzed, executed, missing, el)

    # --- scenario
    applied, unapplied = SC.split(inputs, executed, el, {p["skill_id"]: p.get("applied_scenario_inputs") or [] for p in parts})

    countries = [{**c, "name": CR.name(c["country"], el),
                  "issues": [{"workflow": w, "reason_code": "WORKFLOW_LIMIT" if CR.is_pooled(w) else "MISSING_DATA",
                              "reason": (("δίνει κοινή εκτίμηση για όλες τις χώρες ή για ομάδες χωρών" if el else "it gives one estimate for all countries, or for groups of them")
                                         if CR.is_pooled(w) else ("το αποτέλεσμα δεν έχει τιμή για τη χώρα" if el else "its result has no value for the country"))}
                             for w in c["without_result"]]}
                 for c in CR.results(question, [p for p in parts if p["skill_id"] in executed])]
    subs = [result["rerouted_from"]] if result.get("rerouted_from") else []
    c: dict[str, Any] = {
        "countries": countries,
        "requested_workflows": requested, "executed_workflows": executed, "also_covered": also,
        "components": components, "not_executed": missing,
        "requested_sectors": want, "analyzed_sectors": analyzed, "excluded_sectors": cons["excluded_sectors"],
        "missing_sectors": [] if sector_free else gone, "added_sectors": added, "assumed_sectors": assumed,
        "unsupported_sectors": cons["unsupported"], "forbidden_only_sector": cons["forbidden_only_sector"], "sector_issues": issues,
        "all_sectors": cons["all_sectors"], "sector_scope": "explicit" if given else cons["sector_scope"],
        "scenario_inputs": inputs, "applied_scenario_inputs": applied, "unapplied_scenario_inputs": unapplied,
        "substitutions": [{"from": s.get("skill_id"), "to": executed[0] if executed else None, "reason": s.get("reasoning")} for s in subs],
        "data_limitations": _data_limitations([p for p in parts if p["skill_id"] in executed], el),
        "awaiting_clarification": clarify, "refused": refused, "language": "el" if el else "en",
        "meaning": ("Η κάλυψη δείχνει τι εκτελέστηκε, όχι αν ένα αποτέλεσμα είναι επιστημονικά επικυρωμένο." if el
                    else "Coverage shows what ran, not whether a result is scientifically validated."),
    }
    if outputs is not None:                       # additive: only for a user's own game
        c["outputs"] = outputs
    # additive, each only where it says something: a fixed scenario of the application (never the user's own values), what a result
    # covers, and what the question asks of the report itself
    reports = request_plan().reports_asked(question) if plan and plan["mode"] == "all" and not clarify else []
    c.update({k: v for k, v in (("applied_presets", presets), ("scopes", scopes), ("reports", reports)) if v})
    c["unmet_requests"] = _unmet(c)
    c["coverage_status"] = status_of(c)
    c["suggested_question"] = suggestion(c, el)
    if executed and executed != ["user_game"]:    # a user's own game alone has its outputs in ``outputs``
        c["request_plan"] = request_plan().build(question, parts, c, bool(result.get("components")))
    return c


def undisclosed(c: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The contract after its text was compared with the request plan: every output that has a result and is not in the text
    becomes an unmet item, and the status follows. Outputs without a result are unmet already."""
    el = c["language"] == "el"
    lost = [{"item": r["requested_output"], "label": r["label"], "reason_code": "EXECUTION_ERROR",
             "reason": "υπολογίστηκε, αλλά το κείμενο της απάντησης δεν το παρουσιάζει" if el else "it was computed, but the text of the answer does not show it"}
            for r in rows if r["executed"]]
    if not lost:
        return c
    out = {**c, "undisclosed": lost}
    out["unmet_requests"] = _unmet(out)
    out["coverage_status"] = status_of(out)
    out["suggested_question"] = suggestion(out, el)
    return out


def _missing_outputs(step: str, block: dict[str, Any], workflow: str | None, el: bool, miss: Any) -> None:
    """A step whose other outputs have values: each one that has none is listed by itself, with its own reason."""
    rp = request_plan()
    for output, why in output_problems(step, block).items():
        reason = f"δεν έδωσε αποτέλεσμα («{why.rstrip('. ')}»)" if el else f"it gave no result (\"{why.rstrip('. ')}\")"
        miss(f"{workflow or step} [{output}]", reason, error_code(why), label=rp.OUTPUT_LABELS[output][0 if el else 1])


def _leading_scope(part: dict[str, Any]) -> dict[str, Any]:
    from .leading_diagnostic import overall_scope
    r = part.get("leading_diag") or {}
    return {**(r.get("scope") or overall_scope(r.get("results") or [])),
            "indicators": [{"indicator": x["indicator"], **(x.get("scope") or {})} for x in r.get("results") or [] if x.get("usable")]}


_LARGER = ("παίγνιο με περισσότερους από δύο παίκτες ή δύο στρατηγικές", "game with more than two players or two strategies")


def _unread_game(result: dict[str, Any]) -> dict[str, Any]:
    """The record of a user's game that was not solved, with its reason, or {}. Neither case is a failed run: a table to
    complete or correct is a question to the user, and a larger game is a method the application does not have."""
    g = result.get("user_game") or {} if result.get("skill_id") == "user_game" else {}
    return g if g.get("status") == "unreadable" and g.get("reason_code") in ("CLARIFICATION_REQUIRED", "UNSUPPORTED_METHOD") else {}


def _fixed_game_outputs(question: str, el: bool, miss: Any) -> None:
    """KAIROS's own fixed game is searched for pure-strategy equilibria only. Any other result asked of it is listed."""
    from . import game_context as CTX
    for k in CTX.asked_of_fixed_game(question):
        miss(f"fixed_game_{k}", "το σταθερό παίγνιο του KAIROS εξετάζεται μόνο για ισορροπίες σε καθαρές στρατηγικές" if el
             else "KAIROS's own fixed game is searched for pure-strategy equilibria only", "UNSUPPORTED_METHOD", True,
             label=f"{CTX.OUTPUTS[k][0]} (σταθερό παίγνιο)" if el else f"{CTX.OUTPUTS[k][1]} (fixed game)")


def _game_outputs(question: str, solution: dict[str, Any], el: bool, miss: Any) -> dict[str, Any]:
    """What the question asks of its game against what the structured solution contains. Nothing is taken from the text."""
    from . import game_context as CTX
    from . import user_game as UG
    i = 0 if el else 1
    want, foreign = CTX.requested(question, solution.get("labels"))
    have = UG.delivered(solution)
    for k in want:
        if k not in have:
            miss(k, "ζητήθηκε και υποστηρίζεται, αλλά λείπει από το αποτέλεσμα" if el else "it was asked for and is supported, but the result does not contain it",
                 "EXECUTION_ERROR", True, label=CTX.OUTPUTS[k][i], supported=True, type="output")
    for k in foreign:
        _, names, why = CTX.UNSUPPORTED[k]
        miss(k, why[i], "UNSUPPORTED_METHOD", True, label=names[i])
    return {"requested": want, "delivered": have, "labels": {k: CTX.OUTPUTS[k][i] for k in dict.fromkeys([*want, *have])}}


UNSUPPORTED = "unsupported_request"                          # the skill_id of an answer that ran nothing, on purpose


def _sector_issues(cons: dict[str, Any], want: list[str], gone: list[str], analyzed: list[str], executed: list[str],
                   missing: list[dict[str, Any]], el: bool) -> list[dict[str, Any]]:
    """Why a sector of the request was not analysed, sector by sector. A sector whose own analysis failed is already listed."""
    out = []
    listed = {m["workflow"].split(" [")[1].rstrip("]") for m in missing if " [" in m["workflow"]}
    ran = ", ".join(analyzed)
    for s in gone:
        if s in listed:
            continue
        if not set(want) & set(analyzed):
            code, why = "ROUTING_ERROR", (f"η ανάλυση έγινε στον κλάδο {ran}" if el else f"the analysis ran on sector {ran}")
        elif not set(executed) & set(WP.MULTI_SECTOR):
            code, why = "WORKFLOW_LIMIT", (f"η ροή αναλύει έναν κλάδο κάθε φορά και έτρεξε για τον {ran}" if el
                                           else f"the workflow analyses one sector at a time and ran on {ran}")
        else:
            code, why = "EXECUTION_ERROR", ("καμία ροή δεν έδωσε αποτέλεσμα για τον κλάδο" if el else "no workflow gave a result for the sector")
        out.append({"sector": s, "reason_code": code, "reason": why})
    out += [{"sector": s, "reason_code": "MISSING_DATA", "reason": "ο κωδικός δεν υπάρχει στα δεδομένα και δεν αντικαταστάθηκε" if el
             else "the code is not in the data and was not replaced"} for s in cons["unsupported"]]
    out += [{"sector": s, "reason_code": "ROUTING_ERROR", "reason": "αναλύθηκε, αν και η ερώτηση τον αποκλείει" if el
             else "it was analysed although the question rules it out"} for s in analyzed if s in cons["excluded_sectors"]]
    if cons["forbid_single_sector"] and len(analyzed) == 1 and len(want) != 1 and not out:
        out.append({"sector": analyzed[0], "reason_code": "ROUTING_ERROR", "reason": "αναλύθηκε μόνο ένας κλάδος, αν και η ερώτηση το αποκλείει" if el
                    else "only one sector was analysed although the question rules that out"})
    return out


def _data_limitations(parts: list[dict[str, Any]], el: bool) -> list[dict[str, str]]:
    """Inputs of the results that are not observations, read from the results themselves."""
    out: dict[str, dict[str, str]] = {}
    synthetic: list[str] = []

    def add(key: str, text_el: str, text_en: str) -> None:
        out.setdefault(key, {"input": key, "text": text_el if el else text_en})

    for p in parts:
        sid = p["skill_id"]
        if sid in WP.MULTI_SECTOR:
            for s in (p.get(sid) or {}).get("sectors") or []:
                if s.get("status") == "completed" and s.get("evidence_class") not in ("observed", None) and s["sector"] not in synthetic:
                    synthetic.append(s["sector"])
        states = [p.get("state") or {}]
        blocks = (p.get("showcase") or {}).get("blocks") or {}
        states += [b["result"] for b in blocks.values() if b.get("ok") and isinstance(b.get("result"), dict)]
        for st in states:
            if st.get("supply_chain"):
                add("supplier_shares", "τα μερίδια προμηθευτών, και άρα ο HHI, είναι προσομοιωμένα, όχι στοιχεία εισαγωγών",
                    "supplier shares, and so the HHI, are simulated, not import data")
            nc = st.get("nowcast")
            if isinstance(nc, dict) and any(str(x).lower().startswith("synthetic") for x in nc.get("sources") or []):
                add("crisis_index", "ο δείκτης κρίσης προέρχεται από συνθετική σειρά, χωρίς επαρκή ζωντανά δεδομένα",
                    "the crisis index comes from a synthetic series, without enough live data")
            if st.get("competitive_rl"):
                add("simulated_market", "η πολιτική ενισχυτικής μάθησης εκπαιδεύεται και αξιολογείται σε προσομοιωμένη αγορά",
                    "the reinforcement-learning policy is trained and evaluated in a simulated market")
        if sid == "rl_evaluation":
            add("simulated_market", "η πολιτική ενισχυτικής μάθησης εκπαιδεύεται και αξιολογείται σε προσομοιωμένη αγορά",
                "the reinforcement-learning policy is trained and evaluated in a simulated market")
    if synthetic:
        secs = ", ".join(synthetic)
        add("synthetic_rows", f"συνθετικές τιμές συμπληρώνουν τα δεδομένα στους κλάδους {secs}· τα αποτελέσματά τους είναι διερευνητικά",
            f"synthetic values complete the data of sectors {secs}; their results are exploratory")
    return list(out.values())


# ------------------------------------------------------------------ what was not met, and the status that follows
def _blocks(item: dict[str, Any]) -> bool:
    """Whether an unmet item means that the execution is incomplete. An unsupported item, or the declared limit of a general
    request, does not; a supported workflow that failed, or that was named one by one and did not run, does."""
    code = item["reason_code"]
    if code in ("ROUTING_ERROR", "EXECUTION_ERROR"):
        return True
    return item["supported"] and code != "UNAPPLIED_SCENARIO" and (item["explicit"] or code == "MISSING_DATA")


def _unmet(c: dict[str, Any]) -> list[dict[str, Any]]:
    """One list of everything that was not met, each item with its own code. The status is a function of this list."""
    el = c["language"] == "el"
    rows = [{"type": m.get("type") or ("workflow" if m["supported"] else "method"), "item": m["workflow"], **{k: m[k] for k in ("label", "reason_code", "reason", "supported", "explicit")}}
            for m in c["not_executed"]]
    rows += [{"type": "scenario_input", "item": i["parameter"], "label": i["label"], "reason_code": i["reason_code"], "reason": i["reason"],
              "supported": False, "explicit": True} for i in c["unapplied_scenario_inputs"]]
    rows += [{"type": "sector", "item": i["sector"], "label": f"{'κλάδος' if el else 'sector'} {i['sector']}", "reason_code": i["reason_code"],
              "reason": i["reason"], "supported": i["sector"] not in c["unsupported_sectors"], "explicit": True} for i in c["sector_issues"]]
    # a workflow that ran and has no figure for one country is a limit of its result, not a workflow that did not run
    rows += [{"type": "country", "item": x["country"], "label": f"{x['name']}: {label(i['workflow'], el)}", "reason_code": i["reason_code"],
              "reason": i["reason"], "supported": False, "explicit": True} for x in c["countries"] for i in x["issues"]]
    rows += [{"type": "output", **{k: i[k] for k in ("item", "label", "reason_code", "reason")}, "supported": True, "explicit": True} for i in c.get("undisclosed") or []]
    return [{**r, "blocks_completion": _blocks(r)} for r in rows]


def status_of(c: dict[str, Any]) -> str:
    """The status that follows from the items of a contract, whatever status it carries."""
    if c.get("awaiting_clarification"):
        return "clarification_required"
    unmet = c.get("unmet_requests") or []
    if c.get("refused"):
        return "unsupported_request"
    if not c["executed_workflows"] or any(_blocks(r) for r in unmet):
        return "incomplete_execution"
    return "complete_with_disclosed_limitations" if unmet else "complete"


def violations(c: dict[str, Any], verdict: str | None) -> list[str]:
    """Rules no record may break, whoever wrote it: "complete" lists nothing unmet, the status is the one its items give, and
    the review never says more than the status. An empty list for every contract that build() and review() make."""
    out, status, unmet = [], c["coverage_status"], c.get("unmet_requests") or []
    if status == "complete" and unmet:
        out.append("complete, with unmet requests")
    if status in FINISHED and status != status_of(c):
        out.append(f"{status}, but the items give {status_of(c)}")
    if verdict == "sound" and status != "complete":
        out.append(f"sound, for {status}")
    if verdict == "sound_with_disclosed_limits" and status != "complete_with_disclosed_limitations":
        out.append(f"sound_with_disclosed_limits, for {status}")
    o = c.get("outputs")
    if o and set(o["requested"]) - set(o["delivered"]) - {r["item"] for r in unmet}:
        out.append("a requested output is neither delivered nor listed as unmet")
    items = {r["item"] for r in unmet}
    for r in c.get("request_plan") or []:         # narrative_disclosed is None until the text exists
        gone = r["narrative_disclosed"] is False and r["requested_output"] not in items if r["executed"] else not any(
            r["requested_output"] in (i, f"scenario:{i}") for i in items)
        if gone:
            out.append(f"{r['requested_output']} is neither shown nor listed as unmet")
    return out


# ------------------------------------------------------------------ one question the application can answer in full
_ASK = {
    "bootstrap_mcs": ("Υπολόγισε τα διαστήματα bootstrap και το Model Confidence Set (MC-3) για τον κλάδο {s}.",
                      "Compute the bootstrap intervals and the Model Confidence Set (MC-3) for sector {s}."),
    "stress_test": ("Τρέξε το προκαθορισμένο σενάριο πίεσης της κρίσης του 2008 για τον κλάδο {s}.",
                    "Run the preset stress test of the 2008 crisis for sector {s}."),
    "forecast_growth": ("Ποια είναι η πρόβλεψη ανάπτυξης στον κλάδο {s};", "What is the growth forecast in sector {s}?"),
    "supply_chain_risk": ("Ποιος είναι ο κίνδυνος της εφοδιαστικής αλυσίδας στον κλάδο {s};", "What is the supply chain risk in sector {s}?"),
    "valuation_npv": ("Ποια είναι η αποτίμηση (NPV) στον κλάδο {s};", "What is the valuation (NPV) in sector {s}?"),
    "governance": ("Πόσο συμβαδίζει η διακυβέρνηση με την πορεία του κλάδου {s};", "How does governance relate to sector {s}?"),
    "convergence": ("Τι δείχνει ο έλεγχος σύγκλισης στον κλάδο {s};", "What does the convergence test show in sector {s}?"),
}


def suggestion(c: dict[str, Any], el: bool) -> str | None:
    """One small next question that an existing workflow answers in full, when it is close to what was not met. It is offered,
    never asked in the user's place."""
    if c["coverage_status"] in ("complete", "clarification_required"):
        return None
    one = [s for s in c["requested_sectors"] if s in nace.SECTIONS or s in c["analyzed_sectors"]]
    sector = one[0] if one and not c["all_sectors"] else (c["assumed_sectors"] or ["M"])[0]
    if sector in c["excluded_sectors"]:
        return None
    codes = {r["item"]: r for r in c["unmet_requests"]}
    dropped = [i["sector"] for i in c["sector_issues"] if i["reason_code"] == "WORKFLOW_LIMIT"]
    if dropped and c["executed_workflows"][0] in _ASK:
        wf, sector = c["executed_workflows"][0], dropped[0]
    elif {"hc3_standard_errors", "leave_one_out", "bootstrap_checks"} & set(codes):
        wf = "bootstrap_mcs"
    elif c["unapplied_scenario_inputs"]:
        wf = "stress_test"
    else:
        return None
    return _ASK[wf][0 if el else 1].format(s=sector)


def _sector_agnostic() -> frozenset[str]:
    from .router import _SECTOR_AGNOSTIC_SKILLS
    return _SECTOR_AGNOSTIC_SKILLS


# ------------------------------------------------------------------ the automatic review
def _names(items: list[dict[str, Any]], el: bool, most: int = 4) -> str:
    return ", ".join(i["label"] for i in items[:most]) + ((" κ.ά." if el else " and others.") if len(items) > most else ".")


def review(c: dict[str, Any], model_review: dict[str, Any] | None, el: bool, locked: bool = False) -> dict[str, Any]:
    """The automatic review of an answer: decided by coverage; a model's doubt about the skill choice is kept, and lowers the
    verdict unless the choice was ``locked`` (an explicit rule made it, from what the question says).

    "sound" only for "complete", "sound_with_disclosed_limits" only for "complete_with_disclosed_limitations". The status is
    worked out again from the items, so a contract that calls itself complete and lists a failure is still "incomplete"."""
    mr = model_review or {"verdict": "not_evaluated", "reasoning": ""}
    status = status_of(c)
    if c["coverage_status"] not in FINISHED and status in FINISHED:       # a claimed problem is never cleared here
        status = c["coverage_status"]
    base = {"basis": "deterministic_coverage", "coverage_status": status, "skill_choice_review": mr}
    unmet = c.get("unmet_requests") or []
    if status == "clarification_required":
        return {**mr, **base, "verdict": "not_evaluated", "reasoning": "αναμένεται διευκρίνιση" if el else "waiting for a clarification"}
    if status == "unsupported_request":
        return {**base, "verdict": "unsupported", "reasoning": "Το κύριο αίτημα δεν υποστηρίζεται. Δεν υπολογίστηκε κανένα αποτέλεσμα." if el
                else "The main request is not supported. No result was computed."}
    if status == "incomplete_execution":
        bad = [r for r in unmet if r["blocks_completion"]]
        why = (("Δεν εκτελέστηκαν ή απέτυχαν: " if el else "Did not run or failed: ") + _names(bad, el) if bad else
               "Καμία ζητούμενη ροή δεν έδωσε αποτέλεσμα." if el else "No requested workflow returned a result.")
        return {**base, "verdict": "incomplete", "reasoning": f"{OPEN_EL if el else OPEN_EN} {why}"}
    if mr.get("verdict") == "questionable" and not locked:
        return {**base, "verdict": "questionable", "reasoning": mr.get("reasoning", "")}
    if status == "complete_with_disclosed_limitations":
        return {**base, "verdict": "sound_with_disclosed_limits", "reasoning": (
            f"Οι υποστηριζόμενες ροές εκτελέστηκαν. Δηλωμένα όρια: {_names(unmet, el)} Αφορά την κάλυψη, όχι επιστημονική επικύρωση." if el
            else f"The supported workflows ran. Declared limits: {_names(unmet, el)} This is about coverage, not scientific validation.")}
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
        free = ", ".join(label(w, el) for w in x.get("not_about_a_country") or [])
        bits += [f"Δεν αφορά καμία χώρα: {free}." if el else f"About no country: {free}."] if free else []
        if bits:
            L.append((f"Χώρα της ερώτησης: {who}. " if el else f"Country in the question: {who}. ") + " ".join(bits))
    return L


def _assumed_line(c: dict[str, Any], el: bool) -> list[str]:
    if not c["assumed_sectors"]:
        return []
    s = ", ".join(c["assumed_sectors"])
    w = [x["label"] for x in c["components"] if x["status"] == "completed" and x["workflow"] not in (*WP.MULTI_SECTOR, "leading_diagnostic")
         and set(x["sectors"]) & set(c["assumed_sectors"])]
    if not w:
        return []
    names = ", ".join(w)
    if len(w) == 1:
        return [f"Η ροή «{names}» τρέχει για έναν κλάδο κάθε φορά. Δεν όρισες ποιον, οπότε έτρεξε στον κλάδο αναφοράς {s}. Τα αποτελέσματά της αφορούν μόνο αυτόν." if el
                else f"The workflow \"{names}\" runs on one sector at a time. You named none, so it ran on the reference sector {s}. Its results concern that sector only."]
    return [f"Τρέχουν για έναν κλάδο κάθε φορά: {names}. Δεν όρισες ποιον, οπότε έτρεξαν στον κλάδο αναφοράς {s}. Τα αποτελέσματά τους αφορούν μόνο αυτόν." if el
            else f"These run on one sector at a time: {names}. You named none, so they ran on the reference sector {s}. Their results concern that sector only."]


def _applied_line(c: dict[str, Any], el: bool) -> list[str]:
    """The inputs of the question that a result records as applied, with the workflow that applied each."""
    return [f"Το σενάριο εφαρμόστηκε: {SC.label(i, el)}, στη ροή «{', '.join(label(w, el) for w in i['workflows'])}»." if el
            else f"The scenario was applied: {SC.label(i, el)}, in the workflow \"{', '.join(label(w, el) for w in i['workflows'])}\"." for i in c["applied_scenario_inputs"]]


# the first words of an answer that is not complete. narrative_conflicts() holds each of them to its status
DONE_EL, DONE_EN = "Ολοκληρώθηκε η υποστηριζόμενη ανάλυση.", "The supported analysis is complete."
OPEN_EL, OPEN_EN = "Η εκτέλεση δεν ολοκληρώθηκε.", "The execution is incomplete."


def opening(c: dict[str, Any], el: bool) -> str:
    """The first lines of an answer: whether the supported part finished, what is unsupported, what ran and on which sectors."""
    status = c["coverage_status"]
    if status == "complete":
        return "\n".join([*_applied_line(c, el), *_assumed_line(c, el)])
    if status not in ("complete_with_disclosed_limitations", "incomplete_execution"):
        return ""
    unmet = c["unmet_requests"]
    lost = [r for r in unmet if r["type"] == "output" and r["item"] in {x["item"] for x in c.get("undisclosed") or []}]
    bad = [r for r in unmet if r["blocks_completion"] and r not in lost]
    # each kind of reason has its own sentence. "Unsupported" is said of a method the application does not have, and of nothing else:
    # a workflow that exists and was not run, a scenario that was not applied and data that do not exist are not unsupported requests
    rest = [r for r in unmet if not r["blocks_completion"] and r["type"] not in ("country", "scenario_input", "sector")]
    by = lambda *codes: [r for r in rest if r["reason_code"] in codes]  # noqa: E731
    unsupported, preset = by("UNSUPPORTED_METHOD"), by("UNAPPLIED_SCENARIO")
    join = lambda rows: "· ".join(r["label"] for r in rows)  # noqa: E731
    first = [DONE_EL if el else DONE_EN] if status != "incomplete_execution" else [OPEN_EL if el else OPEN_EN]
    if status == "incomplete_execution":
        if bad:
            first.append(f"Δεν εκτελέστηκαν ή απέτυχαν: {join(bad)}." if el else f"Did not run or failed: {join(bad)}.")
        if lost:
            first.append(f"Υπολογίστηκαν, αλλά δεν παρουσιάζονται στο κείμενο: {join(lost)}." if el else f"Computed, but not shown in the text: {join(lost)}.")
    if unsupported:
        first.append(f"Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: {join(unsupported)}." if el else f"These unsupported requests did not run: {join(unsupported)}.")
    L = [" ".join(first)]
    if by("MISSING_DATA"):
        L.append(f"Δεν υπάρχουν δεδομένα για: {join(by('MISSING_DATA'))}." if el else f"There are no data for: {join(by('MISSING_DATA'))}.")
    if preset:
        L.append(f"Υποστηρίζεται, αλλά δεν εκτελέστηκε: {join(preset)}. Δέχεται μόνο προκαθορισμένα σενάρια, όχι τις τιμές της ερώτησης." if el
                 else f"Supported, but not run: {join(preset)}. It takes preset scenarios only, not the values of the question.")
    if by("CLARIFICATION_REQUIRED"):
        L.append(f"Χρειάζονται στοιχεία που η ερώτηση δεν έδωσε: {join(by('CLARIFICATION_REQUIRED'))}." if el
                 else f"These need information that the question did not give: {join(by('CLARIFICATION_REQUIRED'))}.")
    limits = by("WORKFLOW_LIMIT", "SIDE_EFFECT_BLOCKED")
    if limits:
        L.append(f"Ένα γενικό αίτημα δεν περιλαμβάνει: {join(limits)}. Οι λόγοι βρίσκονται στο τέλος." if el
                 else f"A general request does not include: {join(limits)}. The reasons are at the end.")
    if c["executed_workflows"] == ["user_game"]:      # no sector to name
        L.append(f"{'Εκτελέστηκε' if el else 'Ran'}: {label('user_game', el)}.")
    elif c["executed_workflows"]:
        ran = ", ".join(label(w, el) for w in c["executed_workflows"])
        one = len(c["executed_workflows"]) == 1
        L.append(f"{'Εκτελέστηκε' if one else 'Εκτελέστηκαν'}: {ran}. {'Αναλύθηκε' if len(c['analyzed_sectors']) == 1 else 'Αναλύθηκαν'}: {_sector_phrase(c, el)}." if el
                 else f"Ran: {ran}. Analysed: {_sector_phrase(c, el)}.")
    L += _applied_line(c, el)
    un = c["unapplied_scenario_inputs"]
    if un and c["executed_workflows"]:
        s = "· ".join(SC.label(i, el) for i in un)
        L.append((f"Το σενάριο δεν εφαρμόστηκε ({s}). Καμία διαθέσιμη ροή δεν δέχεται αυτές τις παραμέτρους και κανένα αποτέλεσμα παρακάτω "
                  "δεν δείχνει την επίδρασή τους." if len(un) > 1 else
                  f"Το σενάριο δεν εφαρμόστηκε ({s}). Καμία διαθέσιμη ροή δεν δέχεται αυτή την παράμετρο και κανένα αποτέλεσμα παρακάτω δεν δείχνει "
                  "την επίδρασή της.") if el else
                 f"The scenario was not applied ({s}). No available workflow takes such an input and no result below shows its effect.")
    L += country_lines(c, el)
    L += _assumed_line(c, el)
    L += [(f"Κλάδος {i['sector']}: {i['reason']}." if el else f"Sector {i['sector']}: {i['reason']}.") for i in c["sector_issues"]]
    return "\n".join(L)


RAN_EL, RAN_EN, NOT_RUN_EL, NOT_RUN_EN = "## Τι εκτελέστηκε", "## What ran", "## Τι δεν εκτελέστηκε", "## What did not run"
LOST_EL, LOST_EN, DATA_EL, DATA_EN = "## Τι υπολογίστηκε και δεν παρουσιάζεται", "## What was computed and is not shown", "## Περιορισμοί δεδομένων", "## Data limitations"


def closing(c: dict[str, Any], el: bool) -> str:
    """The lists at the end of an answer with something unmet: every item that ran, every item that did not, with the kind of
    reason and the reason itself, the inputs that are not observations, and one question that can be answered in full."""
    if c["coverage_status"] not in ("complete_with_disclosed_limitations", "incomplete_execution"):
        return ""
    L: list[str] = []
    if len(c["executed_workflows"]) > 1 or c["also_covered"]:      # a single workflow is already named in the opening
        L += [RAN_EL if el else RAN_EN] + [f"• {label(w, el)}" for w in c["executed_workflows"]]
        if c["also_covered"]:
            L.append(("• μέσα από αυτές: " if el else "• through these: ") + ", ".join(label(w, el) for w in c["also_covered"]))
        L.append("")
    if c["not_executed"]:
        L += [NOT_RUN_EL if el else NOT_RUN_EN]
        L += [f"• {m['label']} ({CODE_LABELS[m['reason_code']][0 if el else 1]}): {m['reason'].rstrip('. ')}." for m in c["not_executed"]] + [""]
    if c.get("undisclosed"):
        L += [LOST_EL if el else LOST_EN] + [f"• {i['label']} ({CODE_LABELS[i['reason_code']][0 if el else 1]}): {i['reason']}." for i in c["undisclosed"]] + [""]
    if c["data_limitations"]:
        L += [DATA_EL if el else DATA_EN] + [f"• {d['text'][:1].upper()}{d['text'][1:]}." for d in c["data_limitations"]] + [""]
    if c["suggested_question"]:
        L.append(f"Μια μικρή επόμενη ερώτηση που απαντιέται πλήρως: «{c['suggested_question']}»" if el
                 else f"A small next question that can be answered in full: \"{c['suggested_question']}\"")
    return "\n".join(L).strip()


def refusal(c: dict[str, Any], el: bool) -> str:
    """The whole answer when the main request has no workflow: what it needs, and no number in its place."""
    L = ["Το κύριο αίτημα δεν μπορεί να εκτελεστεί. Δεν έτρεξε καμία ροή και δεν δίνεται υποκατάστατο αριθμητικό αποτέλεσμα." if el
         else "The main request cannot be run. No workflow was started and no substitute number is given.", ""]
    for r in c["unmet_requests"]:
        if r["type"] not in ("method", "scenario_input", "workflow"):
            continue
        need = _SCENARIO_NEEDS if r["type"] == "scenario_input" else NEEDS.get(r["item"])
        L.append(f"• {r['label']} ({CODE_LABELS[r['reason_code']][0 if el else 1]}): {r['reason'].rstrip('. ')}."
                 + ((f" Χρειάζεται: {need[0]}." if el else f" It needs: {need[1]}.") if need else ""))
    if c["suggested_question"]:
        L += ["", f"Μια μικρή ερώτηση που απαντιέται πλήρως: «{c['suggested_question']}»" if el
              else f"A small question that can be answered in full: \"{c['suggested_question']}\""]
    return "\n".join(L)


# ------------------------------------------------------------------ the text against the contract
_CLAIMS_ALL = re.compile(r"\bπλήρη?ς?\s+κάλυψη\b(?!\s+(?:πηγ|δεδομέν|χωρ))|\b(?:όλες\s+οι|κάθε)\s+(?:ζητούμεν\w+\s+)?ροές?\s+εκτελέστηκ\w+|\bόλα\s+τα\s+workflows?\s+εκτελέστηκ\w+"
                         r"|\bfull\s+coverage\b(?!\s+(?:of\s+(?:the\s+)?)?(?:source|data|countr))|\ball\s+(?:the\s+)?(?:requested\s+)?workflows\s+(?:ran|were\s+(?:run|executed))", re.I)
_RAN = r"(?:εκτελέστηκ\w+|έτρεξ\w+|υπολογίστηκ\w+|εφαρμόστηκ\w+|\bran\b|\bwas\s+(?:run|executed|computed|applied)|\bwere\s+(?:run|executed|computed|applied))"
_NOT = re.compile(r"\b(?:δεν|μη|χωρίς|ούτε|not|no|never|without|nor)\b", re.I)


def _bullets(text: str, heads: tuple[str, str]) -> list[str] | None:
    for h in heads:
        if h in text:
            block = text.split(h, 1)[1].split("\n## ")[0]
            return [ln[1:].strip() for ln in block.split("\n") if ln.startswith("•")]
    return None


def narrative_conflicts(c: dict[str, Any], text: str) -> list[str]:
    """Where the words of an answer disagree with its contract: a list that names another workflow, an opening of another
    status, a claim of full coverage, or a sentence that says an item ran which did not."""
    out: list[str] = []
    el, status = c["language"] == "el", c["coverage_status"]
    if (DONE_EL in text or DONE_EN in text) and status != "complete_with_disclosed_limitations":
        out.append(f"the text says the supported analysis is complete, the status is {status}")
    if (OPEN_EL in text or OPEN_EN in text) and status != "incomplete_execution":
        out.append(f"the text says the execution is incomplete, the status is {status}")
    if status in ("complete_with_disclosed_limitations", "incomplete_execution") and not any(x in text for x in (DONE_EL, DONE_EN, OPEN_EL, OPEN_EN)):
        out.append("the text does not say that something was not met")
    if status != "complete" and _CLAIMS_ALL.search(text):
        out.append(f"the text claims full coverage, the status is {status}")
    ran = _bullets(text, (RAN_EL, RAN_EN))
    if ran is not None:
        ran = [x for x in ran if not x.startswith(("μέσα από αυτές", "through these"))]
        if sorted(ran) != sorted(label(w, el) for w in c["executed_workflows"]):
            out.append("the list of what ran differs from executed_workflows")
    gone = _bullets(text, (NOT_RUN_EL, NOT_RUN_EN))
    if c["not_executed"] and status in ("complete_with_disclosed_limitations", "incomplete_execution"):
        want = [m["label"] for m in c["not_executed"]]
        if gone is None or len(gone) != len(want) or not all(any(g.startswith(w + " (") for g in gone) for w in want):
            out.append("the list of what did not run differs from not_executed")
    body = re.sub(r"\n## (?:Τι δεν εκτελέστηκε|What did not run)\n(?:•[^\n]*(?:\n|\Z))+", "\n", text)
    for m in c["not_executed"]:
        name = re.escape(re.split(r" [\[(]", m["label"])[0])
        for s in re.split(r"(?<=[.;!?])\s+|\n+", body):
            if re.search(name, s, re.I) and re.search(_RAN, s, re.I) and not _NOT.search(s) and m["workflow"].split(" [")[0] not in c["executed_workflows"]:
                out.append(f"the text says that {m['workflow']} ran")
                break
    return out + _support_conflicts(c, text) + _scenario_conflicts(c, text) + _scope_conflicts(c, text)


_CALLS_UNSUPPORTED = re.compile(r"μη\s+υποστηριζόμεν\w*|δεν\s+υποστηρίζ\w+|\bunsupported\b|\bnot\s+supported\b", re.I)


def _support_conflicts(c: dict[str, Any], text: str) -> list[str]:
    """A workflow of the application that the text calls unsupported."""
    known = {m["label"]: m["workflow"] for m in c["not_executed"] if m["supported"]}
    known.update({label(w, c["language"] == "el"): w for w in [*c["executed_workflows"], *c["also_covered"]]})
    out = []
    for s in _sentences(text):
        if not _CALLS_UNSUPPORTED.search(s):
            continue
        listed = s.split(": ", 1)[1].rstrip(".").split("· ") if ": " in s else []
        for name, w in known.items():
            if (s.startswith(f"• {name} (") if s.startswith("•") else name in listed if listed else re.search(rf"(?<!\w){re.escape(name)}(?!\w)", s, re.I)):
                out.append(f"the text calls {w} unsupported, the record says it is supported")
    return list(dict.fromkeys(out))


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.;!?])\s+|\n+", text)


_SCENARIO, _APPLIED = re.compile(r"\bσενάρι\w+|\bscenarios?\b", re.I), re.compile(r"εφαρμόστηκ\w+|εφαρμόσαμε|\b(?:was|were|is|has\s+been)\s+(?:not\s+)?applied\b", re.I)


def _scenario_conflicts(c: dict[str, Any], text: str) -> list[str]:
    """The scenario in the record and in the words. The one source is what the results record as applied: each input that was asked
    for is applied or not, never both and never neither, and the text names it on the same side."""
    asked = {(i["parameter"], i["value"]) for i in c["scenario_inputs"]}
    yes, no = ({(i["parameter"], i["value"]) for i in c[k]} for k in ("applied_scenario_inputs", "unapplied_scenario_inputs"))
    out = []
    if yes & no or yes | no != asked:
        out.append("the record does not say for every scenario input whether it was applied")
    if not asked or not c["executed_workflows"]:
        return out
    said = [x for x in _sentences(text) if _SCENARIO.search(x) and _APPLIED.search(x)]
    said_no = " ".join(x for x in said if _NOT.search(x))
    said_yes = " ".join(x for x in said if not _NOT.search(x))
    if said_yes and not yes:
        out.append("the text says the scenario was applied, no result records it")
    if said_no and not no:
        out.append("the text says the scenario was not applied, the record says it was")
    if c["coverage_status"] in ("complete_with_disclosed_limitations", "incomplete_execution"):
        out += [f"the text does not say that {i['label']} was not applied" for i in c["unapplied_scenario_inputs"] if i["label"] not in said_no]
        out += [f"the text does not name the applied input {i['label']}" for i in c["applied_scenario_inputs"] if i["label"] not in text or i["label"] in said_no]
    return out


_SECTOR_NAMED = re.compile(r"(?:\bκλάδο(?:ς|υ)?|\bκλάδους|\bsectors?)\s+([A-S](?:\d\d)?(?:-[A-S]?\d*)?)(?![\w])")


def _scope_conflicts(c: dict[str, Any], text: str) -> list[str]:
    """The scope of the leading indicators in the words against the structured result: no sector and no area that the result does
    not have, each indicator with its own scope, and no claim that an aggregate ran on a sector."""
    sc = (c.get("scopes") or {}).get("leading_diagnostic")
    if not sc or "leading_diagnostic" not in c["executed_workflows"]:
        return []
    from . import leading_diagnostic as LD
    el = c["language"] == "el"
    name = label("leading_diagnostic", el)
    title = name[:1].upper() + name[1:]
    ends = "|".join(re.escape(h) for h in (RAN_EL, RAN_EN, NOT_RUN_EL, NOT_RUN_EN, LOST_EL, LOST_EN, DATA_EL, DATA_EN))
    others = "|".join(re.escape(x["label"][:1].upper() + x["label"][1:]) for x in c["components"] if x["workflow"] != "leading_diagnostic")
    if f"## {title}\n" in text:
        body = re.split(rf"\n(?=(?:{ends})\b)" + (rf"|\n(?=## (?:{others})\n)" if others else ""), text.split(f"## {title}\n", 1)[1])[0]
    else:
        body = text.replace(opening(c, el), "").replace(closing(c, el), "") if len(c["components"]) == 1 else ""
    out = []
    for s in sorted(set(_SECTOR_NAMED.findall(body)) - set(sc["sectors"])):
        out.append(f"the text gives the leading indicators sector {s}, the result has {', '.join(sc['sectors']) or 'no sector'}")
    names = G.GEO_EL if el else LD.GEO_EN
    said = {n for n in names.values() if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", body)}
    real = {names.get(g, G.country(g) if el else g) for g in sc["geographies"]}
    out += [f"the text gives the leading indicators the area {n}, the result does not" for n in sorted(said - real)]
    if body:
        for x in sc["indicators"]:
            rec = {k: v for k, v in x.items() if k != "indicator"}
            own = G._indicator_scope(rec) if el else LD.indicator_scope({"scope": rec})
            if own not in body:
                out.append(f"the text does not give the scope of {x['indicator']} ({own})")
    for s in (text.replace(body, "") if body else text).split("\n"):
        if name in s and re.search(r"κλάδο αναφοράς|reference sector", s) and sc["aggregation_level"] == "aggregate":
            out.append("the text says the leading indicators ran on a reference sector, the result covers groups of countries")
    return out
