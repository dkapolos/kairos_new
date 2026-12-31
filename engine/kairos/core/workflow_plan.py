"""Which workflows a question asks for, read deterministically, and which of them one answer can run.

The LLM router picks ONE skill. That is right for one question with one purpose; for "run every workflow" or for
"resilience AND capital–labour" it silently drops the rest. This module reads the requested capabilities from the
question itself, so that

  * several explicit purposes become a plan over existing workflows, one after the other,
  * one purpose named explicitly is routed by a rule and not by a model (router.route), and
  * whatever was asked for and did not run can be declared (core/coverage.py), whoever chose the skill.

Nothing here computes a result, and nothing with side effects is ever planned: a twin synchronisation or a news
refresh writes shared state, so in a general "run everything" it is declared as not executed.
"""
from __future__ import annotations

import re
from typing import Any

# the workflows every general request starts with: two over all sectors, and the showcase on one
COMBINABLE = ("resilience_all", "capital_labour", "showcase")
# what the showcase does not contain, that only reads state and needs nothing from the user: a general request runs these too
GENERAL = ("institutions", "leading_diagnostic", "rl_evaluation", "bootstrap_mcs", "full_recommendation")

# showcase block -> the workflow whose own computation that block runs (router.answer()'s branches)
SHOWCASE_BLOCKS = {
    "forecast": "forecast_growth", "nowcast": "crisis_nowcast", "supply_chain": "supply_chain_risk",
    "cross_sector": "cross_sector", "valuation": "valuation_npv", "competition": "competition",
    "robustness": "robustness", "source_diagnostic": "source_diagnostic", "resilience_annual": "resilience",
    "resilience_walkforward": None, "resilience_quarterly": "quarterly_resilience", "recovery": "recovery",
    "governance": "governance", "cross_country": "cross_country", "convergence": "convergence",
    "mc2_backtest": "mc2_backtest", "mc3_bootstrap": "bootstrap_mcs", "variable_analysis": "variable_analysis",
}
# agent in a skill's pipeline -> the workflow it delivers
_AGENT_PROVIDES = {"forecast": "forecast_growth", "nowcasting": "crisis_nowcast", "supply_chain": "supply_chain_risk",
                   "npv": "valuation_npv", "competitive_rl": "competition", "transmission": "institutions"}

# never part of a plan: they write shared state
SIDE_EFFECTS = ("digital_twin", "twin_montecarlo", "news")
# never part of a plan: hundreds of model calls, or the training of a new model
HEAVY = ("dgp_benchmark", "dgp_novelty")
# never part of a plan: it needs a business and its home country
NEEDS_INPUT = ("startup_scaleup",)
# these cover every sector by themselves; any other sector workflow analyses one sector at a time
MULTI_SECTOR = ("resilience_all", "capital_labour")
# not analyses a general request can mean: a discussion of earlier results, a description of sources. A user's own game is one: without
# payoffs in the question it cannot run, and the coverage contract says so instead of leaving it out
_NOT_ANALYSES = ("resilience_discussion", "data_sources")

_PROHIBITION = re.compile(r"^\s*(?:και\s+)?(?:μην?|do\s+not|don'?t|never|avoid|απόφυγε|χωρίς\s+να)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.;!?])\s+|\n+")

_ALL_WORKFLOWS = re.compile(
    r"\b(?:όλα|όλες|όλων|κάθε)\s+(?:τα\s+|τις\s+|των\s+)?(?:[\w-]+\s+){0,3}(?:workflows?|ροές|ροών|αναλύσεις|αναλύσεων|δεξιότητες|δεξιοτήτων)\b"
    r"|\b(?:all|every|each)\s+(?:of\s+)?(?:the\s+|your\s+|its\s+|available\s+|implemented\s+)*(?:[\w-]+\s+){0,2}(?:workflows?|skills)\b"
    r"|\brun\s+everything\b|\bτρέξε\s+(?:τα\s+)?όλα\b|\bεκτέλεσε\s+(?:τα\s+)?όλα\b(?!\s+τα\b)", re.I)
_SHOWCASE = re.compile(r"\bshowcase\b|full\s+framework|πλήρη?ς?\s+επίδειξη", re.I)

_RESILIENCE = re.compile(
    r"resilien|ανθεκτικ|\bwithstand|\bdrawdown|varieties of capitalism|ερμηνευτικ\w+\s+ικανότητ\w+\s+του\s+θεσμικού"
    r"|πτώσ\w+\s+(?:της\s+)?(?:πραγματικ\w+\s+)?προστιθέμεν\w+\s+αξία?ς?[^.;!?]{0,40}κρίσ", re.I)

# imported-input / supplier disruptions and how a cost shock travels
_SUPPLY_CHAIN = re.compile(
    r"supply[- ]?chain[^.;!?\n]{0,40}(?:shock|disrupt\w*|risk|bottleneck|exposure|stress|σοκ|κίνδυν\w*|διαταραχ\w*)"
    r"|(?:shock|disrupt\w*|risk|bottleneck\w*|exposure|σοκ|κίνδυν\w*|διαταραχ\w*|διακοπ\w*|έκθεσ\w*|μετάδοσ\w*)[^.;!?\n]{0,40}(?:supply[- ]?chain|εφοδιαστικ\w+\s+αλυσίδ\w+)"
    r"|εφοδιαστικ\w+\s+αλυσίδ\w+[^.;!?\n]{0,40}(?:σοκ|κίνδυν\w*|διαταραχ\w*|διακοπ\w*|έκθεσ\w*|ευπάθει\w*)"
    r"|(?:κόστο\w*|τιμ(?:ή|ές|ών)|cost\w*|price\w*)[^.;!?\n]{0,40}(?:εισαγόμεν\w+|imported)[^.;!?\n]{0,40}(?:εισρο\w+|πρώτ\w+\s+υλ\w+|input\w*|intermediate\w*)"
    r"|(?:εισαγόμεν\w+|imported)[^.;!?\n]{0,40}(?:εισρο\w+|input\w*|intermediate\w*)[^.;!?\n]{0,40}(?:κόστο\w*|τιμ(?:ή|ές|ών)|cost\w*|price\w*|shock\w*|σοκ)"
    r"|\bupstream\b[^.;!?\n]{0,40}(?:έκθεσ\w*|exposure|dependen\w*|supplier\w*)|έκθεσ\w*\s+(?:\S+\s+)?(?:upstream|ανάντη)"
    r"|(?:μετάδοσ\w*|pass[- ]?through|transmission|propagat\w*)[^.;!?\n]{0,40}(?:κόστο\w*|\bcosts?\b)", re.I)

# the user really wants statistics on variables
_ECONOMETRIC = re.compile(
    r"\bcorr(?:elat\w*|\b)|συσχέτισ\w*|συσχετί\w*|elasticit\w*|ελαστικότητ\w*|\bgranger\b|\badf\b|stationar\w*|στάσιμ\w*|στασιμότητ\w*"
    r"|regress\w*|παλινδρόμησ\w*|οικονομετρικ\w*|econometric\w*|\bμεταβλητ\w*|\bvariables?\b", re.I)
_VARIABLE_CODE = re.compile(r"\b(?:COMP|EMPE?|H_EMPE?|(?:VA|GO|II)_(?:Q|CP|PI|PYP)|(?:I|K|Iq|Kq|Ip)_[A-Z][A-Za-z_]+)\b")
# advice for a business: the supply chain is one input of the answer, not the question
_ADVICE = re.compile(r"\bwhere\s+(?:should|can|could|do)\s+(?:i|we)\b|\bshould\s+(?:i|we)\b|\bmy\s+(?:company|business|startup)\b"
                     r"|\bπού\s+να\b|\bσε\s+ποια\s+χώρα\s+να\b|\bτην?\s+(?:εταιρεία|επιχείρησή)\s+μου\b", re.I)

_CAP: list[tuple[str, re.Pattern]] = [(k, re.compile(rx, re.I)) for k, rx in (
    ("forecast_growth", r"πρόβλεψ\w*\s+(?:της\s+)?ανάπτυξ\w*|growth\s+forecast|forecast\w*\s+(?:of\s+)?(?:the\s+)?growth"),
    ("crisis_nowcast", r"\bnowcast\w*|έγκαιρ\w+\s+προειδοποίησ\w*|early[- ]warning"),
    ("valuation_npv", r"real\s+options?|πραγματικ\w+\s+δικαιωμάτ\w+|\bNPV\b|αποτίμησ\w*"),
    ("competition", r"θεωρί\w*\s+παιγνίων|game[- ]theor\w*|\bnash\b|competitive\s+(?:dynamics|stance)"),
    ("stress_test", r"stress[- ]?test\w*|σενάρι\w*\s+πίεσης"),
    ("digital_twin", r"ψηφιακ\w+\s+δίδυμ\w*|digital\s+twin"),
    ("twin_montecarlo", r"(?:ψηφιακ\w+\s+δίδυμ\w*|digital\s+twin)[^.;!?\n]{0,60}monte\s*carlo|monte\s*carlo[^.;!?\n]{0,40}(?:twin|δίδυμ)"),
    ("institutions", r"μετάδοσ\w*\s+(?:της\s+)?κρίσ\w*|crisis\s+transmission|institutional\s+transmission"),
    ("cross_sector", r"διάχυσ\w*\s+μεταξύ\s+κλάδων|cross[- ]sector\s+spillover\w*|spillovers?\s+(?:between|across)\s+sectors"),
    ("cross_country", r"διάχυσ\w*\s+μεταξύ\s+(?:κλάδων\s+και\s+)?χωρών|cross[- ]country\s+(?:productivity\s+)?(?:spillover|network|link|diffusion|transmission)\w*"),
    ("convergence", r"\bσύγκλισ\w*|\bconvergence\b"),
    ("governance", r"διακυβέρνησ\w*|\bgovernance\b|\bWGI\b"),
    ("recovery", r"ταχύτητ\w*\s+(?:της\s+)?ανάκαμψ\w*|recovery\s+speed|speed\s+of\s+recovery"),
    ("quarterly_resilience", r"τριμηνιαί\w+\s+ανθεκτικότητ\w*|quarterly\s+resilience"),
    ("variable_analysis", r"οικονομετρικ\w+\s+ανάλυσ\w*\s+μεταβλητών|econometric\s+analysis\s+of\s+(?:the\s+)?variables?"),
    ("robustness", r"robustness\s+(?:suite|ελέγχ\w*|checks?|tests?)|ελέγχ\w*\s+ευρωστίας|\bFMOLS\b|\bVECM\b|\bGMM\b"),
    ("dgp_benchmark", r"\bMC-?1\b|επιλογ\w+\s+μοντέλου"),
    ("mc2_backtest", r"\bMC-?2\b|backtest\w*\s+(?:κρίσ\w*|of\s+cris\w*|the\s+crisis)"),
    ("bootstrap_mcs", r"\bMC-?3\b|model\s+confidence\s+set"),
    ("source_diagnostic", r"διάγνωσ\w*\s+πηγών|source\s+(?:contribution|diagnostic\w*)"),
    ("leading_diagnostic", r"πρόδρομ\w+\s+δεικτ\w*|leading[- ]indicator\w*"),
    ("rl_evaluation", r"αξιολόγησ\w*\s+της\s+πολιτικής\s+RL|\bRL\s+evaluation|evaluat\w+\s+(?:of\s+)?the\s+(?:RL|trained)\s+polic\w+"),
    ("full_recommendation", r"συνολικ\w+\s+σύστασ\w*|(?:overall|full|executive)\s+recommendation"),
)]

# asked for by name, but not something the application computes. Declared, never approximated.
_UNSUPPORTED: list[tuple[str, re.Pattern]] = [(k, re.compile(rx, re.I)) for k, rx in (
    ("hc3_standard_errors", r"\bHC[0-4]\b|heterosk\w+[- ](?:robust|consistent)|ετεροσκεδαστ\w*"),
    ("leave_one_out", r"leave[- ]one[- ]out|\bLOO\b|\bLOCO\b|jack-?knife"),
    ("upstream_exposure", r"\bupstream\b|ανάντη|input[- ]output|εισροών[- ]εκροών"),
    ("cost_transmission_channels", r"κανάλι\w*\s+μετάδοσ\w*|transmission\s+channels?|(?:μετάδοσ\w*|pass[- ]?through)[^.;!?\n]{0,30}(?:κόστο\w*|\bcosts?\b)"),
    ("adaptation_options", r"επιλογ\w+\s+προσαρμογ\w*|adaptation\s+options?|mitigation\s+options?"),
)]
_BOOTSTRAP = re.compile(r"\bbootstrap\w*", re.I)
_MC3 = re.compile(r"\bMC-?3\b|model\s+confidence\s+set|monte\s*carlo", re.I)
_INVESTMENT = re.compile(r"πραγματικ\w+\s+επενδύσ\w+|real\s+investment\w*|κινήσ\w+\s+(?:πραγματικ\w+\s+)?επενδύσ\w+", re.I)


def asks(question: str) -> str:
    """The question without its prohibitions: "Μην συναγάγεις αυτοματοποίηση ..." asks for nothing."""
    return "\n".join(s for s in _SENTENCE.split(question or "") if s.strip() and not _PROHIBITION.match(s))


def wants_all_workflows(question: str) -> bool:
    return bool(_ALL_WORKFLOWS.search(asks(question)))


def is_supply_chain_request(question: str) -> bool:
    """An explicit supply-chain disruption, imported-input cost shock, upstream exposure or cost pass-through,
    asked about as such: neither econometrics on named variables nor location advice for a business."""
    q = asks(question)
    return bool(_SUPPLY_CHAIN.search(q)) and not is_econometric_request(question) and not _ADVICE.search(q)


def is_econometric_request(question: str) -> bool:
    """The question explicitly asks for statistics on data variables (or names their codes)."""
    q = asks(question)
    return bool(_ECONOMETRIC.search(q) or _VARIABLE_CODE.search(q))


def wants_resilience(question: str) -> bool:
    return bool(_RESILIENCE.search(asks(question)))


def wants_capital_labour(question: str) -> bool:
    from .capital_labour import _CAPITAL_LABOUR
    return bool(_CAPITAL_LABOUR.search(asks(question)))


# "what is the effect of ...": a question about the consequences of a shock, not about a workflow
_EFFECT = re.compile(r"επίδρασ\w*|επίπτωσ\w*|επιπτώσε\w*|συνέπει\w*|τι\s+θα\s+(?:γίνει|συμβεί|πάθ\w+|άλλαζε|αλλάξει)|πώς\s+θα\s+(?:επηρε\w+|αλλάξ\w+|μεταβλ\w+)"
                     r"|πόσο\s+θα\s+\w+|\beffects?\b|\bimpact\b|\bconsequences?\b|what\s+(?:happens|would\s+happen|if)\b|how\s+(?:much\s+)?(?:would|will)\b", re.I)


def _runnable(question: str, workflows: list[str]) -> list[str]:
    """Without the stress test when the question gives its own shock: that workflow has three fixed presets, and a preset
    must not stand in for the user's numbers."""
    from .scenario import parse
    return [w for w in workflows if w != "stress_test"] if "stress_test" in workflows and parse(question) else list(workflows)


def _names_variables(question: str) -> bool:
    """Statistics on variables of the data: a code, or a variable's name next to an econometric word."""
    q = asks(question)
    if _VARIABLE_CODE.search(q):
        return True
    if not (_ECONOMETRIC.search(q) or re.search(r"\brelation\w*|σχέσ\w*", q, re.I)):
        return False
    try:
        from ..data.variables import extract_variable_codes
        return bool(extract_variable_codes(question))
    except Exception:  # noqa: BLE001 - no workbook to look a name up in
        return False


def main_request_unsupported(question: str) -> list[str] | None:
    """The unsupported items when they are ALL the question asks for (an HC3 check, the effect of a shock), else None.

    High precision on purpose: any workflow named, any data variable, any capital–labour, resilience or advice
    question is answered by its workflow, and the unsupported part is declared beside the result."""
    from .capital_labour import is_capital_labour_request
    from .resilience_discussion import is_discussion_request
    from .scenario import parse
    from .user_game import has_user_game
    q = asks(question)
    if (_runnable(question, requested_workflows(question)) or has_user_game(question) or is_discussion_request(question) or _ADVICE.search(q)
            or is_capital_labour_request(question) or _names_variables(question)):
        return None
    names = unsupported_requests(question)
    return names if names or (parse(question) and (_EFFECT.search(q) or named_workflows(question))) else None


def is_advice(question: str) -> bool:
    return bool(_ADVICE.search(asks(question)))


def names_real_investment(question: str) -> bool:
    """The question asks for annual real investment: the flow, which is not the capital stock of ``capital_labour``."""
    return bool(_INVESTMENT.search(asks(question)))


def _adds_investment(question: str, run: list[str], general: bool) -> bool:
    """Whether ``variable_analysis`` has to run next to the workflows the question names: annual real investment is asked for, for one
    sector. Next to ``capital_labour`` it is planned without a sector too, and then the answer asks for one; a general request without a
    sector covers them all."""
    from . import investment as INV
    if not run or INV.read(question) is None:
        return False
    beside = "capital_labour" in run
    return INV.scope(question) in (("one", "none") if beside and not general else ("one",)) and (beside or not is_advice(question))


def unsupported_requests(question: str, workflows: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Checks and quantities the question names that the application does not have. ``investment_flows`` it has, for one sector at a
    time: coverage.py says what became of it."""
    q = asks(question)
    out = [k for k, rx in _UNSUPPORTED if rx.search(q)]
    # next to HC3 or leave-one-out, "bootstrap" is a check of the institutional model, which the intervals of MC-3 are not
    if _BOOTSTRAP.search(q) and not _MC3.search(q) and ("bootstrap_mcs" not in workflows or {"hc3_standard_errors", "leave_one_out"} & set(out)):
        out.insert(sum(k in ("hc3_standard_errors", "leave_one_out") for k in out), "bootstrap_checks")
    if {"capital_labour", "resilience_all"} & set(workflows) and _INVESTMENT.search(q):      # the two that answer for several sectors
        out.append("investment_flows")
    return out


_RUN = re.compile(r"\b(?:τρέξε\w*|εκτέλεσε\w*|εκτελέστε|κάλεσε|καλέστε|συμπερίλαβε\w*|συμπεριλαμβαν\w+|run|execute|include)\b", re.I)
_GAME_WORDS = re.compile(r"παίγνι\w*|παιγνί\w*|\bgame\b|\bnash\b|payoffs?|αποδοχ\w*|αποδόσ\w*|στρατηγικ\w*|\bstrateg\w+|παίκτ\w*|\bplayers?\b|\d\s*[,;]\s*[+\-−–]?\d", re.I)


def _beside_game(question: str) -> set[str]:
    """Other workflows asked for next to a game of the user's own. Only sentences that order a run and hold nothing of the game
    count: the words that describe a strategy ("diversify the supply chain") ask for nothing."""
    q = "\n".join(s for s in _SENTENCE.split(asks(question)) if _RUN.search(s) and not _GAME_WORDS.search(s))
    if not q:
        return set()
    found = {k for k, rx in _CAP if rx.search(q)} - {"competition"}
    if is_supply_chain_request(q):
        found.add("supply_chain_risk")
    if wants_resilience(q) and not found & {"quarterly_resilience", "recovery", "governance"}:
        found.add("resilience_all")
    if wants_capital_labour(q):
        found.add("capital_labour")
    return found


def named_workflows(question: str) -> list[str]:
    """Workflows the question names one by one, in registry order. High precision on purpose: an ordinary question
    names none, and then the chosen skill is the whole request."""
    from .router import SKILLS
    from .user_game import has_user_game
    if has_user_game(question):                    # the user's own game; its wording describes strategies, not requests
        beside = _beside_game(question)
        return ["user_game", *[s.id for s in SKILLS if s.id in beside]]
    q = asks(question)
    found = {k for k, rx in _CAP if rx.search(q)}
    if is_supply_chain_request(question):
        found.add("supply_chain_risk")
    if "twin_montecarlo" in found and not re.search(r"(?:δίδυμ\w*|twin)\s+(?:και|and)\b", q, re.I):
        found.discard("digital_twin")
    if wants_resilience(question) and not found & {"quarterly_resilience", "recovery", "governance"}:
        found.add("resilience_all")
    if wants_capital_labour(question):
        found.add("capital_labour")
    if _SHOWCASE.search(q):
        found.add("showcase")
    return [s.id for s in SKILLS if s.id in found]


def requested_workflows(question: str) -> list[str]:
    """The workflows named one by one and, for "run every workflow", all the others."""
    from .router import SKILLS
    named = named_workflows(question)
    if not wants_all_workflows(question):
        return named
    return [s.id for s in SKILLS if s.id in named or s.id not in _NOT_ANALYSES]


def provides(skill_id: str) -> set[str]:
    """Workflows whose computation a skill includes (its own, and those of the agents in its pipeline)."""
    from .router import SKILL_BY_ID
    out = {skill_id}
    skill = SKILL_BY_ID.get(skill_id)
    if skill:
        out |= {_AGENT_PROVIDES[a] for a in skill.agents if a in _AGENT_PROVIDES}
    if skill_id in ("resilience", "quarterly_resilience", "governance", "recovery", "resilience_discussion"):
        out.add("resilience_all")                  # a resilience question answered by a resilience workflow
    if skill_id in ("resilience_all", "resilience"):
        out |= {"resilience", "resilience_all"}
    if skill_id == "showcase":
        out |= {w for w in SHOWCASE_BLOCKS.values() if w}
    return out


# (workflow, another one that computes it on the way and does not report it): MC-3, of which the showcase has only the intervals, the crisis
# transmission of the full recommendation, and the inputs that a valuation, a supply-chain answer or a scale-up plan uses without printing them
_NOT_REPORTED = (("bootstrap_mcs", "showcase"), ("institutions", "full_recommendation"), ("supply_chain_risk", "valuation_npv"),
                 ("crisis_nowcast", "supply_chain_risk"), ("supply_chain_risk", "startup_scaleup"), ("valuation_npv", "startup_scaleup"))


def cover(workflows: list[str]) -> list[str]:
    """The fewest of these workflows whose answers contain all of them: a valuation already contains the forecast. Those in
    ``_NOT_REPORTED`` run by themselves when named."""
    def inside(w: str, other: str) -> bool:
        return w in provides(other) and (w, other) not in _NOT_REPORTED
    out = list(workflows)
    for w in sorted(workflows, key=lambda x: len(provides(x))):
        if any(inside(w, o) for o in out if o != w):
            out.remove(w)
    return out


def direct_workflow(question: str) -> str | None:
    """The one workflow that answers everything the question names, when a rule can decide it. None for no named
    workflow, several of them, all-sector resilience (its own rules decide) or advice for a business."""
    named = _runnable(question, named_workflows(question))
    if not named or _ADVICE.search(asks(question)) or wants_all_workflows(question):
        return None
    left = cover([w for w in named if w not in (*SIDE_EFFECTS, *HEAVY, *NEEDS_INPUT)]) or named
    return left[0] if len(left) == 1 and left[0] not in ("resilience_all", "capital_labour", "user_game", "supply_chain_risk") else None


def make_plan(question: str) -> dict[str, Any] | None:
    """A multi-workflow plan, or None when one skill is enough:
    {"mode": "all" | "combined", "run": [...], "requested": [...], "named": [...]}. Workflows that write shared state,
    need hundreds of model calls or need a business are never planned; the coverage contract names them."""
    named = named_workflows(question)
    own = ["user_game"] if "user_game" in named else []          # the question gives a game: it runs, and no other game in its place
    if own and named == own and not wants_all_workflows(question):
        return None
    plan = {"requested": requested_workflows(question), "named": named}

    def with_investment(run: list[str], general: bool) -> list[str]:
        if not _adds_investment(question, run, general):
            return run
        for k in ("requested", "named"):           # the question names the quantity, so its workflow is asked for by name
            plan[k] = list(dict.fromkeys([*plan[k], "variable_analysis"]))
        return list(dict.fromkeys([*run, "variable_analysis"]))
    if wants_all_workflows(question):
        run = with_investment([*COMBINABLE, *GENERAL, *own, *_runnable(question, ["stress_test"])], True)
        return {"mode": "all", "run": run, **plan}
    # in advice for a business a named figure is an input of the answer, not a second question
    allowed = [w for w in named if w in COMBINABLE] if _ADVICE.search(asks(question)) else named
    run = with_investment(cover([w for w in _runnable(question, allowed) if w not in (*SIDE_EFFECTS, *HEAVY, *NEEDS_INPUT)]), False)
    order = [*COMBINABLE, *run]
    return {"mode": "combined", "run": sorted(run, key=order.index), **plan} if len(run) >= 2 else None
