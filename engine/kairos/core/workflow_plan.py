"""Which workflows a question asks for, read deterministically, and which of them one answer can run.

The LLM router picks ONE skill. That is right for one question with one purpose; for "run every workflow" or for
"resilience AND capital–labour" it silently drops the rest. This module reads the requested capabilities from the
question itself, so that

  * several explicit purposes become a plan over existing, compatible workflows (``COMBINABLE``), and
  * whatever was asked for and did not run can be declared (core/coverage.py), whoever chose the skill.

Nothing here computes a result, and nothing with side effects is ever planned: a twin synchronisation or a news
refresh writes shared state, so in a general "run everything" it is declared as not executed.
"""
from __future__ import annotations

import re
from typing import Any

# existing workflows that can be run one after the other in a single answer
COMBINABLE = ("resilience_all", "capital_labour", "showcase")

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

# never part of a general "run everything": they write shared state or start a long training run
SIDE_EFFECTS = ("digital_twin", "twin_montecarlo", "news")
# not analyses a general request can mean: a discussion of earlier results, a description of sources, a user's own game
_NOT_ANALYSES = ("resilience_discussion", "data_sources", "user_game")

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
    ("cross_country", r"διάχυσ\w*\s+μεταξύ\s+(?:κλάδων\s+και\s+)?χωρών|cross[- ]country"),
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


def unsupported_requests(question: str, workflows: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Checks and quantities the question names that the application does not have."""
    q = asks(question)
    out = [k for k, rx in _UNSUPPORTED if rx.search(q)]
    if _BOOTSTRAP.search(q) and not _MC3.search(q) and "bootstrap_mcs" not in workflows:
        out.insert(sum(k in ("hc3_standard_errors", "leave_one_out") for k in out), "bootstrap_checks")
    if "capital_labour" in workflows and _INVESTMENT.search(q):
        out.append("investment_flows")
    return out


def requested_workflows(question: str) -> list[str]:
    """Workflows the question names explicitly, in registry order. High precision on purpose: an ordinary question
    names none, and then the chosen skill is the whole request."""
    from .router import SKILLS
    from .user_game import has_user_game
    if has_user_game(question):                    # the user's own game; its wording describes strategies, not requests
        return ["user_game"]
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
    if wants_all_workflows(question):
        found |= {s.id for s in SKILLS if s.id not in _NOT_ANALYSES}
    return [s.id for s in SKILLS if s.id in found]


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


def make_plan(question: str) -> dict[str, Any] | None:
    """A multi-workflow plan, or None when one skill is enough:
    {"mode": "all" | "combined", "run": [...], "requested": [...]}. Only COMBINABLE workflows are planned."""
    if requested_workflows(question) == ["user_game"]:
        return None
    requested = requested_workflows(question)
    if wants_all_workflows(question):
        return {"mode": "all", "run": list(COMBINABLE), "requested": requested}
    run = [w for w in COMBINABLE if w in requested]
    if len(run) >= 2:
        return {"mode": "combined", "run": run, "requested": requested}
    return None
