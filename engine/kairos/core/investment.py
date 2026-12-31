"""Annual real investment beside employment, hours worked or another variable: one analysis for each sector and each pair.

``capital_labour`` rests on the real capital STOCK. A question that names annual real investment asks for the flow, and the
application has it: ``variable_analysis`` relates the investment volume (Iq_GFCF, or Iq_<asset> when the question names one) to
persons employed (EMP), hours worked (H_EMP) or another variable of the workbooks. This module reads such a request, decides which
sectors it is about, runs the analyses, and writes the lines of the answer from their results.

  * one, several or all sectors  every one is analysed on its own, and so is every pair. No sector stands for another one, a sector
                                 without a result is listed with its reason, and the others stay in the answer
  * next to other workflows      they all run (workflow_plan.make_plan). ``capital_labour`` and this do not stand in for each other
  * no sector                    the existing question about the sector. "Which sectors", "sectors" and a request for every workflow mean all
  * "labour" and no measure of it, or a kind of asset without a series of its own: ``clarification``. Nothing is chosen for the user

Investment is in national currency. The correlation of levels, the Granger test and a trend of the EU mean would mostly compare the
size of currencies, so none of them is reported. What is reported does not depend on the currency: the trend growth of each country
(the measure and the period of ``capital_labour``) and its median, the correlation of growth rates, the elasticity within countries.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_LABOUR = (("EMP", re.compile(r"απασχόλησ\w*|εργαζόμεν\w*|εργατικ\w+\s+δυναμικ\w+|θέσ\w+\s+εργασίας|\bemployment\b|\bpersons\s+employed\b|\bwork\s*force\b|\bworkers\b|\bjobs\b", re.I)),
           ("H_EMP", re.compile(r"\bώρες\b|\bωρών\b|\bhours\b", re.I)))
_ANY_LABOUR = re.compile(r"\bεργασί\w+|\blabou?r\b", re.I)
# an asset named right after the investment: "επενδύσεις σε λογισμικό", "investment in machinery"
_IN = r"(?:επενδύσ\w+\s+σε|investment\w*\s+in)\s+(?:\w+\s+)?"
_ASSETS = {code: (re.compile(_IN + rf"(?:{words})", re.I), names) for code, words, names in (
    ("Iq_RD", r"έρευνα|r\s*&\s*d\b|research", ("έρευνα και ανάπτυξη", "R&D")),
    ("Iq_Soft_DB", r"λογισμικ|software", ("λογισμικό και βάσεις δεδομένων", "software and databases")),
    ("Iq_OMach", r"μηχανήματ|μηχανολογικ|machinery", ("μηχανήματα", "machinery")),
    ("Iq_IT", r"πληροφορικ|IT\s+equipment", ("εξοπλισμό πληροφορικής", "IT equipment")),
    ("Iq_TraEq", r"μεταφορικ|transport\s+equipment", ("μεταφορικό εξοπλισμό", "transport equipment")))}
# kinds of asset that are several series, or that are not told apart by these words
_OTHER_ASSET = re.compile(_IN + r"(?:ΤΠΕ\b|ICT\b|άυλ|intangib|τεχνολογ|technolog|εξοπλισμ|equipment|κτ[ίή]ρι|κατοικί|υποδομ|building|structure|dwelling|housing|infrastructure)", re.I)
_BUSINESS = re.compile(r"\bopportunit\w+|\bdecisions?\b|ευκαιρί\w+|απ[όο]φ[άα]σ\w+", re.I)
_UNREAD = re.compile(r"\b(?:κλάδ(?:οι|ους|ων)|[Ss]ectors)\s+[«\"(]?[A-ZΑ-Ω]\w?(?!\w)")      # "στους κλάδους Α και Ε" in Greek letters: named, and not read
_MANY = re.compile(r"\bκλάδ(?:οι|ους|ων)\b|\bτομ(?:είς|έων)\b|\bsectors\b|\bindustries\b", re.I)
_EACH = re.compile(r"\bανά\s+(?:κλάδο|τομέα)\b|\b(?:by|per)\s+(?:sector|industry)\b", re.I)      # all of them
_REAL = ("πραγματικές επενδύσεις", "real investment")
_NAMES = {"EMP": ("απασχόληση", "employment"), "H_EMP": ("ώρες εργασίας", "hours worked"), "VA_Q": ("πραγματική προστιθέμενη αξία", "real value added"),
          "GO_Q": ("πραγματική παραγωγή", "real gross output"), "II_Q": ("πραγματικές ενδιάμεσες εισροές", "real intermediate inputs"),
          "COMP": ("αμοιβές εργασίας σε τρέχουσες τιμές", "labour compensation in current prices"),
          "K_GFCF": ("απόθεμα κεφαλαίου σε τρέχουσες τιμές", "capital stock in current prices")}
OUTPUTS = {"EMP": "investment_employment", "H_EMP": "investment_hours", None: "investment_growth"}
ASKED = {"labour": ("η ερώτηση δεν λέει αν η σύγκριση είναι με την απασχόληση ή με τις ώρες εργασίας", "the question does not say whether the comparison is with employment or with hours worked"),
         "asset": ("το είδος παγίων που ζητήθηκε δεν αντιστοιχεί σε μία σειρά επενδύσεων", "the kind of asset asked for is not one investment series")}


# ------------------------------------------------------------------ the request
def read(question: str) -> dict[str, Any] | None:
    """{"investment": code, "labour": [codes the question names], "missing": what has to be asked}, or None when it does not ask for
    annual real investment."""
    from .workflow_plan import asks, names_real_investment
    q = asks(question)
    code = _code(q)                # "Iq_GFCF and EMP in sectors F and M". For one sector a request by code stays the analysis it was
    if not names_real_investment(question) and not (code and scope(question) == "many"):
        return None
    labour = [v for v, rx in _LABOUR if rx.search(q)]
    asset = code or next((c for c, (rx, _) in _ASSETS.items() if rx.search(q)), None)
    missing = "asset" if not asset and _OTHER_ASSET.search(q) else "labour" if not labour and _ANY_LABOUR.search(q) else None
    return {"investment": asset or "Iq_GFCF", "labour": labour, "missing": missing}


def _code(text: str) -> str | None:
    """The one investment volume that the text names by its code."""
    from ..data.variables import list_variables
    named = {t.upper() for t in re.findall(r"\bIq_\w+", text, re.I)}
    known = [c for codes in list_variables().values() for c in codes if c.upper() in named] if len(named) == 1 else []
    return known[0] if known else None


def alone(question: str) -> bool:
    """A question about annual real investment that names no other workflow: a rule decides, not a model's guess."""
    from .workflow_plan import is_advice, named_workflows
    return bool(read(question)) and not set(named_workflows(question)) - {"variable_analysis"} and not is_advice(question) and not _BUSINESS.search(question)


def measures(question: str, request: dict[str, Any]) -> list[str | None]:
    """What investment is paired with: the measures of labour, else the other variables of a question about investment only (in a larger
    request they may belong to another workflow). [None]: with nothing, so its own growth is reported."""
    if request["labour"]:
        return request["labour"]
    from ..data.variables import extract_variable_codes
    others = [c for c in extract_variable_codes(question, max_vars=99) if not c.startswith(("I_", "Iq_"))] if alone(question) else []
    return others or [None]


def sectors(question: str) -> list[str]:
    """The sectors the question names, by code or by word, in its order, without reading "capital" or "software" as one."""
    from .capital_labour import parse_request
    from .nace import SECTIONS
    from .sector_request import _scan, normalise_dashes, parse_sector_mentions
    question = _EACH.sub(" ", question)           # "per industry" is not manufacturing
    codes = parse_sector_mentions(question)["sectors"]
    for a, b in _RANGE.findall(question):         # "sectors C to F": those between them too
        between = [s for s in SECTIONS if a <= s <= b]
        codes = [*codes[:codes.index(a)], *between, *(s for s in codes[codes.index(a):] if s not in between)] if a in codes and between else codes
    words = _in_words(question)
    if codes:                                     # "στον κλάδο C και στις κατασκευές": a word counts only in one list with the codes
        text = normalise_dashes(question)
        at = {k: s["code"] for s in _scan(text) if s["code"] in codes for k in (s["start"], s["end"])}
        beside = [w for a, b, w in words if any(_IN_LIST.match(text[min(b, k):max(a, k)]) for k in at if k <= a or k >= b)]
        return [*codes, *(w for w in beside if w[0] not in {c[0] for c in codes})]
    # the words of the router are English for the sections. With two sectors in Greek words, none may be left out in silence; a single
    # word that only the resolver knows is applied, and confirmed in the answer, by core/conversation.py
    found = parse_request(question)["sectors"]
    if len(found) > 1 and "C" in found and not re.search(r"manufactur|factor(?:y|ies)\b", question, re.I):
        found.remove("C")                         # "the construction industry" is one sector
    named = list(dict.fromkeys(w for _, _, w in words))
    return [*named, *(s for s in found if s[0] not in {w[0] for w in named})] if len(named) > 1 else found


_RANGE = re.compile(r"\b(?:κλάδ\w+|[Ss]ectors)\s+([A-S])\s+(?:to|through|έως|ως|μέχρι)\s+(?:και\s+)?([A-S])\b")
_IN_LIST = re.compile(r"^[\s,/]*(?:(?:και|and|or|ή|καθώς\s+και)\b)?\s*(?:(?:in|the|σε|στ\w{1,3}|τ\w{1,3}|η|οι|ο|το|κλάδ\w+|sectors?)\s+){0,3}$", re.I)
_BEFORE_NAME = re.compile(r"(?:^|\b(?:in|of|for|across|between|versus|vs\.?|with|to|than|compar\w+|the|and|or|σε|στ\w{1,3}|τ\w{1,3}|για|και|ή|με|από|έναντι|σ[ύυ]γκρ\w+)\s+|[,;:/(«\"–—]\s*)$", re.I)
# words of core/sector_resolver.py that name something else in a question about investment and labour
_NO_SECTOR = {"industry", "training", "research", "school", "university", "apps", "property", "power", "internet", "media", "engineering", "gas"}
_NOT_AFTER = re.compile(r"\s*(?:cris[ie]s|shocks?|prices?|costs?|war|polic|level|κρ[ίι]σ|σοκ|τιμ[έήώ]|κ[όο]στ|πολιτικ|επ[ίι]πεδ|π[όο]λεμ)", re.I)      # "the energy crisis" is not the sector


def _in_words(question: str, role: str = "requested") -> list[tuple[int, int, str]]:
    """(start, end, sector) of every sector named by a word that core/sector_resolver.py knows, in the order of the text."""
    from .scenario import mask
    from .sector_request import normalise_dashes, role_at
    from .sector_resolver import _PHRASES, _SYN, _norm
    raw = mask(normalise_dashes(question))
    for rx in (*(rx for rx, _ in _ASSETS.values()), _OTHER_ASSET):      # "investment in software" names an asset
        raw = rx.sub(lambda m: " " * len(m.group()), raw)
    flat = "".join(c if len(c) == 1 else " " for c in map(_norm, raw))      # one character for each, so that positions hold
    out = []
    for ph in _PHRASES:                                                # the longest first: "food manufacturing" is not "manufacturing" too
        if ph in _NO_SECTOR:
            continue
        greek = bool(re.search(r"[^\x00-\x7f]", ph))
        stem = re.sub(r"(?:[αο]σ?|εσ|η)$", "", ph) if greek and len(ph) > 6 else ph      # τουρισμός, τουρισμό, τουρισμού
        tail = r"\w{0,3}" if greek else ""
        for m in re.finditer(rf"(?<!\w){re.escape(stem)}{tail}(?!\w)", flat):
            flat = flat[:m.start()] + " " * len(m.group()) + flat[m.end():]
            if _NOT_AFTER.match(raw, m.end()):
                continue
            if (role != "requested" or _BEFORE_NAME.search(raw[:m.start()])) and role_at(raw, m.start(), m.end()) == role:
                out.append((m.start(), m.end(), _SYN[ph][1] or _SYN[ph][0]))
    return sorted(out)


def scope(question: str) -> str:
    """"one", "many" or "none" (nothing says which sector, so it has to be asked)."""
    from .router import _asks_which_sector
    from .sector_request import parse_constraints
    c, named = parse_constraints(question), sectors(question)
    if c["unsupported"] or len(named) > 1 or c["all_sectors"]:
        return "many"
    if named:
        return "one"
    if _UNREAD.search(question) and not (c["excluded_sectors"] or c["forbid_single_sector"]):
        return "none"
    return "many" if c["excluded_sectors"] or c["forbid_single_sector"] or _MANY.search(question) or _EACH.search(question) or _asks_which_sector(question) else "none"


def named(question: str) -> list[str]:
    """The sectors the question names. Those it rules out are not among them, and a request for every sector names none."""
    from .sector_request import parse_constraints
    c = parse_constraints(question)
    return [] if c["all_sectors"] and not c["requested_sectors"] else [s for s in sectors(question) if s not in c["excluded_sectors"]]


def every(question: str) -> list[str]:
    """All the sections, without those the question rules out by code or by word."""
    from .sector_request import expand_all, parse_constraints
    return expand_all([*parse_constraints(question)["excluded_sectors"], *(w for _, _, w in _in_words(question, "excluded"))])


def requested(question: str) -> list[str]:
    """Every sector the question is about, in its order: those it names, or all it means. [] when it has to be asked."""
    return named(question) or (every(question) if scope(question) == "many" else [])


_ALL_REPLY = re.compile(r"^(?:για\s+|σε\s+|for\s+|in\s+)?(?:όλ(?:οι|ους|α)|all)(?:\s+(?:τους|οι|the|of\s+them|them))?(?:\s+(?:κλάδ\w+|τομ\w+|sectors?))?[.!]?$", re.I)


def with_reply(question: str, reply: str) -> tuple[str, list[str]] | None:
    """The question completed with the sectors of the user's answer to "which sector?", and those sectors, when the answer names several
    or all of them. None for one sector, which the conversation keeps by itself (core/conversation.py), and for other questions."""
    from .sector_request import parse_constraints
    from .text_qa import question_language
    if read(question) is None or parse_constraints(f"κλάδοι: {reply}")["unsupported"]:
        return None
    several = named(f"κλάδοι: {reply}")
    several = several if len(several) > 1 else every(reply) if _ALL_REPLY.match(reply.strip()) or scope(reply) == "many" and not several else []
    if not several:
        return None
    return f"{question.rstrip()} {'Κλάδοι' if question_language(question) == 'el' else 'Sectors'}: {', '.join(several)}.", several


def unseen(question: str, analysed: list[str]) -> list[str] | None:
    """These sectors, when the codes of the question alone do not give them (a sector named or ruled out in words): the coverage
    contract reads codes, so it is told. None when it reads the same."""
    from .sector_request import expand_all, parse_constraints
    c = parse_constraints(question)
    return None if list(analysed) == (c["requested_sectors"] or expand_all(c["excluded_sectors"])) else list(analysed)


def clarification(question: str, el: bool) -> str:
    """The question back, for what ``read`` reports as missing. The user sends the whole question again, so it also mentions the sector."""
    where = "" if sectors(question) else " και τον κλάδο" if el else " and the sector"
    if (read(question) or {}).get("missing") == "asset":
        kinds = ", ".join(names[0 if el else 1] for _, names in _ASSETS.values())
        return (f"Για το είδος παγίων που ζητάς δεν υπάρχει μία σειρά ετήσιων πραγματικών επενδύσεων. Μπορώ να αναλύσω το σύνολο ή χωριστά: {kinds}. "
                f"Ποιο από αυτά θέλεις; Στείλε ξανά την ερώτηση με το είδος{where}." if el else
                f"There is no single series of annual real investment for the kind of asset you ask about. I can analyse the total, or separately: {kinds}. "
                f"Which one do you want? Please send the question again with the kind of asset{where}.")
    return (f"Με ποιο μέγεθος να συσχετίσω τις ετήσιες πραγματικές επενδύσεις: την απασχόληση (άτομα), τις ώρες εργασίας ή και τα δύο; Δεν διαλέγω στη θέση σου. "
            f"Στείλε ξανά την ερώτηση με το μέγεθος{where}, π.χ. «κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στον κλάδο F»." if el else
            f"What should annual real investment be compared with: employment (persons), hours worked, or both? I will not pick one for you. "
            f"Please send the question again with the measure{where}, e.g. \"co-movement of real investment, employment and hours worked in sector F\".")


# ------------------------------------------------------------------ the analyses
def _trends(frames: list[Any]) -> dict[str, tuple[float, ...]]:
    """{country: trend growth of each series}, over the years of the common period in which all of them are observed and positive."""
    from . import capital_labour as CL
    m = frames[0].rename(columns={"value": "v0"})
    for i, f in enumerate(frames[1:], 1):
        m = m.merge(f.rename(columns={"value": f"v{i}"}), on=["country", "year"])
    cols = [f"v{i}" for i in range(len(frames))]
    m = m[m["year"].between(*CL.DEFAULT_PERIOD) & (m[cols] > 0).all(axis=1)]
    return {c: tuple(CL._trend(g["year"].to_numpy(float), g[v].to_numpy(float)) for v in cols) for c, g in m.groupby("country") if len(g) >= CL.MIN_YEARS}


def _median(xs: list[float]) -> float | None:
    from . import capital_labour as CL
    return round(CL._median(xs), 5) if len(xs) >= CL.MIN_COUNTRIES else None


def _analyse(investment: str, measure: str | None, sector: str) -> dict[str, Any]:
    from . import var_analysis as VA
    # the elasticity is that of the first with respect to the second: of investment for labour, of the other variable otherwise
    codes = [investment] if measure is None else [investment, measure] if measure in OUTPUTS else [measure, investment]
    out: dict[str, Any] = {}
    if measure is not None:
        r = VA.analyze_variables(codes, sector=sector)
        if r.get("error"):
            return {"error": r["error"]}
        out = {k: r.get(k) for k in ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2", "n_obs", "n_loglog", "n_countries", "years")}
        if out["growth_correlation"] is None and out["fe_loglog_elasticity"] is None:
            return {"error": "too few positive observations for an estimate"}
    frames = [VA.load_variable(c, sector) for c in codes]
    if any(f is None or f.empty for f in frames):
        return out or {"error": f"variable '{codes[0]}' not found for sector {sector}"}
    rates = _trends(frames)
    if measure is not None:
        i = codes.index(investment)
        return {**out, "investment_trend": _median([t[i] for t in rates.values()]), "measure_trend": _median([t[1 - i] for t in rates.values()]), "n_countries_trend": len(rates)}
    trend = _median([t[0] for t in rates.values()])
    if trend is None:
        return {"error": "too few countries with enough positive observations for a trend"}
    order = sorted(rates, key=lambda c: rates[c][0])
    return {"investment_trend": trend, "n_countries_trend": len(rates), "lowest": order[0], "lowest_trend": round(rates[order[0]][0], 5), "highest": order[-1],
            "highest_trend": round(rates[order[-1]][0], 5), "by_country": {c: round(rates[c][0], 5) for c in reversed(order)}}


def run(investment: str, wanted: list[str | None], codes: list[str], on_progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """One analysis for each sector and each measure. One that fails is recorded with its reason and never stops the others.
    ``on_progress(done, total, name)`` is called before each sector and may raise to stop the run."""
    from .capital_labour import DEFAULT_PERIOD
    from .obs import fields, get_logger
    from .resilience_all import resolve_requested
    asked, unsupported = resolve_requested(codes)
    rows: list[dict[str, Any]] = []
    for n, sector in enumerate(asked):
        if on_progress:
            on_progress(n, len(asked), f"sector {sector}")
        for m in wanted:
            if sector in unsupported:
                r = {"error": "the code is not one of the sections or sub-sector bands of the application"}
            else:
                try:
                    r = _analyse(investment, m, sector)
                except Exception as e:  # noqa: BLE001 - reported for this sector and pair
                    get_logger("investment").exception("investment analysis failed", extra=fields(sector=sector, measure=m or "none", error_type=type(e).__name__))
                    r = {"error": f"the analysis stopped with an error ({type(e).__name__})"}
            rows.append({"sector": sector, "output": OUTPUTS.get(m) or f"investment_{str(m).lower()}", "measure": m, **r})
    done = [s for s in asked if any(r["sector"] == s and "error" not in r for r in rows)]
    failed = [{"sector": s, "reason": next(r["error"] for r in rows if r["sector"] == s)} for s in asked if s not in done]
    return {"mode": "investment", "status": "complete" if len(done) == len(asked) and not any("error" in r for r in rows) else "partial" if done else "failed",
            "investment": investment, "trend_period": list(DEFAULT_PERIOD), "requested_sectors": asked, "completed_sectors": done, "failed_sectors": failed, "analyses": rows,
            **({} if done else {"error": failed[0]["reason"]})}


# ------------------------------------------------------------------ the results, for the contract and the request plan
def result_of(part: dict[str, Any] | None) -> dict[str, Any]:
    """The investment analyses of a finished ``variable_analysis``, or {} when it was about other variables."""
    va = (part or {}).get("var_analysis") or {}
    return va if va.get("mode") == "investment" else {}


def several(va: dict[str, Any]) -> bool:
    return len(va["requested_sectors"]) > 1


def key(r: dict[str, Any], va: dict[str, Any]) -> str:
    """The id of one output: the pair, and the sector when there are several."""
    return f"{r['output']} [{r['sector']}]" if several(va) else r["output"]


def name(r: dict[str, Any], el: bool) -> str:
    i, m = 0 if el else 1, r["measure"]
    if m is None:
        return _REAL[i]
    if m not in _NAMES:
        from ..data.variables import describe_variable
        other = f"{describe_variable(m)} ({m})"
    else:
        other = _NAMES[m][i]
    return (" και " if el else " and ").join([_REAL[i], other] if m in OUTPUTS else [other, _REAL[i]])


def label(r: dict[str, Any], va: dict[str, Any], el: bool) -> str:
    return name(r, el) + (f", {'κλάδος' if el else 'sector'} {r['sector']}" if several(va) else "")


def failures(part: dict[str, Any], el: bool) -> list[tuple[str, str, str]]:
    """(id, label, the module's reason) for each sector without any result, and for each pair without one beside others that have it."""
    va = result_of(part)
    if not va:
        return []
    gone = {f["sector"]: f["reason"] for f in va["failed_sectors"]}
    out = [(s, f"{'πραγματικές επενδύσεις' if el else 'real investment'}, {'κλάδος' if el else 'sector'} {s}", why) for s, why in gone.items()]
    return out + [(f"{r['sector']}, {r['output']}" if several(va) else r["output"], label(r, va, el), r["error"]) for r in va["analyses"] if "error" in r and r["sector"] not in gone]


def values(r: dict[str, Any]) -> dict[str, Any]:
    """What the answer reports for one analysis, copied from its result."""
    return {k: v for k, v in r.items() if k not in ("output", "measure", "by_country", "error")}


# ------------------------------------------------------------------ the text
def line(r: dict[str, Any], va: dict[str, Any], el: bool) -> str:
    """The line of one analysis. The request plan looks for these very words in the answer (request_plan.py)."""
    from . import nace
    from .greek_text import _g, country, num, sector_name
    from ..data.loader import _EUROSTAT2_TO_ISO3
    g = _g if el else (lambda x: f"{100 * x:+.2f}%")
    n = num if el else (lambda x: "n/a" if x is None else str(x))
    many = several(va)
    head = (f"κλάδος {r['sector']} ({sector_name(r['sector'])}), " if el else f"sector {nace.describe(r['sector'])}, ") if many else ""
    if r["measure"] is None:
        who = (lambda c: country(_EUROSTAT2_TO_ISO3.get(c, c))) if el else str
        return (f"{head}{name(r, True)}: ρυθμός τάσης {g(r['investment_trend'])} ({r['n_countries_trend']} χώρες), από {g(r['lowest_trend'])} ({who(r['lowest'])}) έως {g(r['highest_trend'])} ({who(r['highest'])})" if el else
                f"{head}{name(r, False)}: trend growth {g(r['investment_trend'])} ({r['n_countries_trend']} countries), from {g(r['lowest_trend'])} ({who(r['lowest'])}) to {g(r['highest_trend'])} ({who(r['highest'])})")
    trends = ""
    if r.get("investment_trend") is not None:
        a, b = (r["investment_trend"], r["measure_trend"]) if r["measure"] in OUTPUTS else (r["measure_trend"], r["investment_trend"])
        trends = f"ρυθμοί τάσης {g(a)} και {g(b)} ({r['n_countries_trend']} χώρες)· " if el else f"trend growth {g(a)} and {g(b)} ({r['n_countries_trend']} countries); "
    used = r.get("n_loglog")                      # a logarithm needs positive values
    size = f"n={r['n_obs']}" + ("" if used in (None, r["n_obs"]) else f", {'ελαστικότητα με' if el else 'elasticity with'} n={used}")
    years = str(r["years"]).replace("-", "–")
    return (f"{head}{name(r, True)}: {trends}συσχέτιση {n(r['growth_correlation'])}· ελαστικότητα {n(r['fe_loglog_elasticity'])} με R² {n(r['fe_within_r2'])} ({years}, {size}, {r['n_countries']} χώρες)" if el else
            f"{head}{name(r, False)}: {trends}correlation {n(r['growth_correlation'])}; elasticity {n(r['fe_loglog_elasticity'])} with R² {n(r['fe_within_r2'])} ({years}, {size}, {r['n_countries']} countries)")


_DIRECTIONS = (("capital_up_labour_down", "επενδύσεις πάνω και {} κάτω", "investment up and {} down"), ("capital_up_labour_up", "και τα δύο πάνω", "both up"),
               ("capital_down_labour_down", "και τα δύο κάτω", "both down"), ("capital_down_labour_up", "επενδύσεις κάτω και {} πάνω", "investment down and {} up"),
               ("indeterminate", "χωρίς σαφή κατεύθυνση", "no clear direction"))


def _directions(rows: list[dict[str, Any]], measure: str, el: bool) -> str:
    """The sectors by the direction of the two median trends, with the tolerance of ``capital_labour``."""
    from .capital_labour import classify
    by: dict[str, list[str]] = {}
    for r in rows:
        if r["measure"] == measure:
            by.setdefault(classify(r.get("investment_trend"), r.get("measure_trend")), []).append(r["sector"])
    what = _NAMES[measure][0 if el else 1]
    bits = [f"{(a if el else b).format(what)} ({', '.join(by[k])})" for k, a, b in _DIRECTIONS if k in by]
    return (f"Κατεύθυνση των ρυθμών τάσης για επενδύσεις και {what}: " if el else f"Direction of the trend growth of investment and {what}: ") + ("· " if el else "; ").join(bits) + "."


def text(va: dict[str, Any], el: bool) -> str:
    from . import nace
    from .greek_text import sector_name
    rows = [r for r in va["analyses"] if "error" not in r]
    many, secs = several(va), va["completed_sectors"]
    paired = any(r["measure"] is not None for r in rows)
    code = va["investment"]
    asset = "" if code == "Iq_GFCF" else f" {'σε' if el else 'in'} {_ASSETS[code][1][0 if el else 1]}" if code in _ASSETS else f" ({code})"
    p0, p1 = va["trend_period"]
    measured = [m for m in OUTPUTS if m and any(r["measure"] == m for r in rows)]
    # in the order of the pairs, so that the sectors of one pair stand together
    ordered = [r for o in dict.fromkeys(r["output"] for r in rows) for r in rows if r["output"] == o]
    sizes = sorted({r.get("n_countries") or r["n_countries_trend"] for r in rows})
    if el:
        L = [f"Ετήσιες πραγματικές επενδύσεις{asset} " + (f"σε {len(secs)} κλάδους" if len(secs) > 1 else f"στον κλάδο {secs[0]} ({sector_name(secs[0])})")
             + ", EU KLEMS. Είναι η ροή κάθε έτους σε όγκο, όχι το απόθεμα κεφαλαίου." + (" Κάθε κλάδος και κάθε ζεύγος αναλύθηκε χωριστά." if many and paired else " Κάθε κλάδος αναλύθηκε χωριστά." if many else ""),
             f"Ρυθμός τάσης: ετήσιος, {p0}–{p1}, διάμεσος των χωρών." + (" Συσχέτιση: των ετήσιων ρυθμών μεταβολής. Ελαστικότητα: του πρώτου μεγέθους ως προς το δεύτερο, μέσα στην ίδια χώρα." if paired else ""),
             *[f"• {line(r, va, True)}." for r in ordered], *([_directions(rows, m, True) for m in measured] if many else [])]
        if paired:
            L.append("Οι ρυθμοί κάθε ζεύγους αφορούν τις χώρες και τα έτη με τιμές και για τα δύο μεγέθη. Γι’ αυτό μπορεί να διαφέρουν από τον ρυθμό του ίδιου μεγέθους σε άλλη ροή.")
        if many and len(sizes) > 1:
            L.append(f"Το δείγμα διαφέρει ανά κλάδο, από {sizes[0]} έως {sizes[-1]} χώρες, άρα οι κλάδοι δεν συγκρίνονται στο ίδιο σύνολο χωρών.")
        L += ["Οι σειρές είναι παρατηρούμενα στοιχεία. " + ("Συσχετίσεις και ελαστικότητες είναι διερευνητικές εκτιμήσεις." if paired else "Ο ρυθμός τάσης είναι περιγραφικός."),
              ("Δεν δίνονται συσχέτιση επιπέδων, έλεγχος Granger και κοινή ευρωπαϊκή τάση" if paired else "Δεν δίνεται κοινή ευρωπαϊκή τάση") + ", γιατί οι επενδύσεις είναι σε εθνικό νόμισμα."
              + (" Τα μεγέθη περιγράφουν κοινή κίνηση, όχι αιτία, υποκατάσταση ή αυτοματοποίηση." if paired else "")]
    else:
        L = [f"Annual real investment{asset} in " + (f"{len(secs)} sectors" if len(secs) > 1 else f"sector {nace.describe(secs[0])}")
             + ", EU KLEMS. It is the flow of each year in volume, not the capital stock." + (" Every sector and every pair was analysed separately." if many and paired else " Every sector was analysed separately." if many else ""),
             f"Trend growth: per year, {p0}–{p1}, median across countries." + (" Correlation: of the annual growth rates. Elasticity: of the first quantity with respect to the second, within countries." if paired else ""),
             *[f"• {line(r, va, False)}." for r in ordered], *([_directions(rows, m, False) for m in measured] if many else [])]
        if paired:
            L.append("The rates of a pair cover the countries and years with values of both quantities. They can differ from the rate of the same quantity in another workflow.")
        if many and len(sizes) > 1:
            L.append(f"The sample differs by sector, from {sizes[0]} to {sizes[-1]} countries, so the sectors are not compared on the same set of countries.")
        L += ["The series are observed data. " + ("Correlations and elasticities are exploratory estimates." if paired else "The trend growth is descriptive."),
              ("The correlation of levels, the Granger test and a common European trend are" if paired else "A common European trend is") + " not given, because investment is in national currency."
              + (" These figures describe co-movement, not a cause, substitution or automation." if paired else "")]
    return "\n".join(L)


def table(va: dict[str, Any], el: bool) -> Any:
    """One row for each analysis; for the growth of one sector, one row for each country."""
    import pandas as pd
    from .resilience_all import sector_name
    rows = [r for r in va["analyses"] if "error" not in r]
    if not several(va) and rows and rows[0].get("by_country"):
        return pd.DataFrame([{"country": c, "investment_trend": t} for c, t in rows[0]["by_country"].items()])
    return pd.DataFrame([{"sector": r["sector"], "name": sector_name(r["sector"]), "pair": name(r, el), **{k: v for k, v in values(r).items() if k != "sector"}} for r in rows])


def public(va: dict[str, Any]) -> dict[str, Any]:
    """The structured result as the API returns it."""
    from ..data.variables import describe_variable
    from .coverage import public_message
    asset = _ASSETS.get(va["investment"])
    return {**{k: va[k] for k in ("status", "trend_period", "requested_sectors", "completed_sectors")}, "variable": va["investment"],
            "description": f"investment volume — {asset[1][1]}" if asset else describe_variable(va["investment"]),
            "failed_sectors": [{**f, "reason": public_message(f["reason"])} for f in va["failed_sectors"]],
            "results": [{"output": r["output"], "measure": r["measure"], **({"error": public_message(r["error"]), "sector": r["sector"]} if "error" in r else values(r))}
                        for r in va["analyses"]]}
