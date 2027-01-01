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

There is one calculation: ``var_analysis.analyze_variables`` for one sector, called once for each cell. This module adds no statistic. It
copies what does not depend on the currency: for a pair the correlation of annual growth rates and the elasticity within countries with
its R², for investment alone the growth rate of each country. Investment is in national currency, so the correlation of levels, the
Granger test and the trend of the EU mean, which would mostly compare the size of currencies, are not reported, and the answer says so.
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
# the name, in English, and in Greek after "of" and after "with respect to"
_REAL = ("πραγματικές επενδύσεις", "real investment", "των επενδύσεων", "τις επενδύσεις")
_NAMES = {"EMP": ("απασχόληση", "employment", "της απασχόλησης", "την απασχόληση"), "H_EMP": ("ώρες εργασίας", "hours worked", "των ωρών εργασίας", "τις ώρες εργασίας"),
          "VA_Q": ("πραγματική προστιθέμενη αξία", "real value added", "της πραγματικής προστιθέμενης αξίας", "την πραγματική προστιθέμενη αξία"),
          "GO_Q": ("πραγματική παραγωγή", "real gross output", "της πραγματικής παραγωγής", "την πραγματική παραγωγή"),
          "II_Q": ("πραγματικές ενδιάμεσες εισροές", "real intermediate inputs", "των πραγματικών ενδιάμεσων εισροών", "τις πραγματικές ενδιάμεσες εισροές"),
          "COMP": ("αμοιβές εργασίας σε τρέχουσες τιμές", "labour compensation in current prices", "των αμοιβών εργασίας", "τις αμοιβές εργασίας"),
          "K_GFCF": ("απόθεμα κεφαλαίου σε τρέχουσες τιμές", "capital stock in current prices", "του αποθέματος κεφαλαίου", "το απόθεμα κεφαλαίου")}
# what each figure is, and how ``analyze_variables`` computes it
PAIR = ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2")
METHOD = {"growth_correlation": "Pearson correlation of annual growth rates. Each rate is computed inside one country, and the rates of all countries of this one sector enter it. No levels and no sectors are pooled",
          "fe_loglog_elasticity": "least squares on logarithms with country fixed effects, first variable on the second",
          "fe_within_r2": "share of the variation within countries that the same regression explains",
          "cagr": "compound annual growth rate of each country on its own, first to last year"}
_STAT_UNITS = {"growth_correlation": "no unit, -1 to 1", "fe_loglog_elasticity": "% change of the first variable for a 1% change of the second", "fe_within_r2": "share, 0 to 1",
               "cagr": "growth per year, as a fraction"}
OUTPUTS = {"EMP": "investment_employment", "H_EMP": "investment_hours", None: "investment_growth"}
ASKED = {"labour": ("η ερώτηση δεν λέει αν η σύγκριση είναι με την απασχόληση ή με τις ώρες εργασίας", "the question does not say whether the comparison is with employment or with hours worked"),
         "asset": ("το είδος παγίων που ζητήθηκε δεν αντιστοιχεί σε μία σειρά επενδύσεων", "the kind of asset asked for is not one investment series")}
# asked for by name, and not reported for a series in national currency: (item, words, label, reason)
_MOVED = r"(?:αυξ[ήάα]\w+|αύξησ\w+|μει[ώω]\w+|μείωσ\w+|υποχ[ώω]ρ\w+|τάσ(?:η|ης|εις)|ros[ei]\w*|rising|grew|fell|fall\w*|declin\w+|increas\w+|decreas\w+|trends?)"
_NOT_GIVEN = (
    ("sector_growth_of_investment", re.compile(rf"\b{_MOVED}\b[^.;!?\n]{{0,60}}\b(?:επενδύσ|invest)|\b(?:επενδύσ|invest)\w*[^.;!?\n]{{0,60}}\b{_MOVED}\b", re.I),
     ("αύξηση ή μείωση των πραγματικών επενδύσεων ενός ολόκληρου κλάδου", "rise or fall of real investment of a whole sector"),
     ("η ροή δίνει ρυθμούς ανά χώρα, όχι έναν ρυθμό για ολόκληρο κλάδο· ο μέσος όρος των χωρών θα ένωνε εθνικά νομίσματα",
      "the workflow gives rates by country, not one rate for a whole sector; a mean of the countries would pool national currencies")),
    ("granger_test_of_investment", re.compile(r"granger", re.I), ("έλεγχος Granger για πραγματικές επενδύσεις", "Granger test for real investment"),
     ("στηρίζεται σε μέσο όρο χωρών, που θα ένωνε εθνικά νομίσματα", "it rests on a mean of countries, which would pool national currencies")),
    ("level_correlation_of_investment", re.compile(r"συσχέτισ\w+\s+(?:των\s+)?επιπέδων|(?:correlation\s+(?:of|in)\s+levels|level\s+correlation)", re.I),
     ("συσχέτιση επιπέδων για πραγματικές επενδύσεις", "correlation of levels for real investment"), ("θα ένωνε επίπεδα σε εθνικά νομίσματα", "it would pool levels in national currencies")))


# ------------------------------------------------------------------ the request
def read(question: str) -> dict[str, Any] | None:
    """{"investment": code, "labour": [codes the question names], "missing": what has to be asked}, or None when it does not ask for
    annual real investment."""
    from .workflow_plan import asks, names_real_investment
    q = asks(question)
    code = _code(q)                               # "Iq_GFCF and EMP in sectors F and M"
    if not names_real_investment(question) and not code:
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


def variables(question: str, request: dict[str, Any]) -> list[list[str]]:
    """What ``analyze_variables`` is asked in each sector: investment with each measure of labour, else with the other variables of a
    question about investment only (in a larger request they may belong to another workflow), else alone. The elasticity is that of the
    first variable with respect to the second, so the order is the one the application already had for the same words or codes."""
    i = request["investment"]
    if request["labour"]:
        return [[i, v] for v in request["labour"]]
    from ..data.variables import extract_variable_codes
    found = extract_variable_codes(question, max_vars=99) if alone(question) else []
    others = [c for c in found if not c.startswith(("I_", "Iq_"))]
    return [[i, c] if i in found and found.index(i) < found.index(c) else [c, i] for c in others] or [[i]]


def not_given(question: str, el: bool) -> list[tuple[str, str, str]]:
    """(item, label, reason) for what the question asks of real investment by name and the answer leaves out because of the currencies."""
    from .workflow_plan import asks
    q, k = asks(question), 0 if el else 1
    return [(item, label_[k], why[k]) for item, rx, label_, why in _NOT_GIVEN if rx.search(q)]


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
def _analyse(codes: list[str], sector: str) -> dict[str, Any]:
    """One cell: the single-sector analysis of the application, and what this answer copies from it."""
    from .var_analysis import analyze_variables
    r = analyze_variables(codes, sector=sector)
    if r.get("error"):
        return {"error": r["error"]}
    out = {k: r.get(k) for k in ((*PAIR, "n_obs", "n_countries", "years") if len(codes) == 2 else ("cagr_top5", "cagr_bottom5", "n_countries", "years"))}
    if all(out[k] is None for k in PAIR[:2]) if len(codes) == 2 else not out["cagr_top5"]:
        return {"error": "too few positive observations for an estimate"}
    counts = {"country_years": r["n_obs"], "elasticity": r["n_loglog"]} if len(codes) == 2 else {}
    figures = PAIR if len(codes) == 2 else ("cagr",)
    return {**out, "period": [int(y) for y in r["years"].split("-")], "observations": {**counts, "countries": r["n_countries"]}, "method": {k: METHOD[k] for k in figures},
            "units": {**{c: unit(c) for c in codes}, **{k: _STAT_UNITS[k] for k in figures}}}


def unit(code: str) -> str:
    """The unit of a series of the EU KLEMS workbooks (docs/integrated_request.md says how it was checked)."""
    if code.startswith("H_"):
        return "thousand hours"
    if code.startswith("EMP"):
        return "thousand persons"
    if code.startswith("Ip_") or code.endswith("_PI"):
        return "price index, 2020 = 100"
    volume = code.startswith(("Iq_", "Kq_")) or code.endswith("_Q")
    return "million units of national currency, " + ("chain-linked volume, reference year 2020" if volume else "previous year's prices" if "pyp" in code.lower() else "current prices")


def run(investment: str, wanted: list[list[str]], codes: list[str], on_progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """One analysis for each sector and each list of variables. One that fails is recorded with its reason and never stops the others.
    ``on_progress(done, total, name)`` is called before each sector and may raise to stop the run."""
    from .obs import fields, get_logger
    from .resilience_all import resolve_requested
    asked, unsupported = resolve_requested(codes)
    rows: list[dict[str, Any]] = []
    for n, sector in enumerate(asked):
        if on_progress:
            on_progress(n, len(asked), f"sector {sector}")
        for vs in wanted:
            r: dict[str, Any]
            if sector in unsupported:
                r = {"error": "the code is not one of the sections or sub-sector bands of the application", "reason_code": "CLARIFICATION_REQUIRED"}
            else:
                try:
                    r = _analyse(vs, sector)
                except Exception as e:  # noqa: BLE001 - reported for this cell
                    get_logger("investment").exception("investment analysis failed", extra=fields(sector=sector, variables=" ".join(vs), error_type=type(e).__name__))
                    r = {"error": f"the analysis stopped with an error ({type(e).__name__})"}
            measure = next((v for v in vs if v != investment), None)
            rows.append({"sector": sector, "output": OUTPUTS.get(measure) or f"investment_{str(measure).lower()}", "measure": measure, "variables": list(vs), **r})
    done = [s for s in asked if any(r["sector"] == s and "error" not in r for r in rows)]
    return {"mode": "investment", "status": "complete" if not any("error" in r for r in rows) else "partial" if done else "failed",
            "investment": investment, "requested_sectors": asked, "completed_sectors": done, "failed_sectors": [s for s in asked if s not in done], "analyses": rows,
            **({} if done else {"error": rows[0]["error"]})}


# ------------------------------------------------------------------ the results, for the contract and the request plan
def result_of(part: dict[str, Any] | None) -> dict[str, Any]:
    """The investment analyses of a finished ``variable_analysis``, or {} when it was about other variables."""
    va = (part or {}).get("var_analysis") or {}
    return va if va.get("mode") == "investment" else {}


def several(va: dict[str, Any]) -> bool:
    return len(va["requested_sectors"]) > 1


def key(r: dict[str, Any], va: dict[str, Any]) -> str:
    """The id of one cell, with a result or without: the pair, and the sector when there are several."""
    return f"{r['output']} [{r['sector']}]" if several(va) else r["output"]


def _name(code: str) -> tuple[str, str, str, str]:
    from ..data.variables import describe_variable
    if code.startswith("Iq_"):
        return _REAL
    return _NAMES.get(code) or (f"{describe_variable(code)} ({code})", f"{describe_variable(code)} ({code})", f"του {code}", f"το {code}")


def name(r: dict[str, Any], el: bool) -> str:
    return (" και " if el else " and ").join(_name(c)[0 if el else 1] for c in r["variables"])


def label(r: dict[str, Any], va: dict[str, Any], el: bool) -> str:
    return name(r, el) + (f", {'κλάδος' if el else 'sector'} {r['sector']}" if several(va) else "")


def failures(part: dict[str, Any], el: bool) -> list[tuple[str, str, str, str | None]]:
    """(id, label, the module's reason, its reason code when it is known) for each cell without a result."""
    va = result_of(part)
    return [(key(r, va) if several(va) else f"variable_analysis [{r['output']}]", label(r, va, el), r["error"], r.get("reason_code")) for r in va.get("analyses") or [] if "error" in r]


def values(r: dict[str, Any]) -> dict[str, Any]:
    """The structured result of one cell: what the answer reports, and what it is."""
    return {k: v for k, v in r.items() if k not in ("output", "measure", "error", "reason_code")}


# ------------------------------------------------------------------ the text
def _rates(rates: dict[str, float], el: bool) -> str:
    from .greek_text import _g, country
    from ..data.loader import _EUROSTAT2_TO_ISO3
    return ", ".join(f"{country(_EUROSTAT2_TO_ISO3.get(c, c))} {_g(x)}" if el else f"{c} {100 * x:+.2f}%" for c, x in rates.items())


def line(r: dict[str, Any], va: dict[str, Any], el: bool) -> str:
    """The line of one cell, the same for one sector and for many. The request plan looks for these very words in the answer."""
    from . import nace
    from .greek_text import num, sector_name
    head = (f"κλάδος {r['sector']} ({sector_name(r['sector'])}), " if el else f"sector {nace.describe(r['sector'])}, ") if several(va) else ""
    if r["measure"] is None:
        slow = dict(reversed(r["cagr_bottom5"].items()))
        return (f"{head}{name(r, True)} ({r['years'].replace('-', '–')}, {r['n_countries']} χώρες): μέσος ετήσιος ρυθμός ανά χώρα, ταχύτερη αύξηση {_rates(r['cagr_top5'], True)}· βραδύτερη {_rates(slow, True)}" if el else
                f"{head}{name(r, False)} ({r['years']}, {r['n_countries']} countries): average growth per year by country, fastest {_rates(r['cagr_top5'], False)}; slowest {_rates(slow, False)}")
    n = num if el else (lambda x: "n/a" if x is None else str(x))
    first, second = (_name(c) for c in r["variables"])
    used = r["observations"]["elasticity"]        # a logarithm needs positive values
    fewer = "" if used == r["n_obs"] else f" (n={used})"
    return (f"{head}{name(r, True)} ({r['years'].replace('-', '–')}, n={r['n_obs']}, {r['n_countries']} χώρες): συσχέτιση ετήσιων ρυθμών μεταβολής {n(r['growth_correlation'])}· "
            f"ελαστικότητα {first[2]} ως προς {second[3]}, μέσα στην ίδια χώρα, {n(r['fe_loglog_elasticity'])} με R² {n(r['fe_within_r2'])}{fewer}" if el else
            f"{head}{name(r, False)} ({r['years']}, n={r['n_obs']}, {r['n_countries']} countries): correlation of annual growth rates {n(r['growth_correlation'])}; "
            f"elasticity of {first[1].removeprefix('real ') if first is _REAL else first[1]} with respect to {second[1]}, within countries, {n(r['fe_loglog_elasticity'])} with R² {n(r['fe_within_r2'])}{fewer}")


def text(va: dict[str, Any], el: bool) -> str:
    from . import nace
    from .greek_text import sector_name
    rows = [r for r in va["analyses"] if "error" not in r]
    many, secs = several(va), va["completed_sectors"]
    paired = any(r["measure"] is not None for r in rows)
    code = va["investment"]
    asset = "" if code == "Iq_GFCF" else f" {'σε' if el else 'in'} {_ASSETS[code][1][0 if el else 1]}" if code in _ASSETS else f" ({code})"
    # in the order of the pairs, so that the sectors of one pair stand together
    lines = [f"• {line(r, va, el)}." for o in dict.fromkeys(r["output"] for r in rows) for r in rows if r["output"] == o]
    sizes = sorted({r["n_countries"] for r in rows})
    if el:
        L = [f"Ετήσιες πραγματικές επενδύσεις{asset} " + (f"σε {len(secs)} κλάδους" if len(secs) > 1 else f"στον κλάδο {secs[0]} ({sector_name(secs[0])})")
             + ", EU KLEMS. Είναι η ροή κάθε έτους σε όγκο, όχι το απόθεμα κεφαλαίου.", *lines]
        if many:
            L.append("Κάθε κλάδος" + (" και κάθε ζεύγος αναλύθηκε χωριστά. Οι ρυθμοί μεταβολής υπολογίζονται μέσα σε κάθε χώρα, και η συσχέτιση είναι μία ανά κλάδο. Δεν ενώνονται επίπεδα σε εθνικά νομίσματα ούτε κλάδοι μεταξύ τους." if paired else " αναλύθηκε χωριστά."))
        if many and len(sizes) > 1:
            L.append(f"Το δείγμα διαφέρει ανά κλάδο, από {sizes[0]} έως {sizes[-1]} χώρες, άρα οι κλάδοι δεν συγκρίνονται στο ίδιο σύνολο χωρών.")
        if many and paired:
            L.append("Οι σειρές είναι παρατηρούμενα στοιχεία. Συσχετίσεις και ελαστικότητες είναι διερευνητικές εκτιμήσεις.")
        L.append("Δεν δίνονται κοινή ευρωπαϊκή τάση και σύγκριση επιπέδων ανάμεσα σε χώρες, γιατί οι επενδύσεις είναι σε εθνικό νόμισμα. Ο ρυθμός συγκρίνει μόνο το πρώτο και το τελευταίο έτος." if not paired else
                 f"Δεν δίνονται συσχέτιση επιπέδων{', έλεγχος Granger και κοινή ευρωπαϊκή τάση' if many else ' και έλεγχος Granger'}, γιατί οι επενδύσεις είναι σε εθνικό νόμισμα. Τα μεγέθη περιγράφουν κοινή κίνηση, όχι αιτία, υποκατάσταση ή αυτοματοποίηση.")
    else:
        L = [f"Annual real investment{asset} in " + (f"{len(secs)} sectors" if len(secs) > 1 else f"sector {nace.describe(secs[0])}")
             + ", EU KLEMS. It is the flow of each year in volume, not the capital stock.", *lines]
        if many:
            L.append("Every sector" + (" and every pair was analysed separately. Growth rates are computed inside each country, and there is one correlation for each sector. No levels in national currencies and no sectors are pooled." if paired else " was analysed separately."))
        if many and len(sizes) > 1:
            L.append(f"The sample differs by sector, from {sizes[0]} to {sizes[-1]} countries, so the sectors are not compared on the same set of countries.")
        if many and paired:
            L.append("The series are observed data. Correlations and elasticities are exploratory estimates.")
        L.append("A common European trend and a comparison of levels between countries are not given, because investment is in national currency. The rate compares only the first and the last year." if not paired else
                 f"The correlation of levels{', the Granger test and a common European trend' if many else ' and the Granger test'} are not given, because investment is in national currency. "
                 "These figures describe co-movement, not a cause, substitution or automation.")
    return "\n".join(L)


def table(va: dict[str, Any], el: bool) -> Any:
    """One row for each cell; for investment alone in one sector, one row for each country."""
    import pandas as pd
    from .resilience_all import sector_name
    rows, many = [r for r in va["analyses"] if "error" not in r], several(va)
    if rows[0]["measure"] is None:
        if not many:
            rates = {**rows[0]["cagr_bottom5"], **rows[0]["cagr_top5"]}
            return pd.DataFrame([{"country": c, "cagr": x} for c, x in rates.items()]).sort_values("cagr", ascending=False)
        ends = [(*list(r["cagr_top5"].items())[0], *list(r["cagr_bottom5"].items())[-1]) for r in rows]
        return pd.DataFrame([{"sector": r["sector"], "name": sector_name(r["sector"]), "years": r["years"], "n_countries": r["n_countries"], "highest": a, "highest_cagr": x, "lowest": b, "lowest_cagr": y}
                             for r, (a, x, b, y) in zip(rows, ends)])
    fewer = any(r["observations"]["elasticity"] != r["n_obs"] for r in rows)
    return pd.DataFrame([{**({"sector": r["sector"], "name": sector_name(r["sector"])} if many else {}), "pair": name(r, el), **{k: r[k] for k in (*PAIR, "n_obs", "n_countries", "years")},
                          **({"n_elasticity": r["observations"]["elasticity"]} if fewer else {})} for r in rows])


def public(va: dict[str, Any]) -> dict[str, Any]:
    """The structured result as the API returns it: every cell, with a result or with the reason it has none."""
    from .coverage import error_code, public_message
    return {**{k: va[k] for k in ("status", "requested_sectors", "completed_sectors", "failed_sectors")}, "variable": va["investment"],
            "results": [{"output": r["output"], **values(r), **({"error": public_message(r["error"]), "reason_code": r.get("reason_code") or error_code(r["error"])} if "error" in r else {})} for r in va["analyses"]]}
