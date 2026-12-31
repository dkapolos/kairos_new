"""Annual real investment beside employment and hours worked, for one sector.

``capital_labour`` rests on the real capital STOCK. A question that names annual real investment asks for the flow, and the
application has it: ``variable_analysis`` relates the investment volume (Iq_GFCF, or Iq_<asset> when the question names one) to
persons employed (EMP) or hours worked (H_EMP), one sector at a time. This module reads such a request, decides whether it is
about one sector, runs one analysis for each pair that was asked for, and writes the lines of the answer from the results.

  * one sector            it runs, next to every other workflow the question names (workflow_plan.make_plan) or alone (router.route);
                          ``capital_labour`` and it do not stand in for each other
  * several, or all       the comparison is a limit of the request (coverage.py)
  * no sector             the existing question about the sector
  * "labour" and no measure of it, or a kind of asset without a series of its own: ``clarification``. Nothing is chosen for the user

The level correlation and the Granger test of ``analyze_variables`` are not reported here: investment is in national currency, so
both would mostly compare the size of currencies. Growth rates and the elasticity within countries do not depend on it.
"""
from __future__ import annotations

import re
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
_MANY = re.compile(r"\bκλάδ(?:οι|ους|ων)\b|\bτομ(?:είς|έων)\b|\bsectors\b|\bindustries\b", re.I)
_NAMES = {"EMP": ("απασχόληση", "employment", "την απασχόληση"), "H_EMP": ("ώρες εργασίας", "hours worked", "τις ώρες εργασίας")}
OUTPUTS = {"EMP": "investment_employment", "H_EMP": "investment_hours"}
ASKED = {"labour": ("η ερώτηση δεν λέει αν η σύγκριση είναι με την απασχόληση ή με τις ώρες εργασίας", "the question does not say whether the comparison is with employment or with hours worked"),
         "asset": ("το είδος παγίων που ζητήθηκε δεν αντιστοιχεί σε μία σειρά επενδύσεων", "the kind of asset asked for is not one investment series")}


def read(question: str) -> dict[str, Any] | None:
    """{"investment": code, "labour": [codes the question names], "missing": what has to be asked}, or None when it does not ask for
    annual real investment."""
    from .workflow_plan import asks, names_real_investment
    q = asks(question)
    if not names_real_investment(question):
        return None
    labour = [v for v, rx in _LABOUR if rx.search(q)]
    asset = next((code for code, (rx, _) in _ASSETS.items() if rx.search(q)), None)
    missing = "asset" if not asset and _OTHER_ASSET.search(q) else "labour" if not labour and _ANY_LABOUR.search(q) else None
    return {"investment": asset or "Iq_GFCF", "labour": labour, "missing": missing}


def alone(question: str) -> bool:
    """A question about annual real investment that names no other workflow: a rule decides, not a model's guess."""
    from .workflow_plan import is_advice, named_workflows
    return bool(read(question)) and scope(question) != "many" and not set(named_workflows(question)) - {"variable_analysis"} and not is_advice(question) and not _BUSINESS.search(question)


def sectors(question: str) -> list[str]:
    """The sectors the question names, by code or by word, without reading "capital" or "software" as one."""
    from .capital_labour import parse_request
    return parse_request(question)["sectors"]


def scope(question: str) -> str:
    """"one", "many" or "none" (nothing says which sector, so it has to be asked)."""
    from .router import _asks_which_sector
    from .sector_request import parse_constraints
    c, named = parse_constraints(question), sectors(question)
    if c["unsupported"] or len(named) > 1 or c["all_sectors"]:
        return "many"
    if named:
        return "one"
    return "many" if c["excluded_sectors"] or c["forbid_single_sector"] or _MANY.search(question) or _asks_which_sector(question) else "none"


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


def run(request: dict[str, Any], sector: str) -> dict[str, Any]:
    """One analysis for each pair. ``error`` only when no pair gave a result; a pair without one keeps the module's own message."""
    from .var_analysis import analyze_variables
    pairs = [{**analyze_variables([request["investment"], v], sector=sector), "output": OUTPUTS[v], "labour": v} for v in request["labour"]]
    failed = [p["error"] for p in pairs if p.get("error")]
    return {"sector": sector, "investment": request["investment"], "pairs": pairs, **({"error": failed[0]} if len(failed) == len(pairs) else {})}


def pairs(part: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The pairs of a finished ``variable_analysis``, or [] when it was about other variables."""
    return ((part or {}).get("var_analysis") or {}).get("pairs") or []


def analysed(part: dict[str, Any]) -> bool:
    """Whether this result is about the investment volume: in pairs, on its own, or next to another variable."""
    va = part.get("var_analysis") or {}
    return bool(va.get("pairs")) or "Iq_" in f"{va.get('variable')} {va.get('pair')}"


def name(pair: dict[str, Any], el: bool) -> str:
    return f"πραγματικές επενδύσεις και {_NAMES[pair['labour']][0]}" if el else f"real investment and {_NAMES[pair['labour']][1]}"


def values(pair: dict[str, Any]) -> dict[str, Any]:
    """The numbers the answer reports for a pair, copied from its result."""
    return {k: pair.get(k) for k in ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2", "n_obs", "n_countries", "years")}


def line(pair: dict[str, Any], el: bool) -> str:
    """The line of one pair. The request plan looks for these very words in the answer (request_plan.py)."""
    from .greek_text import num
    v = values(pair)
    if el:
        return (f"{name(pair, True)} ({str(v['years']).replace('-', '–')}, n={v['n_obs']}, {v['n_countries']} χώρες): συσχέτιση ετήσιων ρυθμών μεταβολής {num(v['growth_correlation'])}· "
                f"ελαστικότητα των επενδύσεων ως προς {_NAMES[pair['labour']][2]}, μέσα στην ίδια χώρα, {num(v['fe_loglog_elasticity'])} με R² {num(v['fe_within_r2'])}")
    na = lambda x: "n/a" if x is None else x  # noqa: E731
    return (f"{name(pair, False)} ({v['years']}, n={v['n_obs']}, {v['n_countries']} countries): correlation of annual growth rates {na(v['growth_correlation'])}; "
            f"elasticity of investment with respect to {_NAMES[pair['labour']][1]}, within countries, {na(v['fe_loglog_elasticity'])} with R² {na(v['fe_within_r2'])}")


def text(va: dict[str, Any], el: bool) -> str:
    from . import nace
    from .greek_text import sector_name
    done = [p for p in va["pairs"] if not p.get("error")]
    asset = "" if va["investment"] == "Iq_GFCF" else f" {'σε' if el else 'in'} {_ASSETS[va['investment']][1][0 if el else 1]}"
    if el:
        L = [f"Ετήσιες πραγματικές επενδύσεις{asset} στον κλάδο {va['sector']} ({sector_name(va['sector'])}), EU KLEMS. Είναι η ροή κάθε έτους σε όγκο, όχι το απόθεμα κεφαλαίου.",
             *[f"• {line(p, True)}." for p in done],
             "Δεν δίνονται συσχέτιση επιπέδων και έλεγχος Granger, γιατί οι επενδύσεις είναι σε εθνικό νόμισμα. Τα μεγέθη περιγράφουν κοινή κίνηση, όχι αιτία, υποκατάσταση ή αυτοματοποίηση."]
    else:
        L = [f"Annual real investment{asset} in sector {nace.describe(va['sector'])}, EU KLEMS. It is the flow of each year in volume, not the capital stock.",
             *[f"• {line(p, False)}." for p in done],
             "The correlation of levels and the Granger test are not given, because investment is in national currency. These figures describe co-movement, not a cause, substitution or automation."]
    return "\n".join(L)
