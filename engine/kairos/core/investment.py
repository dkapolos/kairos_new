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

import itertools
import re
from collections.abc import Callable
from typing import Any

_LABOUR = (("EMP", re.compile(r"απασχόλησ\w*|απασχολο[ύυ]μ[έε]ν\w*|εργαζόμεν\w*|εργατικ\w+\s+δυναμικ\w+|θέσ\w+\s+εργασίας|\bemployment\b|\bpersons\s+employed\b|\bwork\s*force\b|\bworkers\b|\bjobs\b", re.I)),
           ("H_EMP", re.compile(r"\bώρες\b|\bωρών\b|\bεργατο[ώω]ρ\w+|\bhours\b", re.I)))
_ANY_LABOUR = re.compile(r"\bεργασί\w+|\blabou?r\b|\bemployees?\b", re.I)
# the other variables that words can name, as data/variables.py reads them
_OTHERS = (("VA_Q", re.compile(r"προστιθ[έε]μεν\w+\s+αξ\w+|\bvalue\s+added\b", re.I)), ("GO_Q", re.compile(r"ακαθάριστ\w+\s+(?:αξ\w+\s+)?παραγωγ\w+|αξ[ίι]\w*\s+(?:της\s+)?παραγωγής|\bgross\s+output\b", re.I)),
           ("II_Q", re.compile(r"ενδι[άα]μεσ\w+\s+εισρο\w+|\bintermediate\s+inputs?\b", re.I)), ("Kq_GFCF", re.compile(r"πραγματικ\w+\s+απ[όο]θεμα\w*\s+κεφαλα[ίι]ου|\breal\s+capital\s+stock\b", re.I)),
           ("K_GFCF", re.compile(r"απ[όο]θεμα\w*\s+κεφαλα[ίι]ου|\bcapital\s+stock\b", re.I)),
           ("COMP", re.compile(r"(?:\bαμοιβ\w+|\bμισθ(?:ός|ού|ό|οί|ών|ούς)\b)(?:\s+(?:της\s+)?εργασίας)?|\b(?:labou?r\s+)?compensation(?:\s+of\s+employees)?\b|\bwages?\b", re.I)))
# "output" is a variable in "investment, employment and output" and not in "the output as a table" or "η παραγωγή τροφίμων"
_OUTPUT = re.compile(r"(?<!στην )\b(?:παραγωγή|output)\b(?=\s*(?:$|[^\w\s-]|(?:and|or|in|for|by|per|with|on|και|ή|στ\w{1,3}|σε|για|ανά|με|ως)\b))", re.I)
# what is often asked for and is no series of the workbooks: (id, words, Greek, English)
_NO_SERIES = (("productivity", re.compile(r"παραγωγικότητ\w+(?:\s+(?:της\s+)?εργασίας)?|\b(?:labou?r\s+)?productivity\b", re.I), "παραγωγικότητα", "productivity"),
              ("exports", re.compile(r"\bεξαγωγ[έώ]\w+|\bexports\b", re.I), "εξαγωγές", "exports"), ("imports", re.compile(r"\bεισαγωγ[έώ]\w+|\bimports\b", re.I), "εισαγωγές", "imports"),
              ("gdp", re.compile(r"\bΑΕΠ\b|\bGDP\b", re.I), "ΑΕΠ", "GDP"), ("unemployment", re.compile(r"\bανεργί\w+|\bunemployment\b", re.I), "ανεργία", "unemployment"),
              ("profits", re.compile(r"\bκ[έε]ρδ\w+|\bκερδοφορί\w+|\bprofits\b|\bprofitability\b", re.I), "κέρδη", "profits"), ("turnover", re.compile(r"κ[ύυ]κλο\w*\s+εργασιών|\bπωλήσ\w+|\bturnover\b|\bsales\b", re.I), "κύκλος εργασιών", "turnover"),
              ("inflation", re.compile(r"\bπληθωρισμ\w+|\binflation\b", re.I), "πληθωρισμός", "inflation"), ("interest_rates", re.compile(r"\bεπιτ[όο]κι\w+|\binterest\s+rates?\b", re.I), "επιτόκια", "interest rates"),
              ("fdi", re.compile(r"\bΑΞΕ\b|\bFDI\b|άμεσ\w+\s+ξέν\w+\s+επενδύσ\w+|\bforeign\s+direct\s+investment\b", re.I), "άμεσες ξένες επενδύσεις", "foreign direct investment"))
_THE_FLOW = re.compile(r"(?:πραγματικ\w+\s+)?επενδύσ\w+(?:\s+σε\s+(?:\w+\s+)?(?:έρευνα|λογισμικ\w+|μηχαν\w+|πληροφορικ\w+|εξοπλισμ\w+))?|"
                       r"\b(?:real\s+)?investments?(?:\s+in\s+(?:\w+\s+)?(?:research|r\s*&\s*d|software|machinery|equipment))?\b", re.I)
_PLACES = tuple((code, re.compile(rf"(?:{rx.pattern})(?:\s+(?:worked|εργασίας)\b)?", re.I)) for code, rx in (("I", _THE_FLOW), *_OTHERS, *_LABOUR))
# one list or one relation: "investment, employment and value added", "investment with respect to hours"
_BESIDE = re.compile(r"^[^\w.;!?\n·]*(?:(?:and|or|with|to|on|of|versus|vs|against|plus|also|both|as\s+well\s+as|together|respect|the|its|annual|real|total|και|ή|με|ως|προς|καθώς|επίσης|αλλά|όπως|μαζί|σχέση|σε|στ\w{1,3}|τ\w{1,3}|η|οι|ο|"
                     r"πραγματικ\w+|ετήσι\w+|συνολικ\w+|in|logs?|ln|growth|rates?|changes?|increases?|λογ[άα]ριθμ\w+|ρυθμ\w+|μεταβολ\w+|αύξησ\w+|higher|lower|υψηλότερ\w+|μεγαλύτερ\w+)(?!\w)[^\w.;!?\n·]*)*$", re.I)
_LEFT_OUT = re.compile(r"\b(?:not|without|excluding|ignor(?:e|ing)|αγνόησε|except(?:\s+for)?|όχι|χωρίς|εκτός(?:\s+από)?|πλην)\s+(?:the\s+|τ\w{1,3}\s+)?(?:real\s+|πραγματικ\w+\s+)?$", re.I)
# How a question says which variable is explained by which: (the words that ask, what stands between the two, whether the explained one
# comes first). "The elasticity of Y with respect to X", "regress Y on X", "Y depends on X", "the effect of X on Y", "X affects Y".
_ON, _REACTS = r"\b(?:πάνω\s+)?σ(?:ε|τ\w{1,3})\b", r"elastic|respon[ds]|\breact|sensitiv|ελαστικ|ευα[ιί]σθη|απ[όο]κρ[ιί]|αντιδρ[άο]"
_DIRECTION = tuple((re.compile(asks_, re.I), re.compile(between, re.I), first) for asks_, between, first in (
    (rf"{_REACTS}|regress|παλινδρ[όο]μ", r"\bwith\s+respect\s+to\b|\brelative\s+to\b|\b(?:ως\s+)?προς\b", True),
    (r"regress|παλινδρ[όο]μ", rf"\b(?:up)?on\b|\bagainst\b|\bεπί\b|{_ON}", True),
    (_REACTS, rf"\bto\b|{_ON}", True),
    (r"", r"\bdepends?\s+on\b|\b(?:affected|influenced|driven|determined|explained)\s+by\b|\bas\s+a\s+function\s+of\b|\bως\s+συνάρτηση\b", True),
    (r"^(?=.*(?:εξαρτ|επηρεάζ|καθορίζ|ερμηνεύ|εξηγ)\w*ται)", r"\bαπό\b", True),
    (r"\brole\s+of\b", r"\bin\b", False),
    (r"\b(?:effect|impact|influence)s?\b|επ[ίι]δρασ|επιρρο|επ[ίι]πτ[ωώ]σ|\bρ[όο]λο", rf"\b(?:up)?on\b|{_ON}", False),
    (r"", r"\b(?:affect|influence|drive|determine|explain)s?\b|\b(?:lead|contribute)s?\s+to\b|\b(?:επηρεάζ|καθορίζ|ερμηνεύ|συμβάλλ)(?:ει|ουν)\b|\b(?:εξηγ|οδηγ)(?:εί|ούν)\b", False),
    (r"", r"(?<=\w)[\s-]+elasticit(?:y|ies)\s+of\b", False)))
_ITS = re.compile(r"\b(?:its|their)\s+(?:effect|impact|influence)|(?:επ[ίι]δρασ|επιρρο|επ[ίι]πτ[ωώ]σ)\w*\s+(?:τους|της)\s+(?=σ|πάνω)", re.I)      # "real investment and its effect on employment"
# "with employment as the dependent variable", "ερμηνευτική μεταβλητή: η απασχόληση"
_ROLE = re.compile(r"\b(?:(independent|explanatory|ανεξ[άα]ρτητ\w+|ερμηνευτικ\w+)|dependent|explained|εξ[άα]ρτ(?:ημέν|ητ)\w+)\s+(?:variable|μεταβλητή)\b", re.I)
# "when real investment rises by 1%", "για κάθε 1% αύξηση των πραγματικών επενδύσεων": what moves first
_GIVEN = re.compile(r"\b(?:if|when|for\s+(?:an?|each|every)|όταν|αν|εάν|για\s+(?:κάθε|μία|μια))\b(?=[^,]*(?:%|percent|τοις\s+εκατό))[^,]*", re.I)
_IS = r"\s+(?:(?:is|are|will|does|είναι)\s+)?(?:\w+ly\s+)?"      # "employment is sensitive to real investment", "employment responds to"
_BOTH_WAYS = re.compile(r"\bvice\s+versa\b|\b(?:both|either)\s+(?:directions?|ways?)\b|\band\s+(?:the\s+)?(?:reverse|opposite|other\s+way\s+(?:a)?round)\b|\bκαι\s+(?:το\s+)?αντ[ίι]στροφ(?:α|ο|ως)\b|\bαντιστρόφως\b|(?:δύο|δυο)\s+κατευθύνσεις", re.I)
_LABOUR_PRICE = re.compile(r"(?:αμοιβ\w+|μισθ\w+|παραγωγικότητ\w+)\s+(?:της\s+)?εργασίας|\blabou?r\s+(?:compensation|productivity)|\bcompensation\s+of\s+employees", re.I)
# a relation is asked, so there has to be a second variable
_RELATION = re.compile(r"(?<!\bno )(?<!\bwithout )(?<!χωρίς )(?<!όχι )\b(?:correlat\w+|regress\w*|elasticit\w+|relation\w*|συσχ[έε]τ[ιί]σ\w+|παλινδρ[όο]μ\w+|ελαστικότητ\w+|σχέσ\w+)\b", re.I)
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
# "investment in machinery and in buildings", "Iq_GFCF and Iq_OMach": two kinds of asset are two series too
_TWO_ASSETS = re.compile(_IN + r"(?:έρευνα|research|λογισμικ|software|μηχαν|machinery|πληροφορικ|IT\b|μεταφορικ|transport)[^.;!?\n]{0,25}?(?:,|\band\b|\bκαι\b)\s+(?:in\s+|σε\s+)?(?:έρευνα|research|λογισμικ|software|μηχανήμ|machinery|κτ[ίή]ρι|κατοικί|"
                         r"εξοπλισμ|equipment|building|dwelling|structure|infrastructure|υποδομ)", re.I)
_BUSINESS = re.compile(r"\bopportunit\w+|\bdecisions?\b|ευκαιρί\w+|απ[όο]φ[άα]σ\w+", re.I)
_UNREAD = re.compile(r"\b(?:κλάδ(?:οι|ους|ων)|[Ss]ectors)\s+[«\"(]?[A-ZΑ-Ω]\w?(?!\w)")      # "στους κλάδους Α και Ε" in Greek letters: named, and not read
_MANY = re.compile(r"\bκλάδ(?:οι|ους|ων)\b|\bτομ(?:είς|έων)\b|\bsectors\b|\bindustries\b", re.I)
_EACH = re.compile(r"\bανά\s+(?:κλάδο|τομέα)\b|\b(?:by|per|each|every)\s+(?:sector|industry)\b", re.I)      # all of them
# the name, in English, and in Greek after "of" and after "with respect to"
_REAL = ("πραγματικές επενδύσεις", "real investment", "των επενδύσεων", "τις επενδύσεις")
_NAMES = {"EMP": ("απασχόληση", "employment", "της απασχόλησης", "την απασχόληση"), "H_EMP": ("ώρες εργασίας", "hours worked", "των ωρών εργασίας", "τις ώρες εργασίας"),
          "VA_Q": ("πραγματική προστιθέμενη αξία", "real value added", "της πραγματικής προστιθέμενης αξίας", "την πραγματική προστιθέμενη αξία"),
          "GO_Q": ("πραγματική παραγωγή", "real gross output", "της πραγματικής παραγωγής", "την πραγματική παραγωγή"),
          "II_Q": ("πραγματικές ενδιάμεσες εισροές", "real intermediate inputs", "των πραγματικών ενδιάμεσων εισροών", "τις πραγματικές ενδιάμεσες εισροές"),
          "COMP": ("αμοιβές εργασίας σε τρέχουσες τιμές", "labour compensation in current prices", "των αμοιβών εργασίας", "τις αμοιβές εργασίας"),
          "Kq_GFCF": ("πραγματικό απόθεμα κεφαλαίου", "real capital stock", "του πραγματικού αποθέματος κεφαλαίου", "το πραγματικό απόθεμα κεφαλαίου"),
          "K_GFCF": ("απόθεμα κεφαλαίου σε τρέχουσες τιμές", "capital stock in current prices", "του αποθέματος κεφαλαίου", "το απόθεμα κεφαλαίου")}
# what each figure is, and how ``analyze_variables`` computes it
PAIR = ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2")
METHOD = {"growth_correlation": "one pooled Pearson correlation of annual growth rates for the sector. Each rate is computed inside one country, and then the rates of all countries of this one sector, "
                                "which have no unit, enter together. It is not a mean of correlations of single countries. The first year of a country has no rate. No levels and no sectors are pooled. Descriptive, not causal",
          "fe_loglog_elasticity": "least squares on logarithms with country fixed effects, first variable on the second. Descriptive, not causal",
          "fe_within_r2": "share of the variation within countries that the same regression explains. Descriptive, not causal",
          "cagr": "compound annual growth rate of each country on its own, first to last year"}
# the same in the text, (Greek, English), for one sector and for several
POOLED = ("Οι ρυθμοί μεταβολής υπολογίζονται πρώτα μέσα σε κάθε χώρα. Έπειτα οι ρυθμοί όλων των χωρών του ίδιου κλάδου μπαίνουν μαζί σε μία περιγραφική συσχέτιση, που δεν είναι μέσος όρος συσχετίσεων ανά χώρα.",
          "Growth rates are first computed inside each country. Then the rates of all countries of the same sector enter together into one descriptive correlation, which is not a mean of correlations by country.")
_STAT_UNITS = {"growth_correlation": "no unit, -1 to 1", "fe_loglog_elasticity": "% change of the first variable for a 1% change of the second", "fe_within_r2": "share, 0 to 1",
               "cagr": "growth per year, as a fraction"}
OUTPUTS = {"EMP": "investment_employment", "H_EMP": "investment_hours", None: "investment_growth"}
ASKED = {"labour": ("η ερώτηση δεν λέει αν η σύγκριση είναι με την απασχόληση ή με τις ώρες εργασίας", "the question does not say whether the comparison is with employment or with hours worked"),
         "asset": ("το είδος παγίων που ζητήθηκε δεν αντιστοιχεί σε μία σειρά επενδύσεων", "the kind of asset asked for is not one investment series")}
# asked for by name, and not reported for a series in national currency: (item, words, label, reason)
_MOVED = r"(?:αυξ[ήάα]\w+|αύξησ\w+|μει[ώω]\w+|μείωσ\w+|υποχ[ώω]ρ\w+|τάσ(?:η|ης|εις)|ros[ei]\w*|rising|grew|fell|fall\w*|declin\w+|increas\w+|decreas\w+|trends?)"
_NOT_GIVEN = (
    ("sector_growth_of_investment", re.compile(rf"\b{_MOVED}\b[^.;!?\n]{{0,60}}\b(?:επενδύσ|invest|Iq_)|\b(?:επενδύσ|invest|Iq_)\w*[^.;!?\n]{{0,60}}\b{_MOVED}\b", re.I),
     ("αύξηση ή μείωση των πραγματικών επενδύσεων ενός ολόκληρου κλάδου", "rise or fall of real investment of a whole sector"),
     ("η ροή δίνει ρυθμούς ανά χώρα, όχι έναν ρυθμό για ολόκληρο κλάδο· ο μέσος όρος των χωρών θα ένωνε εθνικά νομίσματα",
      "the workflow gives rates by country, not one rate for a whole sector; a mean of the countries would pool national currencies")),
    ("granger_test_of_investment", re.compile(r"granger", re.I), ("έλεγχος Granger για πραγματικές επενδύσεις", "Granger test for real investment"),
     ("στηρίζεται σε μέσο όρο χωρών, που θα ένωνε εθνικά νομίσματα", "it rests on a mean of countries, which would pool national currencies")),
    ("level_correlation_of_investment", re.compile(r"συσχέτισ\w+\s+(?:των\s+)?επιπέδων|(?:correlation\s+(?:of|in)\s+levels|level\s+correlation)", re.I),
     ("συσχέτιση επιπέδων για πραγματικές επενδύσεις", "correlation of levels for real investment"), ("θα ένωνε επίπεδα σε εθνικά νομίσματα", "it would pool levels in national currencies")))


_BY_COUNTRY = re.compile(r"(?:ανά|κατά|κάθε)\s+χώρα|(?:ποιες|ποιων|των)\s+χ[ωώ]ρ(?:ες|ών)|(?:by|per|each|every|which|what)\s+countr(?:y|ies)", re.I)
_GROWTH = re.compile(r"(?:\bgrowth\s+(?:rates?\s+)?of\s+(?:annual\s+)?(?:real\s+)?invest|\bρυθμ\w+\s+(?:ανάπτυξης|μεταβολής)\s+των\s+(?:ετήσιων\s+)?(?:πραγματικών\s+)?επενδύσ)[^.;!?\n]*", re.I)
_COMMON_TREND = re.compile(r"\b(?:EU|ΕΕ|European|common|overall|aggregate|κοιν\w+|ευρωπαϊκ\w+|συνολικ\w+)\s+(?:\w+\s+)?(?:trend|τάσ)", re.I)


# ------------------------------------------------------------------ the request
def read(question: str) -> dict[str, Any] | None:
    """{"investment": code, "labour": [codes the question names], "missing": what has to be asked}, or None when it does not ask for
    annual real investment."""
    from .workflow_plan import asks, names_real_investment
    q = asks(question)
    code = _code(q)                               # "Iq_GFCF and EMP in sectors F and M"
    codes = [c for c in _literal(q) if c.startswith("Iq_")]
    if not names_real_investment(question) and not codes:
        return None
    two = len(codes) > 1 or _TWO_ASSETS.search(q)
    labour = [v for v, rx in _LABOUR if rx.search(q)]
    asset = code or next((c for c, (rx, _) in _ASSETS.items() if rx.search(q)), None)
    by_code = [c for c in _literal(q) if c in OUTPUTS]
    missing = "asset" if two or (not asset and _OTHER_ASSET.search(q)) else "labour" if not (labour or by_code) and _ANY_LABOUR.search(_LABOUR_PRICE.sub(" ", q)) else None
    request = {"investment": asset or "Iq_GFCF", "labour": labour, "missing": missing}
    if not missing and _RELATION.search(q) and alone(question, request) and variables(question, request) == [[request["investment"]]]:
        request["missing"] = "labour"             # "the correlation of real investment with the exports": with something that is no variable here
    return request


def _literal(text: str) -> list[str]:
    """The variables of the workbooks that the text names by their codes, in its order."""
    from ..data.variables import list_variables
    known = {c.upper(): c for codes in list_variables().values() for c in codes}
    return list(dict.fromkeys(known[t.upper()] for t in re.findall(r"\w+", text) if t.upper() in known))


def _code(text: str) -> str | None:
    """The one investment volume that the text names by its code."""
    named = [c for c in _literal(text) if c.startswith("Iq_")]
    return named[0] if len(named) == 1 else None


def alone(question: str, request: dict[str, Any] | None = None) -> bool:
    """A question about annual real investment that names no other workflow: a rule decides, not a model's guess."""
    from .workflow_plan import is_advice, named_workflows
    return bool(request or read(question)) and not set(named_workflows(question)) - {"variable_analysis"} and not is_advice(question) and not _BUSINESS.search(question)


def variables(question: str, request: dict[str, Any]) -> list[list[str]]:
    """What ``analyze_variables`` is asked in each sector: investment with each measure of labour and with every other variable that the
    question puts beside it, by word or by code, else alone. The elasticity is that of the first variable with respect to the second. The
    order is the one the question asks for ("the elasticity of employment with respect to real investment"). Without one it is that of the
    codes, and investment comes first when labour is named in words."""
    from ..data.variables import extract_variable_codes
    from .workflow_plan import asks
    i, text = request["investment"], asks(question)
    found = _literal(text)
    by_code = i in found
    only = alone(question, request)
    if only and not request["labour"]:
        found = extract_variable_codes(question, max_vars=99)
    beside, ways = [m["code"] for m in _beside(question)], _directions(text)
    found = list(dict.fromkeys([*(c for c in found if c != "K_GFCF" or "Kq_GFCF" not in beside), *(c for c in (*beside, *ways) if c)]))
    others = [c for c in found if not c.startswith(("I_", "Iq_")) and c not in request["labour"] and (only or by_code or c in OUTPUTS or c in beside or c in ways)]
    first = bool(request["labour"])               # labour named in words: investment comes first
    pairs = [[i, v] for v in request["labour"]] + [[i, c] if first or (i in found and found.index(i) < found.index(c)) else [c, i] for c in others]
    both = _BOTH_WAYS.search(text) and (ways or _DIRECTION[0][0].search(text))
    pairs = [p for c in ((set(p) - {i}).pop() for p in pairs) for p in _ordered(i, c, {True, False} if both and (c in ways or not ways) else ways.get(c), pairs)]
    return pairs + [[i]] if not pairs or _growth_by_country(question) else pairs


def _ordered(i: str, c: str, ways: set[bool] | None, usual: list[list[str]]) -> list[list[str]]:
    """The pair of investment and ``c`` in the usual order, or as the question asks: True is investment with respect to ``c``."""
    return [[i, c] if w else [c, i] for w in sorted(ways, reverse=True)] if ways else [p for p in usual if c in p]


def _measures(text: str) -> list[dict[str, Any]]:
    """Every place where the text names investment (code "I"), a variable of the workbooks, or something they do not have (code None)."""
    from ..data.variables import list_variables
    known = {c.upper(): c for codes in list_variables().values() for c in codes}
    out: list[dict[str, Any]] = []

    def add(rx: re.Pattern[str], code: str | None, **more: Any) -> None:
        for m in rx.finditer(text):
            c = known.get(m.group().upper()) if code == "" else code
            if c != "" and (c or more) and all(m.end() <= x["start"] or m.start() >= x["end"] for x in out):
                out.append({"start": m.start(), "end": m.end(), "code": "I" if str(c).startswith(("I_", "Iq_")) else c, **more})

    add(re.compile(r"\w+"), "")
    for id_, rx, el, en in _NO_SERIES:
        add(rx, None, id=id_, names=(el, en))
    for code, rx in _PLACES:
        add(rx, code)
    add(_OUTPUT, "GO_Q", bare=True)
    return sorted(out, key=lambda m: m["start"])


def _joined(text: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether nothing but joining words stands between two places."""
    return bool(_BESIDE.match(text[a["end"]:b["start"]]))


def _beside(question: str) -> list[dict[str, Any]]:
    """What the question names beside investment, apart from labour: anywhere when no other workflow could take it, else in one list or
    relation with investment. In a larger request the value added and the capital stock belong to the resilience and the capital-labour
    analysis, unless they follow the investment ("real investment with employment and value added")."""
    from .workflow_plan import asks, named_workflows
    text = asks(question)
    groups: list[list[dict[str, Any]]] = []
    for m in _measures(text):
        last = groups[-1][-1] if groups else None
        joined = bool(last) and _joined(text, last, m)
        m["sentence"] = len(re.findall(r"[.;!?\n]", text[:m["start"]]))
        m["out"] = bool(_LEFT_OUT.search(text[:m["start"]])) or joined and last["out"]      # "not value added", "without value added or wages"
        groups[-1].append(m) if joined else groups.append([m])
    free = not set(named_workflows(question)) - {"variable_analysis", "capital_labour"} and not re.search(r"κεφ[άα]λα|\bcapital\b(?!\s+stock)", text, re.I)
    flows = {m["sentence"] for g in groups for m in g if m["code"] == "I"}

    def counts(m: dict[str, Any], group: list[dict[str, Any]]) -> bool:
        before = [x["start"] for x in group if x["code"] == "I"]
        if before and (free or m["code"] not in ("VA_Q", "K_GFCF", "Kq_GFCF") or min(before) < m["start"]):
            return True
        return "bare" not in m and (free or m["code"] in ("COMP", "GO_Q") and m["sentence"] in flows)
    return [m for g in groups for m in g if not m["out"] and ("id" in m or m["code"] not in ("I", *OUTPUTS)) and counts(m, g)]


def _directions(text: str) -> dict[str, set[bool]]:
    """{variable: {True}} where the question asks for investment with respect to it, {False} for it with respect to investment."""
    out: dict[str, set[bool]] = {}
    named = {m["code"] for m in _measures(text)}
    for s in re.split(r"[.;!?\n]", text):
        found = _measures(s)
        for asks_, between, explained_first in _DIRECTION:
            start = asks_.search(s)
            ops = [op for op in between.finditer(s, start.start()) if any(_BESIDE.match(s[op.end():m["start"]]) for m in found if m["start"] >= op.end())] if start else []
            if not ops:
                continue
            first, op = (0 if _ITS.search(s) else start.start()), ops[0].start()
            left, early = _run([m for m in found if first <= m["start"] and m["end"] <= op][::-1], s), [m for m in found if m["end"] <= first][::-1]
            if not left and early and re.fullmatch(_IS, s[early[0]["end"]:first], re.I):
                left = _run(early, s)
            if left and "elasticit" in ops[0].group().lower() and left[0]["end"] != op:      # "the employment elasticity of investment"
                continue
            for op, then in itertools.zip_longest(ops, ops[1:]):
                here = [m for m in found if op.end() <= m["start"] and (not then or m["end"] <= then.start())]
                cut = next((k for k in range(1, len(here)) if re.search(r"\b(?:of|της|των|του)\b", s[here[k - 1]["end"]:here[k]["start"]])), len(here))
                if then and cut == len(here) > 1 and next(m["code"] for m in found if m["start"] >= then.end()) in [m["code"] for m in (*left, *here[:-1])]:
                    cut -= 1                      # "regress employment on real investment and hours worked on real investment"
                right = _run(here[:cut], s)
                if not left and re.match(r"\s+(?:οι|η|ο|το)\b", s[op.end():]):      # "πώς επηρεάζουν οι πραγματικές επενδύσεις την απασχόληση"
                    left, right = right[:1], _run(here, s)[1:]
                for c, way in _pairs(*((left, right) if explained_first else (right, left))):
                    out.setdefault(c, set()).add(way)
                left = _run(here[cut:][::-1], s) or left      # "... with respect to employment, and of hours with respect to ..."
        for given in _GIVEN.finditer(s):
            moved = next((m["code"] for m in found if given.start() <= m["start"] < given.end()), None)
            for c in OUTPUTS if moved == "I" else (moved,) if moved in OUTPUTS else ():
                out.setdefault(c, set()).add(moved != "I")
        for role in _ROLE.finditer(s):
            whose = next((m["code"] for m in found if re.fullmatch(r"\s+(?:as|is|are|ως|σαν|είναι)\s+(?:(?:the|an?|η)\s+)?", s[m["end"]:role.start()]) or
                          re.fullmatch(r"(?:\W|\b(?:is|are|the|real|είναι|η|οι|τ\w{1,3}|πραγματικ\w+)\b)+", s[role.end():m["start"]])), None)
            for c in named if whose == "I" else {whose}:
                out.setdefault(c, set()).add((whose == "I") != bool(role.group(1)))
    return {c: ways for c, ways in out.items() if c in named - {None, "I"}}


def _pairs(explained: list[dict[str, Any]], by: list[dict[str, Any]]) -> list[tuple[str, bool]]:
    y, x = ([m["code"] for m in ms] for ms in (explained, by))
    return [(c, way) for here, there, way in ((y, x, True), (x, y, False)) if "I" in here for c in there if c not in (None, "I")]


def _run(found: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """The list that the first item opens, going on while nothing but joining words stands between two items."""
    out = found[:1]
    for m in found[1:]:
        if not _joined(text, *sorted((out[-1], m), key=lambda x: x["start"])):
            break
        out.append(m)
    return out


def _growth_by_country(question: str) -> bool:
    from .workflow_plan import asks
    return any(_BY_COUNTRY.search(s) for s in (*_growth_sentences(asks(question)), *_GROWTH.findall(asks(question))))


def _growth_sentences(text: str) -> list[str]:
    """The sentences that ask whether investment rises or falls."""
    return [s for s in re.split(r"[.;!?\n]", text) if _NOT_GIVEN[0][1].search(s)]


def not_given(question: str, el: bool) -> list[tuple[str, str, str, str]]:
    """(item, label, reason, reason code) for what the question asks of real investment by name and the answer leaves out: because of the
    currencies, or because the workbooks have no such series."""
    from .workflow_plan import asks
    q, k = asks(question), 0 if el else 1
    growth = any(not _BY_COUNTRY.search(s) or _COMMON_TREND.search(s) for s in _growth_sentences(q))      # by country it is given
    out = [(item, label_[k], why[k], "UNSUPPORTED_METHOD") for item, rx, label_, why in _NOT_GIVEN if (growth if rx is _NOT_GIVEN[0][1] else rx.search(q))]
    request = read(question)
    gone = {m["id"]: m["names"][k] for m in _beside(question) if "id" in m} if request else {}
    out += [(f"unread_sector_{name}", f"«{name}» ως κλάδος" if el else f"“{name}” as a sector",
             "δεν αναγνωρίστηκε ως κλάδος της εφαρμογής· αν είναι κλάδος, γράψε τον κωδικό του" if el else "not recognised as a sector of the application; if it is one, please give its code",
             "CLARIFICATION_REQUIRED") for name in (_listed_names(question)[1] if request else [])]
    return out + [(f"relation_with_{id_}", f"σχέση πραγματικών επενδύσεων με: {what}" if el else f"relation of real investment with {what}",
                   "τα αρχεία της εφαρμογής δεν έχουν αυτή τη μεταβλητή ανά κλάδο" if el else "the workbooks of the application have no such variable by sector", "MISSING_DATA") for id_, what in gone.items()]


def sectors(question: str) -> list[str]:
    """The sectors the question asks for, by code or by word, in its order, without reading "capital" or "software" as one."""
    from .capital_labour import parse_request
    question = _EACH.sub(" ", question)           # "per industry" is not manufacturing
    found = _mentions(question)
    out = [s for s in dict.fromkeys(m["code"] for m in found if m["role"] in _WANTED) if s not in _ruled_out(found)]
    router = parse_request(question)["sectors"]
    # a single word that only the resolver knows is applied, and confirmed in the answer, by core/conversation.py
    return [] if len(out) == 1 and not router and all(m["word"] for m in found) else out or ([] if found else router)


_TO = re.compile(r"^\s+(?:to|through|έως|ως|μέχρι)\s+(?:και\s+)?(?:τον\s+)?$", re.I)      # "sectors C to F": those between them too
_SECTORS = re.compile(r"\b(?:κλάδ\w+|[Ss]ectors)\b[^.;!?\n]*$")
_WANTED = ("requested", "requested_not_only")
_KIND = r"(?:κλάδ\w+|τομ[έεή]\w+|sectors?|sections?|industr(?:y|ies)|services?|activities)"
_PLACE = r"(?:in|within|across|σε|στ\w{1,3})"
_JOIN = (r"(?:[,/&+;]|\b(?:και|ή|and|or|plus|also|επίσης|versus|vs\.?|against|with|έναντι|με|alongside|as\s+well\s+as|but\s+also|together\s+with|compared\s+(?:to|with)|"
         r"καθώς\s+και|όπως\s+και|αλλά\s+και|μαζί\s+με|σε\s+(?:σύγκριση|σχέση)\s+με)(?!\w))")
_IN_LIST = re.compile(rf"^(?:\s+{_KIND})?[\s)»\"'”]*{_JOIN}(?:[\s,]*{_JOIN})*\s*(?:(?:{_PLACE}|the|for|of|για|τ\w{{1,3}}|η|οι|ο|το|{_KIND})\s+)*[\s(«\"'“]*$", re.I)
_OPPOSED = re.compile(r"\b(?:but|αλλά|versus|vs|against|έναντι)\b", re.I)      # "not in F but in M": M does not share what is said of F
_SAME = re.compile(r"^[\s(\[:=«\"'“–—-]*$")                                   # "F (construction)", "construction (F)", "J - software": one sector, and the code says which
_OF = re.compile(r"^\s+(?:of\s+(?:the\s+)?|τ\w{1,2}\s+)?$", re.I)              # "furniture manufacturing", "βιομηχανία τροφίμων": one sector, the finer one
_IN_PLACE = re.compile(rf"\b{_PLACE}\s+(?:(?:the|τ\w{{1,3}}|{_KIND})\s+)*$", re.I)
_BEFORE_NAME = re.compile(r"(?:^|\b(?:in|of|for|across|between|versus|vs\.?|with|to|than|compar\w+|the|and|or|σε|στ\w{1,3}|τ\w{1,3}|για|και|ή|με|από|έναντι|σ[ύυ]γκρ\w+|"
                          r"but|not|except|excluding|without|from|both|only|either|also|plus|then|επίσης|sectors?|industr(?:y|ies)|πλην|χωρίς|όχι|εκτός|μόνο|κλάδ\w+|τομ[έεή]\w*)\s+|[,;:/(«\"–—-]\s*)$", re.I)
_EXCEPTION = re.compile(r"(?:\b(?:exception|exclusion)\s+of|\b(?:all|every|each)\b[^.;!?\n]{0,20}\bbut|\bother\s+(?:sectors?\s+)?than|\brather\s+than|\binstead\s+of|\bαντί(?:\s+για)?|"
                        rf"\bόχι(?:\s+όμως)?(?:\s+{_PLACE})?)\s+(?:(?:for|the|sectors?|κλάδ\w+|τ\w{{1,3}})\s+)*$", re.I)      # besides those of sector_request
_THE_REST = re.compile(r"\b(?:other|remaining|rest\s+of\s+the)\s+(?:sectors|industries)\b(?!\s+(?:than|except|apart))|\b(?:and|και|versus|with|με)\s+(?:in\s+|σε\s+)?(?:all\s+(?:the\s+)?|όλους\s+τους\s+)(?:sectors|κλάδους)\b(?!\s*:?\s*[A-S](?:\d|\b))|"
                       r"\b(?:άλλ|υπόλοιπ)(?:οι|ους|ων)\s+(?:κλάδ|τομ)\w+|\bόλους\s+τους\s+(?:άλλους|υπόλοιπους)\b", re.I)
_NOT_ALL = re.compile(r"\b(?:μην?|όχι|not|don['’]t)\s+(?:\w+\s+){0,3}(?:all|every|όλους)\b", re.I)
_WHICH = re.compile(r"\b(?:ποι(?:οι|ους|ων|ες)|which|what)\s+(?:\w+\s+)?(?:κλάδ|τομ|sectors|industries)", re.I)
_ESPECIALLY = re.compile(r"\b(?:especially|particular(?:ly)?|mainly|above\s+all|ιδίως|ιδιαίτερα|ειδικά|κυρίως|ιδιαιτέρως)\b", re.I)
# words of core/sector_resolver.py that name something else in a question about investment and labour
_NO_SECTOR = {"industry", "training", "research", "school", "university", "apps", "property", "power", "internet", "media", "engineering", "gas"}
# words that are a sector only in a list with another one or after "in": they also describe the investment or the workforce
_TOPIC = re.compile(r"(?:technolog|tech|machin|μηχαν[ηή]μ|software|λογισμικ|πληροφορικ|information technology|τεχνολογ|it services|professional|scientific)", re.I)
# "στον κατασκευαστικό και τον τουριστικό κλάδο"
_ADJECTIVES = {"κατασκευαστικ": "F", "μεταποιητικ": "C", "βιομηχανικ": "C", "τουριστικ": "I", "ξενοδοχειακ": "I", "εμπορικ": "G", "αγροτικ": "A", "τραπεζικ": "K",
               "χρηματοπιστωτικ": "K", "ασφαλιστικ": "K", "ενεργειακ": "D", "εκπαιδευτικ": "P", "μεταφορικ": "H"}
_TO_KIND = re.compile(r"(?:\s*(?:,|\b(?:και|η)\b)\s*(?:(?:και|η)\s+)?(?:σ?τ\w{1,3}\s+)?\w+)*\s+(?:κλαδ|τομε)", re.I)      # "κατασκευαστικό, τουριστικό και εκπαιδευτικό κλάδο"
_NOT_AFTER = re.compile(r"\s*(?:cris[ie]s|shocks?|prices?|costs?|war|polic|level|κρ[ίι]σ|σοκ|τιμ[έήώ]|κ[όο]στ|πολιτικ|επ[ίι]πεδ|π[όο]λεμ)", re.I)      # "the energy crisis" is not the sector


def _ruled_out(found: list[dict[str, Any]]) -> list[str]:
    return [m["code"] for m in found if m["role"] == "excluded"]


def _mentions(question: str) -> list[dict[str, Any]]:
    """Every sector the question names, by code or by word, in the order of the text: {"start", "end", "code", "word", "role"}. The role
    is that of core/sector_request.role_at, and a list shares the role of its first item, whether its items are codes or words:
    "all sectors except construction, C and tourism" rules out three. No sector of a list is left out because another one is a code."""
    from .nace import SECTIONS
    from .scenario import mask
    from .sector_request import _PRONOUN_LIKE, _scan, normalise_dashes, role_at, symbols
    text = mask(normalise_dashes(question))
    codes = [{"start": i["start"], "end": i["end"], "code": i["code"], "word": False, "sure": True} for i in _scan(normalise_dashes(question)) if i["valid"]]
    words = _words(text)
    taken = [(c["start"], c["end"]) for c in codes]
    words = [w for w in words if all(w["end"] <= a or w["start"] >= b for a, b in taken)]

    def listed(x: dict[str, Any], y: dict[str, Any]) -> bool:
        return bool(_IN_LIST.match(text[x["end"]:y["start"]]))

    def ranged(x: dict[str, Any], y: dict[str, Any]) -> bool:
        return bool(x["code"] < y["code"] and _TO.match(text[x["end"]:y["start"]]) and _SECTORS.search(text[:x["start"]]))

    # "construction and M", "J - software", "sectors C to F", "all but F": these letters are codes too
    for m in re.finditer(r"(?<![\w-])([A-S])(?![\w-])", text):
        c = {"start": m.start(), "end": m.end(), "code": m.group(1), "word": False, "sure": True}
        if any(c["end"] > a and c["start"] < b for a, b in taken):
            continue
        if any(listed(x, c) and _SECTORS.search(text[:x["start"]]) for x in codes):      # "sectors (F, M)" is no pair of symbols
            codes.append(c)
            continue
        if m.group(1) in _PRONOUN_LIKE | symbols(text) and not any(w["code"][0] == m.group(1) and re.match(r"\s*\($", text[c["end"]:w["start"]]) for w in words):
            continue                              # "I" in "I want", and not in "I (tourism)"
        if _EXCEPTION.search(text[:c["start"]]) or any(ranged(x, c) for x in codes) or any(
                w["sure"] and (listed(w, c) if w["end"] <= c["start"] else listed(c, w))
                or w["code"][0] == m.group(1) and _SAME.match(text[min(c["end"], w["end"]):max(c["start"], w["start"])]) for w in words):
            codes.append(c)
    out: list[dict[str, Any]] = []
    for m in sorted([*codes, *words], key=lambda i: i["start"]):       # one sector said twice is one mention
        last = out[-1] if out else None
        gap = text[last["end"]:m["start"]] if last else ""
        if last and last["word"] != m["word"] and _SAME.match(gap):          # a word right beside a code: the code says which
            out[-1] = {**(m if last["word"] else last), "start": last["start"], "end": m["end"]}
        elif last and last["word"] and m["word"] and last["code"][0] == m["code"][0] and _OF.match(gap):      # "retail trade", "manufacturing of furniture"
            out[-1] = {**(m if len(last["code"]) < len(m["code"]) else last), "start": last["start"], "end": m["end"]}
        else:
            out.append(m)
    for m in out:
        m["role"] = "excluded" if _EXCEPTION.search(text[:m["start"]]) or _ALL_BUT_THIS.search(text[:m["start"]]) else role_at(text, m["start"], m["end"])
    for a, b in list(zip(out, out[1:], strict=False)):
        if not (a["word"] or b["word"]) and {a["code"], b["code"]} <= set(SECTIONS) and ranged(a, b):
            between = [{**a, "code": s} for s in SECTIONS if a["code"] < s < b["code"]]
            out[out.index(b):out.index(b)] = between
            b["role"] = a["role"]
    # beside codes a word counts when it stands in one list with them or after "in"; a word of the topic needs the same beside words
    keep = [m for m in out if not m["word"] or (m["sure"] and not codes) or m["role"] != "requested"
            or (_IN_PLACE.search(text[:m["start"]]) and m["code"][0] not in {c["code"][0] for c in codes})]
    grew = True
    while grew:
        more = [m for i, m in enumerate(out) if m not in keep and ((i and out[i - 1] in keep and listed(out[i - 1], m))
                                                                   or (i + 1 < len(out) and out[i + 1] in keep and listed(m, out[i + 1])))]
        keep, grew = [*keep, *more], bool(more)
    out, before = [m for m in out if m in keep], None
    for m in out:
        gap = text[before["end"]:m["start"]] if before else ""
        if before and m["role"] == "requested" and _IN_LIST.match(gap):
            if not _OPPOSED.search(gap):
                m["role"] = before["role"]
            elif before["role"] == "forbidden_only":   # "not only in F but also in M"
                before["role"] = "requested_not_only"
        before = m
    return out


def _words(text: str) -> list[dict[str, Any]]:
    """The sectors named by a word, each word read once: by the names of the sections, then by the longest word that the router or
    core/sector_resolver.py knows. The router's code comes first, because it is the one a question with a single sector already gets."""
    from .country_request import extract
    from .router import _SECTOR_WORDS, _SUBSECTOR_WORDS, _WORD_NEEDS
    from .sector_resolver import _LABELS, _PHRASES, _SYN, _norm
    raw = text
    for rx in (*(rx for rx, _ in _ASSETS.values()), _OTHER_ASSET):      # "investment in software" names an asset
        raw = rx.sub(lambda m: " " * len(m.group()), raw)

    def plain(t: str) -> str:
        return "".join(c if len(c) == 1 else " " for c in map(_norm, t))      # one character for each, so that positions hold

    flat = plain(raw)
    table = {plain(w): (_SYN[w][1] or _SYN[w][0], False) for w in _PHRASES if w not in _NO_SECTOR}
    table |= {plain(w): (code, True) for words in (_SECTOR_WORDS, _SUBSECTOR_WORDS) for w, code in words.items()}
    label = [(re.sub(r"\s+and\s+", r"\\s+(?:and\\s+)?", re.escape(k).replace(r"\ ", " ")).replace(" ", r"\s+") + r"(?!\w)", code, True, k) for code, k in _LABELS.items() if " " in k and not table.get(k, ("", False))[1]]
    out = []
    label += [(rf"{a}\w{{1,3}}(?!\w)", code, False, a) for a, code in _ADJECTIVES.items()]
    commas = "".join(r_ if r_ == "," else c for r_, c in zip(raw, flat, strict=True))      # ``plain`` leaves no comma
    for rx, code, known, w in [*label, *((None, *table[w], w) for w in sorted(table, key=len, reverse=True))]:
        if rx is None:
            greek = bool(re.search(r"[^\x00-\x7f]", w))
            stem = re.sub(r"(?:[αο]σ?|εσ|η)$", "", w)      # τουρισμός, τουρισμό, τουρισμού
            if greek and stem != w and len(stem) > 3:
                tail = r"(?:α|ασ|ατοσ|ατων|εσ|εων|η|ησ|ο|οι|οσ|ου|ουσ|ων)(?!\w)"
            else:
                stem, tail = w, _WORD_NEEDS.get(w, r"(?!\w)" if len(w) <= 3 else r"\w*") if known else r"\w{0,3}(?!\w)" if greek else r"(?!\w)"
            rx = f"{re.escape(stem)}(?:{tail})"
        for m in re.finditer(rf"(?<!\w){rx}", flat):
            if w in _ADJECTIVES and not _TO_KIND.match(commas, m.end()):
                continue
            flat = flat[:m.start()] + " " * len(m.group()) + flat[m.end():]
            before, adjective = raw[:m.start()], re.search(r"(\w+)\s+$", raw[:m.start()])
            named = _BEFORE_NAME.search(before) or (adjective and extract(adjective.group(1)) and _BEFORE_NAME.search(before[:adjective.start()]))
            if _NOT_AFTER.match(raw, m.end()) or not (named or (known and w != "industry")) or (w in ("paper", "film") and re.search(r"\b(?:the|this|my|our)\s+$", before, re.I)):
                continue
            out.append({"start": m.start(), "end": m.end(), "code": code, "word": True, "sure": not _TOPIC.match(w)})
    return out


def scope(question: str) -> str:
    """"one", "many" or "none" (nothing says which sector, so it has to be asked)."""
    from .router import _asks_which_sector
    from .sector_request import parse_constraints
    c, named, out = parse_constraints(question), sectors(question), _ruled_out(_mentions(question))
    if c["unsupported"] or len(named) > 1 or c["all_sectors"] or _with_the_rest(question):
        return "many"
    if named:
        return "one"
    if _UNREAD.search(question) and not (out or c["forbid_single_sector"]):
        return "none"
    if _NOT_ALL.search(question):                 # "do not run all sectors, only F": not understood as all of them
        return "none"
    if any(m["role"] in _WANTED for m in _mentions(question)) and not _EACH.search(question) and not _WHICH.search(question):
        return "none"                             # "στους κλάδους της μεταποίησης": one word, which core/conversation.py applies and confirms
    return "many" if out or c["forbid_single_sector"] or _MANY.search(question) or _EACH.search(question) or _asks_which_sector(question) else "none"


def named(question: str) -> list[str]:
    """The sectors the question names. Those it rules out are not among them, and a request for every sector names none."""
    from .sector_request import parse_constraints
    codes = [m for m in _mentions(question) if not m["word"] and m["role"] in _WANTED]
    return [] if _with_the_rest(question) or (parse_constraints(question)["all_sectors"] and (not codes or _ESPECIALLY.search(question))) else sectors(question)


def _with_the_rest(question: str) -> bool:
    """"Sector F and all the others": every sector. A sentence that says what not to do does not ask for them."""
    from .workflow_plan import asks
    return bool(_THE_REST.search(asks(question)))


def every(question: str) -> list[str]:
    """All the sections, without those the question rules out by code or by word."""
    from .sector_request import expand_all
    return expand_all(_ruled_out(_mentions(question)))


def requested(question: str) -> list[str]:
    """Every sector the question is about, in its order: those it names, or all it means. [] when it has to be asked."""
    return named(question) or (every(question) if scope(question) == "many" else [])


_ALL_REPLY = re.compile(r"^(?:για\s+|σε\s+|for\s+|in\s+)?(?:όλ(?:οι|ους|α)|all)(?:\s+(?:τους|οι|the|of\s+them|them))?(?:\s+(?:κλάδ\w+|τομ\w+|sectors?))?[.!]?$", re.I)


_AND = re.compile(r"[,;/&+\n]|\b(?:και|ή|and|or|plus)\b", re.I)
_ASIDE = re.compile(r"^(?:please|thanks?(?:\s+you)?|ok|yes|both|etc|(?:σε\s+)?παρακαλώ|ευχαριστώ|ναι|κτλ|EU|ΕΕ|NACE|(?:EU\s+)?KLEMS|OECD|ΟΟΣΑ|KAIROS|χ[ωώ]ρ\w+|countr\w+|οικονομί\w+|econom\w+|years?|έτη|\d.*)?$", re.I)
# what stands before the name of a sector in one item of a list
_LEAD = re.compile(rf"^(?:(?:{_PLACE}|of|for|για|the|an?|τ\w{{1,3}}|η|οι|ο|my|our|only|just|μόνο|maybe|perhaps|ίσως|all|every|each|όλ\w+|κάθε|except|but|excluding|other|than|εκτός|από|πλην|not|όχι|{_KIND})"
                   r"(?!\w)[\s:«\"'“(]*)+", re.I)
_ALL_BUT = re.compile(r"\b(?:all|every|each|όλ(?:οι|ους|α|ων)|κάθε)\b[^.;!?\n]{0,25}?\b(?:except(?:\s+for)?|but|excluding|other\s+than|εκτός(?:\s+από)?|πλην)(?!\w)", re.I)
_ALL_BUT_THIS = re.compile(_ALL_BUT.pattern + r"\s+(?:(?:for|the|sectors?|κλάδ\w+|τ\w{1,3})\s+)*$", re.I)      # "all except F, and a summary" is no "besides F, also"
# "in the sectors X and Y", and what may follow these words without being the name of one
_LIST_OF = re.compile(r"(?P<of>\b(?:in|for|of|across|between|compare|σε|στους|τους|των|για)\s+(?:all\s+)?(?:όλους\s+τους\s+)?(?:the\s+)?)?\b(?:κλάδ(?:οι|ους|ων)|τομείς|sectors)\b\s*:?", re.I)
_GOES_ON = re.compile(r"^(?:που|όπου|ως|κατά|μετά|πριν|ώστε|ε?άν|αν|όταν|ενώ|αλλά|επειδή|δηλαδή|τι|πώς|πόσ\w+|ποι\w+|γιατί|πού|βάσει|σύμφωνα|έπειτα|ύστερα|με|ανά|μεταξύ|χωρίς|μαζί|επίσης|ξεχωριστά|χωριστά|συνολικά|αναλυτικά|γενικά|είναι|ήταν|έχ\w+|υπάρχ\w+|μην?|δεν|"
                      r"over|through\w*|where|that|which|with|after|before|during|since|while|if|when|on|by|from|between|as|is|are|were|was|did|do|have|has|had|without|separately|individually|overall|together|also|only|not|to|"
                      r"those|ones|their|its|differ\w+|similar\w+|relation\w*|όσ\w+|αυτ\w+|διαφορ\w+|ομοιότητ\w+|σχέσ\w+|how|what|why|who|whether|then|because|so|using|including|based|according|namely|χρησιμοποι\w+|συμπεριλαμβ\w+|"
                      r"real|annual|average|growth|rates?|data|periods?|tables?|charts?|results?|summar\w+|interpret\w*|πραγματικ\w+|ετήσι\w+|μέσ\w+|ρυθμ\w+|ανάπτυξ\w+|στοιχεί\w+|δείκτ\w+|"
                      r"περίοδ\w+|διάστημ\w+|πίνακ\w+|γραφήμ\w+|γράφημ\w*|διάγραμμ\w*|διαγράμμ\w+|αποτελέσμ\w+|σύνοψ\w+|ερμηνε\w+|"
                      r"especially|particularly|mainly|above|most|least|more|less|περισσότερο|λιγότερο|ιδίως|ιδιαίτερα|ειδικά|κυρίως|"
                      r"(?:ανάλυσ|σύγκριν|συγκρίν|δείξ|δώσ|υπολόγισ|εξήγησ|πες|γράψ|εκτίμησ|τρέξ|κατάταξ|παρουσίασ|σχολίασ|ανάφερ|compar|show|analy[sz]|comput|calculat|giv|explain|run|tell|report|describ|list|rank)\w*)(?!\w)", re.I)


# what may follow an item of a list: "compare sectors F and X on real investment"
_TAIL = re.compile(r"\s+(?:on|for|with|by|over|in|during|after|since|from|regarding|ως|για|με|σε|στ\w{1,3}|κατά|ανά|από|μετά)(?!\w).*$", re.I)
# what may come after a list instead of its last sector: "sectors F, M and a short comment", "F, M and standard errors"
_NO_ITEM = re.compile(r"^(?:an?|my|our|no|nothing|any|all|every|each|one|side|first|last|vice|reverse|opposite|ένα\w*|μια|μία|τίποτα|όλ\w+|πρώτ\w+|όχι|keep|use|check|add|say|put|make|find|sort|order|draw|plot|write|describe|discuss|mention|"
                      r"κράτα|κάνε|βάλε|πρόσθεσε|χρησιμοποίησε|περ[ίι]γραψε|κατάταξε|έλεγξε|βρες)(?!\w)|"
                      r"\b(?:comment|advice|trend|conclusion|comparison|correlation|explanation|overview|impact|effect|role|answer|source|note|prices?|terms|elasticit|errors?|intervals?|observations?|samples?|units?|numbers?|medians?|means?|"
                      r"averages?|percent|yearly|annual|causal|significan|method|limit|regression|coefficient|countr|level|order|language|euro|time|"
                      r"σχόλι|σχολιασμ|προτάσ|πρότασ|συμπ[έε]ρασμ|συμπεράσμ|σύγκρισ|συσχέτισ|εξήγησ|επεξήγησ|τάσ|επίδρασ|ρόλ|απάντησ|πηγ|σημείωσ|τιμές|όγκο|περίληψ|πρόβλεψ|"
                      r"ελαστικότητ|σφάλμα|διαστήμ|παρατηρ|δείγμα|μονάδ|αριθμ|διάμεσ|ποσοστ|ετησίως|έτος|έτη|αιτι[όώ]τητ|μεθοδολογ|μέθοδ|περιορισμ|όρια|παλινδρ[όο]μ|διαφορ|διαχρονικ|χωρ|γλώσσ|σειρά|λόγια)|\bcapital$", re.I)


# the same list with its word at the end: "the construction, luxury goods and tourism sectors", "τον κατασκευαστικό και τον ναυτιλιακό κλάδο"
_OF_LIST = re.compile(r"\b(?:sectors?|industr(?:y|ies)|κλάδ\w+|τομ[εέ]\w+)", re.I)
_UP_TO = re.compile(rf"^.*(?:^|\s)(?:{_PLACE}|of|for|between|compare|για|σ[ύυ]γκριν\w+)\s+", re.I)
_NOT_ITS_END = re.compile(rf"(?:^|\s)(?:{_PLACE}|in|of|for|by|per|between|compare|the|an?|this|these|those|which|what|all|every|each|both|any|other|others|same|related|similar|remaining|two|three|four|main|selected|respective|"
                          r"τ\w{1,3}|οι|ο|η|ανά|κατά|κάθε|όλ\w+|άλλ\w+|υπόλοιπ\w+|λοιπ\w+|συναφ\w+|δύο|τρεις|ποι\w+|ίδι\w+)\s*$", re.I)


# a word that looks like the name of a trade: "Atlantis", "X99", "garden maintenance services", and in Greek the genitive after "κλάδους"
_A_NAME = re.compile(r"^(?:[A-ZΑ-ΩΆ-Ώ][a-zα-ωά-ώ]|\w*\d|[A-ZΑ-Ω]\w?(?!\w)|\w+-\w+$)|^[α-ωά-ώ]+(?:ης|ής|ου|ού|ων|ών|ας|άς)(?!\w)|"
                     r"(?<!th)(?:ing|services?|industry|industries|activities|production|trade|works|repair|maintenance|care|crafts?)$")


def _names_no_sector(name: str) -> bool:
    """Whether an item of a list is something else than the name of a sector: a country, a year, a measure, a variable, a movement."""
    from ..data.variables import extract_variable_codes
    from .session import resolve_country
    from .workflow_plan import named_workflows
    return bool(_ASIDE.match(name) or named_workflows(name) or (name != "IT" and resolve_country(name)) or extract_variable_codes(name) or _ANY_LABOUR.search(name) or re.match(r"(?:EU|ΕΕ)\s|R²|R2\b|p-val|(?:pre|post)-|English$|Greek$", name) or re.search(rf"\b(?:{_MOVED}|επενδύσ\w+|invest\w*)\b", name, re.I)
                or any(rx.search(name) for _, rx in _LABOUR))


def _without_sectors(text: str) -> str:
    """The text with "§" for every sector that has been read, so that only the rest is looked at."""
    from .sector_request import normalise_dashes
    text = normalise_dashes(text)
    for m in sorted({(m["start"], m["end"]) for m in _mentions(text)}, reverse=True):
        text = f"{text[:m[0]]} § {text[m[1]:]}"
    return text


def unread(question: str) -> list[str]:
    """What a question lists as a sector, after "sectors" or "all except", and is none that the application knows. It is asked about:
    the analysis does not run with fewer sectors, and "sectors X" does not become all of them. Words that merely follow a list ("in
    constant prices", "and a short comment") are no reason to ask, so something has to show that a name is meant: a sector that comes
    after it in the same list, a capital letter, the form of the word, a last word that is a sector ("medical tourism"), or its place
    right after "in sectors"."""
    return _listed_names(question)[0]


def _listed_names(question: str) -> tuple[list[str], list[str]]:
    """What a list of sectors holds that is none: (surely the name of one, perhaps the name of one). "Sectors F, M and luxury goods" and
    "sectors F, M and medians" look the same, so the second kind stops nothing. The answer says that it was not read as a sector."""
    text, by_word = _without_sectors(question), any(m["word"] for m in _mentions(question))
    sure: list[str] = []
    perhaps: list[str] = []
    for cue in (*_LIST_OF.finditer(text), *_ALL_BUT.finditer(text)):
        rest = re.split(r"[.;:!?\n]", text[cue.end():])[0]
        items: list[tuple[str, str]] = []
        for part in _AND.split(rest):
            part = part.strip(" «»\"'“”()")
            whole = _LEAD.sub("", part).strip(" «»\"'“”()")
            name = _TAIL.sub("", whole).strip(" «»\"'“”()")
            if _GOES_ON.match(part) or _GOES_ON.match(name) or len((name if items else whole).split()) > 4 or (name and "§" not in part and _names_no_sector(name)):
                break
            items.append((part, name))
        known = {k for k, (_, name) in enumerate(items) if _is_read(name)}
        last = max(known, default=-1)
        in_sectors = bool(cue.groupdict().get("of")) and not re.search(r"\b(?:all|όλους)\b", cue.group(), re.I)
        for k, (part, name) in enumerate(items):
            if not name or "§" in part or k in known:
                continue
            first = k == 0 and last < 0 and ("of" not in cue.groupdict() or (in_sectors and name.isascii() and not re.match(rf"{_PLACE}\b", part, re.I)))
            words = name.split()
            if k < last or _A_NAME.search(name) or first or len(words) > 1 and any(w["sure"] for w in _words(words[-1])):
                sure.append(name)
                continue
            # the one "and" of a list comes before its last item: "F, M and X", "F and X". After it ("F and M, X") something else may come,
            # and after a comma alone too, unless the sectors are named by words ("construction, tourism, X")
            comma = [j in ",;/" for j in _AND.findall(rest)[:k]]
            last_item = k > 0 and all(comma[:-1]) and (not comma[-1] or by_word and k > 1)
            if last_item and {i for i in range(k) if items[i][1]} <= known and not _NO_ITEM.search(part) and not _measures(name):
                perhaps.append(name)
    for cue in _OF_LIST.finditer(text):
        before = re.split(r"[.;:!?\n]", text[:cue.start()])[-1]
        parts = [p.strip(" «»\"'“”()") for p in _AND.split(before)]
        bare = [_UP_TO.sub("", p) for p in parts]                # "Real investment in the space tourism" -> "the space tourism"
        named = [k for k, p in enumerate(parts) if p.endswith("§") or _is_read(_LEAD.sub("", bare[k]))]
        if named and not _NOT_ITS_END.search(before):
            start = max((k for k in range(named[0]) if bare[k] != parts[k]), default=named[0])
            for k in range(start, len(parts)):
                p = bare[k] if k == start else parts[k]
                name = _LEAD.sub("", p) or re.sub(r"^the\s+", "", p)      # "manufacturing and services sectors"
                if name and "§" not in parts[k] and k not in named and len(name.split()) < 4 and not _GOES_ON.match(name) and not _NO_ITEM.search(p) and not _TAIL.search(name) and not _names_no_sector(name):
                    sure.append(name)
    # "sectors Α and Ε" in Greek letters and nothing else: the ordinary question about the sector (``scope``)
    return [] if "§" not in text and all(len(n) < 3 for n in sure) else list(dict.fromkeys(sure)), list(dict.fromkeys(perhaps))


def _is_read(name: str) -> bool:
    """Whether an item of a list is a sector: one that has been read ("§"), a letter, or a word that the application knows."""
    from .nace import SECTIONS
    return name.startswith("§") or name in SECTIONS or any(w["sure"] and not name[:w["start"]].strip() and not name[w["end"]:].strip() for w in _words(name))


def with_reply(question: str, reply: str) -> tuple[list[str], list[str]] | None:
    """(the sectors, the parts that name no sector) of the user's answer to "which sector?", when the question is about annual real
    investment and the answer names several sectors, all of them, or something that cannot be read beside one that can. None for one
    sector, which the conversation keeps by itself (core/conversation.py), and for other questions."""
    from .sector_request import expand_all, parse_constraints
    from .sector_resolver import _LABELS, _label_key, resolve_sector
    hit = resolve_sector(reply)
    if read(question) is None or (hit and (hit["kind"] in ("verbatim", "letter") or _label_key(reply) == _LABELS[hit["section"]])):
        return None
    text = "κλάδοι: " + re.sub(r"^\s*[IA]\s+(?!and\b|or\b)(?=[a-z])", "", reply)      # "A hotel", "I mean construction"
    found = _mentions(text)
    out, unknown, all_but = _ruled_out(found), [], bool(_ALL_BUT.search(text))
    listed = named(text) or ([] if all_but else list(dict.fromkeys(m["code"] for m in found if m["role"] in _WANTED)))
    for part in _AND.split(_without_sectors(text).removeprefix("κλάδοι:")):
        name = _LEAD.sub("", part.strip(" .!«»\"'()")).strip(" .!«»\"'()")
        bad = parse_constraints(f"κλάδοι: {part}")["unsupported"]
        hit = resolve_sector(name) if "§" not in part else None
        if bad or "§" in part:
            unknown += bad
        elif hit:
            (out if all_but else listed).append(hit["sector"])
        elif len(name.split()) <= 3 and not _names_no_sector(name):
            unknown.append(name)
    listed = list(dict.fromkeys(listed))
    if unknown:
        return (listed or out, unknown) if listed or all_but else None
    if not listed and (any(_ALL_REPLY.match(p.strip()) for p in _AND.split(reply)) or all_but or scope(reply) == "many"):
        return expand_all(out), []
    return (listed, []) if len(listed) > 1 or (listed and out) else None


def unread_clarification(codes: list[str], unknown: list[str], el: bool, reply: bool = True) -> str:
    """The question back, when an item of a list names no sector: nothing is left out and nothing is put in its place."""
    bad, good = ", ".join(f"«{u}»" if el else f"“{u}”" for u in unknown), ", ".join(codes)
    return (f"Δεν αντιστοιχίζεται σε υποστηριζόμενο κλάδο: {bad}. " + (f"Αναγνώρισα: {good}. " if codes else "") + "Δεν θα τρέξω την ανάλυση με άλλους κλάδους από αυτούς που ζητάς. "
            + ("Γράψε ξανά όλους τους κλάδους που θέλεις" if reply else "Στείλε ξανά την ερώτηση με όλους τους κλάδους που θέλεις") + ", με λέξη κλάδου ή με κωδικό." if el else
            f"I could not match {bad} to a supported sector. " + (f"I did recognise: {good}. " if codes else "") + "I will not run the analysis on other sectors than those you ask for. "
            + ("Please name again all the sectors you want" if reply else "Please send the question again with all the sectors you want") + ", by an industry word or by code.")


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
            output = OUTPUTS.get(measure) or f"investment_{str(measure).lower()}"
            twice = any(r_["sector"] == sector and r_["output"] == output for r_ in rows)      # the same pair the other way round
            rows.append({"sector": sector, "output": f"{output}_reverse" if twice else output, "measure": measure, "variables": list(vs), **r})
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
    paired, growth = any(r["measure"] is not None for r in rows), any(r["measure"] is None for r in rows)
    code = va["investment"]
    asset = "" if code == "Iq_GFCF" else f" {'σε' if el else 'in'} {_ASSETS[code][1][0 if el else 1]}" if code in _ASSETS else f" ({code})"
    # in the order of the pairs, so that the sectors of one pair stand together
    lines = [f"• {line(r, va, el)}." for o in dict.fromkeys(r["output"] for r in rows) for r in rows if r["output"] == o]
    sizes = sorted({r["n_countries"] for r in rows})
    if el:
        L = [f"Ετήσιες πραγματικές επενδύσεις{asset} " + (f"σε {len(secs)} κλάδους" if len(secs) > 1 else f"στον κλάδο {secs[0]} ({sector_name(secs[0])})")
             + ", EU KLEMS. Είναι η ροή κάθε έτους σε όγκο, όχι το απόθεμα κεφαλαίου.", *lines]
        if many:
            L.append("Κάθε κλάδος" + (f" και κάθε ζεύγος αναλύθηκε χωριστά. {POOLED[0]} Δεν ενώνονται επίπεδα σε εθνικά νομίσματα ούτε κλάδοι μεταξύ τους." if paired else " αναλύθηκε χωριστά."))
        elif paired:
            L.append(POOLED[0])
        if many and len(sizes) > 1:
            L.append(f"Το δείγμα διαφέρει ανά κλάδο, από {sizes[0]} έως {sizes[-1]} χώρες, άρα οι κλάδοι δεν συγκρίνονται στο ίδιο σύνολο χωρών.")
        if many and paired:
            L.append("Οι σειρές είναι παρατηρούμενα στοιχεία. Συσχετίσεις και ελαστικότητες είναι διερευνητικές εκτιμήσεις.")
        L.append("Δεν δίνονται κοινή ευρωπαϊκή τάση και σύγκριση επιπέδων ανάμεσα σε χώρες, γιατί οι επενδύσεις είναι σε εθνικό νόμισμα. Ο ρυθμός συγκρίνει μόνο το πρώτο και το τελευταίο έτος." if not paired else
                 f"Δεν δίνονται συσχέτιση επιπέδων{', έλεγχος Granger και κοινή ευρωπαϊκή τάση' if many else ' και έλεγχος Granger'}, γιατί οι επενδύσεις είναι σε εθνικό νόμισμα. Συσχέτιση, ελαστικότητα και R² περιγράφουν κοινή κίνηση, όχι αιτία, υποκατάσταση ή αυτοματοποίηση."
                 + (" Ο ρυθμός ανά χώρα συγκρίνει μόνο το πρώτο και το τελευταίο έτος." if growth else ""))
    else:
        L = [f"Annual real investment{asset} in " + (f"{len(secs)} sectors" if len(secs) > 1 else f"sector {nace.describe(secs[0])}")
             + ", EU KLEMS. It is the flow of each year in volume, not the capital stock.", *lines]
        if many:
            L.append("Every sector" + (f" and every pair was analysed separately. {POOLED[1]} No levels in national currencies and no sectors are pooled." if paired else " was analysed separately."))
        elif paired:
            L.append(POOLED[1])
        if many and len(sizes) > 1:
            L.append(f"The sample differs by sector, from {sizes[0]} to {sizes[-1]} countries, so the sectors are not compared on the same set of countries.")
        if many and paired:
            L.append("The series are observed data. Correlations and elasticities are exploratory estimates.")
        L.append("A common European trend and a comparison of levels between countries are not given, because investment is in national currency. The rate compares only the first and the last year." if not paired else
                 f"The correlation of levels{', the Granger test and a common European trend' if many else ' and the Granger test'} are not given, because investment is in national currency. "
                 "The correlation, the elasticity and its R² describe co-movement, not a cause, substitution or automation."
                 + (" The rate by country compares only the first and the last year." if growth else ""))
    return "\n".join(L)


def table(va: dict[str, Any], el: bool) -> Any:
    """One row for each pair, or, for investment alone, one for each sector, and with one sector one for each country."""
    import pandas as pd
    from .resilience_all import sector_name
    rows, many = [r for r in va["analyses"] if "error" not in r], several(va)
    rows = [r for r in rows if r["measure"] is not None] or rows       # the growth of countries beside a pair is in the text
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
