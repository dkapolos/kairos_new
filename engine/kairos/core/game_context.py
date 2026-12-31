"""What a question declares about its own 2x2 game, besides the payoffs.

Who plays, on which route, in which period, in what unit, where the payoffs come from, and which results are asked for.
Everything is read by rule from the question's own words and copied as written. What is not declared stays ``None``: it is
never guessed, and no language model reads, writes or changes any of it.

Payoff provenance is one of ``PROVENANCE_TYPES``:

    hypothetical             the question calls the payoffs hypothetical, or declares nothing (``declared`` is then False)
    observed_monetary        observed amounts of money
    model_based_estimated    estimates of a model, not observed amounts

A question that declares two of them un-negated is contradictory, and one that names a source without saying what the
payoffs are is unclear: ``type`` is then None and no description is chosen.
KAIROS reads the declaration; it does not check the source (``verified_by_kairos`` is always False).
"""
from __future__ import annotations

import re
from typing import Any

PROVENANCE_TYPES = ("hypothetical", "observed_monetary", "model_based_estimated")

_UP = "A-ZÀ-ÖØ-ÞΑ-ΡΣ-ΫΆΈ-ΊΌΎΏ"                       # a capital letter, Latin or Greek
_WORD = rf"[{_UP}][\w'’&-]*"

# ------------------------------------------------------------------ negation
_NEGATED = re.compile(r"\b(?:δεν|δε|όχι|μην?|ούτε|χωρίς|αντί|not|no|never|nor|neither|without|rather\s+than|instead\s+of|isn't|aren't)\b"
                      r"(?:(?!\b(?:αλλά|but|however)\b)[^,;:.()])*$", re.I)


def _stated(rx: re.Pattern, text: str) -> bool:
    """Whether the text states it at least once without a negation before it in the same clause."""
    return any(not _NEGATED.search(line[:m.start()]) for line in re.split(r"(?<=[.;!?])\s+|\n+", text) for m in rx.finditer(line))


def without_labels(question: str, labels: dict[str, str]) -> str:
    """The question without the definitions of its strategies: their words describe a move, not the game or a request."""
    body = question or ""
    for name, words in labels.items():
        body = re.sub(rf"(?<![\w(,]){re.escape(name)}[ \t]*(?::=|=|:)[ \t]*{re.escape(words)}", " ", body)
    return body


# ------------------------------------------------------------------ where the payoffs come from
_MONEY_NOUN = r"(?:κέρδ\w+|έσοδ\w+|ποσ[άών]\w*|χρηματικ\w+|profits?|revenues?|earnings|amounts?|monetary)"
_TYPES = {
    "hypothetical": re.compile(r"\bυποθετικ\w*|\bhypothetical\w*|\bφανταστικ\w*|\bεπινοημέν\w*|\bfictitious\b|\binvented\b|\bmade[- ]up\b", re.I),
    "observed_monetary": re.compile(rf"\b(?:παρατηρημέν|πραγματοποιημέν)\w*\s+(?:\w+\s+){{0,2}}?{_MONEY_NOUN}|\b(?:observed|reali[sz]ed)\s+(?:\w+\s+){{0,2}}?{_MONEY_NOUN}", re.I),
    "model_based_estimated": re.compile(
        r"\bmodel[- ]based\s+(?:\w+\s+){0,2}?(?:estimat\w*|payoffs?|profits?|values?)|\bestimated\s+(?:\w+\s+){0,2}?(?:payoffs?|profits?)|\bmodel\s+estimates?\b"
        r"|\b(?:payoffs?|profits?)\s+(?:are|were)\s+(?:\w+\s+)?estimat\w*"
        r"|\bεκτιμήσ\w+\s+(?:\w+\s+){0,2}?(?:υποδείγματο?ς|υποδειγμάτων|μοντέλ\w+)|\bεκτιμημέν\w+\s+(?:\w+\s+)?(?:αποδοχ\w+|κέρδ\w+|payoffs?)"
        r"|\bεκτιμώμεν\w+\s+(?:\w+\s+)?(?:αποδοχ\w+|κέρδ\w+|payoffs?)|\b(?:αποδοχ\w+|κέρδ\w+|payoffs?)\s+(?:έχουν\s+)?εκτιμ(?:ηθ|ήθ)\w+"
        r"|\b(?:προέρχ|προκύπτ|υπολογί|εκτιμ)\w+\s+(?:\w+\s+){0,3}?(?:υπόδειγμα|μοντέλο)\b|\b(?:derived|computed|calculated|come|taken)\s+from\s+(?:\w+\s+){0,3}?model\b", re.I),
}
_ECONOMETRIC = re.compile(r"\bοικονομετρικ\w+|\beconometric\w*|\bεμπειρικ\w+\s+(?:μελέτ|εκτίμησ|εκτιμήσ|έρευν)\w+|\bempirical\s+(?:stud|estimat|investigat|analys)\w*", re.I)
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s,;)\]»\"]+")
_URL = re.compile(r"https?://[^\s,;)\]»\"]+")
_CITATION = re.compile(rf"({_WORD}(?:,?\s+(?:και|and|&)\s+{_WORD})?(?:\s+(?:κ\.\s?ά\.|et\s+al\.?))?),?\s*\(?\s*\(((?:19|20)\d\d)[a-z]?\b")
_SOURCE_LINE = re.compile(r"(?im)\b(?:πηγή|πηγές|sources?)\s*:\s*([^\n(]{3,200})")


def _sources(body: str) -> list[str]:
    out = [f"{m.group(1)} ({m.group(2)})" for m in _CITATION.finditer(body)]
    out += [m.group(1).strip().rstrip(" .,;") for m in _SOURCE_LINE.finditer(body) if not _CITATION.search(m.group(1))]
    out += [f"doi {m.group(0).rstrip('.')}" for m in _DOI.finditer(body)]
    out += [m.group(0).rstrip(".") for m in _URL.finditer(body) if not _DOI.search(m.group(0))]
    return list(dict.fromkeys(out))


def provenance(body: str, profits: bool) -> dict[str, Any]:
    found = [t for t, rx in _TYPES.items() if _stated(rx, body)]
    sources = _sources(body)
    kind = found[0] if len(found) == 1 else "hypothetical" if not found and not sources else None
    out = {"type": kind, "declared": bool(found), "sources": sources, "verified_by_kairos": False,
           "econometric": kind == "model_based_estimated" and _stated(_ECONOMETRIC, body)}
    if len(found) > 1:
        out["contradictory"] = found
    return {**out, "statement": {"el": _statement(out, profits, True), "en": _statement(out, profits, False)}}


def _statement(p: dict[str, Any], profits: bool, el: bool) -> str:
    """One sentence on the nature of the payoffs. Estimates and observations are described as such only with a source."""
    kind = p["type"]
    if kind is None and not p["declared"]:
        return ("Η ερώτηση αναφέρει πηγή, αλλά δεν λέει αν οι αποδοχές είναι υποθετικές, παρατηρημένες ή εκτιμήσεις υποδείγματος. Δεν επιλέχθηκε κανένας χαρακτηρισμός."
                if el else "The question names a source but does not say whether the payoffs are hypothetical, observed or model-based estimates. No description was chosen.")
    if kind is None:
        return ("Η ερώτηση χαρακτηρίζει τις αποδοχές με αντιφατικούς τρόπους. Δεν επιλέχθηκε κανένας χαρακτηρισμός." if el
                else "The question describes the payoffs in contradictory ways. No description was chosen.")
    if not p["declared"]:
        return ("Η ερώτηση δεν δηλώνει προέλευση για τις αποδοχές. Διαβάζονται ως υποθετικές μονάδες, όχι ως εμπειρικά εκτιμήματα." if el
                else "The question declares no origin for the payoffs. They are read as hypothetical units, not as empirical estimates.")
    if kind == "hypothetical":
        return ("Οι αποδοχές είναι οι υποθετικές μονάδες της ερώτησης, όχι εμπειρικά εκτιμήματα." if el
                else "The payoffs are the hypothetical units of the question, not empirical estimates.")
    if not p["sources"]:
        what = {"model_based_estimated": ("εκτιμήσεις υποδείγματος", "model-based estimates"),
                "observed_monetary": ("παρατηρημένα χρηματικά ποσά", "observed amounts of money")}[kind]
        return (f"Η ερώτηση χαρακτηρίζει τις αποδοχές {what[0]}, αλλά δεν δίνει πηγή." if el
                else f"The question calls the payoffs {what[1]} but gives no source.")
    if kind == "model_based_estimated":
        return (f"Οι αποδοχές είναι εκτιμήσεις {'οικονομετρικού ' if p['econometric'] else ''}υποδείγματος, όχι απευθείας παρατηρημέν{'α κέρδη' if profits else 'ες τιμές'}."
                if el else f"Model-based estimated payoffs, not directly observed {'profits' if profits else 'values'}.")
    return ("Οι αποδοχές είναι παρατηρημένα χρηματικά ποσά, σύμφωνα με την πηγή που δίνει η ερώτηση." if el
            else "Observed monetary payoffs, according to the source given in the question.")


# ------------------------------------------------------------------ players, route, period, unit
_NAME = rf"(?<![\w'’&-])({_WORD}(?:\s+(?:{_WORD}|of|de|&)){{0,5}})"
_IS = r"(?i:\s+(?:είναι|is)|\s*[:=])?\s*(?i:(?:ο|η|το|οι|τα|the)\s+)?"
_PLAYERS = {
    "row": (re.compile(rf"(?i:\bπαίκτη\w*\s+(?:της\s+)?γραμμής|\brow\s+player){_IS}{_NAME}"),
            re.compile(rf"{_NAME}\s*\((?i:(?:the\s+)?row(?:\s+player)?|(?:παίκτης\s+)?γραμμής?)\)")),
    "column": (re.compile(rf"(?i:\bπαίκτη\w*\s+(?:της\s+)?στήλης|\bcolumn\s+player){_IS}{_NAME}"),
               re.compile(rf"{_NAME}\s*\((?i:(?:the\s+)?column(?:\s+player)?|(?:παίκτης\s+)?στήλης?)\)")),
}
_PLACE = rf"{_WORD}(?:\s+{_WORD}){{0,2}}"
_TRIP = r"(?i:(?:πτήσ|διαδρομ|δρομολόγ)\w+|flights?|routes?)"
_ROUTE = (re.compile(rf"\b{_TRIP}\s*:?\s*(?i:(?:από|μεταξύ|between|from|on|the)\s+)*({_PLACE})\s*(?:[–—-]|\s(?i:και|and|to|προς)\s)\s*({_PLACE})"),
          re.compile(rf"({_PLACE})\s*[–—]\s*({_PLACE})\s+{_TRIP}\b"))
_ORDINAL = {"πρώτο": 1, "δεύτερο": 2, "τρίτο": 3, "τέταρτο": 4, "first": 1, "second": 2, "third": 3, "fourth": 4}
_PERIOD = re.compile(r"\b(?:(πρώτο|δεύτερο|τρίτο|τέταρτο|[1-4]ο)\s+τρίμηνο\s+(?:του\s+)?((?:19|20)\d\d)"
                     r"|(first|second|third|fourth|[1-4](?:st|nd|rd|th))\s+quarter\s+(?:of\s+)?((?:19|20)\d\d)"
                     r"|Q([1-4])[\s,-]*((?:19|20)\d\d)|((?:19|20)\d\d)[\s-]*Q([1-4]))\b", re.I)
_TIME_EL = r"(?:\s+(?:ανά|το|τον|την)\s+(?:τρίμηνο|έτος|χρόνο|μήνα|εξάμηνο|εβδομάδα|ημέρα))?"
_TIME_EN = r"(?:\s+(?:per|a|each)\s+(?:quarter|year|month|half-year|week|day))?"
_UNIT = (re.compile(r"\bσε\s+((?:(?:εκατομμύρια|δισεκατομμύρια|χιλιάδες|τρισεκατομμύρια|εκατ\.|δισ\.|χιλ\.)\s+)?(?:δολάρια|ευρώ|λίρες|γεν|γουάν)(?:\s+ΗΠΑ)?" + _TIME_EL + ")", re.I),
         re.compile(r"\bin\s+((?:(?:US\s+)?\$\s?)?(?:(?:millions?|billions?|thousands?|trillions?)(?:\s+of)?)?\s*(?:US\s+|U\.S\.\s+)?(?:dollars|euros?|pounds|yen|USD|EUR|GBP)" + _TIME_EN + ")", re.I),
         re.compile(r"\b(?:μονάδα|μονάδες|units?)(?:\s+(?:των\s+)?αποδοχών|\s+of\s+(?:the\s+)?payoffs?)?\s*:\s*([^\n.;]{2,80})", re.I))
_PAYOFF_WORD = re.compile(r"\bαποδοχ\w+|\bαποδόσ\w+|\bκέρδ\w+|\bpayoffs?\b|\bprofits?\b", re.I)
_PROFIT = re.compile(r"\bκέρδ\w+|\bprofits?\b", re.I)


def _players(body: str, strategies: list[str]) -> dict[str, str] | None:
    """Both players or neither: a half-named game would put one firm's name next to "column player"."""
    out: dict[str, str] = {}
    for side, patterns in _PLAYERS.items():
        m = next((m for rx in patterns for m in [rx.search(body)] if m), None)
        if m and m.group(1) not in strategies:
            out[side] = m.group(1).strip()
    return out if len(out) == 2 and out["row"] != out["column"] else None


def _period(body: str) -> dict[str, str] | None:
    found = {}
    for m in _PERIOD.finditer(body):
        el, el_y, en, en_y, q1, y1, y2, q2 = m.groups()
        n = next(x for x in (el, en, q1, q2) if x).lower()
        found[f"Q{_ORDINAL.get(n) or int(n[0])} {el_y or en_y or y1 or y2}"] = m.group(0)
    return {"quarter": next(iter(found)), "as_written": next(iter(found.values()))} if len(found) == 1 else None


def _payoff_unit(body: str) -> str | None:
    lines = [ln for ln in body.split("\n") if _PAYOFF_WORD.search(ln)]
    found = {re.sub(r"\s+", " ", m.group(1)).strip() for rx in _UNIT for ln in (lines if rx is not _UNIT[2] else [body]) for m in rx.finditer(ln)}
    return next(iter(found)) if len(found) == 1 else None


def read(question: str, strategies: list[str], labels: dict[str, str] | None = None) -> dict[str, Any]:
    """Everything the question declares about its game. Two different values for one fact leave it empty."""
    body = without_labels(question, labels or {})
    route = next((m for rx in _ROUTE for m in [rx.search(body)] if m), None)
    unit = _payoff_unit(body)
    profits = any(_stated(_PROFIT, s) and (_PAYOFF_WORD.search(_PROFIT.sub("", s)) or any(rx.search(s) for rx in _UNIT))
                  for s in re.split(r"(?<=[.;!?])\s+|\n+", body))
    return {"players": _players(body, strategies), "route": f"{route.group(1)}–{route.group(2)}" if route else None,
            "period": _period(body), "payoff_unit": unit, "payoff_measure": "profits" if profits else "payoffs",
            "passengers": bool(re.search(r"\bεπιβάτ\w+|\bpassengers?\b", question or "", re.I)),
            "payoff_provenance": provenance(body, profits)}


# ------------------------------------------------------------------ which results the question asks for
OUTPUTS: dict[str, tuple[str, str]] = {
    "payoff_matrix": ("πίνακας αποδοχών", "payoff matrix"),
    "best_responses": ("βέλτιστες αποκρίσεις", "best responses"),
    "pure_nash_equilibria": ("ισορροπίες Nash σε καθαρές στρατηγικές", "pure-strategy Nash equilibria"),
    "dominant_strategies": ("κυρίαρχες στρατηγικές", "dominant strategies"),
    "mixed_nash_equilibria": ("ισορροπία Nash σε μικτές στρατηγικές", "mixed-strategy Nash equilibrium"),
    "mixed_expected_payoffs": ("αναμενόμενες αποδοχές της μικτής ισορροπίας", "expected payoffs of the mixed equilibrium"),
    "pareto_efficient": ("αποτελέσματα Pareto-efficient", "Pareto-efficient outcomes"),
    "max_joint_payoff": ("μέγιστο άθροισμα αποδοχών", "largest sum of payoffs"),
    "interpretation": ("ερμηνεία και όρια", "interpretation and limits"),
}
_ASKS = {k: re.compile(rx, re.I) for k, rx in {
    "payoff_matrix": r"payoff\s+matri|πίνακα?\w*\s+(?:των\s+)?αποδοχ",
    "best_responses": r"best[- ]respons|(?:βέλτιστ|καλύτερ)\w+\s+αποκρ",
    "pure_nash_equilibria": r"\bnash\b|pure[- ]strateg|καθαρ\w+\s+στρατηγικ|ισορροπί",
    "dominant_strategies": r"\bdominan|κυρίαρχ|κυριαρχ",
    "mixed_nash_equilibria": r"mixed|μικτ",
    "mixed_expected_payoffs": r"expected\s+pay|αναμενόμεν\w+\s+(?:αποδο|κέρδ)",
    "pareto_efficient": r"pareto",
    "max_joint_payoff": r"(?:joint|combined|sum\s+of)[^.\n]{0,30}pay|maximi[sz]\w+[^.\n]{0,40}(?:sum|joint|total)|άθροισμ\w*[^.\n]{0,30}(?:αποδοχ|κερδ)|(?:κοινό|μέγιστο)\s+(?:\w+\s+)?άθροισμ",
    "interpretation": r"interpret|explain|\blimits?\b|limitation|ερμην|εξήγησ|\bόρια\b|περιορισμ",
}.items()}
_ONLY_SOME = re.compile(r"\bpure\b|καθαρ\w+|mixed|μικτ", re.I)      # the question itself says which kind it wants
_STATIC = ("λύνονται μόνο στατικά παίγνια 2×2 με τις αποδοχές της ερώτησης· η μέθοδος δεν έχει υλοποιηθεί",
           "only static 2x2 games with the payoffs of the question are solved; this method is not implemented")
UNSUPPORTED: dict[str, tuple[re.Pattern, tuple[str, str], tuple[str, str]]] = {k: (re.compile(rx, re.I), names, why) for k, (rx, names, why) in {
    "correlated_equilibrium": (r"correlated\s+equilibri|συσχετισμέν\w+\s+ισορροπ", ("συσχετισμένη ισορροπία", "correlated equilibrium"), _STATIC),
    "sequential_game": (r"subgame|stackelberg|extensive[- ]form|sequential\s+(?:game|move|equilibri)|υποπαιγνί|διαδοχικ\w+\s+(?:παίγν|παιγν|κινήσ)|δυναμικ\w+\s+(?:παίγν|παιγν)",
                        ("παίγνιο με διαδοχικές κινήσεις", "sequential game"), _STATIC),
    "repeated_game": (r"repeated\s+game|folk\s+theorem|επαναλαμβανόμεν\w+\s+(?:παίγν|παιγν)", ("επαναλαμβανόμενο παίγνιο", "repeated game"), _STATIC),
    "evolutionary_stability": (r"evolutionar\w+\s+stab|\bESS\b|εξελικτικ\w+\s+(?:σταθερ|ευσταθ)", ("εξελικτικά σταθερή στρατηγική", "evolutionarily stable strategy"), _STATIC),
    "equilibrium_refinement": (r"trembling|proper\s+equilibri|risk[- ]dominan|κυριαρχί\w+\s+κινδύνου", ("επιλογή μεταξύ ισορροπιών (refinement)", "equilibrium refinement"), _STATIC),
    "security_strategy": (r"\bmaximin|\bminimax|\bminmax|security\s+(?:level|strateg)|μεγιστοελάχιστ|ελαχιστομέγιστ|στρατηγικ\w+\s+ασφάλειας", ("στρατηγικές maximin και minimax", "maximin and minimax strategies"), _STATIC),
    "iterated_elimination": (r"iterat\w+\s+(?:\w+\s+){0,2}?(?:elimination|deletion|dominance)|rationali[sz]ab|επαναληπτικ\w+\s+(?:απαλοιφ|απαλειφ|διαγραφ|εξάλειψ)|διαδοχικ\w+\s+(?:απαλοιφ|απαλειφ|διαγραφ|εξάλειψ)|εκλογικεύσιμ",
                             ("διαδοχική απαλοιφή κυριαρχούμενων στρατηγικών", "iterated elimination of dominated strategies"), _STATIC),
    "incomplete_information": (r"bayes\w*[- ](?:nash|game|equilibri)|(?:incomplete|private|asymmetric)\s+information|(?:ελλιπ|ατελ|ασύμμετρ|ιδιωτικ)\w+\s+πληροφόρησ|(?:παίγνι|ισορροπί)\w*\s+(?:\w+\s+)?bayes",
                               ("παίγνιο με ελλιπή πληροφόρηση", "game with incomplete information"), _STATIC),
    "quantal_response": (r"quantal|logit\s+equilibri|level[- ]k\b", ("ισορροπία quantal response", "quantal response equilibrium"), _STATIC),
    "price_of_anarchy": (r"price\s+of\s+(?:anarchy|stability)|(?:τίμημα|κόστος)\w*\s+της\s+αναρχίας", ("τίμημα της αναρχίας", "price of anarchy"), _STATIC),
    "bargaining_solution": (r"nash\s+bargaining|shapley|kalai|διαπραγματευτικ\w+\s+λύσ", ("λύση διαπραγμάτευσης", "bargaining solution"), _STATIC),
    "welfare_analysis": (r"consumer\s+surplus|deadweight|social(?:ly)?\s+(?:welfare|optim)|welfare\s+(?:analys|effect)|πλεόνασμα\w*\s+(?:του\s+|των\s+)?καταναλωτ|κοινωνικ\w+\s+(?:ευημερ|βέλτιστ|όφελ)",
                         ("ανάλυση κοινωνικής ευημερίας", "social-welfare analysis"),
                         ("χρειάζεται υπόδειγμα ευημερίας με στοιχεία για καταναλωτές και τρίτους, που δεν υπάρχει· το άθροισμα αποδοχών δεν το αντικαθιστά",
                          "it needs a welfare model with data on consumers and third parties, which does not exist; the sum of payoffs does not stand in for it")),
}.items()}


_OF_FIXED = {k: re.compile(rx, re.I) for k, rx in {
    "mixed_nash_equilibria": r"mixed[- ]strateg|mixed\s+(?:nash|equilibri)|μικτ\w+\s+(?:στρατηγικ|ισορροπ)",
    "dominant_strategies": r"dominan\w+\s+strateg|(?:κυρίαρχ|κυριαρχ)\w+\s+στρατηγικ",
    "pareto_efficient": r"\bpareto\b",
    "max_joint_payoff": r"(?:joint|combined|sum\s+of)[^.\n]{0,30}payoff|άθροισμ\w*[^.\n]{0,30}αποδοχ",
}.items()}


def fixed_game_equilibria(gt: dict[str, Any], el: bool) -> str:
    """The pure-strategy equilibria of KAIROS's own fixed game WITH their payoffs, copied from the structured result."""
    n = (lambda x: str(x).replace(".", ",")) if el else str

    def one(e: dict[str, Any]) -> str:
        (a, b), (p, q) = e["profile"], e["payoff"]
        if p == q:
            return f"({a}, {b}) με αποδοχή {n(p)} για κάθε παίκτη" if el else f"({a}, {b}) with payoff {n(p)} for each player"
        return f"({a}, {b}) με αποδοχές {n(p)} για τον πρώτο και {n(q)} για τον δεύτερο παίκτη" if el else f"({a}, {b}) with payoffs {n(p)} for the first and {n(q)} for the second player"
    eqs = [one(e) for e in gt["nash_equilibria"]]
    if not eqs:
        return "δεν έχει ισορροπία Nash σε καθαρές στρατηγικές" if el else "has no Nash equilibrium in pure strategies"
    if len(eqs) == 1:
        return f"έχει μία ισορροπία Nash σε καθαρές στρατηγικές: {eqs[0]}" if el else f"has one pure-strategy Nash equilibrium: {eqs[0]}"
    return (f"έχει {len(eqs)} ισορροπίες Nash σε καθαρές στρατηγικές: " if el else f"has {len(eqs)} pure-strategy Nash equilibria: ") + ("· " if el else "; ").join(eqs)


def asked_of_fixed_game(question: str) -> list[str]:
    """Outputs asked of KAIROS's own fixed game that its workflow does not compute."""
    from .workflow_plan import asks
    text = asks(question)
    return [k for k, rx in _OF_FIXED.items() if _stated(rx, text)]


def requested(question: str, labels: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
    """(supported outputs, unsupported methods) the question asks for. A question that names no output asks for all of them."""
    from .workflow_plan import asks
    text = asks(without_labels(question, labels or {}))
    named = [k for k, rx in _ASKS.items() if _stated(rx, text)]
    if "pure_nash_equilibria" in named and not _ONLY_SOME.search(text):       # "all Nash equilibria": the mixed ones too
        named = [k for k in _ASKS if k in named or k == "mixed_nash_equilibria"]
    return named or list(OUTPUTS), [k for k, (rx, _, _) in UNSUPPORTED.items() if _stated(rx, text)]
