"""Claims a narrative may not make, checked by code before it is shown (answer.validate_narrative).

A model writing about a correlation tends to upgrade it. Each rule below is one upgrade that was observed or
that the numbers cannot carry:

  R² is not a share of dependence         "εξαρτάται κατά 93,9%" for a within-R² of 0.939
  nothing here proves anything            "αποδεικνύει", "proves"
  correlation is not causation            "η συσχέτιση δείχνει ότι το X προκαλεί το Y"
  an elasticity of two volumes            is not the effect of a price or cost shock
  finishing without an error              is not a validation
  a sector label                          must be a sector that was analysed

A denial ("δεν αποδεικνύει", "is not evidence that ... causes") is what a careful text says and always passes.
Pure text checks: they return violations, never rewrite, and never touch a number.
"""
from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?;·])\s+|\n+")
_NEG = re.compile(r"\b(?:δεν|μην?|όχι|ούτε|χωρίς|καμία|κανένα\w*|not|no|never|cannot|without|nor|neither)\b|n['’]t\b", re.I)

_PROOF = re.compile(r"\bαποδεικν\w+|\bαποδεί(?:ξ|χ)\w+|\bαπόδειξη\b|\bαποδεδειγμέν\w+|\bprov(?:es?|ed|en|ing)\b|\bproof\b|\bdemonstrat(?:es?|ed)\s+that\b", re.I)
_DEPENDS = re.compile(r"\bεξαρτ(?:άται|ώνται|ώμεν\w+|άτ\w+)|\bεξάρτησ\w*|\bοφείλ(?:εται|ονται)|\bκαθορίζ(?:εται|ονται)|\bπροέρχ(?:εται|ονται)"
                      r"|\bdepend(?:s|ent|ence)?\b|\bdue\s+to\b|\battributable\b|\bdetermined\s+by\b", re.I)
_PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|percent\b|τοις\s+εκατό)", re.I)
_R2 = re.compile(r"R\s*(?:²|2|\^2)|r-squared", re.I)
_R2_VALUE = re.compile(r"(?:R\s*(?:²|2)|r-squared)[^\d\n]{0,12}(0?[.,]\d+|1(?:[.,]0+)?)", re.I)
_ASSOCIATION = re.compile(r"συσχέτισ\w*|συσχετί\w*|συμμεταβολ\w*|κοιν\w+\s+κίνησ\w*|ελαστικότητ\w*|\bgranger\b|\bcorrelat\w*|\bassociat\w*|co-?movement|elasticit\w*", re.I)
_CAUSES = re.compile(r"\bπροκαλ\w+|\bαιτία\b|\bοδηγ(?:εί|ούν)\s+σε\b|\bέχει\s+ως\s+αποτέλεσμα\b|\bεπιφέρ\w+|\bcaus(?:e|es|ed|ing)\b|\bleads?\s+to\b|\bresults?\s+in\b|\bdrives?\b", re.I)
_ELASTICITY = re.compile(r"ελαστικότητ\w*|elasticit\w*", re.I)
_PRICE_SHOCK = re.compile(r"\bσοκ\b|\bshock\w*|αύξησ\w*\s+(?:\w+\s+){0,3}(?:κόστ\w+|τιμ\w+)|(?:cost|price)\s+(?:increase|rise|shock)|(?:increase|rise)\s+in\s+(?:\w+\s+){0,3}(?:costs?|prices?)", re.I)
_FINISHED = re.compile(r"εκτελέστηκ\w+|ολοκληρώθηκ\w+|\b\d+\s*/\s*\d+\b|\bcompleted\b|\bexecuted\b|\bfinished\b|\bran\b", re.I)
_VALIDATED = re.compile(r"επικυρ\w+|επαληθε\w+|\bvalidat\w+|\bverified\b", re.I)
_SECTOR_REF = re.compile(r"\b(?:sectors?|κλάδο(?:ς|υ|ι|υς)?|κλάδων|τομέα(?:ς)?|τομείς|τομέων)\s+([A-S](?:\d{2}[A-Z]?)?(?:[-–][A-S]?\d{0,2})?)(?![\w-])")


def _claimed(sent: str, m: re.Match) -> bool:
    return not _NEG.search(sent[max(0, m.start() - 70):m.start()])


def check_claims(text: str, facts: str = "") -> list[str]:
    """Violations in a narrative; ``facts`` is the deterministic text it was written from (its R² values)."""
    r2 = [float(v.replace(",", ".")) for v in _R2_VALUE.findall(facts or "")]
    out: list[str] = []
    for sent in _SENT.split(text or ""):
        s = sent.strip()
        if not s:
            continue
        m = _PROOF.search(s)
        if m and _claimed(s, m):
            out.append(f"claims proof (“{m.group(0)}”): the results are descriptive or model-based: “{s[:110]}”")
        m = _DEPENDS.search(s)
        if m and _claimed(s, m):
            pcts = [float(p.replace(",", ".")) for p in _PCT.findall(s)]
            if (pcts and _R2.search(s)) or any(abs(p - 100 * v) < 0.06 for p in pcts for v in r2):
                out.append(f"reads R² as a share of dependence; it is only the fit of a model: “{s[:110]}”")
        a, c = _ASSOCIATION.search(s), _CAUSES.search(s)
        if a and c and _claimed(s, c):
            out.append(f"turns an association into a cause: “{s[:110]}”")
        e, p = _ELASTICITY.search(s), _PRICE_SHOCK.search(s)
        if e and p and _claimed(s, p):
            out.append(f"uses an elasticity between two volumes as the effect of a price or cost shock: “{s[:110]}”")
        f, v = _FINISHED.search(s), _VALIDATED.search(s)
        if f and v and _claimed(s, v):
            out.append(f"presents completion without an error as a validation: “{s[:110]}”")
    return out[:8]


def check_sector_labels(text: str, analysed: list[str] | None) -> list[str]:
    """A sector the text names must be one the structured result rests on."""
    if not analysed:
        return []
    known = set(analysed)
    out = []
    for m in _SECTOR_REF.finditer(text or ""):
        code = m.group(1).replace("–", "-")
        if code not in known and f"names sector {code}, which was not analysed" not in out:
            out.append(f"names sector {code}, which was not analysed")
    return out[:4]
