"""Explicit sector codes named in a natural-language question, and what the question says about them.

A question such as "Compare crisis resilience across C10–C12, R–S and M" must become the same
structured request as ``sectors: ["C10-C12", "R-S", "M"]``. This module reads the codes the user
actually typed — section letters (``M``), sub-sector bands (``C10-C12``, ``R-S``) and single
sub-sector codes (``G45``) — and nothing else:

* every dash variant (hyphen, en/em dash, minus, non-breaking hyphen) is one range separator;
* a range is ONE code: ``R–S`` is the band R-S, never sectors R and S; ``C10–C12`` is never C;
* a code-shaped mention that is not supported (``X99``, ``C10–C13``, ``R–T``) is reported as
  unsupported — it is never dropped and never replaced by a neighbouring sector;
* the user's order is kept, duplicates are removed;
* a single letter is a sector only in sector context: next to a sector word ("sector M", "κλάδος M",
  "NACE N"), in a list of sector codes, or after an article once the question is clearly about
  sectors. A symbol the question defines or uses as a strategy ("N = no investment", "(I,N)") is not
  a sector, and neither is a pronoun, an article or an abbreviation (``I``, ``A``, ``R&D``, ``U.S.``).

A mention is not always a choice. ``parse_constraints`` keeps the three meanings apart:

  "εκτός του M", "όχι τον M", "except M"                 M is EXCLUDED
  "μην επιλέξεις (σιωπηρά) μόνο τον M", "not only M"     M is allowed; analysing ONLY M is forbidden
  "τον κλάδο M", "M, F and J"                            M is REQUESTED

Pure text processing: no analytical calculation is touched.
"""
from __future__ import annotations

import re
from typing import Any

from . import nace

# hyphen-minus, hyphen, non-breaking hyphen, figure dash, en dash, em dash, horizontal bar, minus sign,
# small hyphen-minus, fullwidth hyphen-minus
_DASHES = "‐‑‒–—―−﹘﹣－"
_DASH_RE = re.compile(f"[{_DASHES}]")

_CODE_D = r"[A-Z]\d{2}[A-Z]?"                       # a sub-sector code with digits: C10, G45, L68A, Q87
_RANGE_D = re.compile(rf"(?<![\w])({_CODE_D})\s*-\s*({_CODE_D})(?![\w-])", re.I)
_RANGE_L = re.compile(r"(?<![\w&.])([A-U])\s*-\s*([A-U])(?![\w&-])")       # R-S, M-N, D-E (upper case only)
_SINGLE_D = re.compile(rf"(?<![\w-])({_CODE_D})(?![\w-])", re.I)
_BARE = re.compile(r"(?<![\w&.-])([A-Z])(?![\w&-]|\.[A-Z])")
_LOWER_AFTER_CUE = re.compile(r"\bsectors?\s+([a-s])(?![\w&-])")             # "sector c"

_ARTICLE = r"(?:the|τον|την|το|τους|τις|τα|του|της|των|τη|ο|η|οι)"
_SECTOR_WORD = r"(?:nace(?:\s+rev\.?\s*2)?|sectors?|sections?|κλάδ\w*|κλαδ\w*|τομέ\w*|τομε\w*)"
_CUE_BEFORE = re.compile(rf"{_SECTOR_WORD}(?:\s+(?:nace|code|codes|section|sections|με\s+κωδικό))?[\s:\-«\"'“(]*$", re.I)
_CUE_AFTER = re.compile(r"^[»\"'”)]*\s+(?:sectors?|section|industry)\b", re.I)
_LIST_GAP = re.compile(rf"^[\s,/&]*(?:(?:and|or|vs\.?|versus|with|και|ή|καθώς\s+και)\b[\s,]*)?"
                       rf"(?:{_ARTICLE}\s+)?(?:{_SECTOR_WORD}\s+)?$", re.I)
_AFTER_FUNCTION_WORD = re.compile(rf"(?:\b(?:in|for|of|to|and|or|with|versus|vs\.?|between|και|ή|στον|στους|στην|στο|σε|για|με)"
                                  rf"|\b{_ARTICLE})\s+$", re.I)
_PRONOUN_LIKE = {"I", "A"}

# "N = μη επένδυση", "I := invest", "(I,N)", "p(I)": the letter is a symbol of the question, not a NACE code
_SYMBOL_DEF = re.compile(r"(?<![\w])([A-Z])\s*(?::=|≡|=(?!=))")
_SYMBOL_TUPLE = re.compile(r"\(\s*([A-Z])\s*[,;]\s*([A-Z])\s*\)")
_SYMBOL_PROB = re.compile(r"\b[pPqQ]\s*\(\s*([A-Z])\s*\)")
# "options A, B and C", "firm M": a labelled thing, not a sector
_OTHER_LABEL = re.compile(r"(?:options?|scenarios?|plans?|variants?|groups?|cases?|players?|strateg(?:y|ies)|firms?|compan(?:y|ies)|"
                          r"grade|class|vitamins?|categor(?:y|ies)|επιλογ\w+|σενάρι\w+|σχέδι\w+|ομάδ\w+|περίπτωσ\w+|περιπτώσ\w+|στρατηγικ\w+|"
                          r"παίκτ\w+|εταιρ\w+|επιχείρησ\w+|επιχειρήσ\w+|κατηγορί\w+)[\s:«\"'“(]*$", re.I)

# ------------------------------------------------------------------ negation
_CLAUSE_END = re.compile(r"[.;!?·\n](?:\s|$)|\b(?:αλλά|όμως|ενώ|but|however|whereas)\b", re.I)
_ONLY = r"(?:μόνο(?:ν)?|μονάχα|αποκλειστικά|only|just|solely|exclusively)"
_SILENT = r"(?:σιωπηρ\w+|αυθαίρετ\w+|silently|implicitly|by\s+default|default\s+to|arbitrarily)"
_NEG = r"(?:μην?|δεν|όχι|χωρίς\s+να|not|don'?t|never|without)"
_NEG_ONLY = re.compile(rf"\b{_NEG}\b[^.;!?,\n]{{0,80}}?\b(?:{_ONLY}|{_SILENT})\b[^.;!?\n]{{0,40}}$", re.I)
_NEG_ANY = re.compile(rf"\b{_NEG}\b[^.;!?\n]{{0,60}}$", re.I)
_ONLY_AFTER = re.compile(rf"^[»\"'”)]*\s*(?:{_ONLY}|alone|{_SILENT})\b", re.I)
_NOT_ONLY_BUT = re.compile(rf"\b(?:όχι|not)\s+{_ONLY}\s+(?:(?:για|σε|in|for|{_ARTICLE}|στον|στους|{_SECTOR_WORD})\s+)*$", re.I)
_ONE_SECTOR = re.compile(rf"\b{_NEG}\b[^.;!?\n]{{0,80}}?\b(?:{_ONLY}|{_SILENT})\b[^.;!?\n]{{0,20}}\b(?:έναν?|ένας|one|a\s+single)\s+"
                         rf"(?:μόνο\s+)?{_SECTOR_WORD}", re.I)
_EXCLUDE = re.compile(
    rf"(?:\b(?:εκτός|πλην|εξαιρουμέν\w*|εξαιρώντας|εξαίρεσε|εξαίρεση|αφαίρεσε|χωρίς|δίχως|όχι|ούτε|except(?:\s+for)?|excluding|exclude|"
    rf"without|other\s+than|apart\s+from|aside\s+from|leav(?:e|ing)\s+out|omit|skip|not)\b"
    rf"|\bμην\s+(?:\w+\s+)?(?:συμπεριλάβεις|βάλεις|αναλύσεις|επιλέξεις|χρησιμοποιήσεις|τρέξεις|εξετάσεις|πάρεις|συγκρίνεις)\b"
    rf"|\b(?:do\s+not|don'?t|never)\s+(?:include|analy[sz]e|use|run|select|choose|pick|consider|compare)\b)"
    rf"(?:\s+(?:από|of|for|from|in|για|σε|στον|στους|και|{_ARTICLE}|{_SECTOR_WORD}|code))*[\s:«\"'“(]*$", re.I)
_BESIDES = re.compile(r"\b(?:εκτός\s+από|besides|apart\s+from|aside\s+from)\b", re.I)
_ALSO = re.compile(rf"^[^.;!?\n]{{0,12}},[^.;!?\n]{{0,60}}\b(?:και\s+{_ARTICLE}|επίσης|also|too|as\s+well)\b", re.I)
_EXCLUDED_AFTER = re.compile(r"^[»\"'”)]*\s*(?:να\s+)?(?:εξαιρε\w+|εξαιρούν\w+|excluded|left\s+out)\b", re.I)


def normalise_dashes(text: str) -> str:
    return _DASH_RE.sub("-", text or "")


def _bands() -> set[str]:
    from .router import _SUBSECTOR_CODES            # lazy: router imports this module
    return set(_SUBSECTOR_CODES)


def _canon(code: str) -> str:
    return re.sub(r"\s+", "", code).upper()


def symbols(question: str) -> set[str]:
    """Single letters the question itself uses as symbols (strategies, probabilities), not as sectors."""
    t = question or ""
    out = {m.group(1) for m in _SYMBOL_DEF.finditer(t)} | {m.group(1) for m in _SYMBOL_PROB.finditer(t)}
    for m in _SYMBOL_TUPLE.finditer(t):
        out |= {m.group(1), m.group(2)}
    return out


def _scan(text: str) -> list[dict[str, Any]]:
    """Every sector-code mention, in text order: {code, start, end, valid, kind}."""
    allowed = set(nace.SECTIONS) | _bands()
    items: list[dict[str, Any]] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    def add(m: re.Match, code: str, kind: str) -> None:
        a, b = m.span()
        if not free(a, b):
            return
        taken.append((a, b))
        items.append({"code": code, "start": a, "end": b, "valid": code in allowed, "kind": kind})

    for m in _RANGE_D.finditer(text):
        add(m, _canon(f"{m.group(1)}-{m.group(2)}"), "range")
    for m in _RANGE_L.finditer(text):
        add(m, _canon(f"{m.group(1)}-{m.group(2)}"), "range")
    for m in _SINGLE_D.finditer(text):
        add(m, _canon(m.group(1)), "code")

    sym = symbols(text)
    letters = [{"code": m.group(1), "start": m.start(), "end": m.end(), "valid": m.group(1) in nace.SECTIONS, "kind": "letter"}
               for m in _BARE.finditer(text) if free(*m.span())]
    letters += [{"code": m.group(1).upper(), "start": m.start(1), "end": m.end(1), "valid": True, "kind": "letter"}
                for m in _LOWER_AFTER_CUE.finditer(text) if m.group(1) != "a" and free(*m.span(1))]
    letters.sort(key=lambda i: i["start"])

    def adjacent(x: dict, y: dict) -> bool:
        a, b = (x, y) if x["end"] <= y["start"] else (y, x)
        gap = text[a["end"]:b["start"]]
        return len(gap) <= 24 and bool(_LIST_GAP.match(gap))

    def cued(it: dict) -> bool:
        return bool(_CUE_BEFORE.search(text[:it["start"]]) or _CUE_AFTER.search(text[it["end"]:]))

    accepted = list(items) + [i for i in letters if cued(i)]
    pending = [i for i in letters if i not in accepted and i["code"] not in sym]
    # a list without any sector word ("M and J") counts when it holds two or more unambiguous letters and is
    # not a list of something else ("options A, B and C")
    runs: list[list[dict]] = []
    for it in pending:
        if runs and adjacent(runs[-1][-1], it):
            runs[-1].append(it)
        else:
            runs.append([it])
    for run in runs:
        if _OTHER_LABEL.search(text[:run[0]["start"]]):
            pending = [i for i in pending if i not in run]
        elif sum(i["valid"] and i["code"] not in _PRONOUN_LIKE for i in run) >= 2:
            accepted += run
    if not accepted:                              # "όχι τον M", "except M": the negation itself is the sector context
        accepted = [i for i in pending if i["valid"] and i["code"] not in _PRONOUN_LIKE
                    and (role_at(text, i["start"], i["end"]) != "requested" or _EXCLUDE.search(_clause_left(text, i["start"])))]
    # grow lists from anything accepted ("C10-C12, R-S, M και F"), pronoun-like letters included
    grew = True
    while grew:
        grew = False
        for it in pending:
            if it not in accepted and any(adjacent(it, o) for o in accepted):
                accepted.append(it)
                grew = True
    # once the question is clearly about sectors, "στον F", "for J" or "not K" names one too
    if accepted:
        for it in pending:
            left = _clause_left(text, it["start"])
            if (it not in accepted and it["valid"] and it["code"] not in _PRONOUN_LIKE
                    and (_AFTER_FUNCTION_WORD.search(left) or _EXCLUDE.search(left))):
                accepted.append(it)
    accepted.sort(key=lambda i: i["start"])
    for i, it in enumerate(accepted):
        it["_prev_adjacent"] = i > 0 and adjacent(accepted[i - 1], it)
    return accepted


def _clause_left(text: str, start: int) -> str:
    cut = 0
    for m in _CLAUSE_END.finditer(text, 0, start):
        cut = m.end()
    return text[cut:start]


def role_at(text: str, start: int, end: int) -> str:
    """What the sentence says about the sector mentioned at text[start:end]:
    "requested" | "excluded" | "forbidden_only" | "requested_not_only"."""
    left, right = _clause_left(text, start), text[end:end + 90]
    if _NOT_ONLY_BUT.search(left):
        return "requested_not_only"               # "όχι μόνο τον M, αλλά και τον F": M is wanted, but not alone
    if _NEG_ONLY.search(left) or (_NEG_ANY.search(left) and _ONLY_AFTER.search(right)):
        return "forbidden_only"
    if _EXCLUDED_AFTER.search(right):
        return "excluded"
    m = _EXCLUDE.search(left)
    if m:
        if _BESIDES.search(m.group(0)) and _ALSO.search(right):
            return "requested"                    # "εκτός από τον M, ανάλυσε και τον F": besides, not except
        return "excluded"
    return "requested"


def _components(code: str) -> list[str]:
    """Supported bands that contain a single sub-sector code: C11 -> [C10-C12]."""
    m = re.fullmatch(r"([A-Z])(\d{2})", code)
    if not m:
        return []
    out = []
    for band in _bands():
        r = re.fullmatch(r"([A-Z])(\d{2})-([A-Z])(\d{2})", band)
        if r and r.group(1) == r.group(3) == m.group(1) and int(r.group(2)) <= int(m.group(2)) <= int(r.group(4)):
            out.append(band)
    return out


def parse_constraints(question: str) -> dict[str, Any]:
    """What the question says about sectors, as data (codes only; sector WORDS are the router's):

    requested_sectors       supported codes the user asks for, in the user's order
    excluded_sectors        codes the user rules out
    forbidden_only_sector   the code that must not be the only (or a silently chosen) sector, or None
    forbid_single_sector    True when no single sector may stand in for the request
    all_sectors             the question asks about every sector
    sector_scope            "explicit" | "sections" | "unspecified"
    unsupported             code-shaped mentions that are not supported (never replaced)
    unsupported_components  codes that exist only inside a requested band (C11 in C10-C12)
    conflicting_sectors     codes both requested and excluded; the exclusion wins"""
    from .resilience_all import names_every_sector
    text = normalise_dashes(question or "")
    req: list[str] = []
    exc: list[str] = []
    only: list[str] = []
    bad: list[str] = []
    role = "requested"
    for it in _scan(text):
        own = role_at(text, it["start"], it["end"])
        # a list shares the role of its first item: "εκτός των M, N και O"
        role = role if (own == "requested" and it["_prev_adjacent"]) else own
        if not it["valid"]:
            bucket = [bad]
        elif role == "excluded":
            bucket = [exc]
        elif role == "forbidden_only":
            bucket = [only]
        elif role == "requested_not_only":
            bucket = [only, req]
        else:
            bucket = [req]
        for b in bucket:
            if it["code"] not in b:
                b.append(it["code"])
    conflicts = [c for c in req if c in exc]
    req = [c for c in req if c not in exc]
    comp = [c for c in bad if any(b in req for b in _components(c))]
    everything = names_every_sector(question or "")
    return {
        "requested_sectors": req, "excluded_sectors": exc,
        "forbidden_only_sector": only[0] if only else None, "forbidden_only_sectors": only,
        "forbid_single_sector": bool(only) or bool(_ONE_SECTOR.search(text)),
        "all_sectors": everything,
        "sector_scope": "sections" if everything else ("explicit" if req else "unspecified"),
        "unsupported": [c for c in bad if c not in comp], "unsupported_components": comp,
        "conflicting_sectors": conflicts,
    }


def parse_sector_mentions(question: str) -> dict[str, list[str]]:
    """-> {"sectors": supported codes the user asks for, in the user's order, "unsupported": code-shaped
    mentions that are not supported (order kept)}. Words ("manufacturing") are not read here; excluded
    codes and codes named only to forbid choosing them alone are not in "sectors"."""
    c = parse_constraints(question)
    return {"sectors": c["requested_sectors"], "unsupported": c["unsupported"]}


def expand_all(excluded: list[str], scope: str = "sections") -> list[str]:
    """Every supported sector of ``scope`` minus the excluded ones (a band that spans an excluded section goes too)."""
    from .resilience_all import covered_sections, resolve_requested
    codes, _ = resolve_requested(None, scope)
    gone = set(excluded)
    whole = {c for c in excluded if c in nace.SECTIONS}
    return [c for c in codes if c not in gone and not (c not in nace.SECTIONS and whole & set(covered_sections(c)))]


def mask_codes(question: str) -> str:
    """The question with every code-shaped mention (supported or not) and every symbol blanked out, dashes
    normalised — so neither a range nor a strategy symbol is ever re-read as sector letters."""
    text = normalise_dashes(question or "")
    for it in sorted(_scan(text), key=lambda i: -i["start"]):
        text = text[:it["start"]] + " " * (it["end"] - it["start"]) + text[it["end"]:]
    return text


def multi_sector_request(question: str) -> dict[str, list[str]] | None:
    """The structured multi-sector request a resilience question contains, or None.

    Returned when the question has resilience intent, does not ask for ALL sectors, and either names
    two or more supported sectors or names any unsupported code (which must be clarified, never
    replaced). One supported sector and nothing else is an ordinary single-sector question."""
    from .resilience_all import wants_all_sectors
    from .router import _RESILIENCE_INTENT
    q = (question or "").lower()
    if wants_all_sectors(question) or not any(kw in q for kw in _RESILIENCE_INTENT):
        return None
    p = parse_sector_mentions(question)
    if len(p["sectors"]) >= 2 or p["unsupported"]:
        return p
    return None


def clarification_text(p: dict[str, list[str]], el: bool = False) -> str:
    bands = ", ".join(sorted(_bands()))
    bad = ", ".join(p["unsupported"])
    known = ", ".join(p["sectors"])
    if el:
        return (f"Δεν αντιστοιχίζεται σε υποστηριζόμενο κωδικό κλάδου: {bad}. " + (f"Αναγνώρισα: {known}. " if known else "")
                + "Δεν θα βάλω άλλον κλάδο στη θέση του. Στείλε ξανά την ερώτηση με υποστηριζόμενους κωδικούς: ενότητες "
                f"{', '.join(nace.SECTIONS)} ή ομάδες υποκλάδων {bands}.")
    lead = (f"I could not match {bad} to a supported sector code. "
            + (f"I did recognise: {known}. " if known else "")
            + "I will not substitute a different sector. ")
    return (lead + "Please send the question again using supported codes — sections "
            f"{', '.join(nace.SECTIONS)} or sub-sector bands: {bands}.")
