"""Explicit sector codes named in a natural-language question.

A question such as "Compare crisis resilience across C10–C12, R–S and M" must become the same
structured request as ``sectors: ["C10-C12", "R-S", "M"]``. This module reads the codes the user
actually typed — section letters (``M``), sub-sector bands (``C10-C12``, ``R-S``) and single
sub-sector codes (``G45``) — and nothing else:

* every dash variant (hyphen, en/em dash, minus, non-breaking hyphen) is one range separator;
* a range is ONE code: ``R–S`` is the band R-S, never sectors R and S; ``C10–C12`` is never C;
* a code-shaped mention that is not supported (``X99``, ``C10–C13``, ``R–T``) is reported as
  unsupported — it is never dropped and never replaced by a neighbouring sector;
* the user's order is kept, duplicates are removed;
* bare letters are accepted only when they cannot be a pronoun, an article or an abbreviation
  (``I``/``A`` need list context; ``R&D``, ``R²``, ``U.S.`` are not sectors).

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
_SECTOR_WORD_BEFORE = re.compile(r"sectors?\s*[:\-]?\s*$", re.I)
_LIST_GAP = re.compile(r"^[\s,/&]*(?:(?:and|or|vs\.?|versus|with|και)\b[\s,]*)?$", re.I)
_PRONOUN_LIKE = {"I", "A"}


def normalise_dashes(text: str) -> str:
    return _DASH_RE.sub("-", text or "")


def _bands() -> set[str]:
    from .router import _SUBSECTOR_CODES            # lazy: router imports this module
    return set(_SUBSECTOR_CODES)


def _canon(code: str) -> str:
    return re.sub(r"\s+", "", code).upper()


def _scan(text: str) -> list[dict[str, Any]]:
    """Every code-shaped mention, in text order: {code, start, end, valid, kind}."""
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

    strong = list(items)

    def adjacent(a: int, b: int, others: list[dict[str, Any]]) -> bool:
        for o in others:
            gap = text[o["end"]:a] if o["end"] <= a else text[b:o["start"]] if o["start"] >= b else None
            if gap is not None and len(gap) <= 12 and _LIST_GAP.match(gap):
                return True
        return False

    plain: list[dict[str, Any]] = []
    weak: list[re.Match] = []
    for m in _BARE.finditer(text):
        a, b = m.span()
        if not free(a, b):
            continue
        tok = m.group(1)
        if tok in nace.SECTIONS and tok not in _PRONOUN_LIKE:
            plain.append({"code": tok, "start": a, "end": b, "valid": True, "kind": "letter"})
        else:
            weak.append(m)
    items.extend(plain)
    for m in weak:             # I / A / letters outside the registry: only inside an explicit list
        a, b = m.span()
        tok = m.group(1)
        if _SECTOR_WORD_BEFORE.search(text[:a]) or adjacent(a, b, strong + plain):
            items.append({"code": tok, "start": a, "end": b, "valid": tok in nace.SECTIONS, "kind": "letter"})
    items.sort(key=lambda i: i["start"])
    return items


def parse_sector_mentions(question: str) -> dict[str, list[str]]:
    """-> {"sectors": supported codes in the user's order, "unsupported": code-shaped mentions that are
    not supported (order kept)}. Words ("manufacturing") are not read here."""
    sectors: list[str] = []
    unsupported: list[str] = []
    for it in _scan(normalise_dashes(question or "")):
        bucket = sectors if it["valid"] else unsupported
        if it["code"] not in bucket:
            bucket.append(it["code"])
    return {"sectors": sectors, "unsupported": unsupported}


def mask_codes(question: str) -> str:
    """The question with every code-shaped mention (supported or not) blanked out, dashes normalised —
    so a range is never re-read as its letters."""
    text = normalise_dashes(question or "")
    for it in sorted(_scan(text), key=lambda i: -i["start"]):
        if it["kind"] in ("range", "code"):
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


def clarification_text(p: dict[str, list[str]]) -> str:
    bands = ", ".join(sorted(_bands()))
    bad = ", ".join(p["unsupported"])
    known = ", ".join(p["sectors"])
    lead = (f"I could not match {bad} to a supported sector code. "
            + (f"I did recognise: {known}. " if known else "")
            + "I will not substitute a different sector. ")
    return (lead + "Please send the question again using supported codes — sections "
            f"{', '.join(nace.SECTIONS)} or sub-sector bands: {bands}.")
