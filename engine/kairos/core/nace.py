"""NACE Rev. 2 section table: the ground truth for every sector statement KAIROS makes.

The mapping is fixed by the classification, not interpretable: I is always
"Accommodation & food service", H is always "Transportation & storage". The
narrative layer must never hedge it ("usually means ... depending on the
codification" is wrong); `check_nace_facts()` fails a narrative that does, and
the explain prompt states the table (see answer._EXPLAIN_SYSTEM).

`SECTIONS` is the list the system itself displays (data/loader.NACE_SECTORS);
tests/test_conversation.py asserts the two stay identical.
"""
from __future__ import annotations
import re

SECTIONS: dict[str, str] = {
    "A": "Agriculture, forestry & fishing",
    "B": "Mining & quarrying",
    "C": "Manufacturing",
    "D": "Electricity & gas",
    "E": "Water supply & waste",
    "F": "Construction",
    "G": "Wholesale & retail trade",
    "H": "Transportation & storage",
    "I": "Accommodation & food service",
    "J": "Information & communication",
    "K": "Financial & insurance",
    "L": "Real estate",
    "M": "Professional, scientific & technical (KIBS)",
    "N": "Administrative & support services",
    "O": "Public administration & defence",
    "P": "Education",
    "Q": "Human health & social work",
    "R": "Arts, entertainment & recreation",
    "S": "Other services",
}

# Words that unambiguously belong to ONE section's label (used by check_nace_facts).
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "A": ("agricultur", "forestry", "fishing"), "B": ("mining", "quarry"),
    "C": ("manufacturing",), "D": ("electricity", "gas supply"), "E": ("water supply", "waste"),
    "F": ("construction",), "G": ("wholesale", "retail"), "H": ("transport", "storage"),
    "I": ("accommodation", "food service", "hospitality"), "J": ("information & communication",
                                                                  "information and communication"),
    "K": ("financial", "insurance"), "L": ("real estate",), "M": ("professional, scientific",),
    "N": ("administrative & support", "administrative and support"), "O": ("public administration",),
    "P": ("education",), "Q": ("health", "social work"), "R": ("arts, entertainment",),
    "S": ("other services",),
}


def label(code: str) -> str:
    return SECTIONS[code.upper()[0]]


def describe(code: str) -> str:
    """'C — Manufacturing' for a section, 'C10-C12 (within C — Manufacturing)' for a sub-sector."""
    code = code.upper()
    return f"{code} — {SECTIONS[code]}" if code in SECTIONS else f"{code} (within {code[0]} — {SECTIONS[code[0]]})"


_HEDGE = re.compile(
    r"(usually|typically|sometimes|can|may|might)\s+(also\s+)?(mean|refer|denote|stand)s?\b"
    r"|depend(s|ing)?\s+on\s+(the\s+)?(codification|classification|nomenclature|coding)"
    r"|codification\s+(used|varies)|\bor\s+sometimes\b", re.I)
_SECTION_REF = re.compile(r"\b(?:sector|section|nace)\s+([A-S])\b", re.I)
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")


def check_nace_facts(text: str) -> list[str]:
    """Violations: a sector letter paired with another section's label, or hedging the mapping."""
    out: list[str] = []
    for s in _SENT.split(text or ""):
        refs = {m.group(1).upper() for m in _SECTION_REF.finditer(s)}
        if not refs:
            continue
        low = s.lower()
        if _HEDGE.search(s):
            out.append(f"hedges/reinterprets the fixed NACE mapping: “{s.strip()[:140]}”")
            continue
        for r in refs:
            for other, words in _KEYWORDS.items():
                if other == r or other in refs:
                    continue
                for w in words:
                    # "sector I ... transportation" within one clause, without also naming `other`
                    m = re.search(rf"\b(?:sector|section|nace)\s+{r.lower()}\b[^.;]{{0,40}}?\b{re.escape(w)}", low)
                    if m and not re.search(r"\b(not|unlike|versus|vs|than|whereas|from)\b", low[m.start():m.end()]):
                        out.append(f"pairs sector {r} ({SECTIONS[r]}) with “{w}” which belongs to "
                                   f"{other} ({SECTIONS[other]}): “{s.strip()[:140]}”")
    return out[:6]
