"""Fixed glossary + post-pass for Greek answers.

The Greek narrative used to be written by the lite model from English structured text and read as
word-for-word translation. Two layers fix it (core/answer.py):
  1. generation: a stronger model + a style guide that states these conventions (STYLE_PROMPT)
  2. this module: a deterministic post-pass that rewrites the observed garbled phrases to the chosen
     convention, and a check that fails the narrative (-> regenerate) if any of them survives.

Conventions (chosen once, here):
  %                : always the symbol  ("17,7%", never "17,7 τοις εκατό")
  premium          : kept as the Latin loanword "premium"  ("premium προέλευσης"), never "πριμ"
  home credit      : "πλεονέκτημα έδρας"
  RCA              : first mention "δείκτης αποκαλυπτόμενου συγκριτικού πλεονεκτήματος (RCA)", then "RCA"
"""
from __future__ import annotations
import re

RCA_LONG = "δείκτης αποκαλυπτόμενου συγκριτικού πλεονεκτήματος (RCA)"

_ACC = {"α": "[αά]", "ε": "[εέ]", "η": "[ηή]", "ι": "[ιίϊΐ]", "ο": "[οό]", "υ": "[υύϋΰ]", "ω": "[ωώ]"}


def _p(phrase: str) -> str:
    """accent-insensitive pattern from an accent-free Greek phrase ('\\w*' tails are kept verbatim)."""
    out, i = [], 0
    while i < len(phrase):
        if phrase.startswith("\\w*", i) or phrase.startswith("\\s+", i):
            out.append(phrase[i:i + 3]); i += 3
            continue
        out.append(_ACC.get(phrase[i], re.escape(phrase[i]))); i += 1
    return "".join(out)


# (pattern, replacement) — applied in order, case-insensitive
_RULES: list[tuple[re.Pattern, str]] = [
    # "17,7 τοις εκατό" -> "17,7%"
    (re.compile(r"(\d[\d.,]*)\s*" + _p("τοις") + r"\s+" + _p("εκατ") + r"\w*", re.I), r"\1%"),
    # the garbled RCA name (any inflection) -> the fixed long form
    (re.compile(_p(r"αποκαλυπτικ\w*\s+δεικτ\w*\s+αποκαλυπτομεν\w*\s+συγκριτικ\w*\s+πλεονεξ\w*"), re.I), RCA_LONG),
    (re.compile(_p(r"δεικτ\w*\s+αποκαλυπτομεν\w*\s+συγκριτικ\w*\s+πλεονεξ\w*"), re.I), RCA_LONG),
    # "πριμ" -> premium
    (re.compile(r"(?<!\w)" + _p("πριμ") + r"(?!\w)", re.I), "premium"),
    # home credit
    (re.compile(_p(r"πιστωτικ\w*\s+πλεονεκτημα\w*\s+βασ\w*"), re.I), "πλεονέκτημα έδρας"),
    (re.compile(_p(r"πιστωση\w*\s+βασ\w*"), re.I), "πλεονέκτημα έδρας"),
    (re.compile(r"\bhome[- ](?:base )?credit\b", re.I), "πλεονέκτημα έδρας"),
    # "cross-sector": the coined words a translation produced for it
    (re.compile(r"(?<!\w)Δια(?:συλαδικ|συνκλαδικ|συγκλαδικ|τομεακ)", 0), "Διακλαδικ"),
    (re.compile(r"(?<!\w)δια(?:συλαδικ|συνκλαδικ|συγκλαδικ|τομεακ)", 0), "διακλαδικ"),
    # a connector that reads as a calque
    (re.compile(_p(r"ως\s+τιμημα\s+αυτων\s+των\s+υπολογισμων"), re.I), "Ως επιφύλαξη"),
]

# the observed garbled phrases = regression cases: none may appear in any Greek output
GARBLED_CASES = [
    "αποκαλυπτικό δείκτη αποκαλυπτόμενης συγκριτικής πλεονεξίας",
    "17,7 τοις εκατό",
    "πριμ",
    "Ως τίμημα αυτών των υπολογισμών",
    "πιστωτικό πλεονέκτημα βάσης",
    "Διασυλαδική θεσμική ανθεκτικότητα",
]
_BANNED: list[tuple[str, re.Pattern]] = [
    ("misspelt “Διακλαδική”", re.compile(r"(?<!\w)δια(?:συλαδικ|συνκλαδικ|συγκλαδικ)", re.I)),
    ("garbled RCA name", re.compile(_p(r"αποκαλυπτικ\w*\s+δεικτ\w*") + "|" + _p(r"συγκριτικ\w*\s+πλεονεξ\w*"), re.I)),
    ("“τοις εκατό” after a number (use %)", re.compile(r"\d\s*" + _p("τοις") + r"\s+" + _p("εκατ"), re.I)),
    ("“πριμ” (use premium)", re.compile(r"(?<!\w)" + _p("πριμ") + r"(?!\w)", re.I)),
    ("“Ως τίμημα αυτών των υπολογισμών”", re.compile(_p(r"ως\s+τιμημα\s+αυτων\s+των\s+υπολογισμων"), re.I)),
    ("“πιστωτικό πλεονέκτημα βάσης” (use πλεονέκτημα έδρας)", re.compile(_p(r"πιστωτικ\w*\s+πλεονεκτημα\w*\s+βασ\w*"), re.I)),
    ("“home credit” left untranslated (use πλεονέκτημα έδρας)", re.compile(r"\bhome[- ](?:base )?credit\b", re.I)),
]


def apply_glossary(text: str) -> str:
    out = text or ""
    for pat, rep in _RULES:
        out = pat.sub(rep, out)
    # first standalone "RCA" -> the long form, unless the text already introduces it
    if not re.search(_p("συγκριτικ\\w*\\s+πλεονεκτ"), out, re.I) and "(RCA)" not in out:
        def expand(m: re.Match) -> str:
            art = (m.group(1) or "").lower()
            if art in ("το", "ο"):                       # "Το RCA" -> "Ο δείκτης ... (RCA)" (gender agrees)
                return ("Ο " if m.group(1)[0].isupper() else "ο ") + RCA_LONG
            if art == "του":
                return "του " + RCA_LONG.replace("δείκτης", "δείκτη", 1)
            return RCA_LONG
        out = re.sub(r"(?<![\w(])(?:(Το|το|Του|του|Ο|ο)\s+)?RCA(?![\w)])", expand, out, count=1)
    return out


def check_glossary(text: str) -> list[str]:
    return [f"glossary violation: {name}" for name, pat in _BANNED if pat.search(text or "")]


STYLE_PROMPT = (
    "Write natural, idiomatic business Greek, as a native Greek economist would write it for an executive — "
    "NOT a word-for-word translation of the English context. Keep sentences short and plain. Fixed terms: "
    "write percentages with the symbol (17,7%, never «τοις εκατό»); keep the loanword «premium» (e.g. «premium "
    "προέλευσης», never «πριμ»); «home credit» is «πλεονέκτημα έδρας»; on first mention write RCA as «" + RCA_LONG +
    "», afterwards just «RCA»; use a comma as the decimal separator in prose numbers (17,7%) and keep Latin "
    "abbreviations (CE-NPV, VaR, NPV, SD) unchanged. Never invent compound words."
)
