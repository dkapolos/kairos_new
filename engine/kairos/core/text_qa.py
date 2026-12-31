"""Post-generation text QA for LLM-written answers.

Pure functions returning violation lists ([] = pass); answer.explain_validated()
feeds violations back to the model and regenerates, and withholds the narrative
if it still fails.

  check_scripts()    every word's letters must belong to the response language's script
                     (Greek answer: Greek + Latin abbreviations only, no Arabic/Hebrew/
                     Cyrillic/CJK codepoints and no Greek+Latin mixed inside one word)
  check_sentences()  no truncated paragraph, no orphaned sentence fragment
  check_numbers()    every percentage in prose equals the table value to one decimal,
                     and one quantity is never quoted at two precisions (21.9% vs 22%)
  strip_chart_residue()  chart axis ticks / country-code lists that leaked into text
"""
from __future__ import annotations
import re
import unicodedata

import pandas as pd


def question_language(question: str) -> str:
    """"el" for a question with Greek in it. Single Greek letters among English words are symbols (β, a strategy α), not Greek."""
    q = question or ""
    if not re.search(r"[Α-Ωα-ωΆ-ώ]", q):
        return "en"
    return "en" if not re.search(r"[Α-Ωα-ωΆ-ώϊϋΐΰ]{2,}", q) and len(re.findall(r"\b[A-Za-z]{3,}\b", q)) >= 2 else "el"


def text_language(text: str) -> str:
    """Language of an ANSWER: "el" needs a Greek word, not just a symbol such as β or ρ."""
    return "el" if re.search(r"[Α-Ωα-ωΆ-ώϊϋΐΰ]{3,}", text or "") else "en"


def _script(ch: str) -> str:
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return "UNKNOWN"


_WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)


def check_scripts(text: str, lang: str) -> list[str]:
    out: list[str] = []
    for m in _WORD.finditer(text or ""):
        w = m.group(0)
        scripts = {_script(c) for c in w if c.isalpha()}
        foreign = scripts - {"LATIN", "GREEK"}
        if foreign:
            out.append(f"foreign-script characters ({', '.join(sorted(foreign))}) in word “{w}”")
        elif lang == "el" and scripts == {"LATIN", "GREEK"}:
            out.append(f"Greek and Latin letters mixed inside one word “{w}”")
        elif lang == "en" and scripts == {"GREEK"} and len(w) > 1:
            out.append(f"Greek word “{w}” in an English answer")
        if len(out) >= 8:
            break
    return out


# Phonetic Latin->Greek map used ONLY to repair a Greek word that picked up stray Latin letters
# ("συγκritικές" -> "συγκριτικές"). Foreign scripts (Arabic/Hebrew/...) cannot be repaired -> regenerate.
_LATIN_TO_GREEK = {"a": "α", "b": "β", "g": "γ", "d": "δ", "e": "ε", "z": "ζ", "h": "η", "i": "ι", "k": "κ",
                   "l": "λ", "m": "μ", "n": "ν", "x": "ξ", "o": "ο", "p": "π", "r": "ρ", "s": "σ", "t": "τ",
                   "u": "υ", "y": "υ", "f": "φ", "c": "κ", "w": "ω", "v": "β", "j": "ι", "q": "κ"}


def repair_scripts(text: str, lang: str) -> tuple[str, int]:
    """Greek answers: transliterate Latin letters that sit INSIDE a Greek word (>=2 Greek letters, <=4 Latin).
    Pure-Latin tokens (CE-NPV, VaR, caveat) are left alone. Returns (text, words_repaired)."""
    if lang != "el":
        return text, 0
    n = 0

    def fix(m: re.Match) -> str:
        nonlocal n
        w = m.group(0)
        scripts = [_script(c) for c in w if c.isalpha()]
        greek, latin = scripts.count("GREEK"), scripts.count("LATIN")
        if greek >= 2 and 0 < latin <= 4 and not (set(scripts) - {"GREEK", "LATIN"}):
            n += 1
            return "".join((_LATIN_TO_GREEK.get(c.lower(), c) if _script(c) == "LATIN" else c) if c.isalpha() else c
                           for c in w)
        return w
    return _WORD.sub(fix, text or ""), n


# ------------------------------------------------------------------ protecting tokens from a translation
# numbers (with sign, unit and decimals), NACE and variable codes, R², p-values, strategy profiles, ISO codes and URLs:
# everything a translation must return exactly as it was given
_PROTECT = re.compile(
    r"https?://\S+|\([A-Z],\s?[A-Z]\)|\b[A-S]\d{2}(?:[-–][A-S]\d{2})?\b|\b[A-S][-–][A-S]\b"
    r"|(?<=\b[Ss]ector )[A-S]\b|\b[A-Z][A-Za-z]*_[A-Za-z_]+\b|\bR(?:²|2)\b|\bp\s?=|\bn\s?=|\b(?:HHI|NPV|VaR|VoC|CME|MME|DME|CPI|ECI|GDP|LSTM|MC-[123])\b"
    r"|\b[A-Z]{3}\b|[+\-−±]?\d+(?:[.,]\d+)*(?:\s?/\s?\d+)?%?")


def protect(text: str) -> tuple[str, list[str]]:
    """(text with every protected token replaced by ⟦k⟧, the tokens in order)."""
    kept: list[str] = []

    def take(m: re.Match) -> str:
        kept.append(m.group(0))
        return f"⟦{len(kept) - 1}⟧"
    return _PROTECT.sub(take, text or ""), kept


def restore(text: str, kept: list[str]) -> str | None:
    """The translation with its tokens put back, or None when one is missing, repeated or invented."""
    found = [int(k) for k in re.findall(r"⟦\s*(\d+)\s*⟧", text or "")]
    if sorted(found) != list(range(len(kept))):
        return None
    return re.sub(r"⟦\s*(\d+)\s*⟧", lambda m: kept[int(m.group(1))], text)


def strip_fences(text: str) -> str:
    """Remove code-fence lines: the interface shows plain text, so a fence is only ever residue."""
    return "\n".join(l for l in (text or "").split("\n") if not re.match(r"^\s*(?:```|~~~)\w*\s*$", l)).strip("\n")


_ABBREV = ("e.g", "i.e", "vs", "approx", "etc", "cf", "fig", "no", "ca", "inc", "dr", "π.χ", "κ.ά", "δηλ")
_LOWER_START = re.compile(r"([^\s.!?;]+)([.!?])\s+([a-zα-ωά-ώ])")


def check_sentences(text: str) -> list[str]:
    out: list[str] = []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    for i, p in enumerate(paras):
        if len(p) > 60 and p[-1] not in ".!?…:;)”\"»%" and not p[-1].isdigit():
            out.append(f"paragraph {i + 1} looks truncated (ends “…{p[-40:]}”)")
        for m in _LOWER_START.finditer(p):
            prev = m.group(1).lower().rstrip(".")
            if prev in _ABBREV or len(prev) == 1 or prev.isdigit():
                continue
            out.append(f"sentence fragment starting lowercase after “{m.group(1)}{m.group(2)}” "
                       f"(“{m.group(3)}…”)")
            break
        first = next((ch for ch in p if ch.isalpha()), "")
        if first and first.islower() and not p[:1].isdigit():
            out.append(f"paragraph {i + 1} starts mid-sentence (“{p[:40]}…”) — an orphaned fragment")
    return out[:8]


_LEAK = re.compile(r"comparative[_ ]advantage[_ ]used|verdict[_ ]stance|\bverdict field\b|internal rule"
                   r"|must never be called|never (call|present|mention)\b[^.]{0,60}\b(top pick|field)"
                   r"|least-bad option under", re.I)


def check_prompt_leak(text: str) -> list[str]:
    """Internal prompt instructions / field names echoed into the user-facing answer."""
    m = _LEAK.search(text or "")
    return [f"internal instruction or field name leaked into the answer: “{m.group(0)}”"] if m else []


_PCT = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*(?:%|percent\b|τοις εκατό|τοις εκατ\b)", re.I)
_NOT_METRIC = re.compile(r"allocation|portfolio|weight|premium|robust|grid|birth|death|rate\b"
                         r"|κατανομ|σταθμ|ασφάλιστρ|γεννήσ|θανάτ", re.I)
_COL_CUES = (("crisis_prob", re.compile(r"crisis|κρίσ", re.I)),
             ("VaR5", re.compile(r"\bVaR\b", re.I)),
             ("exp_growth", re.compile(r"growth|ανάπτυξ", re.I)))


def check_numbers(text: str, table: pd.DataFrame | None) -> list[str]:
    """A percentage quoted next to a table metric (crisis probability, expected growth,
    VaR) must equal that country's table value to one decimal. Tables hold fractions
    rounded to 3 decimals, so 'x.y%' is exact; '22%' or '9%' for a 21.9% / 9.2% cell is
    a mismatch (also catches one quantity quoted at two precisions). Percentages with no
    metric cue (allocation weight, robustness share, ...) are not checked."""
    from .verdict import _SENT_SPLIT, _mentions
    if table is None or len(table) == 0 or "country" not in table:
        return []
    countries = [str(c) for c in table["country"]]
    out: list[str] = []
    for sent in _SENT_SPLIT.split(text or ""):
        here = [c for c in countries if _mentions(sent, c)] or countries
        for m in _PCT.finditer(sent):
            if re.match(r"\s*(growth-)?VaR", sent[m.end(): m.end() + 14], re.I):
                continue                   # '5% VaR' is the confidence level, not a table value
            ctx = sent[max(0, m.start() - 35): m.end() + 14]
            if _NOT_METRIC.search(sent[max(0, m.start() - 45): m.end() + 25]):
                continue                   # allocation / premium / rate percentages are other quantities
            col = next((c for c, cue in _COL_CUES if c in table and cue.search(ctx)), None)
            if col is None:
                continue
            n = abs(float(m.group(1).replace(",", ".")))
            vals = [(c, abs(float(v)) * 100) for c, v in zip(table["country"], table[col])
                    if c in here and isinstance(v, (int, float)) and v == v]
            if not vals or any(round(n, 1) == round(x, 1) for _, x in vals):
                continue
            c, x = min(vals, key=lambda cx: abs(n - cx[1]))
            if abs(n - x) <= 1.0:
                out.append(f"“{m.group(1)}%” does not match the table ({col} for {c} is {x:.1f}%)")
    return out[:8]


_TICK = re.compile(r"^\s*(?:-?\d+(?:[.,]\d+)?|[A-Z]{3})\s*$")
_TICK_ROW = re.compile(r"^\s*(?:(?:-?\d+(?:[.,]\d+)?|[A-Z]{3})\s*/\s*){3,}(?:-?\d+(?:[.,]\d+)?|[A-Z]{3})\s*$")


def strip_chart_residue(text: str) -> tuple[str, int]:
    """Remove chart axis ticks / country-code lists that leaked into the text stream:
    runs of >=3 lines that are only a number or a 3-letter code, and 'a / b / c / DEU /
    NLD' rows. Returns (clean_text, lines_removed)."""
    lines = (text or "").split("\n")
    drop = set()
    i = 0
    while i < len(lines):
        if _TICK_ROW.match(lines[i]):
            drop.add(i)
        if _TICK.match(lines[i]):
            j = i
            while j < len(lines) and _TICK.match(lines[j]):
                j += 1
            if j - i >= 3:
                drop.update(range(i, j))
            i = j
            continue
        i += 1
    return "\n".join(l for k, l in enumerate(lines) if k not in drop), len(drop)
