"""What-if numbers in a question, read as data and compared with what a workflow really applies.

"αύξηση του κόστους εισαγόμενων ενδιάμεσων εισροών κατά 20% για 12 μήνες" is a scenario input:
{"parameter": "imported_input_cost", "value": 20.0, "unit": "percent", "duration_months": 12}.

No chat workflow takes such a number: ``stress_test`` runs three fixed presets, ``supply_chain_risk`` and
the others take none, and the twin's own what-if parameters are API fields, not text. So every input found
here is reported as NOT applied, with the reason. Nothing is estimated, converted or mapped to a parameter
the user did not name. If a workflow ever accepts one, it is listed in ``ACCEPTS`` and nowhere else.
"""
from __future__ import annotations

import re
from typing import Any

# workflow -> parameters it can apply from a question. Empty on purpose (see the module docstring).
ACCEPTS: dict[str, frozenset[str]] = {}

_TARGETS: list[tuple[str, str, str, re.Pattern]] = [
    ("imported_input_cost", "κόστος εισαγόμενων ενδιάμεσων εισροών", "cost of imported intermediate inputs",
     re.compile(r"εισαγόμεν\w*|εισαγωγ\w*|ενδιάμεσ\w*\s+εισρο\w*|\bimported\b|\bimport\s+(?:cost|price)|intermediate\s+inputs?|input\s+(?:cost|price)", re.I)),
    ("energy_price", "τιμές ενέργειας", "energy prices",
     re.compile(r"ενέργει\w*|ενεργει\w*|ρεύμα\w*|φυσικού\s+αερίου|\benergy\b|electricity\s+price|gas\s+price|oil\s+price", re.I)),
    ("wage_cost", "μισθολογικό κόστος", "wage costs", re.compile(r"μισθ\w*|εργατικ\w*\s+κόστο\w*|\bwages?\b|labou?r\s+cost", re.I)),
    ("interest_rate", "επιτόκια", "interest rates", re.compile(r"επιτόκι\w*|interest\s+rate|discount\s+rate", re.I)),
    ("tariff", "δασμοί", "tariffs", re.compile(r"δασμ\w*|\btariffs?\b", re.I)),
    ("demand", "ζήτηση", "demand", re.compile(r"ζήτησ\w*|\bdemand\b", re.I)),
    ("other_cost_or_price", "άλλο κόστος ή τιμή", "another cost or price",
     re.compile(r"(?:[\w-]+\s+)?\b(?:costs?|prices?)\b|(?:κόστο\w*|\bτιμ(?:ή|ές|ών)\b)(?:\s+\w+)?", re.I)),
    ("output", "παραγωγή", "output", re.compile(r"παραγωγ\w*|\boutput\b|\bproduction\b", re.I)),
]
_UP = r"αύξησ\w*|αυξηθ\w*|αυξάν\w*|άνοδο\w*|ανέβ\w*|increas\w*|ris(?:e|es|ing)|rose|jump\w*|surge\w*|higher"
_DOWN = r"μείωσ\w*|μειωθ\w*|μειών\w*|πτώσ\w*|πέσ\w*|decreas\w*|declin\w*|drop\w*|fall(?:s|ing)?|fell|cut\w*|lower"
_CHANGE = re.compile(rf"(?P<up>{_UP})|(?P<down>{_DOWN})|(?P<shock>\bshock\w*|σοκ)", re.I)
_PCT = re.compile(r"(?P<sign>[+\-−–])?\s*(?P<num>\d+(?:[.,]\d+)?)\s*(?:%|percent\b|per\s+cent\b|τοις\s+εκατό)", re.I)
_MONTHS = re.compile(r"(\d{1,3})\s*(μήν\w*|months?|τρίμην\w*|quarters?|έτ(?:η|ος)|χρόνι\w*|years?)", re.I)
# a percentage is a scenario input only when the text is hypothetical, not when it reports or asks about a figure
_HYPOTHETICAL = re.compile(r"σενάρι\w*|υποθετικ\w*|υπόθεσ\w*|υποθέσ\w*|\bαν\s+(?:αυξηθ|μειωθ|ανέβ|πέσ)\w*|\bshock\w*|σοκ\b|"
                           r"\bscenarios?\b|what[- ]if|\bsuppose\b|\bassum\w+|\bhypothetical\w*|\bif\b[^.?!\n]{0,60}"
                           rf"(?:{_UP}|{_DOWN})|stress[- ]?test"
                           rf"|(?:επίδρασ|επίπτωσ|συνέπει)\w*\s+(?:από\s+)?(?:μιας?|ενός|έναν?)\b[^.;!?\n]{{0,30}}?(?:{_UP}|{_DOWN})"
                           rf"|(?:effects?|impact|consequences?)\s+of\s+an?\b[^.;!?\n]{{0,30}}?(?:{_UP}|{_DOWN})", re.I)
_SENT = re.compile(r"[.;!?\n](?=\s|$)")


def _spans(text: str) -> list[dict[str, Any]]:
    if not text or not _HYPOTHETICAL.search(text):
        return []
    out: list[dict[str, Any]] = []
    prev_end = 0
    for m in _PCT.finditer(text):
        ends = [e.end() for e in _SENT.finditer(text, 0, m.start())]
        lo = max(ends[-1] if ends else 0, prev_end, m.start() - 160)
        left = text[lo:m.start()]
        changes = list(_CHANGE.finditer(left))
        nxt = _SENT.search(text, m.end())
        right = text[m.end():min(len(text), m.end() + 60, nxt.start() if nxt else len(text))]
        near = re.split(r",|\bκαι\b|\band\b", right)[0]
        if not changes and not m.group("sign") and not _CHANGE.search(near):
            continue                              # a plain percentage, not a change
        moves = [c for c in changes if not c.group("shock")] or changes      # "shock: αύξηση ...": start at the change
        start = lo + moves[0].start() if moves else m.start()
        phrase = text[start:m.start()]
        hits = sorted((pid == "other_cost_or_price", h.start(), pid, el, en) for pid, el, en, rx in _TARGETS
                      for h in [rx.search(phrase) or rx.search(near)] if h)       # a named parameter before the generic one
        if not hits and moves:                    # "energy prices rise by 10%": the subject comes before the verb
            before = sorted((pid == "other_cost_or_price", -h.start(), pid, el, en) for pid, el, en, rx in _TARGETS
                            for h in rx.finditer(left[:moves[0].start()]))[:1]
            if before:
                hits, start = before, lo - before[0][1]
        pid, el, en = hits[0][2:] if hits else ("unspecified", "απροσδιόριστη παράμετρος", "unspecified parameter")
        down = bool(changes and changes[-1].group("down")) or (m.group("sign") or "") in ("-", "−", "–")
        dur = _MONTHS.search(near)
        months = None
        if dur:
            n, unit = int(dur.group(1)), dur.group(2).lower()
            months = n * (3 if unit.startswith(("τρίμην", "quarter")) else 12 if unit.startswith(("έτ", "χρόν", "year")) else 1)
        end = m.end() + (dur.end() if dur else 0)
        out.append({"parameter": pid, "label_el": el, "label_en": en,
                    "value": (-1 if down else 1) * float(m.group("num").replace(",", ".")), "unit": "percent",
                    "duration_months": months, "text": " ".join(text[start:end].split()), "_span": (start, end)})
        prev_end = m.end()
    return out


def parse(question: str) -> list[dict[str, Any]]:
    """Scenario inputs in text order, without duplicates."""
    out: list[dict[str, Any]] = []
    for it in _spans(question or ""):
        rec = {k: v for k, v in it.items() if k != "_span"}
        key = (rec["parameter"], rec["value"], rec["duration_months"])
        if key not in [(r["parameter"], r["value"], r["duration_months"]) for r in out]:
            out.append(rec)
    return out


def mask(question: str) -> str:
    """The question with every scenario phrase blanked out (same length), so its words are not read as sectors."""
    text = question or ""
    for it in _spans(text):
        a, b = it["_span"]
        text = text[:a] + " " * (b - a) + text[b:]
    return text


def label(item: dict[str, Any], el: bool) -> str:
    v = item["value"]
    num = f"{abs(v):g}".replace(".", "," if el else ".")
    dur = item.get("duration_months")
    tail = "" if not dur else (f" για {dur} μήνες" if el else f" for {dur} months")
    return f"{item['label_el' if el else 'label_en']} {'+' if v >= 0 else '−'}{num}%{tail}"


def split(inputs: list[dict[str, Any]], executed: list[str], el: bool, recorded: dict[str, list[dict[str, Any]]] | None = None) -> tuple[list[dict], list[dict]]:
    """(applied, unapplied) against the workflows that really ran; each unapplied input carries the reason.

    ``recorded``: what each workflow's own result says it applied ({"parameter", "value"}). With it, an input counts as applied
    only when a result records it: that a workflow could take a parameter does not show that it did. This pair is the one
    source for everything an answer says about the scenario (core/coverage.py holds the text to it)."""
    applied, unapplied = [], []
    for it in [{**i, "label": label(i, el)} for i in inputs]:
        takers = [w for w in executed if it["parameter"] in ACCEPTS.get(w, frozenset())]
        shown = takers if recorded is None else [w for w in takers if any(
            (r.get("parameter"), r.get("value")) == (it["parameter"], it["value"]) for r in recorded.get(w) or [])]
        if shown:
            applied.append({**it, "workflows": shown})
            continue
        if takers:
            why = ("Μια ροή δέχεται αυτή την παράμετρο, αλλά το αποτέλεσμά της δεν δείχνει ότι την εφάρμοσε." if el
                   else "A workflow takes this parameter, but its result does not show that it was applied.")
        else:
            why = ("Καμία διαθέσιμη ροή δεν δέχεται αυτή την παράμετρο ως είσοδο. Κανένα αποτέλεσμα δεν δείχνει την επίδρασή της." if el
                   else "No available workflow takes this parameter as an input. No result shows its effect.")
        unapplied.append({**it, "kind": "not_applied", "reason_code": "UNAPPLIED_SCENARIO", "reason": why})
    return applied, unapplied
