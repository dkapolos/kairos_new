"""Which country a question is about, and what each workflow's result says about that country.

``extract`` reads the question: country names and the adjectives made from them ("ελληνικούς κλάδους", "Greek firms"),
in the order they are mentioned. A language ("απάντησε στα ελληνικά", "answer in Greek") is not a country.

``results`` and ``note`` read the structured results only. They copy values a workflow already computed for the
country; nothing is estimated here. A workflow that returns one figure for all countries together has no result for
one of them, and the coverage contract says so (core/coverage.py).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable

# The 23 countries of the panel (data/loader.py's VOC). Matched on lower-cased text without accents, from the start of a word.
_ADJ = r"ικ(?:ος|ου|ο|οι|ων|ους|η|ης|ες|α)\b"
_STEMS = {
    "AUT": r"austria\w*|αυστριας?\b|αυστριακ(?:ος|ου|ο|οι|ων|ους|η|ης|ες|α)\b",
    "BEL": r"belgi(?:um|an)\w*|βελγι(?:ο|ου)\b|βελγ" + _ADJ,
    "DNK": r"denmark\w*|danish\b|δανιας?\b|δαν(?:εζ)?" + _ADJ,
    "FIN": r"finland\w*|finnish\b|φινλανδιας?\b|φινλανδ" + _ADJ,
    "DEU": r"germany\w*|german\b|γερμανιας?\b|γερμαν" + _ADJ,
    "NLD": r"netherlands\w*|dutch\b|holland\w*|ολλανδιας?\b|ολλανδ" + _ADJ + r"|κατω χωρ(?:ες|ων)\b",
    "SWE": r"sweden\w*|swedish\b|σουηδιας?\b|σουηδ" + _ADJ,
    "FRA": r"france\w*|french\b|γαλλιας?\b|γαλλ" + _ADJ,
    "ITA": r"italy\w*|italian\b|ιταλιας?\b|ιταλ" + _ADJ,
    "ESP": r"spain\w*|spanish\b|ισπανιας?\b|ισπαν" + _ADJ,
    "PRT": r"portugal\w*|portuguese\b|πορτογαλιας?\b|πορτογαλ" + _ADJ,
    "GRC": r"greece\w*|greek\b|hellenic\b|ελλαδας?\b|ελλαδος\b|ελλαδ" + _ADJ + r"|ελλην" + _ADJ + r"|ελλην(?:ας|ες|ων)\b",
    "BGR": r"bulgaria\w*|βουλγαριας?\b|βουλγαρ" + _ADJ,
    "HRV": r"croatia\w*|κροατιας?\b|κροατ" + _ADJ,
    "CZE": r"czech\w*|τσεχιας?\b|τσεχ" + _ADJ,
    "EST": r"estonia\w*|εσθονιας?\b|εσθον" + _ADJ,
    "HUN": r"hungar(?:y|ian)\w*|ουγγαριας?\b|ουγγρ" + _ADJ,
    "LVA": r"latvia\w*|λετονιας?\b|λετον" + _ADJ,
    "LTU": r"lithuania\w*|λιθουανιας?\b|λιθουαν" + _ADJ,
    "POL": r"poland\w*|πολωνιας?\b|πολων" + _ADJ,                   # "Polish" is read below: "polish the text" is a verb
    "ROU": r"romania\w*|ρουμανιας?\b|ρουμαν" + _ADJ,
    "SVK": r"slovakia\w*|slovak\b|σλοβακιας?\b|σλοβακ" + _ADJ,
    "SVN": r"slovenia\w*|slovene\b|σλοβενιας?\b|σλοβεν" + _ADJ,
}
_PATTERNS = {iso: re.compile(rf"(?<!\w)(?:{p})".replace("ς", "σ")) for iso, p in _STEMS.items()}
_POLISH = re.compile(r"(?<!\w)Polish\b(?!\s+(?:the|this|that|it|my|your|up|and)\b)")
# "στα ελληνικά." / "in Greek, please": the language of the answer. "στα ελληνικά νησιά" and "in Greek agriculture" are not.
_LANGUAGE_BEFORE = re.compile(r"(?:\b(?:στα|στην|in|into|to)\s+(?:απλα\s+|simple\s+|plain\s+)?)$")
_LANGUAGE_AFTER = re.compile(r"\s*(?:$|[.,;:!?·)\]»\"\n]|(?:με|και|παρακαλω|χωρις|σε|για|γλωσσα|please|with|and|using|only|language|text)\b)".replace("ς", "σ"))
_LANGUAGE_NOUN = re.compile(r"\s+(?:γλωσσα|language|κειμενο|text|μεταφραση|translation)\b")
_LANGUAGE_NAMES = frozenset("greek german french italian spanish portuguese dutch danish finnish swedish bulgarian croatian czech estonian hungarian "
                            "latvian lithuanian polish romanian slovak slovene slovenian".split())
# "εκτός από την Ελλάδα", "except Greece": named, but not asked about
_EXCLUDED_BEFORE = re.compile(r"(?:εκτος(?: απο)?|πλην|χωρις|εξαιρωντας|except(?: for)?|excluding|other than|without|apart from)\s+(?:την\s+|τη\s+|το\s+|τις\s+|της\s+)?$".replace("ς", "σ"))

def _plain(text: str) -> str:
    """Lower-case without accents and with one form of sigma, one character for one character, so that positions stay
    those of the question."""
    out = []
    for ch in text:
        base = unicodedata.normalize("NFD", ch)[0].lower()
        out.append(base if len(base) == 1 else ch)
    return "".join(out).replace("ς", "σ")


def extract(question: str) -> list[str]:
    """ISO3 codes of the countries the question asks about, in the order first mentioned."""
    raw = unicodedata.normalize("NFC", question or "")
    q = _plain(raw)
    found: list[tuple[int, str]] = []
    for iso, pattern in _PATTERNS.items():
        spans = [m.span() for m in pattern.finditer(q)]
        if iso == "POL":
            spans += [m.span() for m in _POLISH.finditer(raw)]
        for a, b in sorted(spans):
            before, after = q[max(0, a - 40):a], q[b:b + 24]
            may_be_language = q[a:b].endswith("ικα") or q[a:b] in _LANGUAGE_NAMES
            if (may_be_language and _LANGUAGE_BEFORE.search(before) and _LANGUAGE_AFTER.match(after)) or _LANGUAGE_NOUN.match(after):
                continue
            if _EXCLUDED_BEFORE.search(before):
                continue
            found.append((a, iso))
            break
    return [iso for _, iso in sorted(found)]


def name(iso: str, el: bool) -> str:
    from .greek_text import COUNTRY_EL
    from .verdict import _EN_NAMES
    return (COUNTRY_EL if el else _EN_NAMES).get(iso, iso)


# ------------------------------------------------------------------ what a result holds for a country
def _get(d: Any, *path: str) -> Any:
    for p in path:
        d = d.get(p) if isinstance(d, dict) else None
    return d


def _block(part: dict[str, Any], block: str) -> dict[str, Any]:
    b = _get(part, "showcase", "blocks", block) or {}
    r = b.get("result") if b.get("ok") else None
    return r if isinstance(r, dict) and not r.get("error") else {}


def _sector_state(state: dict[str, Any], iso: str) -> dict[str, float]:
    """The values a single-sector state holds for the country, by the name used below."""
    npv = _get(state, "npv", iso)
    values = {"growth": _get(state, "forecast", "annual_growth", iso), "crisis_prob": _get(state, "nowcast", "crisis_prob", iso),
              "supply_risk": _get(state, "supply_chain", "risk_score", iso),
              "expanded_npv": npv.get("expanded_npv") if isinstance(npv, dict) else None}
    return {k: float(v) for k, v in values.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _by_sector(part: dict[str, Any], iso: str) -> list[dict[str, Any]]:
    """One row per completed sector of an all-sector workflow, with the country's own values (None where it has none)."""
    sid = part["skill_id"]
    rows = []
    for s in _get(part, sid, "sectors") or []:
        if s.get("status") != "completed":
            continue
        base = {"sector": s["sector"], "observed": s.get("evidence_class") == "observed"}
        if sid == "resilience_all":
            r = next((x for x in s.get("country_table") or [] if x.get("country") == iso), None)
            v = r.get("mean_drawdown") if r else None
            rows.append({**base, "values": None if v is None else {"mean_drawdown": v, "all_countries": s["resilience_level"]["mean_drawdown"]}})
        else:
            rows.append({**base, "values": (s.get("requested_countries") or {}).get(iso)})
    return rows


_STATE_KEYS = {"supply_chain_risk": ("supply_risk",), "forecast_growth": ("growth",), "crisis_nowcast": ("crisis_prob",),
               "valuation_npv": ("expanded_npv",), "full_recommendation": ("growth", "crisis_prob", "supply_risk", "expanded_npv")}
_SHOWCASE_KEYS = (("forecast", "growth"), ("nowcast", "crisis_prob"), ("supply_chain", "supply_risk"), ("valuation", "expanded_npv"))
# Estimates over all countries, and where their payload sits. Some also list countries; the rest have no figure for one of them.
_POOLED = {"institutions": None, "cross_country": "cross_country", "cross_sector": None, "convergence": "convergence", "governance": None,
           "recovery": "recovery", "quarterly_resilience": "quarterly_resilience", "bootstrap_mcs": None, "robustness": None,
           "variable_analysis": None, "stress_test": None, "mc2_backtest": None, "resilience": "resilience", "leading_diagnostic": None}
# results about no country at all: a simulated market
_NO_COUNTRY = ("rl_evaluation",)


def values(part: dict[str, Any], iso: str) -> dict[str, float] | list[dict[str, Any]] | None:
    """The country's values in one workflow's result: a dict for a single sector, rows for a workflow that runs per sector."""
    sid = part.get("skill_id")
    if sid in ("resilience_all", "capital_labour"):
        rows = _by_sector(part, iso)
        return rows if any(r["values"] for r in rows) else None
    if sid == "showcase":
        out: dict[str, float] = {}
        for block, key in _SHOWCASE_KEYS:
            v = _sector_state(_block(part, block), iso).get(key)
            if v is not None:
                out[key] = v
        return out or None
    if sid in _STATE_KEYS:
        have = _sector_state(part.get("state") or {}, iso)
        return {k: have[k] for k in _STATE_KEYS[sid] if k in have} or None
    return None


def _lists(obj: Any, iso: str) -> bool:
    """Whether a payload has an entry for the country: a key, a row's label, or a row of a table."""
    if isinstance(obj, dict):
        return any(k == iso or _lists(v, iso) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_lists(v, iso) for v in obj)
    if hasattr(obj, "index") and hasattr(obj, "columns"):
        return iso in obj.index or iso in obj.columns or ("country" in obj.columns and iso in set(obj["country"]))
    return isinstance(obj, str) and obj == iso


def has_result(part: dict[str, Any], iso: str) -> bool:
    sid = part.get("skill_id")
    if sid == "stress_test":                 # computed for every country of the forecast (core/answer.py)
        return "growth" in _sector_state(part.get("state") or {}, iso)
    if _POOLED.get(sid):
        return _lists(part.get(_POOLED[sid]), iso)
    return bool(values(part, iso))


def is_pooled(sid: str) -> bool:
    """Whether the workflow estimates one figure for all countries (or groups of them), so that no country has its own."""
    return sid in _POOLED and _POOLED[sid] is None and sid != "stress_test"


def applies(sid: str) -> bool:
    """Whether "for which country?" is a question about this workflow at all (a game or a list of sources has none)."""
    return sid in _STATE_KEYS or sid in _POOLED or sid in ("resilience_all", "capital_labour", "showcase")


def results(question: str, parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For every country the question asks about: the workflows whose result has figures for it, those that have none, and, where
    there are any, those that are about no country."""
    out = []
    for iso in extract(question):
        yes, no = [], []
        for p in parts:
            sid = p.get("skill_id")
            if applies(sid):
                (yes if has_result(p, iso) else no).append(sid)
        free = [p["skill_id"] for p in parts if p.get("skill_id") in _NO_COUNTRY]
        out.append({"country": iso, "with_result": yes, "without_result": no, **({"not_about_a_country": free} if free else {})})
    return out


# ------------------------------------------------------------------ the paragraph of the answer
def _single(v: dict[str, float], el: bool) -> str:
    from . import greek_text as G
    from .verdict import money
    bits: list[tuple[str, Callable[[float], str], str]] = [
        ("growth", lambda x: G.pct(x, signed=True) if el else f"{100 * x:+.1f}%", "πρόβλεψη ετήσιας ανάπτυξης" if el else "forecast annual growth"),
        ("crisis_prob", lambda x: G.pct(x) if el else f"{100 * x:.1f}%", "πιθανότητα κρίσης" if el else "crisis probability"),
        ("supply_risk", lambda x: (G.num(x) + " στα 100") if el else f"{x} out of 100",
         "δείκτης κινδύνου εφοδιασμού" if el else "supply-chain risk score"),
        ("expanded_npv", lambda x: G._money(x) if el else money(x), "διευρυμένη NPV" if el else "expanded NPV")]
    return ", ".join(f"{label} {fmt(v[k])}" for k, fmt, label in bits if k in v)


def _rows_text(sid: str, rows: list[dict[str, Any]], el: bool) -> str:
    """One bullet per sector, in the order of the result."""
    from . import greek_text as G
    p = (lambda x: G.pct(x)) if el else (lambda x: f"{100 * x:.1f}%")
    g = G._g if el else (lambda x: f"{100 * x:+.2f}%")

    def one(r: dict[str, Any]) -> str:
        v, s = r["values"], ("κλάδος " if el else "sector ") + r["sector"]
        if sid == "resilience_all":
            return f"• {s}: {p(v['mean_drawdown'])} (" + ("όλες οι χώρες " if el else "all countries ") + f"{p(v['all_countries'])})"
        return (f"• {s}: κεφάλαιο {g(v['capital'])}, απασχόληση {g(v['employment'])}, ώρες {g(v['hours'])}" if el
                else f"• {s}: capital {g(v['capital'])}, employment {g(v['employment'])}, hours {g(v['hours'])}")

    return "\n".join(one(r) for r in rows)


def note(part: dict[str, Any], question: str, el: bool, already: bool = False) -> str:
    """What the result of ``part`` says about each country the question names. ``already``: the workflow's own text gives it."""
    sid, L = part.get("skill_id"), []
    for iso in extract(question):
        v = values(part, iso)
        if not v:
            continue
        who = name(iso, el)
        if isinstance(v, dict):
            if not already:
                L.append(f"{who}: {_single(v, el)}." if sid != "showcase" else
                         (f"Για τη χώρα της ερώτησης, {who}: {_single(v, True)}." if el else f"For the country in the question, {who}: {_single(v, False)}."))
            continue
        head = {("resilience_all", True): "μέση πτώση της πραγματικής προστιθέμενης αξίας στις κρίσεις",
                ("resilience_all", False): "mean fall of real value added around the crises",
                ("capital_labour", True): "μέσος ετήσιος ρυθμός τάσης", ("capital_labour", False): "mean annual trend growth"}[(sid, el)]
        for observed in (True, False):
            rows = [r for r in v if r["values"] and r["observed"] is observed]
            if rows:
                kind = "" if observed else (" (διερευνητικό, με συνθετικές τιμές)" if el else " (exploratory, with synthetic values)")
                L.append(("\n" if L else "") + f"## {who}: {head}{kind}\n{_rows_text(sid, rows, el)}")
        gone = [r["sector"] for r in v if not r["values"]]
        if gone:
            L.append((f"{who}: δεν υπάρχουν αρκετές τιμές για τους κλάδους {', '.join(gone)}." if len(gone) > 1 else
                      f"{who}: δεν υπάρχουν αρκετές τιμές για τον κλάδο {gone[0]}.") if el else
                     f"{who}: not enough values for sector{'s' if len(gone) > 1 else ''} {', '.join(gone)}.")
    return "\n".join(L)
