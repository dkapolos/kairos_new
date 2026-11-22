"""Resolve what a user typed to a NACE sector, against the list the system itself displays.

Order (first hit wins, each stricter than the next):
  1. verbatim list entry, any punctuation/prefix   "I — Accommodation & food service,"  -> I
  2. bare letter in any format                    "I", "Sector I", "sector c", "(c)"    -> I / C
  3. exact label (accents/&/and/plural-insensitive) "other services"                    -> S
  4. product/industry synonym                      "food", "yogurt", "hotels", "software" -> C / C10-C12 / I / J
  5. near-miss label (difflib >= 0.85)

A synonym hit is "fuzzy": the caller confirms it in ONE line and proceeds. Everything
else is exact and needs no confirmation. Sub-sector bands (C10-C12 for yogurt/dairy) are
returned in `sector` while `section` is always the NACE letter the user would recognise.
"""
from __future__ import annotations
import difflib
import re
import unicodedata

from .nace import SECTIONS, describe


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFD", (text or "").casefold())
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = t.replace("&", " and ").replace("—", " ").replace("–", " ").replace("-", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _label_key(label: str) -> str:
    k = _norm(label)
    k = re.sub(r"\(.*?\)", "", k)
    return re.sub(r"\bservices\b", "service", k).strip()


_LABELS = {code: _label_key(name) for code, name in SECTIONS.items()}
# a few labels people naturally shorten; the FULL displayed label is always in _LABELS
_LABEL_ALIASES = {
    "S": ("other services", "other service"), "I": ("accommodation and food service",
                                                    "accommodation and food services", "accommodation food service"),
    "M": ("professional scientific and technical", "kibs"), "E": ("water supply and waste",),
    "D": ("electricity and gas",), "A": ("agriculture forestry and fishing",),
    "H": ("transportation and storage", "transport and storage"),
    "Q": ("human health and social work",), "R": ("arts entertainment and recreation",),
}

# phrase (normalized) -> (section, sub-sector band or None, what it is, in plain words)
_SYN: dict[str, tuple[str, str | None, str]] = {}


def _add(words: str, section: str, sub: str | None, what: str) -> None:
    for w in words.split("|"):
        _SYN[_norm(w)] = (section, sub, what)


_add("food|foods|food products|food production|food manufacturing|φαγητο|τροφιμα|τρόφιμα", "C", "C10-C12", "food manufacturing")
_add("yogurt|yoghurt|yoghurts|γιαουρτι|γιαούρτι|γιαουρτια|dairy|γαλακτοκομικα|γαλακτοκομικά|cheese|τυρι|τυρί|feta|φετα|φέτα|milk|γαλα|γάλα",
     "C", "C10-C12", "food manufacturing (dairy)")
_add("wine|κρασι|κρασί|beer|μπυρα|μπύρα|beverages|drinks|ποτα|ποτά|olive oil|ελαιολαδο|ελαιόλαδο|ouzo|ουζο|ούζο|bread|bakery|meat|κρεας|κρέας|chocolate|snacks",
     "C", "C10-C12", "food & beverage manufacturing")
_add("manufacturing|manufacturer|factory|μεταποιηση|μεταποίηση|industry|βιομηχανια|βιομηχανία", "C", None, "manufacturing")
_add("hotel|hotels|ξενοδοχειο|ξενοδοχεια|ξενοδοχείο|ξενοδοχεία|restaurant|restaurants|εστιατοριο|εστιατόρια|tourism|τουρισμος|τουρισμός|hospitality|cafe|catering|φιλοξενια",
     "I", None, "hotels, restaurants & tourism")
_add("software|saas|apps|app development|it services|information technology|τεχνολογια πληροφορικης|λογισμικο|λογισμικό|πληροφορικη|πληροφορική",
     "J", "J62-J63", "software & IT services")
_add("telecom|telecoms|telecommunications|media|publishing|internet|τηλεπικοινωνιες", "J", None, "information & communication")
_add("bank|banks|banking|τραπεζα|τράπεζα|τραπεζες|insurance|ασφαλειες|fintech|finance|financial", "K", None, "finance & insurance")
_add("real estate|property|ακινητα|ακίνητα|housing", "L", None, "real estate")
_add("construction|building|κατασκευες|κατασκευές|contractor|civil engineering", "F", None, "construction")
_add("farming|agriculture|αγροτικα|αγροτικά|fishing|αλιεια|forestry|crops|γεωργια|γεωργία", "A", None, "agriculture")
_add("transport|logistics|shipping|freight|μεταφορες|μεταφορές|warehouse|airline|trucking", "H", None, "transport & logistics")
_add("retail|shop|shops|wholesale|trade|εμποριο|εμπόριο|λιανικο|λιανικό|e commerce|ecommerce", "G", None, "retail & wholesale")
_add("consulting|consultancy|legal|law firm|accounting|engineering|architecture|research|advertising|συμβουλευτικη|συμβουλευτική|professional services",
     "M", None, "professional & technical services")
_add("energy|electricity|power|ενεργεια|ενέργεια|utilities|gas", "D", None, "energy & utilities")
_add("mining|quarry|ορυχεια|ορυχεία", "B", None, "mining")
_add("education|school|university|training|εκπαιδευση|εκπαίδευση", "P", None, "education")
_add("healthcare|health|hospital|clinic|pharmacy|υγεια|υγεία|νοσοκομειο", "Q", None, "health & social work")
_add("entertainment|gaming|sports|culture|arts|ψυχαγωγια|ψυχαγωγία", "R", None, "arts & recreation")
_add("waste|recycling|water supply|ανακυκλωση|ανακύκλωση", "E", None, "water & waste")
_add("staffing|cleaning|security services|rental|travel agency", "N", None, "administrative & support")
_add("hairdresser|salon|laundry|repair services|personal services|κομμωτηριο", "S", None, "other personal services")

_PHRASES = sorted(_SYN, key=len, reverse=True)
_LIST_ENTRY = re.compile(r"^\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?\s*[—–\-:.)]\s*\S.*$")
_BARE = re.compile(r"^\s*[\(\[]?\s*(?:(?:sector|section|nace|τομεας|τομέας|κλαδος|κλάδος)\s*[:\-]?\s*)?([a-u])\s*[\)\]]?\s*[.,;!]*\s*$", re.I)
_FILLER = re.compile(r"\b(the|a|an|it s|its|it is|my|our|i m|i am|we are|in|is|of|for|sector|industry|business|company|"
                     r"στο|στον|στην|η|ο|το|ειναι|μου)\b")


def _word_in(phrase: str, normalized: str) -> bool:
    """Whole-word match; a Greek phrase also matches its inflections ("γιαουρτι" in "γιαουρτιου")."""
    tail = r"\w{0,3}" if re.search(r"[^\x00-\x7f]", phrase) else ""
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}{tail}(?!\w)", normalized))


def resolve_sector(message: str) -> dict | None:
    """-> {"section", "sector", "kind", "phrase", "what", "fuzzy"} or None."""
    raw = (message or "").strip()
    if not raw:
        return None
    # 1. verbatim list entry: "I — Accommodation & food service," / "S - Other services"
    m = _LIST_ENTRY.match(raw)
    if m and m.group(1).upper() in SECTIONS:
        code = m.group(1).upper()
        rest = _label_key(raw[m.end(1):])
        # the letter wins; the label only has to not clearly name a DIFFERENT sector
        other = next((c for c, k in _LABELS.items() if c != code and k and rest == k), None)
        if other is None:
            return _hit(code, None, "verbatim", raw, SECTIONS[code], False)
    # 2. bare letter, any format
    m = _BARE.match(raw)
    if m and m.group(1).upper() in SECTIONS:
        return _hit(m.group(1).upper(), None, "letter", raw, SECTIONS[m.group(1).upper()], False)
    n = re.sub(r"\bservices\b", "service", _norm(raw))
    core = re.sub(r"\s+", " ", _FILLER.sub(" ", n)).strip()
    # 3. exact label
    for code in SECTIONS:
        keys = {_LABELS[code], *(_label_key(a) for a in _LABEL_ALIASES.get(code, ()))}
        if n in keys or core in keys:
            return _hit(code, None, "label", raw, SECTIONS[code], False)
    # 3b. a FULL displayed label (or alias) appearing inside a longer message
    for code in SECTIONS:
        for k in {_LABELS[code], *(_label_key(a) for a in _LABEL_ALIASES.get(code, ()))}:
            if len(k) >= 10 and re.search(rf"(?<!\w){re.escape(k)}(?!\w)", n):
                return _hit(code, None, "label", raw, SECTIONS[code], False)
    # 4. synonym (whole words, longest phrase first). A leading "sector X" was handled above.
    for ph in _PHRASES:
        if _word_in(ph, n):
            sec, sub, what = _SYN[ph]
            return _hit(sec, sub, "synonym", ph, what, True)
    # 5. near-miss label
    best = max(((difflib.SequenceMatcher(None, core or n, k).ratio(), c) for c, k in _LABELS.items()), default=(0, None))
    if best[0] >= 0.85:
        return _hit(best[1], None, "label", raw, SECTIONS[best[1]], False)
    return None


def _hit(section: str, sub: str | None, kind: str, phrase: str, what: str, fuzzy: bool) -> dict:
    return {"section": section, "sector": sub or section, "kind": kind, "phrase": phrase,
            "what": what, "fuzzy": fuzzy}


def product_hint(text: str) -> dict | None:
    """A synonym hit only (product/industry word) — used to PRE-SUGGEST a sector from the
    original question without applying it."""
    n = _norm(text)
    for ph in _PHRASES:
        if _word_in(ph, n):
            sec, sub, what = _SYN[ph]
            return _hit(sec, sub, "synonym", ph, what, True)
    return None


def confirm_line(hit: dict, home_label: str | None = None, el: bool = False) -> str:
    """The ONE-line confirmation for a fuzzy match; the analysis proceeds by default."""
    if el:
        what = (f" ({hit['what']}, {hit['sector']})" if hit["sector"] != hit["section"] else f" ({hit['what']})")
        home = f" με έδρα {home_label}" if home_label else ""
        return (f"Για «{hit['phrase']}» ο σχετικός τομέας είναι {describe(hit['section'])}{what}. Τρέχω την ανάλυση για τον "
                f"τομέα {hit['section']}{home} — γράψε «αλλαγή» αν εννοούσες κάτι άλλο.")
    base = (f"For {hit['phrase']} the relevant sector is {describe(hit['section'])}"
            + (f" ({hit['what']}, {hit['sector']})" if hit["sector"] != hit["section"] else f" ({hit['what']})") + ". ")
    home = f" with home base {home_label}" if home_label else ""
    return base + f"Running the analysis for sector {hit['section']}{home} — say 'change' if you meant something else."


def sector_list_text() -> str:
    return "Available sectors: " + ", ".join(f"{c} — {n}" for c, n in SECTIONS.items())
