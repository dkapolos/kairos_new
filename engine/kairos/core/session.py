"""Conversation state carried across turns, and the country slot resolver.

The server stays stateless: the whole Session is returned in every API response
(`session`) and echoed back by the client in the next request, so it survives
restarts and works with more than one instance. It lives in the ORCHESTRATOR
(core/conversation.py) — individual agents never see it; they receive plain
slots (sector, home_country) through router.answer() exactly as before.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field, asdict
from typing import Any

# ISO-2 aliases, accepted only when the WHOLE message is the code ("DE"); never inside text,
# so "it"/"be"/"at" in a sentence cannot become Italy/Belgium/Austria.
_ISO2 = {"AT": "AUT", "BE": "BEL", "DK": "DNK", "FI": "FIN", "DE": "DEU", "NL": "NLD", "SE": "SWE", "FR": "FRA",
         "IT": "ITA", "ES": "ESP", "PT": "PRT", "GR": "GRC", "EL": "GRC", "BG": "BGR", "HR": "HRV", "CZ": "CZE",
         "EE": "EST", "HU": "HUN", "LV": "LVA", "LT": "LTU", "PL": "POL", "RO": "ROU", "SK": "SVK", "SI": "SVN"}


@dataclass
class Session:
    original_question: str | None = None
    home_country: str | None = None            # ISO3
    sector: str | None = None                  # analysis sector code, e.g. "C10-C12" or "C"
    section: str | None = None                 # NACE section letter the user would recognise
    sectors: list | None = None                # several sectors of the user's answer (annual real investment, core/investment.py)
    sector_locked: bool = False                # sector came from the user's slot answer (beats words in the question)
    pending_clarification: str | None = None   # "home_country" | "sector" | "change_sector" | None
    skill_id: str | None = None                # skill chosen for the ORIGINAL question (router bypass)
    suggested_sector: dict | None = None       # product-word hint from the original question
    sector_list_shown: bool = False            # the raw NACE list is shown at most once
    fail_counts: dict = field(default_factory=dict)
    last_fuzzy: dict | None = None             # last fuzzy sector match (for "change")
    turns: int = 0
    answered_clarifications: int = 0
    # slot manager: values kept from an earlier question of the same conversation (offered, never assumed silently)
    carried_home: str | None = None
    carried_sector: str | None = None
    carried_section: str | None = None
    product_text: str = ""                           # product word from the user's sector answer (RCA product class)
    hint_confirm: bool = False                          # a product word was applied; confirm it in ONE line when the analysis runs
    last_assumptions: list = field(default_factory=list)   # slots whose value was reused/guessed this turn ("change" reopens them)
    slot_log: list = field(default_factory=list)           # [{slot, value, source, detail}] — decision log of this question

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Session":
        d = d or {}
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


def resolve_country(message: str) -> str | None:
    """ISO3 for a country named anywhere in the message ('my business is in Germany',
    'Γερμανία', 'στην Ελλάδα', 'DE')."""
    from .home_base import _country_words, _norm
    raw = (message or "").strip()
    if raw.upper() in _ISO2:
        return _ISO2[raw.upper()]
    if re.fullmatch(r"[A-Za-z]{3}", raw):
        from .home_base import valid_country
        v = valid_country(raw)
        if v:
            return v
    q = _norm(raw)
    best, pos = None, 10 ** 9
    for w, iso in _country_words().items():
        m = re.search(rf"(?<!\w){re.escape(w)}\w{{0,3}}(?!\w)", q)
        if m and m.start() < pos:
            best, pos = iso, m.start()
    return best
