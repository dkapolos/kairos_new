"""Conversation orchestrator: slot filling across turns, router continuity, no dead ends.

One turn = converse(message, session) -> (result, session). The session (core/session.py)
holds {original_question, home_country, sector, pending_clarification, ...}.

  * When the system asked a clarifying question (pending_clarification), the next message is the
    ANSWER to it: it is merged into the session and the router is bypassed. The ORIGINAL question
    is then run with every accumulated slot — the reply ("food") is never routed as a new query.
  * The skill chosen for the original question is remembered (session.skill_id) and forced on
    every later call, so a flow can never switch skills (scale-up -> econometric variables).
  * A fuzzy sector match ("food" -> C) is confirmed in ONE line and the analysis proceeds.
  * The raw NACE list is shown at most once per session, and only on request / after repeated
    misses. After repeated misses a product word of the original question becomes a stated default; without
    one the question about the sector stays open and no sector is analysed.
  * A turn that ends in a non-answer (variable codes, "insufficient data") after the user already
    answered clarification questions is replaced by an apology + the best available partial answer.

Policy note (deliberate, from the replay spec): once a clarification flow is active, a sector
word found in the ORIGINAL question ("yogurt") is only a pre-suggestion — the sector slot is
filled by the user's own answer. A question that needs no clarification still uses product words
directly, as before. Flip AUTO_APPLY_HINT_IN_FLOW to apply the hint without asking.
"""
from __future__ import annotations
import re

from .session import Session, resolve_country
from .sector_resolver import resolve_sector, product_hint, confirm_line, sector_list_text
from .nace import describe, SECTIONS

AUTO_APPLY_HINT_IN_FLOW = False

_YES = re.compile(r"^\s*(yes|y|yep|yeah|ok|okay|sure|right|correct|ναι|οκ|εντάξει|εντάξει|σωστά|σωστα)\s*[.!]*\s*$", re.I)
_CHANGE = re.compile(r"^\s*(change|αλλαγή|αλλαγη)\s*[.!]*\s*$", re.I)
_LIST_REQ = re.compile(r"\b(list|show (me )?(the )?sectors|which sectors|what sectors|options|λίστα|λιστα|ποιοι τομείς|ποιοι τομεις)\b", re.I)
_NEW_TOPIC = re.compile(r"\b(new question|start over|forget (that|it)|different question|another question|"
                        r"νέα ερώτηση|νεα ερωτηση|ξεκίνα από την αρχή|ξεκινα απο την αρχη|άλλαξε θέμα)\b", re.I)
# raw variable codes / "specify a variable" / methodology dead-ends must never reach a business user
_NON_ANSWER = re.compile(
    r"\b(COMP|GO_CP|I_RD|VA_Q|EMP|I_GFCF|CAP|LAB)\b[^.]{0,80}\b(COMP|GO_CP|I_RD|VA_Q|EMP|I_GFCF|CAP|LAB)\b"
    r"|specify (a|the|which) (variable|data)|provide (a|the) variable|which variable"
    r"|insufficient (data|information)|not enough data|cannot (be )?(determine|answer)|can mean .{0,40}(transportation|depending)"
    r"|ποια μεταβλητή|δεν επαρκούν τα δεδομένα", re.I)


def _greek(text: str) -> bool:
    return bool(re.search(r"[Ͱ-Ͽ]", text or ""))


def _t(el: bool, en: str, gr: str) -> str:
    return gr if el else en


def _clarify(question: str, text: str, slot: str, s: Session, notes: list[str] | None = None) -> dict:
    return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed",
            "rationale": f"Waiting for: {slot}.", "needs_clarification": True, "clarification": text,
            "slot": slot, "router_critic": None, "rerouted_from": None, "conversation_notes": notes or []}


_GREEK_NAMES = {"AUT": "Αυστρία", "BEL": "Βέλγιο", "DNK": "Δανία", "FIN": "Φινλανδία", "DEU": "Γερμανία",
                "NLD": "Ολλανδία", "SWE": "Σουηδία", "FRA": "Γαλλία", "ITA": "Ιταλία", "ESP": "Ισπανία",
                "PRT": "Πορτογαλία", "GRC": "Ελλάδα", "BGR": "Βουλγαρία", "HRV": "Κροατία", "CZE": "Τσεχία",
                "EST": "Εσθονία", "HUN": "Ουγγαρία", "LVA": "Λετονία", "LTU": "Λιθουανία", "POL": "Πολωνία",
                "ROU": "Ρουμανία", "SVK": "Σλοβακία", "SVN": "Σλοβενία"}


def _home_label(code: str | None, el: bool = False) -> str | None:
    if not code:
        return None
    if el and code in _GREEK_NAMES:
        return _GREEK_NAMES[code]
    from .news_aggregator import COUNTRY_NAMES
    return COUNTRY_NAMES.get(code, code)


# ---------------------------------------------------------------------------
# questions (one plain-language question per turn)
# ---------------------------------------------------------------------------
def _ask_home(s: Session, retry: bool = False) -> dict:
    el = _greek(s.original_question or "")
    if retry:
        text = _t(el, "I didn't catch the country. Which country is your business based in? (for example Germany or Greece)",
                  "Δεν κατάλαβα τη χώρα. Σε ποια χώρα εδρεύει η επιχείρησή σου; (π.χ. Γερμανία ή Ελλάδα)")
    else:
        from .home_base import clarification_text
        text = clarification_text(s.original_question or "")
    s.pending_clarification = "home_country"
    return _clarify(s.original_question, text, "home_country", s)


def _ask_sector(s: Session, retry: bool = False, show_list: bool = False) -> dict:
    el = _greek(s.original_question or "")
    hint = s.suggested_sector
    if show_list and not s.sector_list_shown:
        s.sector_list_shown = True
        text = _t(el, "Here are all the sectors — reply with a letter or an industry word.\n" + sector_list_text(),
                  "Όλοι οι τομείς — απάντησε με γράμμα ή με λέξη κλάδου.\n" + sector_list_text())
    elif show_list:
        text = _t(el, "The list of sectors is above — a letter (like “C”) or an industry word (like “food” or “hotels”) works.",
                  "Η λίστα τομέων είναι παραπάνω — δουλεύει γράμμα (π.χ. «C») ή λέξη κλάδου (π.χ. «τρόφιμα»).")
    elif retry:
        text = _t(el, "I couldn't match that to a sector. Try an industry word (like “food”, “hotels” or “software”) "
                      "or a letter like “C”.",
                  "Δεν μπόρεσα να το αντιστοιχίσω σε τομέα. Δοκίμασε λέξη κλάδου (π.χ. «τρόφιμα», «ξενοδοχεία») ή γράμμα όπως «C».")
    elif hint:
        what = f"{describe(hint['section'])}" + (f" ({hint['what']})" if hint["sector"] != hint["section"] or hint["what"] else "")
        text = _t(el, f"Which sector is your business in? From “{hint['phrase']}” I'd suggest {what} — reply “yes” to use it, "
                      f"or name another sector (an industry word like “hotels”, or a letter like “J”).",
                  f"Σε ποιον τομέα ανήκει η επιχείρησή σου; Από το «{hint['phrase']}» προτείνω {what} — απάντησε «ναι» "
                  f"ή γράψε άλλον τομέα (λέξη κλάδου ή γράμμα).")
    else:
        text = _t(el, "Which sector should I analyse? Name an industry (like “food”, “hotels” or “software”) or a letter like “C”. "
                      "Say “list” to see all sectors.",
                  "Ποιον τομέα να αναλύσω; Γράψε κλάδο (π.χ. «τρόφιμα», «ξενοδοχεία») ή γράμμα όπως «C». Γράψε «λίστα» για όλους.")
    s.pending_clarification = "sector" if s.pending_clarification != "change_sector" else "change_sector"
    return _clarify(s.original_question, text, "sector", s)


# ---------------------------------------------------------------------------
# slot filling
# ---------------------------------------------------------------------------
def _explicit_new_topic(msg: str) -> bool:
    """A clear topic change beats slot filling even when it names a country or sector."""
    from .resilience_discussion import is_discussion_request
    return (bool(_NEW_TOPIC.search(msg)) or is_discussion_request(msg)
            or (msg.strip().endswith("?") and len(msg.split()) >= 6))


def _looks_like_new_question(msg: str) -> bool:
    return bool(_NEW_TOPIC.search(msg)) or (msg.strip().endswith("?") and len(msg.split()) >= 5) or len(msg.split()) >= 9


def _apply_sector(s: Session, hit: dict, notes: list[str]) -> None:
    sector, section = hit["sector"], hit["section"]
    sug = s.suggested_sector
    # a plain section answer ("C") + a product hint inside that section -> the more specific band
    if sector == section and sug and sug["section"] == section and sug["sector"] != section:
        sector = sug["sector"]
    s.sector, s.section, s.sector_locked, s.sectors = sector, section, True, None
    if hit["kind"] == "synonym":
        s.product_text = hit["phrase"]
    s.pending_clarification = None
    s.answered_clarifications += 1
    s.last_assumptions = [a for a in s.last_assumptions if a != "sector"]
    _log(s, "sector", sector, "asked", f"your answer ({hit['kind']}{', confirmed' if hit['fuzzy'] else ''})")
    if hit["fuzzy"]:
        hit = {**hit, "sector": sector}
        el_ = _greek(s.original_question or "")
        notes.append(confirm_line(hit, _home_label(s.home_country, el_), el_))
        s.last_fuzzy = hit
    else:
        s.last_fuzzy = None


def _fill_slot(msg: str, s: Session, notes: list[str]):
    """Interpret `msg` as the answer to s.pending_clarification. Returns a response dict (ask again),
    "NEW" (it is a new question), or None (slot filled / defaulted: go run)."""
    pend = s.pending_clarification
    if pend == "home_country":
        c = resolve_country(msg)
        if c:
            s.home_country, s.pending_clarification = c, None
            s.answered_clarifications += 1
            s.last_assumptions = [a for a in s.last_assumptions if a != "home_country"]
            _log(s, "home_country", c, "asked", "your answer")
            return None
        if _looks_like_new_question(msg):
            return "NEW"
        n = s.fail_counts["home_country"] = s.fail_counts.get("home_country", 0) + 1
        if n >= 2:
            s.pending_clarification = None
            s.fail_counts["no_home"] = 1
            _log(s, "home_country", None, "default", "not identified after 2 tries: all markets compared as greenfield")
            notes.append("I couldn't identify your home country, so I compared all markets as greenfield sites "
                         "(no home-country advantage) — tell me the country any time to add it.")
            return None
        return _ask_home(s, retry=True)
    if pend == "change_which":
        n = msg.lower()
        if re.search(r"home|country|base|έδρα|εδρα|χώρα|χωρα", n):
            s.pending_clarification = "home_country"
            s.home_country = None
            return _ask_home(s)
        if re.search(r"sector|industry|τομέ|τομε|κλάδο|κλαδο", n):
            s.pending_clarification = "change_sector"
            return _ask_sector(s)
        return _ask_change_which(s)
    # sector / change_sector
    el = _greek(s.original_question or msg)
    if _LIST_REQ.search(msg) and not resolve_sector(msg):
        return _ask_sector(s, show_list=True)
    if _YES.match(msg) and s.suggested_sector:
        _apply_sector(s, s.suggested_sector, notes)
        return None
    from .investment import unread_clarification, with_reply
    several = with_reply(s.original_question or "", msg)      # annual real investment is analysed in every sector of the answer
    if several and several[1]:
        return _clarify(s.original_question, unread_clarification(*several, el), "sector", s)
    if several:
        s.sectors = several[0]
        s.sector = s.section = s.suggested_sector = s.pending_clarification = s.last_fuzzy = None
        s.sector_locked = False
        s.answered_clarifications += 1
        s.last_assumptions = [a for a in s.last_assumptions if a != "sector"]
        _log(s, "sector", ", ".join(s.sectors), "asked", "your answer (several sectors)")
        return None
    hit = resolve_sector(msg)
    if hit:
        _apply_sector(s, hit, notes)
        return None
    if _looks_like_new_question(msg):
        return "NEW"
    n = s.fail_counts["sector"] = s.fail_counts.get("sector", 0) + 1
    if n == 1:
        return _ask_sector(s, retry=True)
    if n == 2 and not s.suggested_sector and not s.sector_list_shown:
        return _ask_sector(s, show_list=True)       # the only time the raw list is dumped
    # Stop asking only when the original question itself named a product: that sector is a stated default. With no such
    # hint nothing is analysed in the user's place, and least of all the panel's reference sector.
    pick = s.suggested_sector
    if not pick:
        return _ask_sector(s, retry=True)
    s.sector, s.section, s.pending_clarification, s.sector_locked = pick["sector"], pick["section"], None, True
    _log(s, "sector", pick["sector"], "default", "could not match your answer; stated default")
    s.answered_clarifications += 1
    notes.append(_t(el, f"I couldn't match your answer to a sector, so I'm going with {describe(pick['section'])} "
                        f"(a stated default) — say 'change' and name another sector if that's wrong.",
                    f"Δεν μπόρεσα να αντιστοιχίσω την απάντηση σε τομέα, οπότε πηγαίνω με {describe(pick['section'])} "
                    f"(προεπιλογή) — γράψε «αλλαγή» για άλλον τομέα."))
    return None


# ---------------------------------------------------------------------------
# ONE slot-resolution rule for every slot (home_country, sector, ...)
#   a) EXTRACT from the current message (free text included)
#   b) else REUSE from the session — only with an explicit disclosure, never stated as fact
#   c) else ASK one plain-language question
# Every filled slot is written to the decision log: source = extracted | session | asked | default.
# ---------------------------------------------------------------------------
def _log(s: Session, slot: str, value, source: str, detail: str = "") -> None:
    s.slot_log = [e for e in s.slot_log if e["slot"] != slot] + [
        {"slot": slot, "value": value, "source": source, "detail": detail}]


def _reuse_note(slot: str, value: str, el: bool) -> str:
    if slot == "home_country":
        name = _home_label(value, el) or value
        return _t(el, f"Keeping your home base {name} from earlier in our conversation — say 'change' if that's wrong.",
                  f"Κρατάω ως έδρα σου: {name}, από την προηγούμενη συζήτησή μας — γράψε «αλλαγή» αν δεν ισχύει.")
    return _t(el, f"Keeping sector {describe(value[0] if value[0] in SECTIONS else value)} from earlier in our conversation "
                  f"— say 'change' if that's wrong.",
              f"Κρατάω τον τομέα {describe(value[0] if value[0] in SECTIONS else value)} από την προηγούμενη συζήτησή μας — "
              f"γράψε «αλλαγή» αν δεν ισχύει.")


def _ask_change_which(s: Session) -> dict:
    el = _greek(s.original_question or "")
    s.pending_clarification = "change_which"
    return _clarify(s.original_question, _t(
        el, "Which one should I change — the home base or the sector? Reply “home” or “sector”.",
        "Ποιο να αλλάξω — την έδρα ή τον τομέα; Απάντησε «έδρα» ή «τομέας»."), "change_which", s)


# ---------------------------------------------------------------------------
# one turn
# ---------------------------------------------------------------------------
def converse(message: str, session: dict | None, *, quarter: str, on_progress=None, answer_fn=None,
             sector: str | None = None, home_country: str | None = None,
             context: dict | None = None) -> tuple[dict, dict]:
    """-> (result, session_dict). `result` is router.answer()'s dict, or a clarification dict.
    `context` carries structured results already available (used only by discussion-only requests)."""
    if answer_fn is None:
        from .router import answer as answer_fn
    s = Session.from_dict(session)
    s.turns += 1
    msg = (message or "").strip()
    notes: list[str] = []

    new_question = True
    if s.pending_clarification:
        out = "NEW" if _explicit_new_topic(msg) else _fill_slot(msg, s, notes)
        if isinstance(out, dict):
            return out, s.to_dict()
        new_question = out == "NEW"        # None: the slot was filled / defaulted -> run the ORIGINAL question
    elif _CHANGE.match(msg) and s.original_question and (s.last_assumptions or s.last_fuzzy):
        slots = list(s.last_assumptions) or ["sector"]
        if len(slots) > 1:
            return _ask_change_which(s), s.to_dict()
        if slots[0] == "home_country":
            s.pending_clarification, s.home_country = "home_country", None
            return _ask_home(s), s.to_dict()
        s.pending_clarification = "change_sector"
        s.fail_counts.pop("sector", None)
        return _ask_sector(s), s.to_dict()
    if new_question:
        prev = Session(home_country=s.home_country or s.carried_home, sector_list_shown=s.sector_list_shown, turns=s.turns)
        prev.carried_home = s.home_country or s.carried_home
        prev.carried_sector, prev.carried_section = (s.sector, s.section) if s.sector else (s.carried_sector, s.carried_section)
        s = prev
        s.home_country = None                 # active slots start empty: they are EXTRACTED, REUSED (disclosed) or ASKED
        s.original_question = msg
        s.suggested_sector = _hint(msg)
        _resolve_home_for_new_question(s, msg, home_country, notes)
        if sector:
            hit = resolve_sector(sector)
            if hit:
                s.sector, s.section = hit["sector"], hit["section"]
                _log(s, "sector", s.sector, "extracted", "request field")
    return _run(s, quarter, on_progress, answer_fn, notes, context)


def _hint(msg: str) -> dict | None:
    """A product word that may name the user's sector. Not the words of a what-if ("energy prices +10%"), of the
    user's own game, or of a sector the question rules out."""
    from .router import sector_words
    from .scenario import mask
    from .user_game import has_user_game
    if has_user_game(msg):
        return None
    hit = product_hint(mask(msg))
    if hit and (hit["sector"] in sector_words(msg)["excluded"] or hit["section"] in sector_words(msg)["excluded"]):
        return None
    return hit


def _resolve_home_for_new_question(s: Session, msg: str, home_arg: str | None, notes: list[str]) -> None:
    """a) extract (API field, then free text — 'στην Ελλάδα' inside a longer sentence) b) reuse with disclosure."""
    from .home_base import detect
    if home_arg:
        c = resolve_country(home_arg)
        if c:
            s.home_country = c
            _log(s, "home_country", c, "extracted", "request field")
            return
    hb = detect(msg)
    if hb["home_country"]:
        s.home_country = hb["home_country"]
        _log(s, "home_country", s.home_country, "extracted", "from your message")
        return
    if hb["existing_business"] and s.carried_home:        # b) the question needs a home base and none was stated
        s.home_country = s.carried_home
        s.last_assumptions = [a for a in s.last_assumptions if a != "home_country"] + ["home_country"]
        notes.append(_reuse_note("home_country", s.home_country, _greek(msg)))
        _log(s, "home_country", s.home_country, "session", "kept from earlier in the conversation")


def _skill_needs_sector(skill_id: str | None) -> bool:
    from .router import _SECTOR_AGNOSTIC_SKILLS
    return bool(skill_id) and skill_id not in _SECTOR_AGNOSTIC_SKILLS


# answers that rest on several sectors, or on none
_MANY_SECTORS = ("resilience_all", "resilience_discussion", "capital_labour", "multi_workflow", "user_game")


def _run(s: Session, quarter: str, on_progress, answer_fn, notes: list[str],
         context: dict | None = None) -> tuple[dict, dict]:
    # Active flow + sector only hinted by a product word in the original question: ask (suggesting it).
    if (s.skill_id and s.sector is None and s.suggested_sector and not AUTO_APPLY_HINT_IN_FLOW
            and _skill_needs_sector(s.skill_id)):
        return {**_ask_sector(s), "conversation_notes": notes}, s.to_dict()
    reused_sector = False
    while True:
        extra_kw = {"context": context} if context is not None else {}      # only discussion-only turns read it
        if s.sectors:                         # the user's answer named several: they come before the words of the question
            extra_kw["multi_sector"] = {"sectors": s.sectors, "scope": "sections"}
        r = answer_fn(s.original_question, sector=s.sector, quarter=quarter, on_progress=on_progress,
                      home_country=s.home_country, skill_id=s.skill_id, sector_locked=s.sector_locked,
                      no_home=bool(s.fail_counts.get("no_home")), product_text=s.product_text or None,
                      **extra_kw)
        if not r.get("needs_clarification"):
            break
        if r.get("slot") in ("sector_codes", "structured_results", "variables"):
            # unsupported code in a multi-sector question, or no measure to compare: the clarification is final text (no slot to
            # fill); the user re-sends the question with supported codes as a NEW question
            return {**r, "conversation_notes": notes}, s.to_dict()
        s.skill_id = r.get("intended_skill") or s.skill_id
        if r.get("slot") == "home_country":
            return {**_ask_home(s), "conversation_notes": notes}, s.to_dict()
        # a') the router cannot read a product word ("feta") that the resolver knows: apply it, confirm in ONE line
        if (s.suggested_sector and s.sector is None and not s.answered_clarifications and not s.hint_confirm):
            hint = s.suggested_sector
            s.sector, s.section, s.sector_locked, s.hint_confirm = hint["sector"], hint["section"], True, True
            s.product_text = hint["phrase"]
            s.last_fuzzy = hint
            s.last_assumptions = [a for a in s.last_assumptions if a != "sector"] + ["sector"]
            _log(s, "sector", hint["sector"], "extracted", f"from “{hint['phrase']}” in your question (confirmed)")
            continue
        # b) the question names no sector: reuse the one from earlier in the conversation, disclosed
        if s.carried_sector and not reused_sector and s.sector is None:
            reused_sector = True
            s.sector, s.section, s.sector_locked = s.carried_sector, s.carried_section, True
            s.last_assumptions = [a for a in s.last_assumptions if a != "sector"] + ["sector"]
            notes.append(_reuse_note("sector", s.sector, _greek(s.original_question or "")))
            _log(s, "sector", s.sector, "session", "kept from earlier in the conversation")
            continue
        return {**_ask_sector(s), "conversation_notes": notes}, s.to_dict()
    if s.hint_confirm and s.last_fuzzy:                      # the product word applied above, confirmed at run time
        el_ = _greek(s.original_question or "")
        notes.append(confirm_line(s.last_fuzzy, _home_label(s.home_country, el_), el_))
        s.hint_confirm = False
    # provenance of a sector the question itself supplied (explicit letter/label, or a product word)
    if r.get("skill_id") not in _MANY_SECTORS and len(r.get("sectors_used") or []) < 2 and not any(e["slot"] == "sector" for e in s.slot_log):
        # (an all-sectors answer has no single sector to record: never carry one into the session)
        from .router import extract_sectors
        named = extract_sectors(s.original_question or "")
        ran = r.get("sectors_used")
        if ran is not None:                       # what was analysed decides what is announced, not the question's words
            named = [x for x in named if x in ran] or [x for x in ran if x == (s.suggested_sector or {}).get("sector")]
        hint = s.suggested_sector if s.suggested_sector and named and s.suggested_sector["section"] == named[0][0] else None
        if hint and named and not s.answered_clarifications:       # a product word: confirm in ONE line, proceed
            s.sector, s.section = named[0], hint["section"]
            s.last_fuzzy = {**hint, "sector": named[0]}
            s.last_assumptions = [a for a in s.last_assumptions if a != "sector"] + ["sector"]
            _el = _greek(s.original_question or "")
            notes.append(confirm_line(s.last_fuzzy, _home_label(s.home_country, _el), _el))
            _log(s, "sector", named[0], "extracted", f"from “{hint['phrase']}” in your question (confirmed)")
        elif named:
            s.sector, s.section = named[0], named[0][0]
            _log(s, "sector", named[0], "extracted", "from your message")
    if s.home_country and not any(e["slot"] == "home_country" for e in s.slot_log):
        _log(s, "home_country", s.home_country, "extracted", "from your message")
    s.skill_id = None            # the flow is complete: a new question starts a fresh route
    s.pending_clarification = None
    r["conversation_notes"] = notes
    r["conversation"] = {"answered_clarifications": s.answered_clarifications, "sector": s.sector,
                         "home_country": s.home_country, "original_question": s.original_question,
                         "slot_log": list(s.slot_log)}
    return r, s.to_dict()


# ---------------------------------------------------------------------------
# no non-answers for business users
# ---------------------------------------------------------------------------
def is_non_answer(text: str) -> bool:
    return bool(_NON_ANSWER.search(text or ""))


def rescue(s_dict: dict, quarter: str, on_progress=None, answer_fn=None) -> dict | None:
    """Best available partial answer when a turn ended in a non-answer: re-run the original question
    on the full-recommendation / scale-up skill with the accumulated slots. None without a sector: none is assumed."""
    if answer_fn is None:
        from .router import answer as answer_fn
    s = Session.from_dict(s_dict)
    q = s.original_question
    if not q or not s.sector:
        return None
    skill = "startup_scaleup" if s.home_country else "full_recommendation"
    sec = s.sector
    r = answer_fn(q, sector=sec, quarter=quarter, on_progress=on_progress, home_country=s.home_country,
                  skill_id=skill, sector_locked=True, no_home=not s.home_country)
    if r.get("needs_clarification"):
        return None
    r["conversation_notes"] = [f"I'm sorry — my first attempt didn't produce a usable answer after you had already "
                               f"answered my questions. Here is the best available answer for sector {sec}"
                               + (f" with home base {_home_label(s.home_country)}" if s.home_country else "")
                               + "; say 'change' if the sector is wrong."]
    return r
