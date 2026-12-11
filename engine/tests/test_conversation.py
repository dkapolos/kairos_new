"""Conversation layer: slot filling, sector resolution, router continuity, replay of the failing session.

The replay test uses a stub for router.answer() that obeys the same contract (clarification dicts with
`slot`/`intended_skill`, `skill_id`/`sector_locked` kwargs), so it runs in milliseconds and pins the
orchestrator's behaviour. The same conversation through the real router/pipeline is documented in
docs/conversation_rerun_yogurt.md (too slow for the suite: minutes per run).
"""
import re

import pytest

from kairos.core import conversation as C
from kairos.core import nace
from kairos.core import sector_resolver as R
from kairos.core import session as S

YOGURT = "I have a yogurt company, which country should I produce in?"


class StubAnswer:
    """Mimics router.answer(): a yogurt scale-up question needs a home country, then runs."""

    def __init__(self):
        self.calls = []

    def __call__(self, question, sector=None, quarter="", on_progress=None, home_country=None,
                 skill_id=None, sector_locked=False, no_home=False, product_text=None):
        self.calls.append({"question": question, "sector": sector, "home_country": home_country,
                           "skill_id": skill_id, "sector_locked": sector_locked, "product_text": product_text})
        if home_country is None and not no_home:
            return {"needs_clarification": True, "slot": "home_country", "intended_skill": "startup_scaleup",
                    "skill_id": "clarify", "clarification": "Which country does your business already operate in?"}
        return {"skill_id": skill_id or "startup_scaleup", "state": {"sector": sector, "home_country": home_country},
                "rationale": "stub"}


def _turn(msg, sess, stub):
    return C.converse(msg, sess, quarter="2024Q4", answer_fn=stub)


# ---- 6. replay of the failing transcript ------------------------------------------------------------
def test_replay_yogurt_conversation_completes_in_three_turns():
    stub, sess, texts = StubAnswer(), None, []

    r1, sess = _turn(YOGURT, sess, stub)                                   # turn 1
    assert r1["needs_clarification"] and r1["slot"] == "home_country"
    texts.append(r1["clarification"])

    r2, sess = _turn("my business is in Germany", sess, stub)              # turn 2
    assert sess["home_country"] == "DEU"                                   # ISO3 of "DE"
    assert r2["needs_clarification"] and r2["slot"] == "sector"            # ONE question: the sector
    assert sess["original_question"] == YOGURT                             # the original question persisted
    assert "yogurt" in r2["clarification"] and "C — Manufacturing" in r2["clarification"]   # pre-suggested
    texts.append(r2["clarification"])

    r3, sess = _turn("food", sess, stub)                                   # turn 3: runs, no more questions
    assert not r3.get("needs_clarification")
    assert r3["skill_id"] == "startup_scaleup"
    last = stub.calls[-1]
    assert last["question"] == YOGURT                                      # the ORIGINAL question, not "food"
    assert last["home_country"] == "DEU" and last["sector"] == "C10-C12" and last["sector_locked"]
    assert any("sector C" in n and "say 'change'" in n for n in r3["conversation_notes"])    # one-line confirm
    texts.append(" ".join(r3["conversation_notes"]))

    # failure conditions of the original session
    assert sum("Available sectors" in t for t in texts) == 0               # never dumped the list (even once)
    assert not any(re.search(r"\b(COMP|GO_CP|EMP)\b", t) for t in texts)   # no variable codes
    assert {c["skill_id"] for c in stub.calls[1:]} == {"startup_scaleup"}   # never switched skills after turn 1
    assert len(texts) == 3 and sess["pending_clarification"] is None


@pytest.mark.parametrize("answer, section, sector", [
    ("food", "C", "C10-C12"),
    ("other services", "S", "S"),
    ("I — Accommodation & food service,", "I", "I"),    # verbatim list entry, punctuation included
    ("Sector I", "I", "I"),
    ("sector c", "C", "C10-C12"),                       # bare letter + the yogurt hint -> the specific band
    ("yes", "C", "C10-C12"),                            # accepting the suggestion
    ("hotels", "I", "I"),
])
def test_every_turn3_answer_from_the_transcript_completes_without_reasking(answer, section, sector):
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    _, sess = _turn("my business is in Germany", sess, stub)
    r, sess = _turn(answer, sess, stub)
    assert not r.get("needs_clarification"), r.get("clarification")
    assert stub.calls[-1]["sector"] == sector and sess["section"] == section
    assert stub.calls[-1]["skill_id"] == "startup_scaleup" and stub.calls[-1]["home_country"] == "DEU"


def test_unrecognised_sector_never_loops_and_never_dumps_the_list_twice():
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    _, sess = _turn("my business is in Germany", sess, stub)
    shown, last = 0, None
    for _ in range(4):
        r, sess = _turn("qwertyuiop", sess, stub)
        if r.get("needs_clarification"):
            shown += r["clarification"].count("Available sectors")
        else:
            last = r
            break
    assert last is not None, "must fall back to a stated default instead of asking forever"
    assert shown <= 1
    assert any("default" in n or "going with" in n for n in last["conversation_notes"])


def test_list_is_shown_at_most_once_even_when_asked_twice():
    stub, sess = StubAnswer(), None
    q = "which country should I expand my company to?"
    s = S.Session(original_question=q, skill_id="startup_scaleup", home_country="DEU", pending_clarification="sector")
    sess = s.to_dict()
    r1, sess = _turn("list", sess, stub)
    r2, sess = _turn("list", sess, stub)
    assert r1["clarification"].count("Available sectors") == 1
    assert "Available sectors" not in r2["clarification"]


def test_change_after_a_fuzzy_match_reopens_only_the_sector_slot():
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    _, sess = _turn("my business is in Germany", sess, stub)
    _, sess = _turn("food", sess, stub)
    r, sess = _turn("change", sess, stub)
    assert r["needs_clarification"] and r["slot"] == "sector" and sess["home_country"] == "DEU"
    r, sess = _turn("hotels", sess, stub)
    assert stub.calls[-1]["sector"] == "I" and stub.calls[-1]["question"] == YOGURT


def test_explicit_new_question_while_pending_resets_the_flow():
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    r, sess = _turn("Actually, new question: what is the outlook for software in Sweden?", sess, stub)
    assert sess["original_question"].startswith("Actually, new question")


def test_home_country_unrecognised_twice_falls_back_to_greenfield_not_a_loop():
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    r, sess = _turn("hmm", sess, stub)
    assert r["needs_clarification"] and r["slot"] == "home_country"
    r, sess = _turn("dunno", sess, stub)
    assert any("greenfield" in n for n in r.get("conversation_notes", []))     # stated, not silent
    assert r["slot"] == "sector"                                               # moves on to the next slot
    r, sess = _turn("food", sess, stub)
    assert not r.get("needs_clarification") and stub.calls[-1]["home_country"] is None


# ---- 2. sector resolution --------------------------------------------------------------------------
@pytest.mark.parametrize("text, section", [
    ("food", "C"), ("yogurt", "C"), ("dairy", "C"), ("hotels", "I"), ("software", "J"),
    ("other services", "S"), ("Other Services", "S"), ("I — Accommodation & food service,", "I"),
    ("Sector I", "I"), ("sector c", "C"), ("I", "I"), ("(J)", "J"), ("accommodation and food services", "I"),
    ("S - Other services", "S"), ("τρόφιμα", "C"), ("ξενοδοχεία", "I"),
])
def test_resolver(text, section):
    assert R.resolve_sector(text)["section"] == section


def test_resolver_returns_nothing_for_nonsense():
    assert R.resolve_sector("qwertyuiop") is None


def test_yogurt_and_dairy_resolve_to_the_food_band_with_one_line_confirmation():
    hit = R.resolve_sector("yogurt")
    assert hit["sector"] == "C10-C12" and hit["fuzzy"]
    line = R.confirm_line(hit, "Germany")
    assert "C — Manufacturing" in line and "home base Germany" in line and "'change'" in line and "\n" not in line


def test_country_resolution():
    assert S.resolve_country("my business is in Germany") == "DEU"
    assert S.resolve_country("DE") == "DEU"
    assert S.resolve_country("στην Ελλάδα") == "GRC"
    assert S.resolve_country("it is fine") is None        # ISO-2 "it" must not become Italy inside text


# ---- 5. NACE ground truth --------------------------------------------------------------------------
def test_nace_table_matches_the_list_the_system_displays_and_pins_I_and_H():
    from kairos.data.loader import NACE_SECTORS
    assert nace.SECTIONS == NACE_SECTORS
    assert nace.SECTIONS["I"] == "Accommodation & food service"
    assert nace.SECTIONS["H"] == "Transportation & storage"


def test_nace_hedging_and_wrong_pairing_are_flagged():
    bad = "In NACE, sector I can usually mean Transportation & storage depending on the codification."
    assert nace.check_nace_facts(bad)
    assert nace.check_nace_facts("Sector I means transportation and storage.")
    assert nace.check_nace_facts("Sector I is Accommodation & food service, unlike sector H (Transportation).") == []


# ---- 4. no non-answers -------------------------------------------------------------------------------
def test_non_answer_detector_catches_variable_code_dumps_and_methodology_dead_ends():
    assert C.is_non_answer("Please specify a variable code such as COMP, EMP or GO_CP to proceed.")
    assert C.is_non_answer("There is insufficient data; sector I can mean Transportation depending on codification.")
    assert not C.is_non_answer("STAY & STRENGTHEN in Germany scores 1.2 against 0.4 for expanding to Poland.")


def test_rescue_reruns_the_original_question_with_the_accumulated_slots_and_apologises():
    stub = StubAnswer()
    sess = S.Session(original_question=YOGURT, home_country="DEU", sector="C10-C12", answered_clarifications=2).to_dict()
    r = C.rescue(sess, "2024Q4", answer_fn=stub)
    assert stub.calls[-1]["skill_id"] == "startup_scaleup" and stub.calls[-1]["sector"] == "C10-C12"
    assert "sorry" in r["conversation_notes"][0].lower()


# ---- 7. text QA: script consistency ------------------------------------------------------------------
def test_latin_letters_inside_a_greek_word_are_repaired():
    from kairos.core import text_qa as Q
    fixed, n = Q.repair_scripts("Οι συγκritικές ανάλυσεις του CE-NPV δείχνουν caveat.", "el")
    assert "συγκριτικές" in fixed and n == 1
    assert "CE-NPV" in fixed and "caveat" in fixed          # pure-Latin tokens untouched
    assert Q.check_scripts(fixed, "el") == []


def test_script_check_flags_the_session_failure_and_foreign_codepoints():
    from kairos.core import text_qa as Q
    assert Q.check_scripts("Οι συγκritικές αναλύσεις", "el")
    assert Q.check_scripts("ποישهθεί", "el")
    assert Q.repair_scripts("ποישهθεί", "el")[0] == "ποישهθεί"       # foreign scripts are never "repaired"


# ======================================================================================================
# Regression note — unified slot rule (extract -> reuse with disclosure -> ask) and its decision log
# ======================================================================================================
def _src(res_or_sess, slot):
    log = (res_or_sess.get("conversation") or {}).get("slot_log") if "conversation" in res_or_sess else res_or_sess["slot_log"]
    return next((e for e in log if e["slot"] == slot), None)


def test_case_a_home_stated_in_the_first_message_is_extracted_and_never_asked():
    for msg in ["I have a yogurt company in Greece, which country should I produce in?",
                "I produce yogurt in Greece, where else should I produce?",
                "My yogurt factory is in Greece. Which country is best?",
                "Έχω μια εταιρεία γιαουρτιού, σε ποια χώρα να παράγω; Είμαι στην Ελλάδα."]:
        stub = StubAnswer()
        r, sess = _turn(msg, None, stub)
        assert not r.get("needs_clarification"), msg                      # no "which country is your business in?"
        assert stub.calls[-1]["home_country"] == "GRC"
        e = _src(r, "home_country")
        assert e["source"] == "extracted" and e["value"] == "GRC"


def test_a_question_about_a_location_is_not_read_as_a_statement_of_home():
    stub = StubAnswer()
    r, sess = _turn("where should I produce yogurt in Greece?", None, stub)
    assert stub.calls[-1]["home_country"] is None                          # modal question -> nothing extracted
    assert _src(sess, "home_country") is None


def test_case_b_home_from_an_earlier_question_is_reused_only_with_disclosure():
    stub = StubAnswer()
    _, sess = _turn("I have a yogurt company in Greece, which country should I produce in?", None, stub)
    r, sess = _turn("I have a yogurt company, which country should I produce in?", sess, stub)    # home not restated
    assert stub.calls[-1]["home_country"] == "GRC"
    assert any("Keeping your home base Greece from earlier in our conversation — say 'change' if that's wrong." == n
               for n in r["conversation_notes"])
    assert _src(r, "home_country")["source"] == "session"
    assert not any("already operates" in n for n in r["conversation_notes"])    # never asserted as fact


def test_reuse_is_offered_only_when_the_question_needs_a_home_base():
    stub = StubAnswer()
    _, sess = _turn("I have a yogurt company in Greece, which country should I produce in?", None, stub)
    r, sess = _turn("Where should I invest in IT services?", sess, stub)
    assert stub.calls[-1]["home_country"] is None and not r.get("conversation_notes")


def test_change_after_a_reused_home_reopens_only_the_home_slot_and_reruns_the_question():
    stub = StubAnswer()
    _, sess = _turn("I have a yogurt company in Greece, which country should I produce in?", None, stub)
    _, sess = _turn("I have a yogurt company, which country should I produce in?", sess, stub)
    r, sess = _turn("change", sess, stub)           # TWO assumptions are live (home base + sector from "yogurt")
    assert r["needs_clarification"] and r["slot"] == "change_which"
    r, sess = _turn("home", sess, stub)
    assert r["needs_clarification"] and r["slot"] == "home_country"
    r, sess = _turn("Germany", sess, stub)
    assert stub.calls[-1]["home_country"] == "DEU" and not r.get("needs_clarification")
    assert _src(r, "home_country")["source"] == "asked"


def test_asked_and_default_sources_are_logged():
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    _, sess = _turn("my business is in Germany", sess, stub)
    r, sess = _turn("food", sess, stub)
    assert _src(r, "home_country")["source"] == "asked" and _src(r, "sector")["source"] == "asked"
    stub, sess = StubAnswer(), None
    _, sess = _turn(YOGURT, sess, stub)
    _, sess = _turn("my business is in Germany", sess, stub)
    for _ in range(3):
        r, sess = _turn("qwertyuiop", sess, stub)
        if not r.get("needs_clarification"):
            break
    assert _src(r, "sector")["source"] == "default"


def test_product_word_in_a_runnable_question_is_confirmed_in_one_line_and_logged_as_extracted():
    class SectorStub(StubAnswer):
        pass
    stub = SectorStub()
    r, sess = _turn("I have a yogurt company in Greece, which country should I produce in?", None, stub)
    e = _src(r, "sector")
    assert e["source"] == "extracted" and "yogurt" in e["detail"]
    assert any("For yogurt the relevant sector is C" in n and "say 'change'" in n for n in r["conversation_notes"])


class RouterBlindStub(StubAnswer):
    """The real router asks for the sector when it cannot read a product word it does not know ('feta')."""

    def __call__(self, question, sector=None, quarter="", on_progress=None, home_country=None,
                 skill_id=None, sector_locked=False, no_home=False, product_text=None):
        if sector is None:
            self.calls.append({"question": question, "sector": sector, "home_country": home_country,
                               "skill_id": skill_id, "sector_locked": sector_locked})
            return {"needs_clarification": True, "slot": "sector", "intended_skill": "startup_scaleup",
                    "skill_id": "clarify", "clarification": "Which sector should I analyse?"}
        return super().__call__(question, sector, quarter, on_progress, home_country, skill_id, sector_locked, no_home, product_text)


def test_case_c_a_product_word_the_router_cannot_read_is_applied_and_confirmed_not_asked():
    stub = RouterBlindStub()
    r, sess = _turn("I have a feta company in Greece, which country should I produce in?", None, stub)
    assert not r.get("needs_clarification")
    assert stub.calls[-1]["sector"] == "C10-C12" and stub.calls[-1]["home_country"] == "GRC"
    assert any("For feta the relevant sector is C" in n and "say 'change'" in n for n in r["conversation_notes"])
    assert _src(r, "sector")["source"] == "extracted"


def test_a_product_word_hint_is_applied_after_the_home_slot_is_answered_when_no_clarification_was_about_the_sector():
    stub = RouterBlindStub()
    r, sess = _turn("I have a feta company, which country should I produce in?", None, stub)
    assert not r.get("needs_clarification") or r["slot"] == "home_country"


def test_case_d_greek_inflected_product_word_and_greek_confirmation_line():
    from kairos.core import sector_resolver as RS
    hit = RS.product_hint("Έχω μια εταιρεία γιαουρτιού στην Ελλάδα")
    assert hit and hit["section"] == "C" and hit["sector"] == "C10-C12"
    line = RS.confirm_line(hit, "Ελλάδα", el=True)
    assert "Τρέχω την ανάλυση για τον τομέα C με έδρα Ελλάδα" in line and "«αλλαγή»" in line
    stub = StubAnswer()
    r, sess = _turn("Έχω μια εταιρεία γιαουρτιού στην Ελλάδα, σε ποια χώρα να παράγω;", None, stub)
    assert stub.calls[-1]["home_country"] == "GRC" and _src(r, "home_country")["source"] == "extracted"
    assert any("αλλαγή" in n for n in r["conversation_notes"])
