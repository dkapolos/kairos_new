"""Greek narrative quality: fixed glossary, banned garbled phrases, model choice."""
import pytest

from kairos.core import greek_glossary as G
from kairos.core import text_qa as Q


@pytest.mark.parametrize("garbled", G.GARBLED_CASES)
def test_each_observed_garbled_phrase_is_rewritten_and_no_longer_present(garbled):
    raw = f"Η ανάλυση δείχνει ότι {garbled} επηρεάζει το αποτέλεσμα."
    assert G.check_glossary(raw), "the check must flag the raw phrase"
    clean = G.apply_glossary(raw)
    assert G.check_glossary(clean) == []
    assert garbled not in clean


def test_percent_is_always_a_symbol():
    assert G.apply_glossary("πιθανότητα κρίσης 17,7 τοις εκατό και ανάπτυξη 3 τοις εκατόν") == \
        "πιθανότητα κρίσης 17,7% και ανάπτυξη 3%"


def test_premium_home_credit_and_rca_conventions():
    t = G.apply_glossary("Το πριμ προέλευσης και το home credit επηρεάζουν το RCA της Ελλάδας· το RCA της Γαλλίας είναι 1,1.")
    assert "premium προέλευσης" in t and "πλεονέκτημα έδρας" in t and "πριμ" not in t.split("premium")[0]
    assert t.count("δείκτης αποκαλυπτόμενου συγκριτικού πλεονεκτήματος (RCA)") + t.count("δείκτη αποκαλυπτόμενου") == 1
    assert "το RCA της Γαλλίας" in t                                # only the FIRST mention is expanded


def test_rca_long_form_is_not_added_twice():
    once = G.apply_glossary("Ο δείκτης αποκαλυπτόμενου συγκριτικού πλεονεκτήματος (RCA) της Ελλάδας είναι 2,65.")
    assert once.count("αποκαλυπτόμενου") == 1


def test_the_full_observed_paragraph_is_clean_after_the_post_pass_and_passes_script_checks():
    raw = ("Ο αποκαλυπτικό δείκτη αποκαλυπτόμενης συγκριτικής πλεονεξίας της Ελλάδας είναι 2,65, η πιθανότητα κρίσης είναι "
           "17,7 τοις εκατό και το πριμ προέλευσης είναι +0,45 SD. Ως τίμημα αυτών των υπολογισμών, το πιστωτικό "
           "πλεονέκτημα βάσης της Γερμανίας είναι +0,40 SD.")
    clean = G.apply_glossary(raw)
    for bad in G.GARBLED_CASES:
        assert bad not in clean
    assert G.check_glossary(clean) == [] and Q.check_scripts(clean, "el") == []


def test_style_prompt_states_the_conventions():
    for term in ("17,7%", "premium", "πλεονέκτημα έδρας", "RCA", "word-for-word"):
        assert term in G.STYLE_PROMPT


def test_strong_model_is_chosen_for_greek_only_when_the_current_one_is_lite(monkeypatch):
    from kairos.core import answer as A
    from kairos.core import llm as L
    from kairos.core.model_context import set_model_override

    class FakeLLM:
        model = "gemini-3.5-flash-lite"
        def list_models(self):
            return ["kimi-k2-0905-preview", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
    monkeypatch.setattr(L, "get_llm", lambda: FakeLLM())
    set_model_override(None)
    assert A.narrative_model(True) == "gemini-3.5-flash"
    assert A.narrative_model(False) is None                        # English keeps the fast model
    set_model_override("gemini-3.5-flash")
    assert A.narrative_model(True) is None                         # already a strong model
    set_model_override(None)
