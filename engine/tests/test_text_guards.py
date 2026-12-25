"""Greek templates, protected translation, and the claims a narrative may not make."""
import re

import pytest

from kairos.core import answer as A, capital_labour as CL, greek_text as G, llm as llm_mod, resilience_all as RA, text_qa as QA
from kairos.core.narrative_guards import check_claims, check_sector_labels
from test_capital_labour import CATEGORY_SPEC, make_frame
from test_live_question_regressions import StubLLM, world  # noqa: F401  (fixture)
from test_resilience_all import Recorder, cov, probe_for

FOUR = ["C10-C12", "R-S", "M", "F"]
R2 = {"C10-C12": 0.206, "R-S": 0.284, "M": 0.364, "F": 0.707}


def resilience(sectors=FOUR, coverage=None, fail=()):
    return RA.run_all_sectors(sectors, analyze=Recorder(overrides={c: {"r2": r, "base_dd": 0.04 + i / 50} for i, (c, r) in enumerate(R2.items())}, fail=fail),
                              probe=probe_for(coverage))


# ------------------------------------------------------------------ Greek templates say what the structured result says
def test_the_greek_resilience_text_passes_the_same_consistency_check_as_the_english_one():
    res = resilience()
    t = G.resilience_all(res)
    assert RA.check_consistency(t, res) == []
    for c, r in R2.items():
        assert f"κλάδος {c}: R²={r:.3f}".replace(".", ",") in t
    assert t.startswith("Διακλαδική θεσμική ανθεκτικότητα") and "```" not in t


@pytest.mark.parametrize("old,new,why", [("0,364", "0,634", "wrong R²"), ("n παλινδρόμησης = 22", "n παλινδρόμησης = 25", "regression n"),
                                         ("πίνακας 23 χωρών", "πίνακας 27 χωρών", "country count"), ("621 από 621", "600 από 621", "source-row")])
def test_the_check_really_reads_the_greek_text(old, new, why):
    res = resilience()
    t = G.resilience_all(res)
    assert old in t
    assert any(why in v for v in RA.check_consistency(t.replace(old, new, 1), res))


def test_a_wrong_greek_drawdown_is_caught():
    res = resilience()
    t = re.sub(r"(κλάδος M [^\n]*μέση πτώση )\d+,\d", r"\g<1>9,9", G.resilience_all(res))
    assert any("wrong mean drawdown for sector M" in v for v in RA.check_consistency(t, res))


def test_partial_and_exploratory_results_are_disclosed_in_greek():
    res = resilience(coverage={"R-S": cov(source_rows=500, in_windows=3)}, fail=("F",))
    t = G.resilience_all(res)
    assert "μερικό αποτέλεσμα" in t and "Διερευνητικά αποτελέσματα" in t and "κλάδος R-S" in t.split("Διερευνητικά αποτελέσματα")[1]
    assert RA.check_consistency(t, res) == []


def test_all_nineteen_sectors_stay_readable_and_checked():
    res = resilience(None)
    t = G.resilience_all(res)
    assert RA.check_consistency(t, res) == [] and len(t.split("\n")) < 45 and t.count("R²=") >= 19


def test_the_greek_capital_labour_text_passes_the_same_check_and_separates_the_three_concepts():
    res = CL.run_capital_labour(list("ABCDEF"), df=make_frame(CATEGORY_SPEC))
    t = G.capital_labour(res)
    assert CL.check_consistency(t, res) == []
    assert G.NOT_ESTIMABLE_EL in t and "δεν αξιολογείται" in t and "πραγματικό απόθεμα, όχι η ροή των επενδύσεων" in t
    assert any("wrong κεφάλαιο growth for sector A" in v for v in CL.check_consistency(t.replace("κεφάλαιο +3,00%", "κεφάλαιο +4,00%", 1), res))


def test_every_section_has_a_greek_name():
    from kairos.core import nace
    assert set(G.SECTIONS_EL) == set(nace.SECTIONS) and all(re.fullmatch(r"[Α-Ωα-ωΆ-ώ ,]+", v) for v in G.SECTIONS_EL.values())


@pytest.mark.parametrize("skill,q", [("supply_chain_risk", "Ποιος είναι ο κίνδυνος της εφοδιαστικής αλυσίδας στον κλάδο C για την Ελλάδα;"),
                                     ("forecast_growth", "Ποια είναι η πρόβλεψη ανάπτυξης στον κλάδο C για την Ελλάδα;"),
                                     ("crisis_nowcast", "Υπάρχει ένδειξη κρίσης στον κλάδο C για την Ελλάδα;"),
                                     ("competition", "Ποια στάση ανταγωνισμού προτείνεις στον κλάδο C;")])
def test_single_sector_answers_open_in_greek_with_the_analysed_sector(world, skill, q):  # noqa: F811
    world.llm.route_to = skill
    b = world.ask(q, explain=False)
    assert b["skill_id"] == skill and "κλάδο C (Μεταποίηση)" in b["text"].split("\n")[0]
    assert "skill_translate" not in world.llm.chat_agents
    if skill in ("supply_chain_risk", "forecast_growth", "crisis_nowcast"):
        assert "Ελλάδα:" in b["text"]
    if skill == "supply_chain_risk":
        assert "Προσομοιωμένο: τα μερίδια προμηθευτών" in b["text"]


# ------------------------------------------------------------------ translation of the few texts without a template
class Translator(StubLLM):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.seen = fn, []

    def chat(self, system, user, temperature=0.2, agent="unknown", **kw):
        self.seen.append(user)
        return self.fn(user.split("Text to translate:\n")[1].split("\n\nYour previous")[0])


SRC = "GMM persistence 0.412 in sector M (n = 621, p = 0.031): R² = 0.284 for VA_Q and C10–C12, GRC first."


def translate(monkeypatch, fn, src=SRC):
    t = Translator(fn)
    monkeypatch.setattr(llm_mod, "_LLM", t)
    return A.translate_deterministic_text("Τι δείχνει;", src), t


def test_numbers_codes_and_symbols_never_reach_the_translator(monkeypatch):
    out, t = translate(monkeypatch, lambda s: s.replace("persistence", "εμμονή").replace(" in sector ", " στον κλάδο ").replace(" for ", " για ")
                       .replace(" and ", " και ").replace(" first", " πρώτη"))
    for tok in ("0.412", "621", "0.031", "0.284", "VA_Q", "C10–C12", "R²", "GRC"):
        assert tok not in t.seen[0].split("Text to translate:")[1] and tok in out
    assert "εμμονή" in out and "⟦" not in out


@pytest.mark.parametrize("damage", [lambda s: s.replace("⟦1⟧", ""), lambda s: s + " ⟦0⟧", lambda s: s.replace("⟦0⟧", "⟦99⟧"), lambda s: "Απλώς άλλο κείμενο."])
def test_a_lost_repeated_or_invented_number_rejects_the_translation(monkeypatch, damage):
    out, t = translate(monkeypatch, damage)
    assert out == SRC and len(t.seen) == 2              # one retry, then the source text


def test_fences_are_removed_and_the_misspelt_word_is_corrected(monkeypatch):
    out, _ = translate(monkeypatch, lambda s: "```\nΔιασυλαδική σύγκριση, και διασυλαδικά αποτελέσματα.\n```", src="Cross-sector comparison, and cross-sector results.")
    assert out == "Διακλαδική σύγκριση, και διακλαδικά αποτελέσματα."


def test_a_translation_may_not_claim_more_than_its_source(monkeypatch):
    src = "The correlation is descriptive."
    out, _ = translate(monkeypatch, lambda s: "Η συσχέτιση αποδεικνύει την επίδραση.", src=src)
    assert out == src


def test_text_already_in_greek_is_never_sent(monkeypatch):
    out, t = translate(monkeypatch, lambda s: pytest.fail("must not be called"), src="Διακλαδική ανθεκτικότητα, R²=0,364.")
    assert out.startswith("Διακλαδική") and t.seen == []


def test_protect_and_restore_round_trip():
    masked, kept = QA.protect(SRC)
    assert QA.restore(masked, kept) == SRC and QA.restore(masked.replace("⟦0⟧", "⟦ 0 ⟧"), kept) == SRC


# ------------------------------------------------------------------ claims
FACTS = "VA_Q vs II_Q: within-R2 0.939, elasticity 0.95."


@pytest.mark.parametrize("bad,why", [
    ("Η προστιθέμενη αξία εξαρτάται κατά 93,9% από τις ενδιάμεσες εισροές.", "share of dependence"),
    ("Value added depends 93.9% on intermediate inputs.", "share of dependence"),
    ("Αυτό αποδεικνύει την ισχυρή σύνδεση των δύο μεγεθών.", "claims proof"), ("The result proves the link.", "claims proof"),
    ("Η υψηλή συσχέτιση δείχνει ότι οι εισροές προκαλούν την ανάπτυξη.", "association into a cause"),
    ("The correlation means that inputs drive growth.", "association into a cause"),
    ("Με ελαστικότητα 0,95, μια αύξηση του κόστους κατά 20% μειώνει την παραγωγή κατά 19%.", "price or cost shock"),
    ("Given the elasticity, a cost shock of 20% lowers output by 19%.", "price or cost shock"),
    ("Εκτελέστηκαν 18/18 βήματα, άρα τα αποτελέσματα είναι επικυρωμένα.", "completion"), ("All 18 steps completed, so the results are validated.", "completion"),
])
def test_an_upgraded_claim_is_rejected(bad, why):
    assert any(why in v for v in check_claims(bad, FACTS)), check_claims(bad, FACTS)


@pytest.mark.parametrize("good", [
    "Το R² είναι 0,939 και δείχνει κοινή διακύμανση, όχι μερίδιο εξάρτησης.", "Τα αποτελέσματα δεν αποδεικνύουν αιτιακή σχέση.",
    "Η συσχέτιση δεν σημαίνει ότι το ένα μέγεθος προκαλεί το άλλο.", "The correlation does not mean that one causes the other.",
    "Η ελαστικότητα συνδέει δύο όγκους και δεν δίνει το αποτέλεσμα ενός σοκ τιμών.", "Η ολοκλήρωση 18 από 18 βημάτων δεν αποτελεί επικύρωση.",
    "Η πρόβλεψη για την Ελλάδα είναι −3,5%.", "R² accounts for 36% of the variation in the score.",
])
def test_a_careful_sentence_passes(good):
    assert check_claims(good, FACTS) == []


def test_the_applications_own_texts_pass_their_own_guards():
    res = resilience()
    texts = [G.resilience_all(res), res["synthesis"]["text"], G.capital_labour(CL.run_capital_labour(list("ABCDEF"), df=make_frame(CATEGORY_SPEC))),
             G.variable_analysis({"pair": "VA_Q vs II_Q", "sector": "C10-C12", "n_obs": 621, "n_countries": 23, "level_correlation": 0.99, "growth_correlation": 0.6,
                                  "fe_loglog_elasticity": 0.95, "fe_within_r2": 0.939, "granger_pvalues": {"a→b": 0.03}})]
    for t in texts:
        assert check_claims(t, t) == [], t[:80]


def test_a_sector_label_that_was_not_analysed_is_rejected():
    assert check_sector_labels("Για τον κλάδο D η πρόβλεψη είναι θετική.", ["M"]) == ["names sector D, which was not analysed"]
    assert check_sector_labels("Ο κλάδος M και οι κλάδοι C10–C12.", ["M", "C10-C12"]) == []


def test_a_narrative_that_keeps_making_the_claim_is_withheld(world):  # noqa: F811
    world.llm.route_to = "forecast_growth"
    world.llm.chat = lambda system, user, temperature=0.2, agent="x", **kw: "Η ανάλυση αποδεικνύει ότι ο κλάδος D θα αναπτυχθεί σταθερά τα επόμενα χρόνια."
    b = world.ask("Ποια είναι η πρόβλεψη ανάπτυξης στον κλάδο M;")
    assert b["qa"]["withheld"] is True and "αποδεικνύει" not in b["text"] and "κλάδος D" not in b["text"]
    assert "παραλείφθηκε" in b["text"]
