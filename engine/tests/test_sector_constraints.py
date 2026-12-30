"""What a question says about sectors: requested, excluded, "not only this one", all, or nothing (core/sector_request.py)."""
import pytest

from kairos.core import router
from kairos.core.sector_request import expand_all, mask_codes, parse_constraints, parse_sector_mentions


def c(q):
    return parse_constraints(q)


# ------------------------------------------------------------------ three meanings that must not be confused
@pytest.mark.parametrize("q", ["Ανάλυσε όλους τους κλάδους εκτός του M", "Όλοι οι κλάδοι, όχι τον M", "all sectors except M",
                               "all sectors, excluding sector M", "όλους τους κλάδους χωρίς τον κλάδο M"])
def test_exclusion(q):
    r = c(q)
    assert r["excluded_sectors"] == ["M"] and r["requested_sectors"] == [] and r["all_sectors"] is True
    assert r["forbidden_only_sector"] is None
    assert "M" not in expand_all(r["excluded_sectors"]) and len(expand_all(r["excluded_sectors"])) == 18


@pytest.mark.parametrize("q", ["Μην επιλέξεις μόνο τον M", "Μην επιλέξεις σιωπηρά μόνο τον κλάδο M.", "Μην επιλέξεις μόνο τον κλάδο M",
                               "Do not analyse only sector M", "Don't silently pick sector M", "Don't default to sector M"])
def test_forbidding_only_m_is_not_excluding_m(q):
    r = c(q)
    assert r["forbidden_only_sector"] == "M" and r["forbid_single_sector"] is True
    assert r["excluded_sectors"] == [] and r["requested_sectors"] == []
    assert router.extract_sectors(q) == []


def test_not_only_m_but_also_others_asks_for_all_of_them():
    r = c("Ανάλυσε όχι μόνο τον M, αλλά και τους F και J")
    assert r["requested_sectors"] == ["M", "F", "J"] and r["forbidden_only_sector"] == "M" and r["excluded_sectors"] == []


def test_only_without_a_negation_is_a_plain_request():
    r = c("Ανάλυσε μόνο τον κλάδο F")
    assert r["requested_sectors"] == ["F"] and r["forbidden_only_sector"] is None and r["forbid_single_sector"] is False


def test_forbidding_a_single_unnamed_sector():
    assert c("Μην επιλέξεις σιωπηρά μόνο έναν κλάδο.")["forbid_single_sector"] is True


def test_exclusion_covers_the_whole_list_and_stops_at_a_contrast():
    assert c("εκτός των M, N και O")["excluded_sectors"] == ["M", "N", "O"]
    r = c("όχι τον M αλλά τον F, στους κλάδους της οικονομίας")
    assert r["excluded_sectors"] == ["M"] and r["requested_sectors"] == ["F"]


def test_besides_is_not_except():
    assert c("Εκτός από τον M, ανάλυσε και τον F")["requested_sectors"] == ["M", "F"]


def test_a_negation_about_something_else_does_not_touch_the_sector():
    r = c("Μην παρουσιάσεις το σενάριο ως πρόβλεψη. Ανάλυσε τον κλάδο F.")
    assert r["requested_sectors"] == ["F"] and r["excluded_sectors"] == [] and not r["forbid_single_sector"]


def test_a_sector_both_requested_and_excluded_is_a_conflict_and_the_exclusion_wins():
    r = c("Compare sectors K, L and M but not K")
    assert r["requested_sectors"] == ["L", "M"] and r["excluded_sectors"] == ["K"] and r["conflicting_sectors"] == ["K"]


def test_ruling_out_all_sectors_is_not_asking_for_them():
    r = c("Μην αναλύσεις όλους τους κλάδους, μόνο τον κλάδο F")
    assert r["all_sectors"] is False and r["requested_sectors"] == ["F"]


def test_an_excluded_section_takes_the_bands_that_span_it_along():
    codes = expand_all(["M"], "all")
    assert "M" not in codes and "M-N" not in codes and "N" in codes and "C10-C12" in codes


# ------------------------------------------------------------------ single letters need sector context
@pytest.mark.parametrize("q,expected", [
    ("κλάδος M", ["M"]), ("τον κλάδο N", ["N"]), ("sector F", ["F"]), ("sector f", ["F"]), ("NACE N", ["N"]), ("the M sector", ["M"]),
    ("Compare growth in M and J", ["M", "J"]), ("C10–C12, R–S, M και F", ["C10-C12", "R-S", "M", "F"]),
    ("Σύγκρινε τους κλάδους A, I και M", ["A", "I", "M"]), ("NACE sections K, L and M", ["K", "L", "M"]),
])
def test_letters_in_sector_context(q, expected):
    assert c(q)["requested_sectors"] == expected


@pytest.mark.parametrize("q", [
    "N = μη επένδυση και διατήρηση της υπάρχουσας δομής", "(I,N) = (2,3) και (N,I) = (3,2)", "p(I) = 3/8", "Compare options A, B and C",
    "Οι παίκτες A, B και C", "Is R&D in the U.S. rising?", "Plan B is better", "Vitamin C and D", "What about M?",
])
def test_letters_without_sector_context_are_not_sectors(q):
    assert c(q)["requested_sectors"] == [] and router.extract_sectors(q) == []


def test_a_symbol_can_still_be_a_sector_when_the_question_says_so():
    q = "N = μη επένδυση. Ανάλυσε τον κλάδο N."
    assert c(q)["requested_sectors"] == ["N"]


@pytest.mark.parametrize("dash", ["-", "–", "—", "‑", "−"])
def test_ranges_keep_working_in_every_dash(dash):
    assert c(f"C10{dash}C12 και R{dash}S")["requested_sectors"] == ["C10-C12", "R-S"]


def test_components_of_a_requested_band_are_reported_apart_from_unsupported_codes():
    r = c("C10–C12, και σύγκριση C10, C11 και C12. Επίσης C99.")
    assert r["requested_sectors"] == ["C10-C12"] and r["unsupported_components"] == ["C10", "C11", "C12"] and r["unsupported"] == ["C99"]


def test_masking_hides_symbols_codes_and_letters():
    m = mask_codes("sector M, C10–C12, R–S")
    assert "M" not in m and "C10" not in m and "R" not in m and len(m) == len("sector M, C10–C12, R–S")


def test_the_older_contract_is_kept():
    assert parse_sector_mentions("Compare resilience of M and X99") == {"sectors": ["M"], "unsupported": ["X99"]}


# ------------------------------------------------------------------ sector words
@pytest.mark.parametrize("q,expected", [
    ("What is the outlook for furniture?", ["C31-C33"]), ("Predict growth in sector M", ["M"]), ("Give me information about construction", ["F"]),
    ("information and communication", ["J"]), ("trade-offs in construction", ["F"]), ("κατασκευές εκτός μεταποίησης", []),
])
def test_words_name_a_sector_only_as_words(q, expected):
    assert router.extract_sectors(q) == expected


def test_a_word_inside_a_scenario_describes_the_shock_not_the_sector():
    assert router.extract_sectors("What if transport costs rise by 10%?") == []


# ------------------------------------------------------------------ no silent default
@pytest.fixture
def quiet(no_network, monkeypatch):
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: {"verdict": "not_evaluated", "reasoning": ""})
    monkeypatch.setattr(router, "run_skill", lambda *a, **k: pytest.fail("no analysis may start without a sector"))


@pytest.mark.parametrize("q", ["Ποια είναι η πρόβλεψη ανάπτυξης;", "What is the growth forecast?", "Which sector should I invest in?",
                               "Σε ποιον κλάδο να επενδύσω;"])
def test_an_ambiguous_question_asks_instead_of_choosing(quiet, q):
    r = router.answer(q, quarter="2026Q4")
    assert r["needs_clarification"] and r["slot"] == "sector"
    assert r["coverage"]["analyzed_sectors"] == [] and r["coverage"]["coverage_status"] == "clarification_required" and r["coverage"]["awaiting_clarification"]
    assert r["router_critic"]["verdict"] == "not_evaluated"


def test_which_sector_gets_a_controlled_message_not_a_ranking_of_one(quiet):
    t = router.answer("Which sector should I invest in?", quarter="2026Q4")["clarification"]
    assert "does not rank sectors" in t and "will not pick one for you" in t


def test_the_request_field_does_not_bring_back_an_excluded_sector(quiet):
    r = router.answer("Ποια είναι η πρόβλεψη ανάπτυξης εκτός του κλάδου M;", sector="M", quarter="2026Q4")
    assert r["needs_clarification"] and r["slot"] == "sector"
