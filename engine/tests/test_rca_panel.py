"""RCA fetch path: bands, loud failures, retry, last-good cache and the 0/N sanity check."""
import pandas as pd
import pytest

from kairos.core import comparative_advantage as CA
from kairos.core.config import CFG

COUNTRIES = ["DEU", "FRA", "GRC", "ITA", "ESP", "NLD"]
GOOD = {c: 1.0 + i / 10 for i, c in enumerate(COUNTRIES)}


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    CA.FETCH_ERRORS.clear()


def _fake(results):
    """rca_by_country stub returning successive results (dict) or raising (Exception)."""
    it = iter(results)

    def f(*a, **k):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return f


def test_bands_are_decomposed_into_divisions_instead_of_being_undefined():
    assert CA._band_codes("C10-C12") == ["C10", "C11", "C12"]
    assert CA._band_codes("J62-J63") == ["J62", "J63"]
    assert CA._band_codes("D-E") is None and CA._band_codes("C1051") is None
    assert CA._sbs_table_for("C10-C12") == "sbs_na_ind_r2"         # was None -> the silent 0/23
    assert CA._sbs_table_for("J62-J63") == "sbs_na_1a_se_r2"
    assert CA._sbs_table_for("D-E") is None and CA._sbs_table_for("K") is None


def test_band_value_added_is_the_sum_of_divisions_in_the_latest_complete_year():
    df = pd.DataFrame({"geo\\TIME_PERIOD": ["DE", "DE", "DE", "FR", "FR", "FR"], "nace_r2": ["C10", "C11", "C12"] * 2,
                       "2021": [10.0, 5.0, 1.0, 8.0, None, 1.0], "2022": [12.0, 6.0, 2.0, 9.0, 4.0, 1.0]})
    out = CA._latest_by_geo(df, None, n_codes=3)
    assert out["DE"] == (20.0, "2022") and out["FR"] == (14.0, "2022")
    df.loc[4, "2022"] = None                       # FR 2022 incomplete, 2021 incomplete -> no partial sum
    assert "FR" not in CA._latest_by_geo(df, None, n_codes=3)


def test_undefined_by_design_is_not_reported_as_an_error():
    rca, st = CA.rca_panel("D-E", COUNTRIES, sleep=lambda s: None)
    assert rca == {} and st["state"] == "unavailable_by_design" and "not a fetch error" in st["message"]


def test_live_success_is_ok_and_writes_the_last_good_cache(monkeypatch):
    monkeypatch.setattr(CA, "rca_by_country", _fake([GOOD]))
    rca, st = CA.rca_panel("C", COUNTRIES, sleep=lambda s: None)
    assert rca == GOOD and st["state"] == "ok" and st["coverage"] == 6 and st["attempts"] == 1
    assert CA._load_rca_cache("C__-")["coverage"] == 6


def test_transient_failure_is_retried_and_recovers(monkeypatch):
    slept = []
    monkeypatch.setattr(CA, "rca_by_country", _fake([{}, RuntimeError("503"), GOOD]))
    rca, st = CA.rca_panel("C", COUNTRIES, sleep=slept.append)
    assert rca == GOOD and st["attempts"] == 3 and st["state"] == "ok" and len(slept) == 2


def test_zero_coverage_after_a_covered_run_is_a_pipeline_error_and_uses_the_cache(monkeypatch):
    monkeypatch.setattr(CA, "rca_by_country", _fake([GOOD]))
    CA.rca_panel("C", COUNTRIES, sleep=lambda s: None)                      # previous run: 6/6
    CA.FETCH_ERRORS["sbs_sector"] = "boom"
    monkeypatch.setattr(CA, "rca_by_country", _fake([{}, {}, {}]))
    rca, st = CA.rca_panel("C", COUNTRIES, sleep=lambda s: None)            # now: 0/6, silently
    assert st["state"] == "degraded" and st["source"] == "cache" and rca == GOOD
    assert "DATA-PIPELINE ERROR" in st["message"] and "6/6" in st["message"] and "0/6" in st["message"]
    assert st["attempts"] == 3


def test_zero_coverage_with_no_history_is_loud_not_silent(monkeypatch):
    monkeypatch.setattr(CA, "rca_by_country", _fake([{}, {}, {}]))
    rca, st = CA.rca_panel("C", COUNTRIES, sleep=lambda s: None)
    assert rca == {} and st["state"] == "failed"
    assert st["message"].startswith("WARNING: RCA fetch failed after 3 attempts")
    assert "not a property of the sector" in st["message"]


def test_a_collapse_of_coverage_is_flagged_even_when_something_came_back(monkeypatch):
    monkeypatch.setattr(CA, "rca_by_country", _fake([{c: 1.0 for c in COUNTRIES + ["BEL", "AUT", "SWE", "DNK", "FIN", "POL"]}]))
    CA.rca_panel("C", COUNTRIES + ["BEL", "AUT", "SWE", "DNK", "FIN", "POL"], sleep=lambda s: None)
    monkeypatch.setattr(CA, "rca_by_country", _fake([{"DEU": 1.0}]))
    _, st = CA.rca_panel("C", COUNTRIES + ["BEL", "AUT", "SWE", "DNK", "FIN", "POL"], sleep=lambda s: None)
    assert st["state"] == "degraded" and "fell to 1/12 from 12/12" in st["message"]


# ---- the ACTUAL cause of the 21/23 <-> 0/23 flip: RCA depended on the wording of the question ---------------
def test_same_sector_gives_the_same_data_path_whatever_the_wording(monkeypatch):
    """Old behaviour (reproduced live): sector C10-C12 + hint C1051 -> 21/23, sector C10-C12 + no hint -> 0/23, because a
    hyphenated band was 'undefined'. Both wordings must now reach a real SBS table."""
    assert CA._sbs_table_for("C1051") == "sbs_na_ind_r2"
    assert CA._sbs_table_for("C10-C12") == "sbs_na_ind_r2"
    monkeypatch.setattr(CA, "rca_by_country", _fake([GOOD, GOOD]))
    for cls in ("C1051", None):
        _, st = CA.rca_panel("C10-C12", COUNTRIES, product_class=cls, sleep=lambda s: None)
        assert st["state"] == "ok" and st["coverage"] == 6, cls


def test_product_words_map_to_a_product_level_class_in_both_languages():
    from kairos.core.router import extract_rca_hint as H
    for text, cls in [("a yogurt company", "C1051"), ("I make feta", "C1051"), ("φέτα", "C1051"), ("fresh milk", "C1051"),
                      ("ouzo distillery", "C1101"), ("ούζο", "C1101"), ("olive oil press", "C1041"), ("ελαιόλαδο", "C1041"),
                      ("a bakery", "C1071"), ("ψωμί", "C1071"), ("champagne house", "C1102")]:
        assert H(text) == cls, text
    assert H("I have a food company") is None and H("food") is None        # a generic word has no product class


def test_a_product_named_only_in_the_sector_answer_still_selects_the_product_class():
    from kairos.core import conversation as C
    from kairos.core.router import extract_rca_hint as H
    calls = []

    def stub(question, sector=None, quarter="", on_progress=None, home_country=None, skill_id=None,
             sector_locked=False, no_home=False, product_text=None):
        calls.append({"sector": sector, "product_text": product_text})
        if sector is None:
            return {"needs_clarification": True, "slot": "sector", "intended_skill": "startup_scaleup", "skill_id": "clarify",
                    "clarification": "Which sector?"}
        return {"skill_id": "startup_scaleup", "rationale": "stub"}
    q = "I have a company in Greece, where should I produce?"
    assert H(q) is None                                                     # the question names no product
    r, sess = C.converse(q, None, quarter="2024Q4", answer_fn=stub)
    assert r["needs_clarification"] and r["slot"] == "sector"
    r, sess = C.converse("feta", sess, quarter="2024Q4", answer_fn=stub)
    assert calls[-1]["product_text"] == "feta" and H(calls[-1]["product_text"]) == "C1051"
