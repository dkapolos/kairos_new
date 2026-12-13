"""Natural-language multi-sector questions must become the SAME structured request as
``sectors: [...]`` and run the existing multi-sector workflow.

Regression for the live failure on
  "Compare crisis resilience across C10–C12, R–S and M, including their resilience levels and
   VoC/institutional R²."
which ran only sector R (en-dash codes were not recognised and R–S was split into R and S).

Synthetic fixtures only: the R² values are TEST DATA (the same example mapping as
test_resilience_all.py), never production results. No network, model, bucket or production job.
"""
import re

import pytest

from kairos.core import nace, resilience_all as RA
from test_resilience_all import Recorder, isolated, probe_for  # noqa: F401  (autouse fixture re-used)

UI_QUESTION = ("Compare crisis resilience across C10–C12, R–S and M, including their resilience levels "
               "and VoC/institutional R².")
EXPECTED = ["C10-C12", "R-S", "M"]
R2 = {"C10-C12": 0.206, "R-S": 0.284, "M": 0.364}
DASHES = ["-", "–", "—", "‑", "−"]          # hyphen-minus, en dash, em dash, non-breaking hyphen, minus sign


@pytest.fixture
def env(monkeypatch):
    from kairos.core import router
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: {"verdict": "not_evaluated"})
    rec = Recorder(overrides={c: {"r2": r} for c, r in R2.items()})
    monkeypatch.setattr(RA, "_default_analyze", rec)
    monkeypatch.setattr(RA, "_default_probe", lambda: probe_for())
    return router, rec


@pytest.fixture
def client(env, monkeypatch):
    from fastapi.testclient import TestClient
    from kairos import api
    monkeypatch.setattr(api, "_API_KEY", "test-key")
    api.limiter.reset()
    return TestClient(api.app, raise_server_exceptions=False)


AUTH = {"X-API-Key": "test-key"}


def ask(client, question, **extra):
    r = client.post("/ask", headers=AUTH, json={"question": question, "explain": False, **extra})
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------------ the exact UI question
def test_exact_ui_question_runs_exactly_the_three_requested_sectors_in_order(client, env):
    _, rec = env
    b = ask(client, UI_QUESTION)
    assert b["skill_id"] == "resilience_all"
    assert rec.calls == EXPECTED                         # each once, in the user's order, nothing else
    assert b["sectors"] == EXPECTED and b["sector"] is None
    cs = b["cross_sector"]
    assert cs["status"] == "complete" and cs["requested_sectors"] == EXPECTED
    assert cs["scope"] == "explicit" and cs["unsupported_sectors"] == []
    assert {t["sector"]: t["r2"] for t in cs["comparison"]["table"]} == R2


def test_free_text_gives_the_same_structured_result_as_the_sectors_field(client, env):
    _, rec = env
    free = ask(client, UI_QUESTION)
    explicit = ask(client, "resilience", sectors=EXPECTED)
    for key in ("sectors", "skill_id", "qa"):
        assert free[key] == explicit[key]
    assert free["cross_sector"]["sectors"] == explicit["cross_sector"]["sectors"]
    assert free["cross_sector"]["comparison"] == explicit["cross_sector"]["comparison"]
    assert rec.calls == EXPECTED * 2


def test_ui_question_routes_and_answers_without_the_api_layer(env):
    router, rec = env
    assert router.route(UI_QUESTION)["skill_id"] == "resilience_all"
    res = router.answer(UI_QUESTION, quarter="2022Q1")
    assert res["skill_id"] == "resilience_all" and res["sectors_used"] == EXPECTED
    assert rec.calls == EXPECTED


def test_sector_identities_and_r2_pairs_match_the_structured_result(client):
    b = ask(client, UI_QUESTION)
    by = {s["sector"]: s for s in b["cross_sector"]["sectors"]}
    assert list(by) == EXPECTED
    for code, r2 in R2.items():
        assert by[code]["explanatory_power"]["r2"] == r2 and by[code]["evidence_class"] == "observed"
    from kairos.core.resilience_all import check_consistency
    assert check_consistency(b["text"], b["cross_sector"]) == []
    assert b["qa"]["passed"] is True


# --------------------------------------------------------------------- narrative content
def test_narrative_discusses_only_the_requested_sectors_and_nothing_unrelated(client):
    text = ask(client, UI_QUESTION)["text"]
    low = text.lower()
    for code in EXPECTED:                              # the requested sectors, and their R², are what is discussed
        assert code in text, code
    for r2 in R2.values():
        assert f"{r2:.3f}" in text, r2
    for forbidden in ("exercise", "news", "headline", "http", "source:", "according to", "gdelt",
                      "recommend", "invest", "abandon"):
        assert forbidden not in low, forbidden
    # no unrequested sector's registry label appears
    for code, label in nace.SECTIONS.items():
        name = label if isinstance(label, str) else str(label)
        if code in ("M", "C", "R", "S"):
            continue                                   # M requested; C/R are the parents of the requested bands
        assert name.lower() not in low, code
    for code in ("A", "B", "D", "E", "F", "G", "H", "I", "J", "K", "L", "N", "O", "P", "Q", "T", "U"):
        assert not re.search(rf"\bsector {code}\b", text), code


def test_partial_result_is_marked_partial_and_names_the_failed_sector(client, env):
    _, rec = env
    rec.fail.add("R-S")
    b = ask(client, UI_QUESTION)
    cs = b["cross_sector"]
    assert cs["status"] == "partial" and cs["complete"] is False
    assert [f["sector"] for f in cs["failed_sectors"]] == ["R-S"]
    assert "PARTIAL" in b["text"] and "R-S" in b["text"] and b["qa"]["passed"] is True
    assert {t["sector"] for t in cs["comparison"]["table"]} == {"C10-C12", "M"}


# ------------------------------------------------------------------ dash variants / codes
@pytest.mark.parametrize("dash", DASHES)
def test_every_dash_variant_reads_as_the_same_two_bands(client, env, dash):
    _, rec = env
    b = ask(client, f"Compare resilience across C10{dash}C12 and R{dash}S")
    assert rec.calls == ["C10-C12", "R-S"] and b["sectors"] == ["C10-C12", "R-S"]


def test_spaced_dashes_are_accepted(client, env):
    _, rec = env
    ask(client, "Compare resilience across C10 – C12 and R - S")
    assert rec.calls == ["C10-C12", "R-S"]


def test_r_s_is_one_band_never_r_and_s(client, env):
    _, rec = env
    b = ask(client, "Compare resilience of R–S and M")
    assert rec.calls == ["R-S", "M"] and "R" not in b["sectors"] and "S" not in b["sectors"]


def test_c10_c12_is_one_band_never_c(client, env):
    _, rec = env
    b = ask(client, "Compare resilience of C10–C12 and M")
    assert rec.calls == ["C10-C12", "M"] and "C" not in b["sectors"]


@pytest.mark.parametrize("q, expected", [
    ("Compare the resilience of M and J", ["M", "J"]),
    ("Compare resilience in C10–C12 and M", ["C10-C12", "M"]),
    ("Resilience for sectors K, L and M", ["K", "L", "M"]),
    ("Which is more resilient: R–S, M-N or C10-C12?", ["R-S", "M-N", "C10-C12"]),
    ("Institutional resilience across M, J, K and C10–C12", ["M", "J", "K", "C10-C12"]),
])
def test_two_and_three_sector_subsets_keep_the_requested_order(client, env, q, expected):
    _, rec = env
    b = ask(client, q)
    assert b["skill_id"] == "resilience_all" and rec.calls == expected and b["sectors"] == expected
    assert b["cross_sector"]["scope"] == "explicit" and len(b["cross_sector"]["sectors"]) == len(expected)


def test_a_limited_subset_is_never_routed_to_all_sectors_mode(client, env):
    _, rec = env
    ask(client, "Compare resilience of M and J")
    assert len(rec.calls) == 2 and len(rec.calls) != len(nace.SECTIONS)


def test_duplicates_are_run_once(client, env):
    _, rec = env
    ask(client, "Compare resilience of M, J and M again")
    assert rec.calls == ["M", "J"]


def test_pronoun_and_article_letters_are_not_sectors(client, env):
    _, rec = env
    ask(client, "A question: how resilient are M and J, should I worry?")
    assert rec.calls == ["M", "J"]


# ------------------------------------------------- unsupported / ambiguous: clarify, never substitute
@pytest.mark.parametrize("q, bad", [
    ("Compare resilience across C10–C12, X99 and M", "X99"),
    ("Compare resilience of C10–C13 and M", "C10-C13"),
    ("Compare resilience of M and R–T", "R-T"),
    ("Compare resilience of M, J and C99", "C99"),
])
def test_unsupported_codes_ask_for_clarification_and_run_nothing(client, env, q, bad):
    _, rec = env
    b = ask(client, q)
    assert b["needs_clarification"] is True and rec.calls == []
    assert bad in b["text"] and "cross_sector" not in b
    # the supported codes are not silently analysed in place of the request
    assert b["sector"] is None


def test_unsupported_code_with_a_single_valid_sector_still_clarifies(client, env):
    _, rec = env
    b = ask(client, "Compare resilience of M and X99")
    assert b["needs_clarification"] is True and rec.calls == []


def test_quarter_ranges_are_not_mistaken_for_sector_codes(client, env):
    _, rec = env
    b = ask(client, "Resilience in sector M from Q1–Q2 of 2020")
    assert not b.get("needs_clarification") and b["skill_id"] == "resilience" and rec.calls == []


# ------------------------------------------------------- existing behaviour is preserved
def test_ordinary_single_sector_resilience_request_is_unchanged(client, env):
    _, rec = env
    b = ask(client, "Which countries are most resilient in sector M?", sector="M")
    assert b["skill_id"] == "resilience" and b["sector"] == "M"
    assert rec.calls == [] and "cross_sector" not in b


@pytest.mark.parametrize("dash", ["-", "–"])
def test_a_single_named_band_is_one_band_not_its_letters(client, env, dash):
    _, rec = env
    b = ask(client, f"Which countries are most resilient in R{dash}S?")
    assert b["skill_id"] == "resilience" and b["sector"] == "R-S" and rec.calls == []
    b = ask(client, f"Which countries are most resilient in C10{dash}C12?")
    assert b["skill_id"] == "resilience" and b["sector"] == "C10-C12"


def test_genuine_all_sectors_requests_still_run_every_section(client, env):
    _, rec = env
    b = ask(client, "Compare crisis resilience across all sectors")
    assert b["skill_id"] == "resilience_all" and rec.calls == list(nace.SECTIONS)
    assert b["cross_sector"]["scope"] == "sections" and len(b["cross_sector"]["sectors"]) == 19


def test_explicit_sectors_field_and_all_sectors_flag_are_unchanged(client, env):
    _, rec = env
    assert ask(client, "resilience", sectors=["M", "J"])["sectors"] == ["M", "J"]
    assert len(ask(client, "resilience", all_sectors=True)["sectors"]) == 19


def test_multi_sector_questions_without_resilience_intent_are_not_hijacked(env):
    router, _ = env
    assert router.route("Compare growth in M and J")["skill_id"] != "resilience_all"
    assert router.route("Where should I invest in C10–C12 or M?")["skill_id"] != "resilience_all"


def test_rd_and_sp_abbreviations_are_not_sectors(client, env):
    _, rec = env
    b = ask(client, "Is resilience related to R&D spending in sector M?", sector="M")
    assert rec.calls == [] and b["skill_id"] != "resilience_all"


# --------------------------------------------------------------------- the parser itself
def test_parser_contract():
    from kairos.core.sector_request import parse_sector_mentions as parse
    p = parse(UI_QUESTION)
    assert p["sectors"] == EXPECTED and p["unsupported"] == []
    assert parse("sector M")["sectors"] == ["M"]
    assert parse("no sector here")["sectors"] == []
    assert parse("resilience of X99 and M")["unsupported"] == ["X99"]
