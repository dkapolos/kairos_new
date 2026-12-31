"""The points left open after the production runs of 2026-12-25: the country of the question, the live sources behind the
crisis index, one baseline per request, rank correlations over few sectors, and the language of the answer's labels."""
import pandas as pd
import pytest

from kairos.core import capital_labour as CL
from kairos.core import country_request as CR
from kairos.core import coverage as COV
from kairos.core import greek_text as G
from kairos.core import live_cache
from kairos.core import nowcasting as N
from kairos.core import provenance as P
from kairos.data.loader import VOC
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4
from test_live_question_regressions import world  # noqa: F401  (fixture)
from test_provenance import forecast, live, series  # noqa: F401  (fixtures)


# ------------------------------------------------------------------ which country
@pytest.mark.parametrize("question,expected", [
    (Q1, ["GRC"]), (Q1_ADAPTED, ["GRC"]), (Q2, ["GRC"]), (Q3, []), (Q4, []),
    ("ελληνικές επιχειρήσεις και γερμανική βιομηχανία", ["GRC", "DEU"]), ("η βιομηχανία της Γερμανίας και της Ελλάδας", ["DEU", "GRC"]),
    ("οι κλάδοι του Βελγίου", ["BEL"]), ("ΕΛΛΑΔΑΣ", ["GRC"]), ("τα ελληνικά νησιά", ["GRC"]), ("Κάτω Χώρες", ["NLD"]),
    ("Greek dairy in Germany", ["GRC", "DEU"]), ("risk in Greek agriculture", ["GRC"]), ("Polish firms", ["POL"]),
    ("Απάντησε στα ελληνικά.", []), ("Απάντησε στα ελληνικά με απλά λόγια", []), ("στην ελληνική γλώσσα", []), ("Answer in Greek, please", []),
    ("Polish the text", []), ("Finish the analysis of loans", []), ("Τα δάνεια των επιχειρήσεων", []),
    ("όλες οι χώρες εκτός από την Ελλάδα", []), ("all countries except Greece", []),
])
def test_the_country_is_read_from_names_and_adjectives_but_not_from_a_language(question, expected):
    assert CR.extract(question) == expected


def test_every_country_of_the_panel_is_recognised_by_its_name_in_both_languages():
    assert set(CR._STEMS) == set(VOC) == set(G.COUNTRY_EL)
    for iso in VOC:
        assert CR.extract(f"growth in {CR.name(iso, False)}") == [iso]
        assert CR.extract(f"ανάπτυξη για {CR.name(iso, True)}") == [iso]


def test_the_supply_chain_answer_gives_the_figures_of_the_country_in_the_question(world):
    b = world.ask(Q2)
    assert b["coverage"]["countries"] == [{"country": "GRC", "with_result": ["supply_chain_risk"], "without_result": [], "name": "Ελλάδα", "issues": []}]
    assert "Ελλάδα: δείκτης 40,0 στα 100, θέση" in b["text"] and b["text"].count("Ελλάδα: δείκτης") == 1
    assert "Χώρα της ερώτησης: Ελλάδα. Τιμές για τη χώρα δίνουν: κίνδυνος εφοδιαστικής αλυσίδας." in b["text"]


def test_a_workflow_without_a_figure_for_the_country_is_a_disclosed_limit_and_is_named(world):
    b = world.ask(Q1)                                   # the stubbed all-sector resilience has no row for Greece
    x = b["coverage"]["countries"][0]
    assert x["country"] == "GRC" and "resilience_all" in x["without_result"] and "showcase" in x["with_result"]
    assert "leading_diagnostic" in x["without_result"] and x["not_about_a_country"] == ["rl_evaluation"]
    assert "Δεν αφορά καμία χώρα: αξιολόγηση πολιτικής RL." in b["text"]
    assert "Χωρίς χωριστό αποτέλεσμα για τη χώρα: " in b["text"]
    codes = {i["workflow"]: i["reason_code"] for i in x["issues"]}
    assert codes["resilience_all"] == "MISSING_DATA" and codes["institutions"] == codes["leading_diagnostic"] == "WORKFLOW_LIMIT", codes     # no value / no value possible


def test_country_gap_alone_is_enough_for_a_disclosed_limitation():
    part = {"skill_id": "governance", "governance": {"r2_governance_index": 0.3}, "sectors_used": ["M"], "state": {}}
    c = COV.build("Πόσο εξηγεί η διακυβέρνηση την ανθεκτικότητα στην Ελλάδα, κλάδος M;", part, True)
    assert c["coverage_status"] == "complete_with_disclosed_limitations" and c["countries"][0]["without_result"] == ["governance"]
    assert [(r["type"], r["item"], r["reason_code"], r["blocks_completion"]) for r in c["unmet_requests"]] == [("country", "GRC", "WORKFLOW_LIMIT", False)]
    assert COV.build("Πόσο εξηγεί η διακυβέρνηση την ανθεκτικότητα, κλάδος M;", part, True)["countries"] == []
    game = {"skill_id": "user_game", "user_game": {"status": "solved"}, "state": {}, "sectors_used": []}
    assert COV.build("Δύο ελληνικές επιχειρήσεις παίζουν αυτό το παίγνιο", game, True)["countries"][0]["without_result"] == []


def _resilience_part():
    def sec(code, klass, rows, mean):
        return {"sector": code, "status": "completed", "evidence_class": klass, "country_table": rows, "resilience_level": {"mean_drawdown": mean}}
    return {"skill_id": "resilience_all", "resilience_all": {"sectors": [
        sec("C", "observed", [{"country": "GRC", "mean_drawdown": 0.1245}, {"country": "DEU", "mean_drawdown": 0.05}], 0.08),
        sec("M", "observed", [{"country": "DEU", "mean_drawdown": 0.03}], 0.041),
        sec("T", "exploratory", [{"country": "GRC", "mean_drawdown": 0.2}], 0.1)]}}


def test_the_country_paragraph_copies_the_structured_values_and_names_what_is_missing():
    t = CR.note(_resilience_part(), Q2, True)
    assert "## Ελλάδα: μέση πτώση" in t and "• κλάδος C: 12,4% (όλες οι χώρες 8,0%)" in t
    assert "διερευνητικό, με συνθετικές τιμές" in t and "δεν υπάρχουν αρκετές τιμές για τον κλάδο M" in t
    assert "• sector C: 12.4% (all countries 8.0%)" in CR.note(_resilience_part(), "Greek sectors", False)
    assert CR.note(_resilience_part(), Q4, True) == ""


def test_capital_labour_lists_the_rates_of_a_requested_country_and_changes_nothing_else():
    from test_capital_labour import CATEGORY_SPEC, make_frame
    df = make_frame(CATEGORY_SPEC)
    plain = CL.run_capital_labour(["C"], df=df)
    geo = sorted(df["country"].unique())[0]
    from kairos.data.loader import _geo_to_iso3
    asked = CL.run_capital_labour(["C"], df=df, countries=[_geo_to_iso3(geo), "XXX"])
    row = asked["sectors"][0].pop("requested_countries")
    assert row["XXX"] is None and set(row[_geo_to_iso3(geo)]) == {"capital", "employment", "hours", "value_added", "n_years", "synthetic_years"}
    assert asked["sectors"] == plain["sectors"] and "requested_countries" not in plain["sectors"][0]
    cell = CL._cell(df[(df["sector"] == "C") & (df["country"] == geo)], CL.DEFAULT_PERIOD)
    assert row[_geo_to_iso3(geo)]["capital"] == cell["g"]["capital"]


# ------------------------------------------------------------------ the sources behind the crisis index
def _fetcher(answers):
    @live_cache.cached_fetch(ttl_seconds=0, reuse_s=100)
    def fetch_gdelt_tone():
        return answers.pop(0)
    return fetch_gdelt_tone


def test_a_source_that_stops_answering_keeps_its_last_download_and_says_so(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(live_cache.time, "monotonic", lambda: now[0])
    f = _fetcher([series(1), None, None])
    with live_cache.collect_reuse() as fresh:
        a = f()
    now[0] = 50
    with live_cache.collect_reuse() as events:
        b = f()
    assert fresh == [] and [e["fetcher"] for e in events] == ["fetch_gdelt_tone"] and events[0]["downloaded_at"].endswith("+00:00")
    pd.testing.assert_series_equal(a, b)
    now[0] = 101                                          # older than reuse_s: a missing source is missing
    with live_cache.collect_reuse() as events:
        assert f() is None and events == []


def test_without_reuse_a_failure_stays_a_failure():
    answers = [series(1), None]
    g = live_cache.cached_fetch(ttl_seconds=0)(lambda: answers.pop(0))
    assert g() is not None and g() is None


def test_an_answer_that_did_not_enter_the_index_is_not_reported_as_silence():
    s = N._source_status(["Eurostat[generic EU aggregate]", "GDELT"], ["Eurostat[generic EU aggregate]", "GDELT", "IMF_WEO"],
                         [{"source": "GDELT", "downloaded_at": "2026-12-25T10:00:00+00:00"}])
    assert s["excluded_sources"] == ["IMF_WEO"] and "IMF_WEO" not in s["unavailable_sources"] and "Eurostat" not in s["unavailable_sources"]
    assert "YieldCurve" in s["unavailable_sources"] and s["reused_sources"][0]["source"] == "GDELT"


def test_the_forecast_text_says_that_runs_with_other_sources_are_not_comparable(forecast):
    forecast()
    forecast.live.data["fetch_policy_uncertainty"] = None
    rec = forecast()["forecast"]["provenance"]
    assert rec["change"]["same_sources"] is False
    el, en = P.forecast_text(rec, True), P.forecast_text(rec, False)
    assert "δεν είναι άμεσα συγκρίσιμες" in el and "not directly comparable" in en
    assert "Ο δείκτης εξαρτάται από το ποιες πηγές απαντούν." in el and "π.μ.." not in el
    again = forecast()["forecast"]["provenance"]
    assert again["change"]["same_sources"] is True and "συγκρίσιμες" not in P.forecast_text(again, True)


def test_the_text_names_reused_and_excluded_sources():
    ci = {"unavailable_sources": [], "excluded_sources": ["IMF_WEO"], "reused_sources": [{"source": "GDELT", "downloaded_at": "2026-12-25T10:00:00+00:00"}]}
    el = " ".join(P._source_lines(ci, False, True))
    assert "GDELT (2026-12-25 10:00:00 UTC)" in el and "IMF_WEO" in el and "Δεν απάντησαν σε αυτή" not in el


# ------------------------------------------------------------------ one baseline per request
def _rec(value, growth, at):
    return {"sector": "M", "reference_quarter": "2026Q4", "live": True, "computed_at": at, "model": {"name": "LSTM", "weights_sha256": "w"},
            "crisis_index": {"value": value, "source_as_of": "2026-11-30", "sources": ["GDELT"], "unavailable_sources": []}, "live_inputs": [],
            "fdi_countries": [], "panel_sha256": "p", "model_input_sha256": "x", "by_country": {"GRC": {"growth": growth, "base": growth, "crisis_prob": 0.1}},
            "inputs_sha256": f"i{value}", "result_sha256": f"r{growth}"}


def test_the_text_and_the_structured_record_of_one_answer_compare_with_the_same_earlier_run(monkeypatch, tmp_path):
    monkeypatch.setattr("kairos.core.config.CFG.out_dir", tmp_path)
    with P.request_scope():
        P.register_forecast(_rec(0.1, 0.01, "2026-12-25T09:00:00+00:00"))
    with P.request_scope() as scope:                       # the showcase computes the forecast more than once
        first = P.register_forecast(_rec(0.4, -0.02, "2026-12-25T10:00:00+00:00"))
        second = P.register_forecast(_rec(0.4, -0.02, "2026-12-25T10:00:05+00:00"))
        third = P.register_forecast(_rec(0.3, -0.01, "2026-12-25T10:00:09+00:00"))
        rec = P.run_record("2026Q4", scope["forecasts"])["forecast"]
    assert first["change"]["compared_with"] == second["change"]["compared_with"] == third["change"]["compared_with"] == "2026-12-25T09:00:00+00:00"
    assert second == first and rec["change"]["compared_with"] == "2026-12-25T09:00:00+00:00"
    with P.request_scope():
        nxt = P.register_forecast(_rec(0.3, -0.01, "2026-12-25T11:00:00+00:00"))
    assert nxt["change"]["compared_with"] == "2026-12-25T10:00:09+00:00" and nxt["change"]["status"] == "same_result"


# ------------------------------------------------------------------ few sectors, no rank correlation
@pytest.mark.parametrize("n,stated", [(4, False), (7, False), (8, True)])
def test_a_rank_correlation_is_stated_only_for_enough_sectors(n, stated):
    from test_capital_labour import CATEGORY_SPEC, make_frame
    names = list("ABCDEFGHIJ")[:n]
    specs = list(CATEGORY_SPEC.values())
    res = CL.run_capital_labour(names, df=make_frame({c: specs[i % len(specs)] for i, c in enumerate(names)}))
    c = res["comparison"]["correlation"]
    assert c["value"] is not None and c["reported_in_text"] is stated
    el, en = G.capital_labour(res), CL.synthesize(res)
    assert ("η συσχέτιση κατάταξης της αύξησης κεφαλαίου" in el) is stated and ("δεν δίνεται συσχέτιση κατάταξης" in el) is not stated
    assert ("the rank correlation between" in en) is stated and CL.check_consistency(el, res) == [] == CL.check_consistency(en, res)


# ------------------------------------------------------------------ the answer's language
def test_the_labels_of_a_greek_answer_are_greek(world):
    b = world.ask(Q4)
    assert b["routed_to"].startswith("Η ερώτηση ζητά πολλές ροές.") and "plan" in b["router_rationale"]
    cols = b["table"]["columns"]
    row = dict(zip(cols, b["table"]["rows"][0]))
    assert row["name"] == G.sector_name(row["sector"]) and row["co_movement"] in G.CATEGORY_EL.values()
    assert world.ask(Q2)["routed_to"].startswith("Ροή: κίνδυνος εφοδιαστικής αλυσίδας.")
    en = world.ask("What is the supply-chain risk in sector M?")
    assert "Ροή" not in en["routed_to"]


def test_a_synthetic_crisis_signal_is_declared_in_the_nowcast_answer():
    nc = {"macro_crisis_prob": 0.4, "crisis_prob": {"GRC": 0.2}, "alert_countries": [], "sources": ["synthetic"], "data_through": "2023-12-31"}
    t = G.crisis_nowcast({"nowcast": nc, "sector": "M"}, {}, ["GRC"])
    assert "συνθετική σειρά" in t and "2023-12-31" not in t
    t = G.crisis_nowcast({"nowcast": {**nc, "sources": ["GDELT"], "unavailable_sources": ["YieldCurve"], "data_through": "2026-11-30"}, "sector": "M"}, {}, [])
    assert "Δεδομένα έως 2026-11-30. Πηγές: GDELT." in t and "YieldCurve" in t


def test_the_reason_for_missing_investment_flows_does_not_use_one_word_for_two_things():
    reason = COV._investment_across_sectors(4, {"capital_labour"}, True)
    assert "ροή" not in reason and "απόθεμα κεφαλαίου" in reason
