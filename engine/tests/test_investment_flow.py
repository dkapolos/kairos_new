"""Annual real investment beside employment and hours worked, for one sector: the workflow that can do it runs, and the answer says what ran.

The analysis itself is the real one (``analyze_variables``), on synthetic panels. The expected numbers are computed here in another way
(country dummies instead of demeaning). Nothing licensed is committed; the last test reads the real EU KLEMS workbooks only where they
exist (KAIROS_KLEMS_TEST_DIR), and holds aggregate estimates only."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from kairos.core import coverage as COV
from kairos.core import investment as INV
from kairos.core import var_analysis as VA
from kairos.core import workflow_plan as WP
from kairos.core.greek_text import num
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4
from test_capital_labour import _real_dir
from test_live_question_regressions import FOUR, world  # noqa: F401  (fixture)

ANALYZE = VA.analyze_variables
MEASURES = {"EMP": ("απασχόλησης", "investment_employment"), "H_EMP": ("ωρών εργασίας", "investment_hours")}
BOTH = "Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στον κλάδο {}."
BOTH_EN = "Show the co-movement of real investment, employment and hours worked in sector {}."
NUMBERS = ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2")


def panel(var, sector, countries=12, years=range(1995, 2022)):
    """A series of its own for each variable, sector and country, with levels that differ a lot between countries, as currencies do."""
    rng = np.random.default_rng(sum(ord(ch) * (i + 1) for i, ch in enumerate(f"{var}|{sector}")))
    cycle = np.random.default_rng(len(sector) + ord(sector[0])).normal(0, 0.03, (countries, len(years)))      # shared by the variables of a sector
    return pd.DataFrame([{"country": f"C{i:02d}", "year": y, "value": v} for i in range(countries)
                         for y, v in zip(years, 10.0 ** (i % 4) * 50 * np.cumprod(1.02 + cycle[i] + rng.normal(0, 0.02, len(years))))])


def expected(code, sector, investment="Iq_GFCF", load=panel):
    m = load(investment, sector).merge(load(code, sector), on=["country", "year"], suffixes=("_i", "_l")).sort_values(["country", "year"])
    g = [(b[k] / a[k] - 1) for _, c in m.groupby("country") for a, b in [(c.iloc[:-1].reset_index(), c.iloc[1:].reset_index())] for k in ("value_i", "value_l")]
    p = m[(m.value_i > 0) & (m.value_l > 0)]
    d, y, x = pd.get_dummies(p.country).to_numpy(float), np.log(p.value_i.to_numpy()), np.log(p.value_l.to_numpy())

    def rest(z):
        return y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    full = np.column_stack([x, d])
    return {"growth_correlation": round(np.corrcoef(pd.concat(g[::2]), pd.concat(g[1::2]))[0, 1], 3), "fe_loglog_elasticity": round(np.linalg.lstsq(full, y, rcond=None)[0][0], 3),
            "fe_within_r2": round(1 - rest(full) @ rest(full) / (rest(d) @ rest(d)), 3), "n_obs": len(m), "n_countries": m.country.nunique(), "years": f"{m.year.min()}-{m.year.max()}"}


@pytest.fixture
def flow(world, monkeypatch):  # noqa: F811
    """The application of ``world`` with the real variable analysis; .calls lists its inputs. ``.gone`` removes series, as a workbook without them."""
    world.calls, world.gone = [], set()

    def analyze(codes, sector="C"):
        world.ran.append(("variable_analysis", sector))
        world.calls.append((tuple(codes), sector))
        return ANALYZE(codes, sector)
    monkeypatch.setattr(VA, "analyze_variables", analyze)
    monkeypatch.setattr(VA, "load_variable", lambda var, sector="C": None if var in world.gone else panel(var, sector))
    return world


def rows(b):
    return {r["requested_output"]: r for r in b["coverage"]["request_plan"]}


def codes(b):
    return {r["item"]: r["reason_code"] for r in b["coverage"]["unmet_requests"]}


def outcome(b):
    return b["coverage"]["coverage_status"], (b["router_critic"] or {}).get("verdict")


def consistent(b):
    return COV.narrative_conflicts(b["coverage"], b["text"]) == [] and COV.violations(b["coverage"], b["router_critic"]["verdict"]) == [] and not (b.get("qa") or {}).get("coverage_conflicts")


def section(b, workflow="variable_analysis"):
    return next(s for s in b["sections"] if s["workflow"] == workflow)


# ------------------------------------------------------------------ one sector: it runs, on the right variables, and the answer holds its numbers
@pytest.mark.parametrize("code", MEASURES)
@pytest.mark.parametrize("sector", FOUR)
def test_each_sector_and_pair_is_computed_and_shown(flow, sector, code):
    word, output = MEASURES[code]
    b = flow.ask(f"Δείξε τις κοινές κινήσεις ετήσιων πραγματικών επενδύσεων και {word} στον κλάδο {sector}.")
    c, row, want = b["coverage"], rows(b)[output], expected(code, sector)
    assert flow.calls == [(("Iq_GFCF", code), sector)], "one analysis, of the investment volume, on the sector of the question"
    assert c["requested_workflows"] == c["executed_workflows"] == ["capital_labour", "variable_analysis"] and c["analyzed_sectors"] == [sector]
    assert outcome(b) == ("complete", "sound") and c["unmet_requests"] == c["not_executed"] == [] and "UNSUPPORTED_METHOD" not in json.dumps(b)
    # the record, the table and the words hold the same numbers, and they are the right ones
    assert row["result"] == want and row["executed"] and row["narrative_disclosed"] and row["unmet_reason"] is None
    assert (row["required_capability"], row["supporting_workflow"]) == ("variable_analysis", "variable_analysis")
    s = section(b)
    assert row["output_location"]["section"] == "Οικονομετρική ανάλυση μεταβλητών" and f"## Οικονομετρική ανάλυση μεταβλητών\n{s['text']}" in b["text"]
    assert [dict(zip(s["table"]["columns"], r)) for r in s["table"]["rows"]] == [{"pair": row["label"], **want}]
    line = next(ln for ln in s["text"].split("\n") if ln.startswith("• "))
    assert all(num(want[k]) in line for k in NUMBERS) and f"n={want['n_obs']}, {want['n_countries']} χώρες" in line
    assert set(rows(b)) == {"capital_labour", output}, "the pair that was not asked for is not listed"
    assert consistent(b)


@pytest.mark.parametrize("q,start,words", [
    (BOTH, "Ετήσιες πραγματικές επενδύσεις στον κλάδο F (Κατασκευές), EU KLEMS.", ("όχι το απόθεμα κεφαλαίου", "πραγματικές επενδύσεις και ώρες εργασίας", "Δεν δίνονται συσχέτιση επιπέδων και έλεγχος Granger", "όχι αιτία, υποκατάσταση")),
    (BOTH_EN, "Annual real investment in sector F — Construction, EU KLEMS.", ("not the capital stock", "real investment and hours worked", "correlation of levels and the Granger test are not given", "not a cause, substitution"))], ids=("el", "en"))
def test_both_pairs_of_one_question_are_answered_in_its_language(flow, q, start, words):
    b = flow.ask(q.format("F"))
    assert flow.calls == [(("Iq_GFCF", v), "F") for v in MEASURES] and outcome(b) == ("complete", "sound") and consistent(b)
    s = section(b)["text"]
    assert s.startswith(start) and all(w in s for w in words) and len([ln for ln in s.split("\n") if ln.startswith("• ")]) == 2
    assert {o: rows(b)[o]["result"] for _, o in MEASURES.values()} == {MEASURES[v][1]: expected(v, "F") for v in MEASURES}
    # what the analysis also returns, and cannot be read across currencies, is not in the answer
    assert "level_correlation" not in json.dumps(section(b)) and not {"chat_explain", "skill_translate"} & set(flow.llm.chat_agents)


def test_the_two_workflows_run_and_neither_stands_in_for_the_other(flow):
    b, stock = flow.ask(BOTH.format("F")), flow.ask("Δείξε τις κοινές κινήσεις κεφαλαίου, απασχόλησης και ωρών εργασίας στον κλάδο F.")
    assert stock["coverage"]["executed_workflows"] == ["capital_labour"] and len(flow.calls) == 2, "without annual investment in the question nothing is added"
    assert "Το κεφάλαιο είναι το πραγματικό απόθεμα, όχι η ροή των επενδύσεων." in section(b, "capital_labour")["text"]
    assert section(b, "capital_labour")["text"].strip() in stock["text"] and b["coverage"]["substitutions"] == []


@pytest.mark.parametrize("q", ["Ποια είναι η συσχέτιση ετήσιων πραγματικών επενδύσεων και απασχόλησης στον κλάδο F;", "What is the correlation of real investment and employment in sector F?",
                               "Πώς κινήθηκαν οι πραγματικές επενδύσεις και η απασχόληση στις κατασκευές;", "How did annual real investment and jobs move in construction?"])
def test_other_wordings_of_the_request_reach_the_same_analysis(flow, q):
    b = flow.ask(q)
    assert flow.calls == [(("Iq_GFCF", "EMP"), "F")] and outcome(b) == ("complete", "sound") and rows(b)["investment_employment"]["result"] == expected("EMP", "F") and consistent(b)


def test_without_a_word_for_capital_or_correlation_the_choice_is_not_left_to_a_model(flow):
    flow.llm.route_to = "showcase"
    b = flow.ask("Πώς εξελίχθηκαν οι πραγματικές επενδύσεις και οι θέσεις εργασίας στον κλάδο F;")
    assert b["skill_id"] == "variable_analysis" and flow.calls == [(("Iq_GFCF", "EMP"), "F")] and "router" not in flow.llm.json_agents
    r = rows(b)["investment_employment"]
    assert r["result"] == expected("EMP", "F") and r["output_location"]["section"] is None and r["narrative_disclosed"] and outcome(b) == ("complete", "sound") and consistent(b)


def test_beside_a_workflow_that_is_not_about_capital_it_is_not_dropped(flow):
    b = flow.ask("Δώσε την ανθεκτικότητα του κλάδου F και τις ετήσιες πραγματικές επενδύσεις του.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "variable_analysis"] and flow.calls == [(("Iq_GFCF",), "F")] and outcome(b) == ("complete", "sound")


def test_with_a_third_workflow_and_in_a_general_request_it_runs_too(flow):
    b = flow.ask("Για τον κλάδο F δείξε την ανθεκτικότητα και τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "capital_labour", "variable_analysis"] and outcome(b) == ("complete", "sound") and consistent(b)
    b = flow.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για τον κλάδο F και τις κοινές κινήσεις πραγματικών επενδύσεων και απασχόλησης.")
    r = rows(b)
    assert "variable_analysis" in b["coverage"]["executed_workflows"] and "investment_flows" not in codes(b) and consistent(b)
    assert r["investment_employment"]["result"] == expected("EMP", "F") and r["variable_pair"]["result"]["pair"] == "VA_Q vs I_RD", "the pair of the showcase is another one"


def test_the_asset_that_the_question_names_is_the_one_analysed(flow):
    b = flow.ask("Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων σε λογισμικό και απασχόλησης στον κλάδο M.")
    assert flow.calls == [(("Iq_Soft_DB", "EMP"), "M")] and rows(b)["investment_employment"]["result"] == expected("EMP", "M", "Iq_Soft_DB")
    assert section(b)["text"].startswith("Ετήσιες πραγματικές επενδύσεις σε λογισμικό και βάσεις δεδομένων στον κλάδο M")


def test_real_investment_on_its_own_is_the_volume_and_not_the_current_price_series(flow):
    b = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.")
    assert flow.calls == [(("Iq_GFCF",), "F")] and b["skill_id"] == "variable_analysis" and outcome(b) == ("complete", "sound")
    flow.calls.clear()
    flow.ask("Ανάλυσε τις επενδύσεις στον κλάδο F.")
    assert flow.calls == [(("I_GFCF",), "F")], "without 'real' the series is the one it was"


# ------------------------------------------------------------------ what is not said is asked
def test_without_a_sector_the_answer_asks_for_it_and_then_runs_the_whole_request(flow):
    first = flow.ask("Πώς κινήθηκαν οι πραγματικές επενδύσεις και οι ώρες εργασίας;")
    assert first["needs_clarification"] and first["slot"] == "sector" and flow.ran == [] and outcome(first)[0] == "clarification_required"
    assert set(codes(first).values()) == {"CLARIFICATION_REQUIRED"}
    b = flow.ask("κλάδος F", session=first["session"])
    assert flow.calls == [(("Iq_GFCF", "H_EMP"), "F")] and b["coverage"]["executed_workflows"] == ["capital_labour", "variable_analysis"]
    assert outcome(b) == ("complete", "sound") and rows(b)["investment_hours"]["result"] == expected("H_EMP", "F")


@pytest.mark.parametrize("q,words", [("Πώς κινήθηκαν οι πραγματικές επενδύσεις και η εργασία στον κλάδο F;", ("την απασχόληση (άτομα), τις ώρες εργασίας ή και τα δύο;", "Στείλε ξανά την ερώτηση με το μέγεθος, π.χ.")),
                                     ("How did real investment and labour move?", ("employment (persons), hours worked, or both?", "with the measure and the sector, e.g."))], ids=("el", "en-no-sector"))
def test_without_a_measure_of_labour_the_answer_asks_which_and_picks_none(flow, q, words):
    b = flow.ask(q)
    assert b["needs_clarification"] and b["slot"] == "variables" and flow.ran == [] and all(w in b["text"] for w in words)
    assert outcome(b)[0] == "clarification_required" and set(codes(b).values()) == {"CLARIFICATION_REQUIRED"} and "UNSUPPORTED_METHOD" not in json.dumps(b)
    again = flow.ask(BOTH.format("F"), session=b["session"])                    # the question sent again is a new one
    assert outcome(again) == ("complete", "sound") and len(flow.calls) == 2


def test_a_kind_of_asset_without_a_series_of_its_own_is_asked_and_not_replaced_by_the_total(flow):
    b = flow.ask("Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων σε ΤΠΕ και απασχόλησης στον κλάδο M.")
    assert b["slot"] == "variables" and flow.ran == [] and "δεν υπάρχει μία σειρά" in b["text"] and "λογισμικό και βάσεις δεδομένων" in b["text"]


def test_in_a_general_request_the_missing_measure_is_named_and_the_rest_runs(flow):
    b = flow.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για τον κλάδο F και τις κοινές κινήσεις πραγματικών επενδύσεων και εργασίας.")
    assert codes(b)["investment_flows"] == "CLARIFICATION_REQUIRED" and flow.calls == [] and "capital_labour" in b["coverage"]["executed_workflows"] and consistent(b)


# ------------------------------------------------------------------ a failure is a failure, not a limit
def test_a_pair_without_data_is_missing_data_and_the_other_pair_stays(flow):
    flow.gone = {"H_EMP"}
    b = flow.ask(BOTH.format("F"))
    r, gone = rows(b), "variable_analysis [investment_hours]"
    assert codes(b) == {gone: "MISSING_DATA"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)
    assert r["investment_employment"]["result"] == expected("EMP", "F") and (r[gone]["executed"], r[gone]["result"], r[gone]["output_location"]) == (False, None, None)
    assert "ώρες εργασίας" not in section(b)["text"] and "• πραγματικές επενδύσεις και ώρες εργασίας (έλλειψη δεδομένων): " in b["text"]


@pytest.mark.parametrize("why,code", [("data", "MISSING_DATA"), ("crash", "EXECUTION_ERROR")])
def test_when_the_chosen_workflow_gives_nothing_it_is_listed_with_that_reason(flow, monkeypatch, why, code):
    if why == "data":
        flow.gone = {"Iq_GFCF"}
    else:
        monkeypatch.setattr(VA, "analyze_variables", lambda *a, **k: (_ for _ in ()).throw(ValueError("singular matrix at /srv/x")))
    b = flow.ask(BOTH.format("F"))
    assert codes(b) == {"variable_analysis": code} and outcome(b) == ("incomplete_execution", "incomplete") and b["coverage"]["executed_workflows"] == ["capital_labour"]
    gone = b["coverage"]["not_executed"][0]
    assert gone["supported"] and rows(b)["variable_analysis"]["executed"] is False and "/srv/" not in json.dumps(b) and consistent(b)


def test_if_the_routing_ever_leaves_it_out_that_is_a_routing_error(flow):
    """The state before this change: capital_labour alone answered a question about one sector."""
    part = {"skill_id": "capital_labour", "sectors_used": ["F"], "state": {}, "capital_labour": {"requested_sectors": ["F"], "sectors": [{"sector": "F"}]}}
    c = COV.build(BOTH.format("F"), part, True)
    assert "investment_flows" not in COV.REASONS and COV.is_supported("investment_flows")
    assert {m["workflow"]: m["reason_code"] for m in c["not_executed"]}["investment_flows"] == "ROUTING_ERROR" and c["coverage_status"] == "incomplete_execution"


def test_a_pair_that_the_text_does_not_show_lowers_the_status(flow, monkeypatch):
    text = INV.text
    monkeypatch.setattr(INV, "text", lambda va, el: re.sub(r"• πραγματικές επενδύσεις και ώρες[^\n]*\n", "", text(va, el)))
    b = flow.ask(BOTH.format("F"))
    assert codes(b) == {"investment_hours": "EXECUTION_ERROR"} and outcome(b) == ("incomplete_execution", "incomplete")


# ------------------------------------------------------------------ several sectors: still a limit of one request, and nothing is run for one of them
@pytest.mark.parametrize("q", [Q4, BOTH.format("F και M").replace("στον κλάδο", "στους κλάδους"), "Σε ποιους κλάδους αυξήθηκαν οι πραγματικές επενδύσεις ενώ μειώθηκε η απασχόληση;",
                               "Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων και απασχόλησης σε όλους τους κλάδους.",
                               "In which sectors did real investment rise while employment fell?"])
def test_several_sectors_in_one_request_stay_a_workflow_limit(flow, q):
    b = flow.ask(q)
    assert codes(b)["investment_flows"] == "WORKFLOW_LIMIT" and flow.calls == [] and "variable_analysis" not in b["coverage"]["executed_workflows"]
    assert outcome(b) == ("incomplete_execution", "incomplete") and rows(b)["investment_flows"]["result"] is None and consistent(b)


def test_beside_resilience_the_comparison_across_sectors_is_not_dropped_in_silence(flow):
    b = flow.ask("Δώσε την ανθεκτικότητα και τις ετήσιες πραγματικές επενδύσεις στους κλάδους F και M.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all"] and codes(b) == {"investment_flows": "WORKFLOW_LIMIT"} and flow.calls == []
    assert "απόθεμα κεφαλαίου" not in b["text"] and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)


# ------------------------------------------------------------------ nothing else is routed differently
@pytest.mark.parametrize("q,run", [
    (Q1, [*WP.COMBINABLE, *WP.GENERAL]), (Q1_ADAPTED, [*WP.COMBINABLE, *WP.GENERAL]), (Q2, None), (Q3, None), (Q4, ["resilience_all", "capital_labour"]),
    ("Δείξε τις κοινές κινήσεις κεφαλαίου και απασχόλησης στον κλάδο F", None), ("Compute the regression of VA_Q on COMP in sector M", None),
    ("Κοινές κινήσεις κεφαλαίου και απασχόλησης στον κλάδο F. Μην χρησιμοποιήσεις πραγματικές επενδύσεις.", None)])
def test_the_plan_of_every_other_question_is_what_it_was(q, run):
    plan = WP.make_plan(q)
    assert (plan and plan["run"]) == run


# ------------------------------------------------------------------ the real workbooks, read only
REAL = {  # sector, measure: growth correlation, elasticity within countries, R², observations, countries. Recomputed outside the application
    ("C10-C12", "EMP"): (0.004, -0.337, 0.016, 513, 19), ("C10-C12", "H_EMP"): (0.025, -0.346, 0.021, 498, 19), ("R-S", "EMP"): (0.037, 1.136, 0.187, 725, 27),
    ("R-S", "H_EMP"): (0.063, 1.251, 0.167, 725, 27), ("M", "EMP"): (0.044, 1.228, 0.488, 725, 27), ("M", "H_EMP"): (0.073, 1.345, 0.478, 725, 27),
    ("F", "EMP"): (0.144, 1.947, 0.452, 752, 28), ("F", "H_EMP"): (0.166, 1.86, 0.438, 752, 28)}


@pytest.mark.skipif(_real_dir() is None, reason="EU KLEMS workbooks not available (set KAIROS_KLEMS_TEST_DIR)")
def test_the_eight_pairs_on_the_real_workbooks(monkeypatch):
    from kairos.core.config import CFG
    from kairos.data import variables
    monkeypatch.setattr(CFG, "data_dir", _real_dir())
    variables._workbook.cache_clear()
    try:
        got = {(s, p["labour"]): tuple(INV.values(p)[k] for k in (*NUMBERS, "n_obs", "n_countries")) for s in FOUR
               for p in INV.run({"investment": "Iq_GFCF", "labour": list(MEASURES)}, s)["pairs"]}
    finally:
        variables._workbook.cache_clear()
    assert got == REAL
