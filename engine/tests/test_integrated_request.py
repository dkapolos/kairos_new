"""The general question of 2026-12-31, output by output: what it asks for is in the answer, or the answer says why it is not.

The recorded answer had run the competition and robustness workflows, printed neither the Nash equilibrium nor one robustness
estimate, and listed both as executed. It called the preset stress test "unsupported" while its own record said the opposite, and
said that indicators of the EU and the euro area had been read for sector M. Each test below fails on that answer.

Numbers come from the stubs of test_live_question_regressions (invented) or are written here; none is an economic result.
"""
import copy
import hashlib
import json
import re

import pandas as pd
import pytest

from kairos.core import coverage as COV, game_context as CTX, greek_text as G, leading_diagnostic as LD, leading_indicators as LI
from kairos.core import request_plan as RP, scenario as SC, showcase as SH, workflow_facts as WF, workflow_plan as WP
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4, Q5
from test_live_question_regressions import AUTH, BLOCKS, showcase_blocks, world  # noqa: F401  (fixture)

BOTH = pytest.mark.parametrize("question", [Q1, Q1_ADAPTED], ids=["integrated", "integrated_adapted"])
Q1_EN = ("Run all available workflows for Greece under this scenario: energy prices rise by 10% for 12 months. Include the robustness checks, game theory and "
         "the Nash equilibrium. For each workflow give the data and parameters, whether results are observed, exploratory or scenario-based, and the uncertainty. "
         "Close with a summary by sector and a list of workflows.")
EQ_LINE = "έχει μία ισορροπία Nash σε καθαρές στρατηγικές: (HOLD, HOLD) με αποδοχή 1,5 για κάθε παίκτη"


def plan(b):
    return {r["requested_output"]: r for r in b["coverage"].get("request_plan") or []}


def status(b):
    return b["coverage"]["coverage_status"], b["router_critic"]["verdict"]


def items(b):
    return {r["item"]: r for r in b["coverage"]["unmet_requests"]}


def section(b, title):
    return b["text"].split(f"## {title}\n", 1)[1].split("\n\n## ", 1)[0]


def with_blocks(world, monkeypatch, **changes):
    """The general question with some showcase steps replaced: {step: result} or {step: an exception's text}."""
    from kairos.core import showcase

    def run_showcase(sector="M", quarter="2026Q4", live=True, on_progress=None):
        blocks = showcase_blocks()
        for k, v in changes.items():
            blocks[k] = {"ok": False, "error": v} if isinstance(v, str) else {"ok": True, "result": v}
        return {"sector": sector, "blocks": blocks, "key_findings": [], "summary": {"blocks_run": 18, "blocks_ok": 18, "blocks_failed": 0}}
    monkeypatch.setattr(showcase, "run_showcase", run_showcase)


def robustness(**changes):
    r = copy.deepcopy(showcase_blocks()["robustness"]["result"])
    r["robustness"].update(changes)
    return r


# ------------------------------------------------------------------ the questions are the locked ones
def test_the_questions_are_the_locked_ones():
    sha = lambda q: hashlib.sha256((q + "\n").encode()).hexdigest()  # noqa: E731
    assert sha(Q1) == "a9f516df5fcb54f5798c1de2ec6aab5d5cd56bcdf2e24c3e8c3fd73fc5043bbc"
    assert sha(Q1_ADAPTED) == "98f42f76efa68e2a364300164db037dc8abd3ccfdc4a1cc1f6ab7d462eea5f3c"


# ------------------------------------------------------------------ 1. the Nash equilibrium
@BOTH
def test_1_the_equilibrium_and_its_payoffs_are_in_the_text(world, question):  # noqa: F811
    b = world.ask(question)
    row = plan(b)["fixed_game_nash"]
    assert row["executed"] and row["narrative_disclosed"] and row["output_location"]["section"] == "Επίδειξη πλαισίου σε έναν κλάδο"
    assert row["result"] == {"crisis_level": 0.2, "equilibria": [{"profile": ["HOLD", "HOLD"], "payoff": [1.5, 1.5]}]}
    line = next(ln for ln in b["text"].split("\n") if ln.startswith("• Ισορροπία Nash: "))
    assert EQ_LINE in line and "το σταθερό παίγνιο του KAIROS" in line and "δεν είναι εκτιμήσεις" in line
    # the stance of the RL policy is another output, and the text never gives it as the equilibrium
    assert "• Ανταγωνισμός, στάση της πολιτικής RL (όχι της ισορροπίας του παιγνίου): DEFENSIVE EXIT." in b["text"]


@BOTH
def test_1_a_game_that_the_question_does_not_give_is_asked_for_and_not_replaced(world, question):  # noqa: F811
    b = world.ask(question)
    assert "user_game" not in b["coverage"]["executed_workflows"]
    assert items(b)["user_game"]["reason_code"] == "CLARIFICATION_REQUIRED" and items(b)["user_game"]["blocks_completion"] is False
    assert "• το δικό σου παίγνιο 2×2 (χρειάζεται διευκρίνιση): " in b["text"] and "το σταθερό παίγνιο του KAIROS δεν το αντικαθιστά" in b["text"]


def test_1_a_game_given_inside_a_larger_request_is_solved_there(world):  # noqa: F811
    b = world.ask(Q3 + "\n\nΕκτέλεσε επίσης όλα τα υπόλοιπα διαθέσιμα workflows.")
    assert "user_game" in b["coverage"]["executed_workflows"] and "user_game" not in items(b)
    assert sorted(map(tuple, b["user_game"]["pure_nash_equilibria"])) == [("I", "I"), ("N", "N")]
    assert "(I,I)" in section(b, "Το δικό σου παίγνιο 2×2").replace(" ", "") and plan(b)["user_game"]["narrative_disclosed"]
    assert EQ_LINE in b["text"]                                 # the application's own game stays, under its own name


def test_1_a_game_that_cannot_be_read_inside_a_larger_request_is_a_question_to_the_user(world):  # noqa: F811
    b = world.ask("Εκτέλεσε όλα τα διαθέσιμα workflows. Λύσε και το παίγνιο: (A,A) = (4,4), (A,B) = (2,6), (B,A) = (6,2). Δώσε την ισορροπία Nash.")
    assert items(b)["user_game"]["reason_code"] == "CLARIFICATION_REQUIRED" and status(b) == ("incomplete_execution", "incomplete")
    assert "το δικό σου παίγνιο 2×2" in b["text"].split("\n")[0] and "user_game" not in b["coverage"]["executed_workflows"]


def test_1_a_result_that_the_fixed_game_does_not_give_is_named_in_a_general_answer_too(world):  # noqa: F811
    b = world.ask(Q1.replace("του Nash equilibrium", "του Nash equilibrium σε μικτές στρατηγικές"))
    r = items(b)["fixed_game_mixed_nash_equilibria"]
    assert r["reason_code"] == "UNSUPPORTED_METHOD" and not r["blocks_completion"] and EQ_LINE in b["text"]
    assert not any(k.startswith("fixed_game_") for k in items(world.ask(Q1)))


@pytest.mark.parametrize("q", [Q3, Q5])
def test_1_a_question_about_its_own_game_alone_still_runs_nothing_else(q):
    assert WP.named_workflows(q) == ["user_game"] and WP.make_plan(q) is None


def test_1_the_words_of_a_strategy_ask_for_no_workflow():
    q = "Παίγνιο: A = διαφοροποίηση της εφοδιαστικής αλυσίδας για ανθεκτικότητα, B = καμία αλλαγή. (A,A) = (4,4), (A,B) = (2,6), (B,A) = (6,2), (B,B) = (3,3)."
    assert WP.named_workflows(q) == ["user_game"]
    assert WP.named_workflows(q + " Τρέξε και την πρόβλεψη ανάπτυξης για τον κλάδο C.") == ["user_game", "forecast_growth"] or \
        set(WP.named_workflows(q + " Τρέξε και την πρόβλεψη ανάπτυξης για τον κλάδο C.")) == {"user_game", "forecast_growth"}


@pytest.mark.parametrize("eqs,el,en", [
    ([], "δεν έχει ισορροπία Nash σε καθαρές στρατηγικές", "has no Nash equilibrium in pure strategies"),
    ([(("EXPAND", "EXPAND"), (-0.38, -0.38))], "(EXPAND, EXPAND) με αποδοχή -0,38 για κάθε παίκτη", "(EXPAND, EXPAND) with payoff -0.38 for each player"),
    ([(("EXPAND", "EXIT"), (1.6, -1)), (("EXIT", "EXPAND"), (-1, 1.6))],
     "έχει 2 ισορροπίες Nash σε καθαρές στρατηγικές: (EXPAND, EXIT) με αποδοχές 1,6 για τον πρώτο και -1 για τον δεύτερο παίκτη· (EXIT, EXPAND) με αποδοχές -1 για τον πρώτο και 1,6 για τον δεύτερο παίκτη",
     "has 2 pure-strategy Nash equilibria: (EXPAND, EXIT) with payoffs 1.6 for the first and -1 for the second player; (EXIT, EXPAND)")])
def test_1_every_equilibrium_is_given_with_the_payoffs_of_both_players(eqs, el, en):
    gt = {"crisis_level": 0.6, "nash_equilibria": [{"profile": p, "payoff": v} for p, v in eqs]}
    assert el in CTX.fixed_game_equilibria(gt, True) and en in CTX.fixed_game_equilibria(gt, False)


def test_1_a_showcase_without_an_equilibrium_in_its_record_is_not_complete(world, monkeypatch):  # noqa: F811
    with_blocks(world, monkeypatch, competition={"game_theory": {}, "competitive_rl": {"recommended_competitive_stance": "HOLD", "trained": True}})
    b = world.ask(Q1)
    r = items(b)["competition [fixed_game_nash]"]
    assert r["reason_code"] == "EXECUTION_ERROR" and r["blocks_completion"] and status(b) == ("incomplete_execution", "incomplete")
    assert "• ισορροπία Nash του σταθερού παιγνίου (σφάλμα εκτέλεσης): " in b["text"] and "στάση της πολιτικής RL" in b["text"]


# ------------------------------------------------------------------ 2. the robustness checks
@BOTH
def test_2_every_robustness_check_has_its_result_in_the_text(world, question):  # noqa: F811
    b = world.ask(question)
    for m, numbers in {"FMOLS": ("0,21", "0,33", "0,95"), "VECM": ("-2,5", "-0,11"), "GMM": ("0,74", "0,03"), "Hansen": ("1200,5", "0,4", "12,3")}.items():
        line = next(ln for ln in b["text"].split("\n") if ln.startswith("• Έλεγχοι robustness, ") and m in ln)
        assert all(n in line for n in numbers), (m, line)
        row = plan(b)[f"robustness_{m.lower()}"]
        assert row["executed"] and row["narrative_disclosed"] and row["supporting_workflow"] == "showcase" and row["required_capability"] == "robustness"


@pytest.mark.parametrize("error,code", [("sample too small for VECM", "MISSING_DATA"), ("singular matrix", "EXECUTION_ERROR")])
def test_2_a_check_that_failed_is_named_with_its_own_reason_and_the_execution_is_incomplete(world, monkeypatch, error, code):  # noqa: F811
    with_blocks(world, monkeypatch, robustness=robustness(vecm={"error": error}))
    b = world.ask(Q1)
    r = items(b)["robustness [robustness_vecm]"]
    assert r["reason_code"] == code and r["blocks_completion"] and error in r["reason"] and status(b) == ("incomplete_execution", "incomplete")
    assert "έλεγχος robustness, VECM" in b["text"].split("\n")[0] and "• έλεγχος robustness, VECM (" in b["text"]
    assert "Έλεγχοι robustness, FMOLS (" in b["text"] and "robustness" in b["coverage"]["also_covered"]          # the others gave a result
    assert plan(b)["robustness [robustness_vecm]"]["executed"] is False and "robustness_vecm" not in plan(b)


def test_2_a_suite_that_broke_as_a_whole_is_an_execution_error(world, monkeypatch):  # noqa: F811
    with_blocks(world, monkeypatch, robustness="LinAlgError")
    b = world.ask(Q1)
    assert items(b)["robustness"]["reason_code"] == "EXECUTION_ERROR" and status(b) == ("incomplete_execution", "incomplete")


def test_2_checks_that_the_application_does_not_have_are_an_unsupported_method(world):  # noqa: F811
    b = world.ask(Q1.replace("των robustness ελέγχων", "των robustness ελέγχων (HC3, leave-one-out και bootstrap)"))
    codes = {k: r["reason_code"] for k, r in items(b).items()}
    assert codes["hc3_standard_errors"] == codes["leave_one_out"] == codes["bootstrap_checks"] == "UNSUPPORTED_METHOD"
    assert status(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits")
    first = b["text"].split("\n")[0]
    assert first.endswith("Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: τυπικά σφάλματα HC3· έλεγχοι leave-one-out· έλεγχοι bootstrap του θεσμικού υποδείγματος.")


def test_2_the_suite_alone_gives_the_four_results_in_both_languages(monkeypatch):
    rb = robustness()["robustness"]
    from kairos.core.answer import summarize
    el = summarize({"skill_id": "robustness", "robustness": rb, "state": {}, "question": "Τρέξε τους ελέγχους ευρωστίας στον κλάδο M.", "sectors_used": ["M"]})["text"]
    en = summarize({"skill_id": "robustness", "robustness": rb, "state": {}, "question": "Run the robustness suite for sector M.", "sectors_used": ["M"]})["text"]
    assert el.count("• Έλεγχοι robustness, ") == en.count("• Robustness check, ") == 4 and "HC3" in el and "HC3" in en
    bad = {"sector": "M", "fmols": {"error": "sample too small for FMOLS"}, "vecm": {"error": "sample too small for VECM"}, "gmm": {"error": "sample too small"}, "hansen": {"error": "sample too small"}}
    c = COV.build("Run the robustness suite for sector M", {"skill_id": "robustness", "robustness": bad, "state": {}, "sectors_used": ["M"]}, False)
    assert c["coverage_status"] == "incomplete_execution" and c["executed_workflows"] == []


# ------------------------------------------------------------------ 3. the scenario: requested, supported, applied, said
def test_3_the_preset_stress_test_is_supported_and_not_run_and_nothing_calls_it_unsupported(world):  # noqa: F811
    b = world.ask(Q1)
    row = next(m for m in b["coverage"]["not_executed"] if m["workflow"] == "stress_test")
    assert row["supported"] is True and row["reason_code"] == "UNAPPLIED_SCENARIO"
    assert "Υποστηρίζεται, αλλά δεν εκτελέστηκε: σενάριο πίεσης." in b["text"] and not re.search(r"μη\s+υποστηριζόμεν|δεν\s+υποστηρίζ", b["text"])
    assert "Το σενάριο δεν εφαρμόστηκε (κόστος εισαγόμενων ενδιάμεσων εισροών +20% για 12 μήνες· τιμές ενέργειας +10%)." in b["text"]
    assert "Κανένα αποτέλεσμα δεν είναι scenario-based" in b["text"]


@pytest.fixture
def accepting(monkeypatch):
    """One workflow that takes the energy price and records what it applied. No workflow of the application does today."""
    monkeypatch.setitem(SC.ACCEPTS, "supply_chain_risk", frozenset({"energy_price"}))

    def result(recorded):
        return {"skill_id": "supply_chain_risk", "state": {}, "sectors_used": ["M"], **({"applied_scenario_inputs": recorded} if recorded is not None else {})}
    return result


ASK = "Ποιος είναι ο κίνδυνος της εφοδιαστικής αλυσίδας στον κλάδο M αν αυξηθούν οι τιμές ενέργειας κατά 10%;"


def test_3_an_input_is_applied_only_when_a_result_records_it(accepting):
    value = {"parameter": "energy_price", "value": 10.0}
    c = COV.build(ASK, accepting([value]), True)
    assert [i["parameter"] for i in c["applied_scenario_inputs"]] == ["energy_price"] and c["unapplied_scenario_inputs"] == []
    assert "Το σενάριο εφαρμόστηκε: τιμές ενέργειας +10%, στη ροή «κίνδυνος εφοδιαστικής αλυσίδας»." in COV.opening(c, True)
    for recorded in (None, [], [{**value, "value": 5.0}]):      # accepted in principle, and nothing or another value was used
        c = COV.build(ASK, accepting(recorded), True)
        assert c["applied_scenario_inputs"] == [] and c["unapplied_scenario_inputs"][0]["reason_code"] == "UNAPPLIED_SCENARIO"
        assert c["coverage_status"] == "complete_with_disclosed_limitations" and "Το σενάριο δεν εφαρμόστηκε" in COV.opening(c, True)


def _answer(c, body="Αποτέλεσμα."):
    return "\n\n".join(x for x in (COV.opening(c, True), body, COV.closing(c, True)) if x)


def test_3_every_contradiction_about_the_scenario_is_found(accepting):
    yes = COV.build(ASK, accepting([{"parameter": "energy_price", "value": 10.0}]), True)
    no = COV.build(ASK, accepting(None), True)
    assert COV.narrative_conflicts(yes, _answer(yes)) == COV.narrative_conflicts(no, _answer(no)) == []
    found = lambda c, text: " | ".join(COV.narrative_conflicts(c, text))  # noqa: E731
    assert "the text says the scenario was applied, no result records it" in found(no, _answer(no, "Το σενάριο εφαρμόστηκε σε όλες τις ροές."))
    assert "the text says the scenario was not applied, the record says it was" in found(yes, _answer(yes, "Το σενάριο δεν εφαρμόστηκε."))
    assert "the text does not say that τιμές ενέργειας +10% was not applied" in found(no, _answer(no).replace("Το σενάριο δεν εφαρμόστηκε (τιμές ενέργειας +10%).", ""))
    both = {**no, "applied_scenario_inputs": [{**no["unapplied_scenario_inputs"][0], "workflows": ["supply_chain_risk"]}]}
    assert "does not say for every scenario input" in found(both, _answer(no))
    lost = {**no, "unapplied_scenario_inputs": []}
    assert "does not say for every scenario input" in found(lost, _answer(no))


def test_3_a_supported_workflow_that_the_text_calls_unsupported_is_a_conflict(world):  # noqa: F811
    b = world.ask(Q1)
    c, text = b["coverage"], b["text"]
    assert COV.narrative_conflicts(c, text) == []
    # the opening of the recorded answer
    old = text.replace(COV.DONE_EL, COV.DONE_EL + " Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: σενάριο πίεσης· τιμές ενέργειας +10%.", 1)
    assert "the text calls stress_test unsupported, the record says it is supported" in COV.narrative_conflicts(c, old)
    bullet = text.replace("• σενάριο πίεσης (σενάριο που δεν εφαρμόστηκε)", "• σενάριο πίεσης (μη υποστηριζόμενη μέθοδος)")
    assert "the text calls stress_test unsupported, the record says it is supported" in COV.narrative_conflicts(c, bullet)


def test_3_a_preset_that_really_ran_is_recorded_as_a_preset(world):  # noqa: F811
    b = world.ask("Τρέξε το προκαθορισμένο σενάριο πίεσης της κρίσης του 2008 για τον κλάδο M.")
    assert b["coverage"]["applied_presets"] == [{"workflow": "stress_test", "preset": "2008 GFC"}] and b["coverage"]["scenario_inputs"] == []


# ------------------------------------------------------------------ 4. what the leading indicators cover
def _indicator(name, geography=None, sector=None, months=300, scoped=True):
    r = {"indicator": name, "usable": True, "separation_sd": 0.4, "verdict": "weak lead", "n_months": months, "data_start": "2001-01-31", "data_end": "2026-10-31",
         "per_crisis": [{"crisis": "2008 GFC", "in_sample": True}]}
    return LD._with_scope(r, geography, sector) if scoped else r


def _diagnostic(*rows):
    return {"results": list(rows), "scope": LD.overall_scope(list(rows)), "best_indicator": rows[0]["indicator"], "best_separation": 0.4, "summary": "s"}


CASES = {
    "eu": (_diagnostic(_indicator("ESI", "EU27_2020"), _indicator("OECD_CLI", "EA20")), "aggregate", ["EU27_2020", "EA20"], []),
    "sector_m": (_diagnostic(_indicator("NewsSentiment", None, "M")), "sector", [], ["M"]),
    "other_sector": (_diagnostic(_indicator("NewsSentiment", None, "C")), "sector", [], ["C"]),
    "mixed": (_diagnostic(_indicator("ESI", "EU27_2020"), _indicator("NewsSentiment", None, "M")), "mixed", ["EU27_2020"], ["M"]),
    "missing": (_diagnostic(_indicator("ESI", None), _indicator("OECD_CLI", "EA20")), None, ["EA20"], []),
    "no_record": (_diagnostic(_indicator("ESI", scoped=False)), None, [], []),
}


@pytest.mark.parametrize("case", CASES)
def test_4_the_scope_in_the_words_is_the_scope_of_the_result(world, monkeypatch, case):  # noqa: F811
    r, level, areas, sectors = CASES[case]
    monkeypatch.setattr("kairos.core.leading_diagnostic.diagnose_leading", lambda news_sector="M", **kw: copy.deepcopy(r))
    b = world.ask(Q1)
    sc = b["coverage"]["scopes"]["leading_diagnostic"]
    assert (sc["aggregation_level"], sc["geographies"], sc["sectors"]) == (level, areas, sectors)
    part = section(b, "Διάγνωση πρόδρομων δεικτών")
    named = set(re.findall(r"κλάδο\w*\s+([A-S])\b", part))
    assert named == set(sectors), part
    assert ("ΕΕ-27" in part) == ("EU27_2020" in areas) and ("ευρωζώνη" in part) == ("EA20" in areas)
    if level == "aggregate":
        assert "όχι για κλάδο" in part and "2001-01 έως 2026-10, 300 μήνες" in part
    if level is None:
        assert "δεν δηλώνει για όλους τους δείκτες" in part and "χωρίς δηλωμένο πεδίο" in part
    component = next(x for x in b["coverage"]["components"] if x["workflow"] == "leading_diagnostic")
    assert component["sectors"] == sectors
    # never in the list of workflows that ran on a reference sector
    assumed = next(ln for ln in b["text"].split("\n") if ln.startswith("Τρέχουν για έναν κλάδο κάθε φορά"))
    assert "πρόδρομων" not in assumed and not (b["qa"] or {}).get("coverage_conflicts")


def test_4_a_text_with_another_scope_than_the_result_is_a_conflict(world, monkeypatch):  # noqa: F811
    b = world.ask(Q1)
    c, text = b["coverage"], b["text"]
    bad = lambda t: " | ".join(COV.narrative_conflicts(c, t))  # noqa: E731
    assert bad(text) == ""
    assert "sector M" in bad(text.replace("(ευρωζώνη), όχι για κλάδο", "(ευρωζώνη), στον κλάδο M"))
    assert "the area ΕΕ-27" in bad(text.replace("σύνολα χωρών (ευρωζώνη)", "σύνολα χωρών (ΕΕ-27)"))
    assert "does not give the scope of OECD_CLI" in bad(text.replace("(ευρωζώνη, 2001-01 έως 2026-10, 310 μήνες)", ""))
    # the recorded answer: an aggregate in the list of what ran on the reference sector
    assert "ran on a reference sector" in bad(text.replace("Τρέχουν για έναν κλάδο κάθε φορά: ", "Τρέχουν για έναν κλάδο κάθε φορά: διάγνωση πρόδρομων δεικτών, "))
    m = copy.deepcopy(CASES["sector_m"][0])
    monkeypatch.setattr("kairos.core.leading_diagnostic.diagnose_leading", lambda news_sector="M", **kw: m)
    b = world.ask(Q1)
    assert "the area ΕΕ-27" in " | ".join(COV.narrative_conflicts(b["coverage"], b["text"].replace("(κλάδος M, ", "(ΕΕ-27, ")))


def test_4_the_single_question_reports_no_sector_for_an_aggregate(world):  # noqa: F811
    world.llm.route_to = "leading_diagnostic"
    b = world.ask("Ποιοι πρόδρομοι δείκτες προηγούνται των κρίσεων;")
    assert b["skill_id"] == "leading_diagnostic" and b["sector"] is None and b["coverage"]["analyzed_sectors"] == [] and status(b) == ("complete", "sound")
    assert "όχι για κλάδο" in b["text"]


def test_4_a_sector_that_the_indicators_do_not_have_is_declared(world):  # noqa: F811
    world.llm.route_to = "leading_diagnostic"
    b = world.ask("Διάγνωση πρόδρομων δεικτών για τον κλάδο C.")
    r = items(b)["leading_diagnostic [sector]"]
    assert r["reason_code"] == "UNSUPPORTED_METHOD" and not r["blocks_completion"] and "όχι τον κλάδο C" in r["reason"]
    assert status(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits") and "C" not in b["coverage"]["analyzed_sectors"]


def test_4_the_real_diagnostic_takes_the_area_from_the_series_and_never_assumes_one(monkeypatch):
    idx = pd.date_range("2000-01-31", "2024-12-31", freq="ME")
    series = pd.Series(range(len(idx)), index=idx, dtype=float).mod(17)

    def fetched(area):
        s = series.copy()
        return LI._covers(s, area) if area else s
    monkeypatch.setattr(LD, "LEADING_FETCHERS", {"OECD_CLI": lambda *a, **k: fetched("G7"), "ESI": lambda *a, **k: fetched(None)}, raising=False)
    monkeypatch.setattr(LI, "LEADING_FETCHERS", {"OECD_CLI": lambda *a, **k: fetched("G7"), "ESI": lambda *a, **k: fetched(None)}, raising=False)
    monkeypatch.setattr("kairos.core.news_aggregator.fetch_news_signal", lambda sector: fetched(None) if sector == "C" else None)
    r = LD.diagnose_leading(news_sector="C")
    scope = {x["indicator"]: x.get("scope") for x in r["results"] if x["usable"]}
    assert scope["OECD_CLI"]["geography"] == "G7" and scope["OECD_CLI"]["aggregation_level"] == "aggregate" and scope["OECD_CLI"]["months"] == 300
    assert scope["ESI"]["geography"] is None and scope["ESI"]["aggregation_level"] is None and scope["NewsSentiment"]["sector"] == "C"
    assert r["scope"] == {"aggregation_level": None, "geographies": ["G7"], "sectors": ["C"]}
    assert not any(x["usable"] for x in LD.diagnose_leading(news_sector=None)["results"] if x["indicator"] == "NewsSentiment")


def test_4_no_value_of_a_series_changes_when_its_area_is_written_on_it():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2020-01-31", periods=3, freq="ME"))
    out = LI._covers(s.copy(), "EA20")
    assert out.equals(s) and out.attrs == {"geography": "EA20"}
    plain, marked = LD.evaluate_indicator("ESI", _long()), LD.evaluate_indicator("ESI", LI._covers(_long(), "EA20"))
    assert plain == marked


def _long():
    idx = pd.date_range("2000-01-31", "2024-12-31", freq="ME")
    return pd.Series(range(len(idx)), index=idx, dtype=float).mod(13)


# ------------------------------------------------------------------ 5. the narrative and the structured result
def _numbers(text):
    return {x.replace(".", "").replace(",", ".") if "," in x else x for x in re.findall(r"-?\d+(?:[.,]\d+)*", text)}


@BOTH
def test_5_every_output_of_the_plan_is_shown_or_named(world, question):  # noqa: F811
    b = world.ask(question)
    rows = plan(b)
    assert {o for outs in RP.STEP_OUTPUTS.values() for o, _, _ in outs} <= set(rows)
    for r in rows.values():
        assert set(r) == {"requested_output", "label", "kind", "required_capability", "supporting_workflow", "executed", "output_location", "result", "unmet_reason", "narrative_disclosed"}
        assert r["narrative_disclosed"] is True, r
        assert (r["unmet_reason"] is None) == r["executed"] and (r["output_location"] is not None) == r["executed"], r
        if not r["executed"]:
            assert r["unmet_reason"]["reason_code"] in COV.CODES and r["unmet_reason"]["reason"], r
    assert COV.violations({**b["coverage"], "request_plan": list(rows.values())}, b["router_critic"]["verdict"]) == []


def test_5_the_numbers_of_each_line_are_those_of_its_step():
    blocks = showcase_blocks()
    lines = dict(G.showcase_findings({"sector": "M", "blocks": blocks}))
    assert set(lines) == {o for outs in RP.STEP_OUTPUTS.values() for o, _, _ in outs}
    want = {"robustness_fmols": ("0,21", "0,33", "0,95", "Εσθονία"), "robustness_gmm": ("0,74", "0,03", "60"), "robustness_hansen": ("1200,5", "0,4", "0,1", "12,3"),
            "fixed_game_nash": ("(HOLD, HOLD)", "1,5", "0,2"), "source_contribution": ("GDELT 0,61", "ESI 0,17"), "walk_forward": ("0,21", "ασθενής γενίκευση"),
            "country_network": ("2 στατιστικά", "Γερμανία (2)", "0,88"), "mc3_intervals": ("88,7", "[82,0· 93,0]"), "quarterly_r2": ("0,18", "0,05", "0,52", "88")}
    for output, bits in want.items():
        assert all(x in lines[output] for x in bits), (output, lines[output])
    en = dict((o, t) for o, t in SH.findings(blocks) if o)
    assert set(en) == set(lines)
    for o in lines:                          # the two languages give the same numbers
        el_n, en_n = _numbers(lines[o]), {x.replace("+", "") for x in re.findall(r"-?\d+(?:\.\d+)?", en[o])}
        assert {float(x) for x in el_n} == {float(x) for x in en_n} or o in ("expanded_npv",), (o, lines[o], en[o])


def test_5_the_showcase_values_are_copied_and_no_result_is_changed():
    blocks = showcase_blocks()
    kept = copy.deepcopy(blocks)
    G.showcase({"sector": "M", "blocks": blocks})
    SH.findings(blocks)
    assert json.dumps(blocks, default=str) == json.dumps(kept, default=str)


@BOTH
def test_5_the_summary_by_sector_and_the_facts_are_those_of_the_results(world, question):  # noqa: F811
    b = world.ask(question)
    part = b["text"].split("## Συγκριτική σύνοψη ανά κλάδο\n", 1)[1].split("\n\n", 1)[0]
    rows = re.findall(r"^• κλάδος (\S+): (.*)$", part, re.M)
    assert sorted(s for s, _ in rows) == sorted(b["coverage"]["analyzed_sectors"])
    for s, text in rows:
        assert f"μέση πτώση {G.pct(b['cross_sector']['sectors'][[x['sector'] for x in b['cross_sector']['sectors']].index(s)]['resilience_level']['mean_drawdown'])}" in text, (s, text)
    facts = b["text"].split("## Δεδομένα, παράμετροι και είδος αποτελέσματος ανά ροή\n", 1)[1].split("\n\n## ", 1)[0]
    ran = [w for w in dict.fromkeys([*b["coverage"]["executed_workflows"], *b["coverage"]["also_covered"]]) if w != "showcase"]
    for w in ran:
        line = next(ln for ln in facts.split("\n") if ln.startswith(f"• {COV.label(w, True)}. "))
        assert all(f" {k}: " in line for k in ("Δεδομένα", "Παράμετροι", "Είδος", "Όρια")), line
        assert any(k in line for k in (WF.OBSERVED, WF.EXPLORATORY, WF.SCENARIO)), line
    assert "προσομοιωμένα μερίδια προμηθευτών" in facts and "4000 προσομοιώσεις" in facts and "200 επεισόδια" in facts


def test_5_the_two_sections_are_written_only_when_the_question_asks_for_them(world):  # noqa: F811
    b = world.ask(Q4)
    assert "## Συγκριτική σύνοψη ανά κλάδο" not in b["text"] and "## Δεδομένα, παράμετροι" not in b["text"]
    assert "reports" not in b["coverage"]


def test_5_the_same_question_in_english(world):  # noqa: F811
    b = world.ask(Q1_EN)
    assert status(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits") and all(r["narrative_disclosed"] for r in plan(b).values())
    assert "has one pure-strategy Nash equilibrium: (HOLD, HOLD) with payoff 1.5 for each player" in b["text"]
    assert b["text"].count("• Robustness check, ") == 4 and "## Comparative summary by sector" in b["text"] and "## Data, parameters and kind of result by workflow" in b["text"]
    assert "Supported, but not run: stress test." in b["text"] and "not a sector" in b["text"] and "unsupported" not in b["text"]


# ------------------------------------------------------------------ 6. an omission never passes as complete
@pytest.mark.parametrize("output,words", [("fixed_game_nash", "ισορροπία Nash του σταθερού παιγνίου"), ("robustness_hansen", "έλεγχος robustness, Hansen"), ("source_contribution", "συμβολή κάθε πηγής του nowcast")])
def test_6_an_output_that_was_computed_and_not_printed_makes_the_execution_incomplete(world, monkeypatch, output, words):  # noqa: F811
    """The bug itself, put back: the record keeps the result and the words lose it."""
    real = G.showcase
    monkeypatch.setattr(G, "showcase", lambda sh, skip=(): "\n".join(
        ln for ln in real(sh, skip).split("\n") if ln != dict(G.showcase_findings(sh, skip)).get(output)))
    b = world.ask(Q1)
    assert status(b) == ("incomplete_execution", "incomplete")
    r = items(b)[output]
    assert (r["type"], r["reason_code"], r["supported"], r["blocks_completion"]) == ("output", "EXECUTION_ERROR", True, True)
    assert plan(b)[output]["executed"] is True and plan(b)[output]["narrative_disclosed"] is False
    assert b["text"].startswith(f"{COV.OPEN_EL} Υπολογίστηκαν, αλλά δεν παρουσιάζονται στο κείμενο: {words}.")       # said in the words too, and why
    assert f"{COV.LOST_EL}\n• {words} (σφάλμα εκτέλεσης): υπολογίστηκε, αλλά το κείμενο της απάντησης δεν το παρουσιάζει." in b["text"]
    assert COV.violations(b["coverage"], b["router_critic"]["verdict"]) == [] and not (b["qa"] or {}).get("coverage_conflicts")


def test_6_a_result_in_an_unusual_shape_is_reported_and_breaks_nothing(world, monkeypatch):  # noqa: F811
    with_blocks(world, monkeypatch, robustness=robustness(vecm={"cointegration_vector": [1.0, 2.0], "variables": ["a", "b"]}))      # no adjustment speed
    b = world.ask(Q1)
    assert items(b)["robustness_vecm"]["reason_code"] == "EXECUTION_ERROR" and status(b) == ("incomplete_execution", "incomplete")
    assert "Υπολογίστηκαν, αλλά δεν παρουσιάζονται στο κείμενο: έλεγχος robustness, VECM." in b["text"]


def test_6_a_section_replaced_by_the_message_that_it_was_withheld_is_not_a_result(world):  # noqa: F811
    b = world.ask(Q1)
    c = {**b["coverage"], "request_plan": RP.build(Q1, *_parts(world, b))}
    text = b["text"].replace(section(b, "Θεσμική ανθεκτικότητα ανά κλάδο"), "The cross-sector narrative was withheld: it failed the automatic consistency checks.")
    assert "resilience_all" in [r["requested_output"] for r in RP.disclose(c, text)]


def _parts(world, b):  # noqa: F811
    parts = [{"skill_id": w, "state": {}} for w in b["coverage"]["executed_workflows"]]
    next(p for p in parts if p["skill_id"] == "showcase")["showcase"] = {"sector": "M", "blocks": showcase_blocks()}
    return parts, b["coverage"]


def test_6_a_step_that_returned_nothing_is_not_a_result(world, monkeypatch):  # noqa: F811
    with_blocks(world, monkeypatch, valuation={"note": "ran"}, resilience_walkforward={"folds": []})
    b = world.ask(Q1)
    r = items(b)
    assert r["valuation_npv"]["reason_code"] == r["resilience [walk_forward]"]["reason_code"] == "EXECUTION_ERROR" and status(b) == ("incomplete_execution", "incomplete")
    assert "ανθεκτικότητα εκτός δείγματος" in b["text"].split("\n")[0]


def test_6_a_record_that_claims_more_than_its_plan_breaks_the_rules(world):  # noqa: F811
    c = world.ask(Q1)["coverage"]
    assert COV.violations(c, "sound_with_disclosed_limits") == []
    hidden = copy.deepcopy(c)
    next(r for r in hidden["request_plan"] if r["requested_output"] == "fixed_game_nash")["narrative_disclosed"] = False
    assert "fixed_game_nash is neither shown nor listed as unmet" in COV.violations(hidden, "sound_with_disclosed_limits")
    silent = copy.deepcopy(c)
    silent["unmet_requests"] = [r for r in silent["unmet_requests"] if r["item"] != "user_game"]
    assert "user_game is neither shown nor listed as unmet" in COV.violations(silent, "sound_with_disclosed_limits")
    assert "sound, for complete_with_disclosed_limitations" in COV.violations(c, "sound")
    assert any("complete, with unmet requests" in x for x in COV.violations({**c, "coverage_status": "complete"}, "sound"))


def test_6_the_adaptation_stays_incomplete_for_what_it_names_and_cannot_run(world):  # noqa: F811
    b = world.ask(Q1_ADAPTED)
    assert status(b) == ("incomplete_execution", "incomplete")
    assert {k for k, r in items(b).items() if r["blocks_completion"]} == {"digital_twin", "twin_montecarlo", "dgp_benchmark"}
    first = b["text"].split("\n")[0]
    assert all(COV.label(w, True) in first for w in ("digital_twin", "twin_montecarlo", "dgp_benchmark"))


# ------------------------------------------------------------------ 7 and 8. what was right before stays right
def test_7_the_other_locked_questions_keep_their_answers(world):  # noqa: F811
    q2, q3, q4, q5 = (world.ask(q) for q in (Q2, Q3, Q4, Q5))
    assert [x["coverage"]["executed_workflows"] for x in (q2, q3, q4, q5)] == [["supply_chain_risk"], ["user_game"], ["resilience_all", "capital_labour"], ["user_game"]]
    assert status(q3) == status(q5) == ("complete", "sound") and "request_plan" not in q3["coverage"]
    # the four sectors: annual real investment, which exists for one sector at a time, is no longer in the list of missing methods
    assert q4["text"].startswith("Η εκτέλεση δεν ολοκληρώθηκε. Δεν εκτελέστηκαν ή απέτυχαν: ετήσιες πραγματικές επενδύσεις. "
                                 "Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: τυπικά σφάλματα HC3· "
                                 "έλεγχοι leave-one-out· έλεγχοι bootstrap του θεσμικού υποδείγματος")
    assert status(q2) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits")
    assert "Δεν υπάρχουν δεδομένα για: άμεση και upstream έκθεση από πίνακες εισροών–εκροών" in q2["text"] and "Το σενάριο δεν εφαρμόστηκε" in q2["text"]


@pytest.mark.parametrize("named,runs", [
    (["valuation_npv", "forecast_growth"], ["valuation_npv"]),                      # its text gives the growth: one run is enough
    (["supply_chain_risk", "crisis_nowcast"], ["supply_chain_risk", "crisis_nowcast"]), (["valuation_npv", "supply_chain_risk"], ["valuation_npv", "supply_chain_risk"]),
    (["showcase", "competition"], ["showcase"]), (["showcase", "bootstrap_mcs"], ["showcase", "bootstrap_mcs"])])
def test_8_a_workflow_stands_for_another_only_when_its_answer_reports_it(named, runs):
    assert WP.cover(named) == runs


def test_8_the_plan_reads_the_text_and_changes_nothing_in_it(world):  # noqa: F811
    b = world.ask(Q1)
    parts, c = _parts(world, b)
    c = {**c, "request_plan": RP.build(Q1, parts, c)}
    before = b["text"]
    RP.disclose(c, b["text"])
    assert b["text"] == before and BLOCKS == tuple(RP.STEP_OUTPUTS)


# ------------------------------------------------------------------ DECISION_REQUIRED: the fixed game inside the investment ranking
def _fixed(c):
    from kairos.agents.strategy import agent_game_theory
    return agent_game_theory({"nowcast": {"crisis_prob": {"X": c}}, "log": []})["game_theory"]


@pytest.mark.parametrize("crisis,eqs,used", [(0.2, 1, 0.2), (0.45, 1, -0.8), (0.501, 2, 2.0), (0.6, 2, 1.6), (0.66, 2, 1.36), (0.7, 1, 0.25), (0.9, 1, 1.0)])
def test_the_ranking_uses_the_first_equilibrium_of_the_list(crisis, eqs, used):
    """A characterization, not an endorsement: no document of the application says which of two equilibria the penalty should
    follow, so the behaviour was left as it is and written down (docs/integrated_request.md)."""
    from kairos.core.risk_scoring import nash_payoff
    gt = _fixed(crisis)
    assert len(gt["nash_equilibria"]) == eqs and nash_payoff(gt) == pytest.approx(used, abs=0.011)
    if eqs == 2:
        assert [n["profile"] for n in gt["nash_equilibria"]] == [("EXPAND", "EXIT"), ("EXIT", "EXPAND")] and gt["nash_equilibria"][1]["payoff"][0] == -1


def test_the_two_equilibria_give_the_two_ends_of_the_penalty():
    from kairos.core import risk_scoring as R
    from kairos.core.config import CFG
    df = pd.DataFrame({"country": ["A"], "npv": [100.0], "crisis_prob": [0.2], "VaR5": [0.0], "sc_risk": [0.0], "exp_growth": [0.01], "resilience": [50.0]})
    first, second = (R.score(df, R.DEFAULT_POSTURE, nash=x)["pen_nash"].iloc[0] for x in (1.6, -1.0))
    assert first == 0.0 and second == pytest.approx(CFG.nash_penalty_cap * 100.0)
