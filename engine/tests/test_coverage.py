"""The coverage contract and the automatic review that follows from it (core/coverage.py)."""
import pytest

from kairos.core import coverage as COV
from kairos.core import router
from live_questions import Q1, Q2, Q3, Q4
from test_live_question_regressions import FOUR, world  # noqa: F401  (fixture)

KEYS = {"requested_workflows", "executed_workflows", "not_executed", "requested_sectors", "analyzed_sectors", "excluded_sectors",
        "scenario_inputs", "applied_scenario_inputs", "unapplied_scenario_inputs", "coverage_status"}


def single(skill="forecast_growth", sectors=("M",), **extra):
    return {"skill_id": skill, "sectors_used": list(sectors), "state": {}, **extra}


# ------------------------------------------------------------------ every answer carries it
@pytest.mark.parametrize("q", [Q1, Q2, Q3, Q4, "Compare crisis resilience across all sectors", "Ποια είναι η πρόβλεψη ανάπτυξης;"])
def test_every_answer_and_every_clarification_carries_the_contract(world, q):  # noqa: F811
    world.llm.route_to = "forecast_growth"
    b = world.ask(q)
    assert KEYS <= set(b["coverage"]) and b["coverage"]["coverage_status"] in COV.STATUSES
    for m in b["coverage"]["not_executed"]:
        assert set(m) >= {"workflow", "reason", "reason_code", "kind"} and m["reason_code"] in COV.CODES and m["reason"]
        assert m["kind"] in ("unsupported", "skipped", "failed")          # the older field, for an interface that reads it
    for r in b["coverage"]["unmet_requests"]:
        assert r["reason_code"] in COV.CODES and r["reason"] and isinstance(r["blocks_completion"], bool)


def test_a_simple_question_that_was_answered_is_complete_and_its_text_is_untouched(world):  # noqa: F811
    world.llm.route_to = "forecast_growth"
    b = world.ask("What is the growth forecast in sector M?", explain=False)
    assert b["coverage"]["coverage_status"] == "complete" and b["router_critic"]["verdict"] == "sound"
    assert b["coverage"]["analyzed_sectors"] == ["M"] == b["coverage"]["requested_sectors"] and b["sector"] == "M"
    assert not b["text"].startswith(COV.DONE_EN) and "What did not run" not in b["text"]
    assert "not scientific validation" in b["router_critic"]["reasoning"]


# ------------------------------------------------------------------ sectors: requested against analysed
def test_a_second_sector_that_was_dropped_is_reported():
    c = COV.build("Compare growth in sectors M and J", single(), False)
    assert c["requested_sectors"] == ["M", "J"] and c["missing_sectors"] == ["J"] and c["coverage_status"] == "incomplete_execution"
    assert [(i["sector"], i["reason_code"]) for i in c["sector_issues"]] == [("J", "WORKFLOW_LIMIT")]
    assert c["suggested_question"] == "What is the growth forecast in sector J?"
    r = COV.review(c, {"verdict": "sound", "reasoning": "x"}, False)
    assert r["verdict"] == "incomplete" and "J" in r["reasoning"]


def test_an_analysed_sector_that_differs_from_the_request_is_never_sound():
    c = COV.build("Πρόβλεψη ανάπτυξης στον κλάδο D", single(), True)          # the historical D/M mismatch
    assert c["missing_sectors"] == ["D"] and c["added_sectors"] == ["M"]
    assert [(i["sector"], i["reason_code"]) for i in c["sector_issues"]] == [("D", "ROUTING_ERROR")]
    assert COV.review(c, {"verdict": "sound", "reasoning": ""}, True)["verdict"] == "incomplete"


def test_only_one_sector_when_the_question_forbids_it_is_a_routing_error():
    c = COV.build("Μην επιλέξεις μόνο τον κλάδο M.", single(), True)
    assert c["coverage_status"] == "incomplete_execution" and c["forbidden_only_sector"] == "M"
    assert c["sector_issues"][0]["reason_code"] == "ROUTING_ERROR" and "μόνο ένας κλάδος" in COV.opening(c, True)


def test_comparison_peers_that_were_added_are_visible_and_do_not_lower_the_status():
    c = COV.build("Spillovers in sector F", single("cross_sector", ("F", "M", "J", "K", "C")), False)
    assert c["added_sectors"] == ["M", "J", "K", "C"] and c["coverage_status"] == "complete"


def test_a_failed_sector_of_a_multi_sector_run_is_listed():
    ra = {"status": "partial", "completed_sectors": ["M"], "failed_sectors": [{"sector": "R-S", "reason": "no countries with data"}]}
    c = COV.build("resilience of R–S and M", single("resilience_all", ("R-S", "M"), resilience_all=ra), False)
    assert c["analyzed_sectors"] == ["M"] and c["missing_sectors"] == ["R-S"] and c["coverage_status"] == "incomplete_execution"
    assert ("resilience_all [R-S]", "MISSING_DATA") in [(m["workflow"], m["reason_code"]) for m in c["not_executed"]] and c["sector_issues"] == []


# ------------------------------------------------------------------ workflows
def test_a_workflow_that_returned_an_error_did_not_execute():
    c = COV.build("Convergence in sector M", single("convergence", convergence={"error": "fetch failed"}), False)
    assert c["executed_workflows"] == [] and c["analyzed_sectors"] == [] and c["coverage_status"] == "incomplete_execution"
    assert c["not_executed"][0]["reason_code"] == "EXECUTION_ERROR" and "fetch failed" in c["not_executed"][0]["reason"]
    assert COV.review(c, {"verdict": "sound", "reasoning": ""}, False)["verdict"] == "incomplete"


def test_a_showcase_step_without_a_result_is_not_counted_even_when_it_raised_nothing():
    growth = {"forecast": {"annual_growth": {"EST": 0.02, "GRC": -0.01}}}
    blocks = {"forecast": {"ok": True, "result": growth}, "valuation": {"ok": True, "result": {"note": "ran"}}, "governance": {"ok": True, "result": {"error": "WGI unavailable"}},
              "recovery": {"ok": False, "error": "timeout"}}
    c = COV.build("showcase on sector M", single("showcase", showcase={"sector": "M", "blocks": blocks}), False)
    codes = {m["workflow"]: m["reason_code"] for m in c["not_executed"]}
    assert codes == {"valuation_npv": "EXECUTION_ERROR", "governance": "MISSING_DATA", "recovery": "EXECUTION_ERROR"} and c["coverage_status"] == "incomplete_execution"


def test_a_workflow_asked_for_by_name_but_replaced_by_another_is_declared():
    c = COV.build("Run the digital twin for sector M", single("forecast_growth"), False)
    assert [m["workflow"] for m in c["not_executed"]] == ["digital_twin"] and c["coverage_status"] == "incomplete_execution"


def test_a_reroute_is_a_declared_substitution():
    c = COV.build("x in sector M", single(rerouted_from={"skill_id": "crisis_nowcast", "reasoning": "mismatch"}), False)
    assert c["substitutions"] == [{"from": "crisis_nowcast", "to": "forecast_growth", "reason": "mismatch"}]


def test_one_planned_workflow_that_crashes_does_not_stop_the_others(world, monkeypatch):  # noqa: F811
    from kairos.core import capital_labour as CL

    def boom(*a, **k):
        raise RuntimeError("secret=hunter2 /srv/private")
    monkeypatch.setattr(CL, "run_capital_labour", boom)
    b = world.ask(Q4)
    c = b["coverage"]
    assert c["executed_workflows"] == ["resilience_all", "variable_analysis"] and c["coverage_status"] == "incomplete_execution"
    failed = next(m for m in c["not_executed"] if m["workflow"] == "capital_labour")
    assert failed["reason_code"] == "EXECUTION_ERROR" and "RuntimeError" in failed["reason"] and b["router_critic"]["verdict"] == "incomplete"
    assert b["text"].startswith(COV.OPEN_EL) and "hunter2" not in str(b) and "/srv/" not in str(b)


# ------------------------------------------------------------------ the review
def test_a_model_can_lower_the_verdict_but_not_raise_it():
    ok = COV.build("growth in sector M", single(), False)
    assert COV.review(ok, {"verdict": "questionable", "reasoning": "wrong skill"}, False)["verdict"] == "questionable"
    bad = COV.build("growth in sectors M and J", single(), False)
    assert COV.review(bad, {"verdict": "sound", "reasoning": "perfect"}, False)["verdict"] == "incomplete"
    assert COV.review(ok, {"verdict": "not_evaluated", "reasoning": ""}, False)["basis"] == "deterministic_coverage"


# ------------------------------------------------------------------ the plan
def test_question_4_reports_both_measures_side_by_side_per_sector(world):  # noqa: F811
    b = world.ask(Q4)
    assert b["skill_id"] == "multi_workflow" and b["sectors"] == FOUR and b["sector"] is None
    cols, rows = b["table"]["columns"], b["table"]["rows"]
    assert [r[cols.index("sector")] for r in rows] == FOUR and {"mean_drawdown", "r2", "capital_growth", "employment_growth", "hours_growth"} <= set(cols)
    assert [s["workflow"] for s in b["sections"]] == ["resilience_all", "capital_labour", "variable_analysis"]
    assert "Επίπεδο ανθεκτικότητας" in b["text"] and "Ερμηνευτική ικανότητα" in b["text"]
    assert b["cross_sector"]["requested_sectors"] == FOUR and b["capital_labour"]["requested_sectors"] == FOUR
    assert b["qa"]["passed"] is True and {q["workflow"] for q in b["qa"]["components"]} == {"resilience_all", "capital_labour"}


def test_the_reference_sector_is_stated_when_the_showcase_had_to_run_on_one(world):  # noqa: F811
    b = world.ask(Q1)
    assert b["coverage"]["assumed_sectors"] == ["M"] and "κλάδο αναφοράς M" in b["text"].split("##")[0]
    assert world.ran.count(("showcase", "M")) == 1


def test_a_named_sector_replaces_the_reference_sector(world):  # noqa: F811
    b = world.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για τον κλάδο F.")
    assert ("showcase", "F") in world.ran and {s for _, s in world.ran if s} == {"F"} and b["coverage"]["assumed_sectors"] == []


def test_an_excluded_reference_sector_is_not_replaced_by_another_silent_choice(world):  # noqa: F811
    b = world.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για όλους τους κλάδους εκτός του M.")
    assert "showcase" not in world.workflows() and "M" not in {s for _, s in world.ran} and len({s for _, s in world.ran if s}) == 18
    sh = next(m for m in b["coverage"]["not_executed"] if m["workflow"] == "showcase")
    assert sh["reason_code"] == "CLARIFICATION_REQUIRED" and "δεν επιλέχθηκε άλλος" in sh["reason"]


def test_an_unsupported_code_in_a_plan_asks_and_runs_nothing(world):  # noqa: F811
    b = world.ask("Σύγκρινε ανθεκτικότητα και κοινές κινήσεις επενδύσεων και απασχόλησης στους κλάδους M και X99.")
    assert b["needs_clarification"] and "X99" in b["text"] and world.ran == []


def test_progress_of_a_plan_is_one_sequence(world):  # noqa: F811
    seen = []
    router.answer(Q4, quarter="2026Q4", on_progress=lambda i, n, name: seen.append((i, n, name)))
    assert {n for _, n, _ in seen} == {12} and [i for i, _, _ in seen] == sorted(i for i, _, _ in seen)
    assert seen[0][2].startswith("resilience_all: ") and seen[-1][2].startswith("variable_analysis: ")


def test_a_plans_resilience_results_can_be_discussed_afterwards(world):  # noqa: F811
    first = world.ask(Q4)
    n = len(world.ran)
    b = world.ask("Do not rerun the analysis. Using only the structured results above, discuss M and F.", session=first["session"])
    assert b["skill_id"] == "resilience_discussion" and len(world.ran) == n
    assert b["coverage"]["coverage_status"] in COV.FINISHED


# ------------------------------------------------------------------ scenario
def test_no_narrative_is_requested_when_the_scenario_was_not_applied(world):  # noqa: F811
    b = world.ask(Q2)
    assert "chat_explain" not in world.llm.chat_agents and b["qa"]["skipped"] == "scenario_not_applied"
    assert "κανένα αποτέλεσμα παρακάτω δεν δείχνει την επίδρασή της" in b["text"]


def test_an_unsupported_code_in_a_greek_question_is_answered_in_greek(world):
    b = world.ask("Σύγκρινε την ανθεκτικότητα στους κλάδους C10–C13, M και F")
    assert b["needs_clarification"] and b["text"].startswith("Δεν αντιστοιχίζεται") and "C10-C13" in b["text"].replace("–", "-")
    assert b["coverage"]["coverage_status"] == "clarification_required" and b["coverage"]["analyzed_sectors"] == []


@pytest.mark.parametrize("raw,leak", [
    ("HTTPSConnectionPool(host='internal.example.run.app', port=443): Max retries exceeded", "run.app"),
    ("403 GET https://storage.googleapis.com/some-bucket/state/x.json", "some-bucket"), ("no object gs://some-bucket/data/x.xlsx", "some-bucket"),
    ("[Errno 2] No such file: '/app/outputs/secret/model.pt'", "/app/outputs"), ("denied for runtime@project.iam.gserviceaccount.com", "gserviceaccount"),
])
def test_a_module_message_is_shown_without_addresses_paths_or_accounts(raw, leak):
    from kairos.core.coverage import public_message
    assert leak in raw and leak not in public_message(raw) and "[…]" in public_message(raw)


def test_an_ordinary_module_message_is_kept():
    from kairos.core.coverage import public_message
    for m in ("Eurostat quarterly data unavailable (need live fetch).", "within-R²/n = 0.2/23, and/or too few rows"):
        assert public_message(m) == m
