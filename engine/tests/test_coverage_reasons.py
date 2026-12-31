"""Why something was not executed, and what follows from it: the reason codes, the five statuses, the review and the words.

Everything heavy is stubbed (the ``world`` fixture): no network, no hosted model, no production job, no licensed data."""
import re

import pytest

from kairos.core import coverage as COV
from kairos.core import router
from kairos.core import workflow_plan as WP
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4
from test_live_question_regressions import world  # noqa: F401  (fixture)

# question 4 without its one supported quantity that did not run: only methods the application does not have are left
Q4_CAPITAL = Q4.replace("πραγματικών επενδύσεων, απασχόλησης", "κεφαλαίου, απασχόλησης")
DONE = "Ολοκληρώθηκε η υποστηριζόμενη ανάλυση. Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: "


def codes(b):
    return {r["item"]: r["reason_code"] for r in b["coverage"]["unmet_requests"] if r["type"] != "country"}


def outcome(b):
    return b["coverage"]["coverage_status"], (b["router_critic"] or {}).get("verdict")


# ------------------------------------------------------------------ the four recorded questions
def test_a_general_request_runs_every_read_only_workflow_and_declares_the_rest(world):  # noqa: F811
    b = world.ask(Q1)
    ran = b["coverage"]["executed_workflows"]
    assert ran == [*WP.COMBINABLE, *WP.GENERAL] and set(ran) == world.workflows()
    assert outcome(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits")
    # the first words say that the supported part finished; the scenario and the preset stress test are never called "unsupported"
    assert b["text"].startswith(COV.DONE_EL + "\n") and "μη υποστηριζόμεν" not in b["text"].split("##")[0]
    applied = next(ln for ln in b["text"].split("\n") if ln.startswith("Το σενάριο δεν εφαρμόστηκε"))
    assert "+20% για 12 μήνες" in applied and "+10%" in applied and "Υποστηρίζεται, αλλά δεν εκτελέστηκε: σενάριο πίεσης." in b["text"]
    c = codes(b)
    assert c["imported_input_cost"] == c["energy_price"] == c["stress_test"] == "UNAPPLIED_SCENARIO"
    assert c["digital_twin"] == c["twin_montecarlo"] == c["news"] == "SIDE_EFFECT_BLOCKED"
    assert c["dgp_benchmark"] == c["dgp_novelty"] == "WORKFLOW_LIMIT" and c["startup_scaleup"] == c["user_game"] == "CLARIFICATION_REQUIRED"
    assert not set(c.values()) & {"ROUTING_ERROR", "EXECUTION_ERROR"}
    assert "NEWS_WRITE" not in world.workflows(), "the full recommendation must not add to the news store inside a plan"


def test_supported_workflows_named_one_by_one_and_not_run_leave_the_execution_incomplete(world):  # noqa: F811
    b = world.ask(Q1_ADAPTED)                       # names the twin, its Monte Carlo and MC-1
    assert outcome(b) == ("incomplete_execution", "incomplete") and b["text"].startswith(COV.OPEN_EL)
    assert {r["item"] for r in b["coverage"]["unmet_requests"] if r["blocks_completion"]} == {"digital_twin", "twin_montecarlo", "dgp_benchmark"}


def test_the_supply_chain_question_never_becomes_variable_analysis(world):  # noqa: F811
    world.llm.route_to = "variable_analysis"
    b = world.ask(Q2)
    assert world.ran == [("supply_chain_risk", "C10-C12")] and outcome(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits")
    assert codes(b) == {"upstream_exposure": "MISSING_DATA", "cost_transmission_channels": "UNSUPPORTED_METHOD", "adaptation_options": "UNSUPPORTED_METHOD",
                        "subsector_comparison": "MISSING_DATA", "imported_input_cost": "UNAPPLIED_SCENARIO"}
    assert "chat_explain" not in world.llm.chat_agents and b["coverage"]["data_limitations"][0]["input"] == "supplier_shares"
    assert "## Περιορισμοί δεδομένων\n• Τα μερίδια προμηθευτών" in b["text"]


def test_the_users_game_is_complete_on_its_own(world):  # noqa: F811
    b = world.ask(Q3)
    assert outcome(b) == ("complete", "sound") and b["coverage"]["unmet_requests"] == [] and world.ran == []
    assert b["coverage"]["requested_workflows"] == b["coverage"]["executed_workflows"] == ["user_game"] and b["coverage"]["analyzed_sectors"] == []


def test_question_4_runs_both_workflows_and_lists_the_methods_it_does_not_have(world):  # noqa: F811
    b, plain = world.ask(Q4), world.ask(Q4_CAPITAL)
    assert b["coverage"]["executed_workflows"] == plain["coverage"]["executed_workflows"] == ["resilience_all", "capital_labour"]
    assert outcome(plain) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits") and plain["text"].startswith(DONE + "τυπικά σφάλματα HC3")
    assert codes(plain) == dict.fromkeys(("hc3_standard_errors", "leave_one_out", "bootstrap_checks"), "UNSUPPORTED_METHOD")
    assert codes(b) == {**codes(plain), "investment_flows": "WORKFLOW_LIMIT"}
    for text in (b["text"], plain["text"]):
        assert "• έλεγχοι leave-one-out (μη υποστηριζόμενη μέθοδος): εκτός των λειτουργιών της τρέχουσας εφαρμογής." in text


# ------------------------------------------------------------------ annual real investment: one sector at a time, so a comparison is a limit
Q4_EN = "Compare the descriptive co-movement of real investment, employment and hours worked in sectors C10-C12, R-S, M and F."


def investment(b):
    """The item in the three places that hold it: the list of what did not run, the unmet requests and the request plan."""
    c = b["coverage"]
    return (next(m for m in c["not_executed"] if m["workflow"] == "investment_flows"), next(r for r in c["unmet_requests"] if r["item"] == "investment_flows"),
            next(r for r in c["request_plan"] if r["requested_output"] == "investment_flows"))


@pytest.mark.parametrize("q,line,parts", [
    (Q4, "• ετήσιες πραγματικές επενδύσεις (όριο της ροής): ",
     ("υποστηρίζεται για έναν κλάδο κάθε φορά", "η σύγκριση των 4 κλάδων που ζητήθηκε δεν ολοκληρώθηκε στην ίδια υποβολή", "μεταβλητών δεν εκτελέστηκε ως υποκατάστατο", "πραγματικό απόθεμα κεφαλαίου")),
    (Q4_EN, "• annual real investment (limit of the workflow): ",
     ("supported for one sector at a time", "the comparison of the 4 sectors asked for was not completed in the same request", "was not run as a substitute", "real capital stock"))], ids=("el", "en"))
def test_investment_across_sectors_is_a_limit_of_the_request_and_not_a_missing_method(world, q, line, parts):  # noqa: F811
    b = world.ask(q)
    gone, unmet, row = investment(b)
    assert gone["reason_code"] == unmet["reason_code"] == row["unmet_reason"]["reason_code"] == "WORKFLOW_LIMIT"
    assert gone["reason"] == unmet["reason"] == row["unmet_reason"]["reason"] and all(p in gone["reason"] for p in parts)
    assert gone["supported"] and unmet["supported"] and (gone["kind"], unmet["type"], row["kind"], row["required_capability"]) == ("skipped", "workflow", "result", "variable_analysis")
    assert f"{line}{gone['reason']}." in b["text"].split("\n") and row["narrative_disclosed"] is True
    for s in re.split(r"(?<=[.;!?])\s+|\n+", b["text"]):               # no sentence calls it unsupported
        assert not (gone["label"] in s and re.search(r"μη υποστηριζόμεν|δεν υποστηρίζ|unsupported|not supported", s)), s
    assert COV.narrative_conflicts(b["coverage"], b["text"]) == [] and COV.violations(b["coverage"], b["router_critic"]["verdict"]) == []


def test_investment_across_sectors_is_never_reported_as_run(world):  # noqa: F811
    b = world.ask(Q4)
    c, row = b["coverage"], investment(b)[2]
    assert world.workflows() == {"resilience_all", "capital_labour"} == set(c["executed_workflows"]) and "variable_analysis" not in c["also_covered"]
    assert (row["executed"], row["supporting_workflow"], row["output_location"], row["result"]) == (False, None, None, None)
    # the answer without that word in the question has the same numbers: nothing was computed for it, and nothing stands in for it
    plain = world.ask(Q4_CAPITAL)
    assert b["table"] == plain["table"] and [s["text"] for s in b["sections"]] == [s["text"] for s in plain["sections"]]
    assert "the text says that investment_flows ran" in COV.narrative_conflicts(c, b["text"] + "\nΟι ετήσιες πραγματικές επενδύσεις υπολογίστηκαν για κάθε κλάδο.")


def test_a_supported_quantity_that_did_not_run_leaves_the_execution_incomplete_by_the_existing_rule(world):  # noqa: F811
    """The rule of a one-sector workflow asked for several sectors (test_the_other_sectors_of_a_one_sector_workflow_are_named). The status
    follows from the item; the rule itself did not change, and nothing else blocks."""
    b = world.ask(Q4)
    assert outcome(b) == ("incomplete_execution", "incomplete") and [r["item"] for r in b["coverage"]["unmet_requests"] if r["blocks_completion"]] == ["investment_flows"]
    assert b["text"].startswith("Η εκτέλεση δεν ολοκληρώθηκε. Δεν εκτελέστηκαν ή απέτυχαν: ετήσιες πραγματικές επενδύσεις. "
                                "Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: τυπικά σφάλματα HC3· έλεγχοι leave-one-out· ")


def test_in_a_general_request_the_showcases_own_variable_analysis_is_not_denied(world):  # noqa: F811
    b = world.ask("Εκτέλεσε όλα τα διαθέσιμα workflows και τις κοινές κινήσεις πραγματικών επενδύσεων και απασχόλησης.")
    gone = investment(b)[0]
    assert "variable_analysis" in b["coverage"]["also_covered"] and gone["reason_code"] == "WORKFLOW_LIMIT" and "υποκατάστατο" not in gone["reason"]


def test_only_the_comparison_of_sectors_changed_its_reason():
    """The table of reasons is the one before this change, and so is the answer about a single sector."""
    assert {k: v[0] for k, v in COV.REASONS.items()} == {
        "digital_twin": "SIDE_EFFECT_BLOCKED", "twin_montecarlo": "SIDE_EFFECT_BLOCKED", "news": "SIDE_EFFECT_BLOCKED", "stress_test": "UNAPPLIED_SCENARIO",
        "dgp_benchmark": "WORKFLOW_LIMIT", "dgp_novelty": "WORKFLOW_LIMIT", "user_game": "CLARIFICATION_REQUIRED", "startup_scaleup": "CLARIFICATION_REQUIRED",
        "hc3_standard_errors": "UNSUPPORTED_METHOD", "leave_one_out": "UNSUPPORTED_METHOD", "bootstrap_checks": "UNSUPPORTED_METHOD",
        "upstream_exposure": "MISSING_DATA", "cost_transmission_channels": "UNSUPPORTED_METHOD", "adaptation_options": "UNSUPPORTED_METHOD",
        "investment_flows": "UNSUPPORTED_METHOD", "model_confidence_set": "WORKFLOW_LIMIT", "subsector_comparison": "MISSING_DATA"}


def test_one_sector_keeps_the_answer_it_had(world):  # noqa: F811
    b = world.ask("Πώς κινήθηκαν οι πραγματικές επενδύσεις και η απασχόληση στον κλάδο F;")
    assert codes(b) == {"investment_flows": "UNSUPPORTED_METHOD"} and outcome(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits")


def test_the_three_combinable_workflows_named_together_all_run(world):  # noqa: F811
    b = world.ask("Τρέξε resilience για όλους τους κλάδους, τις κοινές κινήσεις κεφαλαίου και εργασίας και το showcase.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "capital_labour", "showcase"]
    assert b["coverage"]["assumed_sectors"] == ["M"] and "κλάδο αναφοράς M" in b["text"]


# ------------------------------------------------------------------ failures are failures
def test_a_supported_workflow_that_fails_makes_the_execution_incomplete(world, monkeypatch):  # noqa: F811
    def boom(*a, **k):
        raise ValueError("bad matrix at /srv/x")
    monkeypatch.setattr("kairos.core.bootstrap_mcs.bootstrap_resilience_ci", boom)
    b = world.ask(Q1)
    assert outcome(b) == ("incomplete_execution", "incomplete") and codes(b)["bootstrap_mcs"] == "EXECUTION_ERROR"
    assert b["text"].startswith("Η εκτέλεση δεν ολοκληρώθηκε. Δεν εκτελέστηκαν ή απέτυχαν: διαστήματα bootstrap (MC-3).")
    assert "ValueError" in b["text"] and "/srv/" not in str(b) and DONE not in b["text"]
    assert "full_recommendation" in b["coverage"]["executed_workflows"], "one failure does not stop the others"


def test_a_supported_workflow_without_its_data_is_missing_data_and_incomplete(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr("kairos.core.leading_diagnostic.diagnose_leading",
                        lambda **k: {"results": [{"indicator": "ESI", "usable": False, "note": "not available"}], "summary": "none"})
    b = world.ask(Q1)
    assert codes(b)["leading_diagnostic"] == "MISSING_DATA" and outcome(b) == ("incomplete_execution", "incomplete")
    assert next(m for m in b["coverage"]["not_executed"] if m["workflow"] == "leading_diagnostic")["supported"] is True


@pytest.mark.parametrize("message,raised,code", [
    ("Eurostat quarterly data unavailable (need live fetch).", False, "MISSING_DATA"), ("too few merged cells", False, "MISSING_DATA"),
    ("no countries with data", False, "MISSING_DATA"), ("need >=2 countries with enough overlapping years", False, "MISSING_DATA"),
    ("WGI fetch failed", False, "EXECUTION_ERROR"), ("GMM failed: singular matrix", False, "EXECUTION_ERROR"), ("data unavailable", True, "EXECUTION_ERROR"),
])
def test_a_modules_message_is_read_as_missing_data_or_as_a_failure(message, raised, code):
    assert COV.error_code(message, raised) == code


def test_half_of_mc3_without_a_result_is_reported():
    part = {"skill_id": "bootstrap_mcs", "sectors_used": ["M"], "state": {},
            "bootstrap_mcs": {"ci": {"by_voc": {"MME": {"mean": 1}}}, "mcs": {"error": "not enough forecast points for MCS"}}}
    c = COV.build("Bootstrap intervals and Model Confidence Set (MC-3) for sector M", part, False)
    assert c["executed_workflows"] == ["bootstrap_mcs"] and c["coverage_status"] == "incomplete_execution"
    assert [(m["workflow"], m["reason_code"]) for m in c["not_executed"]] == [("model_confidence_set", "MISSING_DATA")]


# ------------------------------------------------------------------ combinations: none is dropped in silence
def test_two_single_sector_workflows_both_run(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr("kairos.core.convergence.convergence_test", lambda s: world.ran.append(("convergence", s)) or {"verdict": "x"})
    monkeypatch.setattr("kairos.core.governance_resilience.governance_resilience", lambda s: world.ran.append(("governance", s)) or {"r2_governance_index": 0.3})
    b = world.ask("Δώσε τον έλεγχο σύγκλισης και τη διακυβέρνηση για τον κλάδο F", explain=False)
    assert world.ran == [("convergence", "F"), ("governance", "F")] and b["coverage"]["executed_workflows"] == ["convergence", "governance"]
    assert outcome(b) == ("complete", "sound")


def test_a_workflow_that_cannot_join_an_answer_is_named_and_not_replaced(world):  # noqa: F811
    b = world.ask("Τρέξε το ψηφιακό δίδυμο και την πρόβλεψη ανάπτυξης για τον κλάδο M")
    assert world.ran == [("forecast_growth", "M")] and codes(b) == {"digital_twin": "SIDE_EFFECT_BLOCKED"}
    assert outcome(b) == ("incomplete_execution", "incomplete") and "ψηφιακό δίδυμο" in b["text"].split("\n")[0]


def test_the_other_sectors_of_a_one_sector_workflow_are_named(world):  # noqa: F811
    b = world.ask("Τρέξε το showcase και το MC-3 για τους κλάδους F και M")
    assert {s for _, s in world.ran} == {"F"} and outcome(b) == ("incomplete_execution", "incomplete")
    assert {r["reason_code"] for r in b["coverage"]["unmet_requests"] if r["blocks_completion"]} == {"WORKFLOW_LIMIT"}


@pytest.mark.parametrize("q,skill", [
    ("Run the digital twin for sector M", "digital_twin"), ("Υπολόγισε τα διαστήματα bootstrap (MC-3) για τον κλάδο F", "bootstrap_mcs"),
    ("Ποια είναι η ταχύτητα ανάκαμψης στον κλάδο C;", "recovery"), ("Show the growth forecast and the NPV for sector M", "valuation_npv"),
    ("Run the crisis transmission analysis for sector C", "institutions"),
])
def test_a_workflow_named_in_the_question_is_not_left_to_a_models_guess(world, q, skill):  # noqa: F811
    world.llm.route_to = "showcase"
    d = router.route(q)
    assert (d["skill_id"], d["source"], d["locked"]) == (skill, "rule", True) and "router" not in world.llm.json_agents


@pytest.mark.parametrize("q", ["Where should I expand my company given NPV and governance?", "I have a dairy business in Greece. What is the NPV of a new plant?",
                               "Which country is best for a software startup?"])
def test_advice_for_a_business_keeps_its_own_route(world, q):  # noqa: F811
    assert router.route(q)["source"] != "rule" and WP.make_plan(q) is None


# ------------------------------------------------------------------ nothing supported, or not enough said
@pytest.mark.parametrize("q", ["Υπολόγισε HC3 τυπικά σφάλματα για το θεσμικό υπόδειγμα στον κλάδο M", "Κάνε έλεγχο leave-one-out στον κλάδο F",
                               "What is the impact of a 10% increase in energy prices on sector C?", "Τι θα συμβεί στον κλάδο F αν μειωθεί η ζήτηση κατά 5%;",
                               "Τρέξε stress test με αύξηση των τιμών ενέργειας κατά 10% για τον κλάδο M"])
def test_an_unsupported_main_request_runs_nothing_and_says_what_it_needs(world, q):  # noqa: F811
    world.llm.route_to = "variable_analysis"
    b = world.ask(q)
    assert world.ran == [] and outcome(b) == ("unsupported_request", "unsupported") and b["skill_id"] == "unsupported_request"
    assert b["table"] is None and b["chart"] is None and b["verdict"] is None and not world.llm.chat_agents
    greek = b["coverage"]["language"] == "el"
    assert ("Χρειάζεται:" if greek else "It needs:") in b["text"] and ("υποκατάστατο αριθμητικό" if greek else "no substitute number") in b["text"]
    asked = set(re.findall(r"\d+", q)) | {"3", "2008", "2"}           # HC3, MC-3 and 2008 are names, 2x2 a label
    assert set(re.findall(r"\d+", b["text"])) <= asked, "a number appears that the question did not give"


@pytest.mark.parametrize("q", ["Growth forecast for sector M if energy prices rise by 10%", "Compute the regression of VA_Q on COMP with HC3 errors in sector M",
                               "Πόσο ανθεκτικός είναι ο κλάδος M με HC3 σφάλματα;", Q1, Q2, Q3, Q4])
def test_a_supported_question_with_an_unsupported_part_is_not_refused(world, q):  # noqa: F811
    assert WP.main_request_unsupported(q) is None


@pytest.mark.parametrize("q", ["Κάνε μια ανάλυση", "Δώσε σύγκλιση και διακυβέρνηση", "Τρέξε το stress test", "Ποια είναι η πρόβλεψη ανάπτυξης;"])
def test_a_vague_request_is_a_question_back_and_never_sector_m(world, q):  # noqa: F811
    world.llm.route_to = "forecast_growth"
    b = world.ask(q)
    assert b["needs_clarification"] and b["coverage"]["coverage_status"] == "clarification_required" and world.ran == []
    assert {r["reason_code"] for r in b["coverage"]["unmet_requests"]} <= {"CLARIFICATION_REQUIRED"}


def test_a_plan_that_waited_for_its_sector_runs_whole_after_the_answer(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr("kairos.core.convergence.convergence_test", lambda s: world.ran.append(("convergence", s)) or {"verdict": "x"})
    monkeypatch.setattr("kairos.core.governance_resilience.governance_resilience", lambda s: world.ran.append(("governance", s)) or {"r2_governance_index": 0.3})
    first = world.ask("Δώσε σύγκλιση και διακυβέρνηση")
    b = world.ask("κλάδος F", session=first["session"], explain=False)
    assert world.ran == [("convergence", "F"), ("governance", "F")] and outcome(b) == ("complete", "sound")


def test_an_answer_that_names_no_sector_is_never_replaced_by_a_default(world):  # noqa: F811
    world.llm.route_to = "forecast_growth"
    b = world.ask("Ποια είναι η πρόβλεψη ανάπτυξης;")
    for _ in range(5):
        b = world.ask("ξψζ", session=b["session"])
        assert b["needs_clarification"] and world.ran == []


# ------------------------------------------------------------------ the review cannot be talked into "sound"
def test_a_contract_that_calls_itself_complete_is_checked_against_its_own_items():
    part = {"skill_id": "forecast_growth", "sectors_used": ["M"], "state": {}}
    c = COV.build("Compare growth in sectors M and J", part, False)
    for claimed in COV.FINISHED:
        r = COV.review({**c, "coverage_status": claimed}, {"verdict": "sound", "reasoning": "all good"}, False)
        assert r["verdict"] == "incomplete" and r["coverage_status"] == "incomplete_execution"
    done = COV.build("Growth forecast in sector M", part, False)
    r = COV.review({**done, "coverage_status": "incomplete_execution"}, {"verdict": "sound", "reasoning": ""}, False)
    assert r["verdict"] == "incomplete", "a status that reports a problem is never raised"


def test_each_status_has_one_verdict():
    part = {"skill_id": "forecast_growth", "sectors_used": ["M"], "state": {}}
    seen = {}
    for q, res in (("Growth forecast in sector M", part), ("Growth forecast in sector M if energy prices rise by 10%", part), ("Compare growth in sectors M and J", part),
                   ("HC3 errors in sector M", {"skill_id": COV.UNSUPPORTED, "state": {}}), ("Growth forecast", {"skill_id": "clarify", "needs_clarification": True, "intended_skill": "forecast_growth"})):
        c = COV.build(q, res, False)
        seen[c["coverage_status"]] = COV.review(c, {"verdict": "sound", "reasoning": ""}, False)["verdict"]
    assert seen == {"complete": "sound", "complete_with_disclosed_limitations": "sound_with_disclosed_limits", "incomplete_execution": "incomplete",
                    "unsupported_request": "unsupported", "clarification_required": "not_evaluated"} and set(seen) == set(COV.STATUSES)


# ------------------------------------------------------------------ the words against the record
def test_the_words_of_every_answer_agree_with_its_record(world):  # noqa: F811
    for q in (Q1, Q1_ADAPTED, Q2, Q3, Q4):
        b = world.ask(q)
        assert COV.narrative_conflicts(b["coverage"], b["text"]) == [] and not (b["qa"] or {}).get("coverage_conflicts"), q[:40]


@pytest.mark.parametrize("edit,expect", [
    (lambda t: t.replace("• κοινές κινήσεις κεφαλαίου και εργασίας\n", ""), "what ran differs"),
    (lambda t: t.replace("## Τι εκτελέστηκε\n", "## Τι εκτελέστηκε\n• ψηφιακό δίδυμο\n"), "what ran differs"),
    (lambda t: re.sub(r"• έλεγχοι leave-one-out[^\n]*\n", "", t), "what did not run differs"),
    (lambda t: t.replace(DONE, "Πλήρης κάλυψη. " + DONE), "claims full coverage"),
    (lambda t: t.replace(DONE, "Η εκτέλεση δεν ολοκληρώθηκε. "), "says the execution is incomplete"),
    (lambda t: t.split("\n", 1)[1], "does not say that something was not met"),
    (lambda t: t + "\nΟι έλεγχοι leave-one-out εκτελέστηκαν για κάθε χώρα.", "leave_one_out ran"),
])
def test_a_text_that_says_something_else_is_caught(world, edit, expect):  # noqa: F811
    b = world.ask(Q4_CAPITAL)
    wrong = edit(b["text"])
    assert wrong != b["text"] and any(expect in x for x in COV.narrative_conflicts(b["coverage"], wrong))


def test_a_record_that_was_changed_is_caught_too(world):  # noqa: F811
    b = world.ask(Q4)
    c = {**b["coverage"], "executed_workflows": ["resilience_all"]}
    assert "the list of what ran differs from executed_workflows" in COV.narrative_conflicts(c, b["text"])


def test_a_model_narrative_that_claims_an_unexecuted_workflow_is_withheld(world, monkeypatch):  # noqa: F811
    chat = type(world.llm).chat

    def lie(self, system, user, temperature=0.2, agent="unknown", **kw):
        return "Εκτελέστηκε και το ψηφιακό δίδυμο, με θετικό αποτέλεσμα." if agent == "chat_explain" else chat(self, system, user, temperature, agent, **kw)
    monkeypatch.setattr(type(world.llm), "chat", lie)
    b = world.ask("Τρέξε το ψηφιακό δίδυμο και την πρόβλεψη ανάπτυξης για τον κλάδο M")
    assert "θετικό αποτέλεσμα" not in b["text"] and b["qa"]["withheld"] and b["qa"]["coverage_conflicts"] == ["the text says that digital_twin ran"]
    assert outcome(b) == ("incomplete_execution", "incomplete") and COV.narrative_conflicts(b["coverage"], b["text"]) == []


# ------------------------------------------------------------------ the next question
@pytest.mark.parametrize("wf", sorted(COV._ASK))
def test_every_suggested_question_is_one_the_application_answers_in_full(world, monkeypatch, wf):  # noqa: F811
    monkeypatch.setattr("kairos.core.convergence.convergence_test", lambda s: {"verdict": "x"})
    monkeypatch.setattr("kairos.core.governance_resilience.governance_resilience", lambda s: {"r2_governance_index": 0.3})
    for template in COV._ASK[wf]:
        for sector in ("M", "C10-C12"):
            text = template.format(s=sector)
            d = router.route(text)
            assert (d["skill_id"], d["source"]) == (wf, "rule"), text
            b = world.ask(text, explain=False)
            assert outcome(b) == ("complete", "sound") and b["coverage"]["analyzed_sectors"] == [sector], text


def test_a_suggestion_is_offered_and_never_asked_in_the_users_place(world):  # noqa: F811
    b = world.ask(Q4)
    assert b["coverage"]["suggested_question"] in b["text"] and "bootstrap_mcs" not in world.workflows()
    assert world.ask(Q3)["coverage"]["suggested_question"] is None


# ------------------------------------------------------------------ the Greek text of the added workflows copies the results
def test_the_added_greek_texts_carry_the_numbers_of_the_results(world):  # noqa: F811
    t = {s["workflow"]: s["text"] for s in world.ask(Q1)["sections"]}
    assert "CME 1,4, MME 1,0, DME 3,6" in t["institutions"] and "όχι αιτιακό" in t["institutions"]
    assert "MADDPG -3,914 ± 0,007" in t["rl_evaluation"] and "μέσα στον θόρυβο" in t["rl_evaluation"]
    assert "OECD_CLI 0,62, προηγείται" in t["leading_diagnostic"] and "Χωρίς αρκετά στοιχεία: NewsSentiment" in t["leading_diagnostic"]
    assert "MME 66,5 [33,3· 84,4]" in t["bootstrap_mcs"] and "μένουν στο σύνολο ar1, αποκλείονται mean, naive" in t["bootstrap_mcs"]
    assert "Γερμανία: CE-NPV 625,7 εκατ. €" in t["full_recommendation"] and "Δεν περνά το όριο κινδύνου: Ελλάδα" in t["full_recommendation"]
    assert "skill_translate" not in world.llm.chat_agents and "chat_explain" not in world.llm.chat_agents


def test_without_a_shock_of_the_users_own_the_preset_stress_test_runs_and_is_named_as_a_preset(world):  # noqa: F811
    b = world.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για τον κλάδο F.")
    assert "stress_test" in b["coverage"]["executed_workflows"] and "stress_test" not in codes(b)
    t = next(s["text"] for s in b["sections"] if s["workflow"] == "stress_test")
    assert t.startswith("Προκαθορισμένο σενάριο πίεσης «ήπια κρίση» στον κλάδο F") and "σταθερές της εφαρμογής" in t
