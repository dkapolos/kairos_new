"""Scenario inputs, requested workflows, and the routing order (core/scenario.py, core/workflow_plan.py, router.route)."""
import pytest

from kairos.core import router, scenario as SC, workflow_plan as WP
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4


def ins(q):
    return [(i["parameter"], i["value"], i["duration_months"]) for i in SC.parse(q)]


@pytest.mark.parametrize("q,expected", [
    (Q1, [("imported_input_cost", 20.0, 12), ("energy_price", 10.0, None)]), (Q2, [("imported_input_cost", 20.0, 12)]), (Q3, []), (Q4, []),
    ("What if energy prices rise by 10% in sector M?", [("energy_price", 10.0, None)]),
    ("Υποθετικό σενάριο: μείωση της ζήτησης κατά 5,5% για 2 τρίμηνα", [("demand", -5.5, 6)]),
    ("Suppose tariffs increase by 25% for 1 year", [("tariff", 25.0, 12)]),
    ("Growth was 5% in sector M", []), ("the 95% confidence interval of the scenario", []),
])
def test_scenario_inputs_are_read_as_numbers_with_a_parameter(q, expected):
    assert ins(q) == expected


def test_no_chat_workflow_accepts_a_user_shock_so_every_input_is_unapplied_with_a_reason():
    applied, un = SC.split(SC.parse(Q1), ["resilience_all", "stress_test", "supply_chain_risk", "showcase"], True)
    assert applied == [] and len(un) == 2 and all(u["reason"] for u in un)


def test_an_input_counts_as_applied_only_when_a_workflow_that_ran_accepts_it(monkeypatch):
    monkeypatch.setitem(SC.ACCEPTS, "stress_test", frozenset({"energy_price"}))
    items = SC.parse(Q1)
    a, u = SC.split(items, ["stress_test"], False)
    assert [i["parameter"] for i in a] == ["energy_price"] and [i["parameter"] for i in u] == ["imported_input_cost"]
    assert SC.split(items, ["showcase"], False)[0] == []


def test_masking_a_scenario_keeps_every_other_character_in_place():
    q = "Ανάλυσε τον κλάδο M αν αυξηθούν οι τιμές ενέργειας κατά 10% φέτος"
    m = SC.mask(q)
    assert len(m) == len(q) and "ενέργειας" not in m and "κλάδο M" in m and "φέτος" in m


# ------------------------------------------------------------------ what is requested
def test_the_two_questions_that_need_more_than_one_workflow_get_a_plan():
    for q in (Q1, Q1_ADAPTED):
        p = WP.make_plan(q)
        assert p["mode"] == "all" and p["run"] == ["resilience_all", "capital_labour", "showcase", "institutions", "leading_diagnostic", "rl_evaluation",
                                                   "bootstrap_mcs", "full_recommendation"]
    p = WP.make_plan(Q4)
    assert p["mode"] == "combined" and p["run"] == ["resilience_all", "capital_labour", "variable_analysis"]
    assert WP.make_plan(Q2) is None and WP.make_plan(Q3) is None


def test_a_showcase_is_not_all_workflows():
    assert WP.make_plan("Show me the full framework showcase on sector M") is None
    assert WP.requested_workflows("Show me the full framework showcase on sector M") == ["showcase"]


def test_side_effects_are_never_planned():
    for q in (Q1, Q1_ADAPTED, "Run all workflows", "τρέξε όλα τα workflows και ανανέωσε το ψηφιακό δίδυμο"):
        assert not set(WP.make_plan(q)["run"]) & set(WP.SIDE_EFFECTS)


@pytest.mark.parametrize("q", ["Where should I invest in IT services?", "Is there a crisis signal in manufacturing?", "Show me a full analysis of sector M",
                               "Compare crisis resilience across all sectors", "How does automation affect crisis resilience in manufacturing?"])
def test_an_ordinary_question_gets_no_plan(q):
    assert WP.make_plan(q) is None


def test_a_prohibition_requests_nothing():
    q = "Δείξε την ανθεκτικότητα στον κλάδο M. Μην συναγάγεις αυτοματοποίηση ή υποκατάσταση εργασίας από κινήσεις επενδύσεων και απασχόλησης."
    assert not WP.wants_capital_labour(q) and WP.make_plan(q) is None


def test_checks_the_application_does_not_have_are_recognised():
    assert WP.unsupported_requests(Q4, ["resilience_all", "capital_labour"])[:3] == ["hc3_standard_errors", "leave_one_out", "bootstrap_checks"]
    assert WP.unsupported_requests(Q2) == ["upstream_exposure", "cost_transmission_channels", "adaptation_options"]
    assert WP.unsupported_requests("Bootstrap confidence intervals and Model Confidence Set for sector M") == []


# ------------------------------------------------------------------ routing order
@pytest.fixture
def variables(monkeypatch):
    from kairos.data import variables as V
    monkeypatch.setattr(V, "list_variables", lambda: {"national": ["VA_Q", "GO_Q", "II_Q", "COMP", "EMP", "H_EMP"], "capital": ["I_RD", "I_GFCF", "K_GFCF"]})


@pytest.mark.parametrize("q", [
    Q2, "What happens to C10–C12 after a supply chain disruption? Analyse intermediate inputs and output.",
    "Ανάλυσε την έκθεση της παραγωγής σε διαταραχή της εφοδιαστικής αλυσίδας στον κλάδο C",
    "Analyse the upstream exposure of output in sector C", "Ανάλυσε τη μετάδοση κόστους στην παραγωγή του κλάδου C",
])
def test_an_explicit_supply_chain_question_precedes_the_variable_rule(variables, q):
    d = router.route(q)
    assert d["skill_id"] == "supply_chain_risk" and d["source"] == "rule" and d["locked"]


@pytest.mark.parametrize("q", [
    "What is the correlation between intermediate inputs and value added in sector C?", "Ανάλυσε τη σχέση ενδιάμεσων εισροών και παραγωγής στον κλάδο C",
    "relationship between VA_Q and COMP in sector M", "Οικονομετρική ανάλυση: ελαστικότητα παραγωγής ως προς εισαγόμενες ενδιάμεσες εισροές, σοκ κόστους, κλάδος C",
    "Regression of GO_Q on II_Q with a supply chain shock dummy, relationship in sector C",
])
def test_control_cases_where_variable_analysis_is_right(variables, q):
    assert router.route(q)["skill_id"] == "variable_analysis"


def test_a_locked_decision_is_not_rerouted_on_a_models_opinion(no_network, monkeypatch, variables):
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: {"verdict": "questionable", "reasoning": "no"})
    monkeypatch.setattr(router, "run_skill", lambda sid, sector="M", quarter="", state=None: {"sector": sector, "ran": sid})
    r = router.answer(Q2, quarter="2026Q4")
    assert r["skill_id"] == "supply_chain_risk" and r["rerouted_from"] is None and r["router_critic"]["verdict"] == "sound_with_disclosed_limits"
    assert r["router_critic"]["skill_choice_review"] == {"verdict": "questionable", "reasoning": "no"}        # kept on record


def test_business_location_advice_is_not_captured_by_the_supply_chain_rule():
    assert not WP.is_supply_chain_request("Where should I expand my company given supply chain risk in sector C?")


@pytest.mark.parametrize("q,param,value", [
    ("Ποια είναι η επίδραση μιας αύξησης 20% στις τιμές εισαγόμενων εισροών στον κλάδο C;", "imported_input_cost", 20.0),
    ("Ποιες είναι οι συνέπειες από μια πτώση 5% στη ζήτηση για τον κλάδο F;", "demand", -5.0),
    ("What is the impact of a 10% increase in energy prices on sector C?", "energy_price", 10.0),
])
def test_an_effect_question_states_a_shock_too(q, param, value):
    assert [(i["parameter"], i["value"]) for i in SC.parse(q)] == [(param, value)]


@pytest.mark.parametrize("q", ["Ποια είναι η επίδραση των θεσμών στην πτώση 5% που καταγράφηκε στον κλάδο M;",
                               "What was the impact of the 2009 crisis, when output fell 5%, on sector M?"])
def test_a_reported_figure_is_not_a_shock(q):
    assert SC.parse(q) == []
