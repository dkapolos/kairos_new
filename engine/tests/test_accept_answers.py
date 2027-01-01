"""The acceptance checks must accept the specified behaviour and reject the recorded one."""
import copy
import json
import re

import pytest

import accept_answers as ACC
from test_investment_flow import flow  # noqa: F401  (fixture)
from test_live_question_regressions import AUTH, world  # noqa: F401  (fixture)


_ANSWERS: dict = {}
GREECE = "every workflow that has figures by country gives them for Greece"


@pytest.fixture
def answers(request):
    if not _ANSWERS:                             # asked once for the whole file; every test gets its own copy
        client = request.getfixturevalue("flow").client
        _ANSWERS.update({n: client.post("/ask", json={"question": q}, headers=AUTH).json() for n, q in ACC.QUESTIONS.items()})
    return copy.deepcopy(_ANSWERS)


def failed(name, body, **kw):
    return [c["check"] for c in ACC.check(name, body, **kw) if not c["passed"]]


def test_the_answers_of_this_version_pass(answers):
    # the stubbed workbook is not the licensed one, and the stubbed resilience has no row for Greece: checks on their values are exempt here
    data = {"4_four_sectors": {"mean drawdown and R² equal the validated values", "621 of 621 observed rows in each sector", "the estimates equal the validated values"},
            "1_general": {GREECE}, "1_general_adapted": {GREECE}, "5_one_sector_investment": {"the estimates equal the validated values"},
            "6_all_sectors_investment": {"the estimates equal the validated values"}}
    for n, b in answers.items():
        assert set(failed(n, b)) <= data.get(n, set()), (n, failed(n, b))


@pytest.mark.parametrize("name,edit,expect", [
    ("1_general", lambda b: b["coverage"].update(analyzed_sectors=["M"]), "not a silent analysis of M alone"),
    ("1_general", lambda b: b["coverage"].update(unapplied_scenario_inputs=[]), "+20% and +10% are declared as not applied"),
    ("1_general", lambda b: b["router_critic"].update(verdict="sound"), "the review follows from the status"),
    ("1_general", lambda b: b["coverage"].update(coverage_status="complete"), "the status follows from the unmet items"),
    ("1_general", lambda b: b["coverage"]["executed_workflows"].remove("resilience_all"), "showcase, resilience_all and capital_labour ran"),
    ("1_general", lambda b: b["coverage"]["executed_workflows"].remove("rl_evaluation"), "the other read-only workflows ran too"),
    ("1_general", lambda b: b["coverage"]["unmet_requests"][0].update(reason_code="OTHER"), "every unmet item has one reason code and a reason"),
    ("1_general", lambda b: b.update(text="Πλήρης κάλυψη. " + b["text"]), "the text opens with its status"),
    ("1_general", lambda b: b.update(text="\n".join(ln for ln in b["text"].split("\n") if "Ισορροπία Nash" not in ln)), "the Nash equilibrium is in the text, with its payoffs"),
    ("1_general", lambda b: b.update(text="\n".join(ln for ln in b["text"].split("\n") if "VECM" not in ln)), "every robustness check is in the text, or named with its reason"),
    ("1_general", lambda b: b.update(text=b["text"].replace("Υποστηρίζεται, αλλά δεν εκτελέστηκε: ", "Δεν εκτελέστηκαν τα παρακάτω μη υποστηριζόμενα αιτήματα: ")),
     "the scenario is not called unsupported"),
    ("1_general", lambda b: b.update(text=b["text"].replace("όχι για κλάδο", "στον κλάδο M")), "the leading indicators keep their own scope"),
    ("1_general", lambda b: b["coverage"]["request_plan"][0].update(narrative_disclosed=False), "every requested output is shown or named"),
    ("1_general_adapted", lambda b: b["coverage"].update(coverage_status="complete_with_disclosed_limitations"), "the status is incomplete_execution"),
    ("2_supply_chain", lambda b: b["coverage"].update(data_limitations=[]), "the simulated supplier shares are declared"),
    ("3_custom_game", lambda b: b["coverage"].update(executed_workflows=["competition"]), "only the user's game ran"),
    ("2_supply_chain", lambda b: b.update(skill_id="variable_analysis"), "supply_chain_risk ran and nothing replaced it"),
    ("2_supply_chain", lambda b: b["coverage"].update(countries=[]), "the country of the question is Greece and every workflow is accounted for"),
    ("2_supply_chain", lambda b: b["coverage"]["countries"][0].update(with_result=[], without_result=["supply_chain_risk"]),
     GREECE),
    ("2_supply_chain", lambda b: b.update(routed_to="Explicit supply-chain question"), "the routing line is in the language of the answer"),
    ("4_four_sectors", lambda b: b["capital_labour"]["comparison"]["correlation"].update(reported_in_text=True), "no rank correlation is stated for four sectors"),
    ("3_custom_game", lambda b: b["coverage"].update(analyzed_sectors=["N"]), "no analysis of sector N or any other"),
    ("3_custom_game", lambda b: b["user_game"].update(pure_nash_equilibria=[["N", "N"]]), "pure equilibria (I,I) and (N,N)"),
    ("3_custom_game", lambda b: b.update(text=b["text"] + " DEFENSIVE EXIT"), "the fixed game and its policy do not appear"),
    ("4_four_sectors", lambda b: b["coverage"].update(executed_workflows=["resilience_all", "capital_labour"]), "resilience_all, capital_labour and variable_analysis ran"),
    ("4_four_sectors", lambda b: b["coverage"]["unmet_requests"].append({"item": "investment_flows", "reason_code": "WORKFLOW_LIMIT", "reason": "x", "supported": True, "blocks_completion": True}),
     "nothing else is missing"),
    ("4_four_sectors", lambda b: b["coverage"].update(request_plan=[r for r in b["coverage"]["request_plan"] if not re.search(r"investment_.*\[(?!C10)", r["requested_output"])]),
     "every sector and pair has a result of its own"),
    ("4_four_sectors", lambda b: b["investment_flows"].update(completed_sectors=["C10-C12"], status="partial"), "the structured result covers the same sectors"),
    ("4_four_sectors", lambda b: b["sections"][-1].update(text="\n".join(ln for ln in b["sections"][-1]["text"].split("\n") if not ln.startswith("• κλάδος M "))), "the text holds the numbers of the results"),
    ("4_four_sectors", lambda b: next(r for r in b["coverage"]["request_plan"] if r["requested_output"] == "investment_hours [M]")["result"].pop("units"), "every result says its variables, period, observations, method and units"),
    ("6_all_sectors_investment", lambda b: b["coverage"].update(analyzed_sectors=["A"]), "capital_labour and variable_analysis ran, on all sectors"),
    ("6_all_sectors_investment", lambda b: b.update(table={"columns": ["eu_trend"], "rows": []}), "no common trend and no correlation of levels in national currencies"),
    ("5_one_sector_investment", lambda b: b["coverage"].update(executed_workflows=["capital_labour"]), "capital_labour and variable_analysis ran, on sector F"),
    ("5_one_sector_investment", lambda b: b["coverage"].update(not_executed=[{"workflow": "investment_flows", "reason_code": "UNSUPPORTED_METHOD"}]), "nothing is called unsupported, limited or left out"),
    ("5_one_sector_investment", lambda b: b["coverage"]["request_plan"][-1].update(result=None), "every sector and pair has a result of its own"),
    ("5_one_sector_investment", lambda b: b["sections"][-1].update(text=re.sub(r"(ρυθμών μεταβολής) -?[\d,]+", r"\1 0,5", b["sections"][-1]["text"])), "the text holds the numbers of the results"),
    ("4_four_sectors", lambda b: b["coverage"].update(not_executed=[]), "HC3, leave-one-out and bootstrap are declared as unavailable"),
    ("4_four_sectors", lambda b: b.update(note="https://x-abc.a.run.app"), "no internal address, account or key in the answer"),
])
def test_each_recorded_behaviour_is_rejected(answers, name, edit, expect):
    b = copy.deepcopy(answers[name])
    edit(b)
    assert expect in failed(name, b)


def test_the_required_questions_are_these(capsys):
    """Adding or removing one changes what a release needs. It is a decision, so it changes this list too."""
    required = ["1_general", "1_general_adapted", "2_supply_chain", "3_custom_game", "4_four_sectors", "5_one_sector_investment", "6_all_sectors_investment"]
    assert list(ACC.QUESTIONS) == list(ACC.CHECKS) == required and ACC.main(["--list"]) == 0 and json.loads(capsys.readouterr().out) == required


def test_an_answer_without_the_contract_is_rejected_and_identifiers_are_compared(answers):
    old = {k: v for k, v in answers["3_custom_game"].items() if k not in ("coverage", "provenance")}
    assert failed("3_custom_game", old) == ["the answer carries coverage and provenance"]
    assert set(failed("3_custom_game", answers["3_custom_game"], job_id="j", revision="r", commit="c" * 40)) == {
        "the answer names the job that produced it", "answered by the expected revision", "built from the expected commit"}


def test_a_run_writes_evidence_once_and_never_the_key(world, monkeypatch, tmp_path, capsys):  # noqa: F811
    def call(url, payload=None, timeout=60):
        path = url.removeprefix("http://svc")
        r = world.client.post(path, json=payload, headers=AUTH) if payload is not None else world.client.get(path, headers=AUTH)
        return r.json()
    monkeypatch.setattr(ACC, "_call", call)
    monkeypatch.setenv("KAIROS_API_KEY", "test-key-never-stored")
    out = tmp_path / "evidence"
    args = ["http://svc", "--out", str(out), "--only", "3_custom_game", "--poll", "0.05"]
    assert ACC.main(args) == 0
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    run = m["runs"][0]
    assert [r["id"] for r in m["runs"]] == ["3_custom_game"] and all(c["passed"] for c in run["checks"])
    assert m["all_passed"] and run["job_id"] and run["sha256"]["3_custom_game_answer.json"]
    table = (out / "coverage.md").read_text(encoding="utf-8")
    assert "| 3_custom_game | user_game | user_game | complete | sound |" in table
    assert "test-key-never-stored" not in "".join(p.read_text(encoding="utf-8") for p in out.iterdir()) + capsys.readouterr().out
    with pytest.raises(SystemExit):
        ACC.main(args)                          # the folder is not empty: evidence is never overwritten
