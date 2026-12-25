"""The acceptance checks must accept the specified behaviour and reject the recorded one."""
import copy
import json

import pytest

import accept_answers as ACC
from test_live_question_regressions import AUTH, world  # noqa: F401  (fixture)


_ANSWERS: dict = {}


@pytest.fixture
def answers(request):
    if not _ANSWERS:                             # asked once for the whole file; every test gets its own copy
        client = request.getfixturevalue("world").client
        _ANSWERS.update({n: client.post("/ask", json={"question": q}, headers=AUTH).json() for n, q in ACC.QUESTIONS.items()})
    return copy.deepcopy(_ANSWERS)


def failed(name, body, **kw):
    return [c["check"] for c in ACC.check(name, body, **kw) if not c["passed"]]


def test_the_answers_of_this_version_pass(answers):
    # the stubbed workbook is not the licensed one and the stubbed showcase is empty, so the checks on their values are exempt here
    data = {"4_four_sectors": {"mean drawdown and R² equal the validated values", "621 of 621 observed rows in each sector"},
            "1_general": {"every workflow that ran gives figures for Greece"}, "1_general_adapted": {"every workflow that ran gives figures for Greece"}}
    for n, b in answers.items():
        assert set(failed(n, b)) <= data.get(n, set()), (n, failed(n, b))


@pytest.mark.parametrize("name,edit,expect", [
    ("1_general", lambda b: b["coverage"].update(analyzed_sectors=["M"]), "not a silent analysis of M alone"),
    ("1_general", lambda b: b["coverage"].update(unapplied_scenario_inputs=[]), "+20% and +10% are declared as not applied"),
    ("1_general", lambda b: b["router_critic"].update(verdict="sound"), "coverage is partial and the review is not 'sound'"),
    ("2_supply_chain", lambda b: b.update(skill_id="variable_analysis"), "supply_chain_risk ran and nothing replaced it"),
    ("2_supply_chain", lambda b: b["coverage"].update(countries=[]), "the country of the question is Greece and every workflow is accounted for"),
    ("2_supply_chain", lambda b: b["coverage"]["countries"][0].update(with_result=[], without_result=["supply_chain_risk"]),
     "every workflow that ran gives figures for Greece"),
    ("2_supply_chain", lambda b: b.update(routed_to="Explicit supply-chain question"), "the routing line is in the language of the answer"),
    ("4_four_sectors", lambda b: b["capital_labour"]["comparison"]["correlation"].update(reported_in_text=True), "no rank correlation is stated for four sectors"),
    ("3_custom_game", lambda b: b["coverage"].update(analyzed_sectors=["N"]), "no analysis of sector N or any other"),
    ("3_custom_game", lambda b: b["user_game"].update(pure_nash_equilibria=[["N", "N"]]), "pure equilibria (I,I) and (N,N)"),
    ("3_custom_game", lambda b: b.update(text=b["text"] + " DEFENSIVE EXIT"), "the fixed game and its policy do not appear"),
    ("4_four_sectors", lambda b: b["coverage"].update(not_executed=[]), "HC3, leave-one-out and bootstrap are declared as unavailable"),
    ("4_four_sectors", lambda b: b.update(note="https://x-abc.a.run.app"), "no internal address, account or key in the answer"),
])
def test_each_recorded_behaviour_is_rejected(answers, name, edit, expect):
    b = copy.deepcopy(answers[name])
    edit(b)
    assert expect in failed(name, b)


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
    assert m["all_passed"] and run["job_id"] and run["sha256"]["3_custom_game_answer.json"]
    assert "test-key-never-stored" not in "".join(p.read_text(encoding="utf-8") for p in out.iterdir()) + capsys.readouterr().out
    with pytest.raises(SystemExit):
        ACC.main(args)                          # the folder is not empty: evidence is never overwritten
