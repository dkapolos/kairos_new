"""The outputs of a user's own 2x2 game: where the payoffs come from, Pareto efficiency, names, units, decimals, words and coverage.

``Q5`` is the documented American Airlines and United Airlines example. The other games are synthetic: they test the rules
of the algorithm and describe nothing real."""
import copy
import hashlib
import itertools
import json
import re
import time
from fractions import Fraction as F
from pathlib import Path

import pytest

from kairos.core import coverage as COV
from kairos.core import game_context as CTX
from kairos.core import user_game as G
from live_questions import Q3, Q5
from test_live_question_regressions import world  # noqa: F401  (fixture)
from test_user_game import game

EL = "Οι αποδοχές είναι εκτιμήσεις οικονομετρικού υποδείγματος, όχι απευθείας παρατηρημένα κέρδη."
EN = "Model-based estimated payoffs, not directly observed profits."
Q5_EN = """Solve this 2x2 game with the deterministic user_game workflow.
The row player is American Airlines and the column player is United Airlines, on direct flights between Chicago and Los Angeles, Q3 1985.
Large = 64 thousand passengers per quarter
Small = 48 thousand passengers per quarter
The payoffs are the profits of each airline in million US dollars per quarter. They are model-based estimated payoffs from Perloff (2006), not observed profits.
(Large, Large) = (4.1, 4.1), (Large, Small) = (5.1, 3.8), (Small, Large) = (3.8, 5.1), (Small, Small) = (4.6, 4.6)
Give the Nash equilibria, the Pareto-efficient outcomes, the largest sum of payoffs and a short interpretation."""
TABLE = " (A,A) = (1,2), (A,B) = (0,0), (B,A) = (0,0), (B,B) = (2,1)"
L, S = "Μεγάλη", "Μικρή"
LL, LS, SL, SS = f"({L},{L})", f"({L},{S})", f"({S},{L})", f"({S},{S})"
_WELFARE = re.compile(r"κοινωνικ\w+\s+βέλτιστ|βέλτιστ\w+\s+κοινωνικ|social(?:ly)?[\s_]+optim", re.I)
_FRACTION = re.compile(r"\d/\d")


@pytest.fixture(scope="module")
def q5():
    return G.solve_question(Q5)


# 1, 2 ------------------------------------------------------------- where the payoffs come from
def test_a_hypothetical_game_keeps_its_disclaimer():
    p = G.solve_question(Q3)["payoff_provenance"]
    assert (p["type"], p["declared"]) == ("hypothetical", True)
    assert "υποθετικές μονάδες της ερώτησης, όχι εμπειρικά εκτιμήματα" in G.text(G.solve_question(Q3), True)
    assert "hypothetical units of the question, not empirical estimates" in G.text(G.solve_question(Q3), False)


def test_a_model_based_game_is_never_called_hypothetical(q5):
    p = q5["payoff_provenance"]
    assert (p["type"], p["declared"], p["verified_by_kairos"]) == ("model_based_estimated", True, False)
    assert p["statement"] == {"el": EL, "en": EN} and p["sources"] == ["Perloff (2006)", "Brander και Zhang (1990)", "doi 10.2202/1935-5041.1005"]
    assert EL in G.text(q5, True) and EN in G.text(q5, False)
    assert not re.search(r"υποθετικ|hypothetical", G.text(q5, True) + G.text(q5, False) + json.dumps(G.to_json(q5), ensure_ascii=False), re.I)


@pytest.mark.parametrize("words,kind,declared", [
    ("Solve this game.", "hypothetical", False),
    ("The payoffs are hypothetical.", "hypothetical", True),
    ("The payoffs are hypothetical, not model-based estimates.", "hypothetical", True),
    ("Οι αποδοχές είναι υποθετικές μονάδες και όχι παρατηρημένα κέρδη.", "hypothetical", True),
    ("Μην παρουσιάσεις τις αποδοχές ως υποθετικές. Είναι εκτιμήσεις υποδείγματος από τη μελέτη Perloff (2006).", "model_based_estimated", True),
    ("The payoffs are estimated profits from Perloff (2006).", "model_based_estimated", True),
    ("The payoffs are observed profits in million euros per year. Source: annual reports.", "observed_monetary", True),
    ("Οι αποδοχές είναι παρατηρημένα κέρδη σε εκατομμύρια ευρώ ανά έτος. Πηγή: ετήσιες εκθέσεις.", "observed_monetary", True),
    ("The payoffs are hypothetical. They are model-based estimates.", None, True),
    ("Οι αποδοχές προέρχονται από εκτιμημένο υπόδειγμα των Brander και Zhang (1990).", "model_based_estimated", True),
    ("Οι αποδοχές είναι εκτιμώμενα κέρδη από τη μελέτη Perloff (2006).", "model_based_estimated", True),
    ("The payoffs come from a demand model, Perloff (2006).", "model_based_estimated", True),
    ("The payoffs are in Perloff (2006).", None, False),
])
def test_provenance_is_read_from_what_the_question_declares(words, kind, declared):
    s = G.solve_question(words + TABLE)
    assert (s["payoff_provenance"]["type"], s["payoff_provenance"]["declared"]) == (kind, declared)
    for el in (True, False):
        said = bool(re.search(r"υποθετικ|hypothetical", G.text(s, el), re.I))
        assert said == (kind == "hypothetical") or "No description" in G.text(s, el) or "κανένας χαρακτηρισμός" in G.text(s, el), G.text(s, el)


def test_an_estimate_without_a_source_is_neither_vouched_for_nor_called_hypothetical():
    t = G.text(G.solve_question("The payoffs are model-based estimates." + TABLE), False)
    assert "gives no source" in t and "not directly observed" not in t and "hypothetical" not in t


def test_a_source_line_ends_before_the_table_and_long_input_is_read_quickly():
    s = G.solve_question("The payoffs are observed profits in EUR. Source: Annual report 2020," + TABLE)
    assert s["payoff_provenance"]["sources"] == ["Annual report 2020"]
    t = time.perf_counter()
    G.solve_question("American Airlines " * 2000 + TABLE)
    assert time.perf_counter() - t < 2


def test_the_word_econometric_needs_an_econometric_or_empirical_basis_in_the_question():
    s = G.solve_question("Οι αποδοχές είναι εκτιμήσεις υποδείγματος από τον Perloff (2006)." + TABLE)
    assert "Οι αποδοχές είναι εκτιμήσεις υποδείγματος, όχι απευθείας παρατηρημένες τιμές." in G.text(s, True)


def test_structured_provenance_is_carried_and_an_unknown_type_is_refused():
    g = G.parse_game(Q5)
    assert G.solve(g)["payoff_provenance"] == g["context"]["payoff_provenance"]
    g["context"]["payoff_provenance"]["type"] = "real"
    with pytest.raises(ValueError, match="provenance"):
        G.solve(g)


# 3, 4, 5 ---------------------------------------------------------- the documented game
def test_the_locked_question_is_unchanged():
    assert hashlib.sha256((Q5 + "\n").encode()).hexdigest() == "68fd41f035412a622cb79ecf196dd041bf4b5b0175ee7d124fe9451485dc38e4"
    assert hashlib.sha256(Q5.encode()).hexdigest() == "251bea6d030c89fc33e612d16631e2e563ab60c2c3d5955d79eeca59eb533340"      # as it was sent


def test_the_american_united_matrix_is_read_exactly(q5):
    assert q5["payoff_matrix"] == {LL: [F(41, 10), F(41, 10)], LS: [F(51, 10), F(19, 5)], SL: [F(19, 5), F(51, 10)], SS: [F(23, 5), F(23, 5)]}
    assert q5["pure_nash_equilibria"] == [[L, L]] and q5["mixed_nash_equilibria"] == [] and q5["equilibrium_continua"] == []
    assert q5["dominant_strategies"] == {"row": {"strategy": L, "kind": "strict"}, "column": {"strategy": L, "kind": "strict"}}


def test_three_outcomes_are_pareto_efficient_and_the_equilibrium_is_dominated(q5):
    assert q5["pareto_efficient"] == [LS, SL, SS] and q5["pareto_dominated"] == {LL: [SS]}
    t = "\n".join(q5["interpretation"]["el"])
    assert f"Η μοναδική ισορροπία Nash σε καθαρές στρατηγικές είναι το {LL} (American Airlines 4,1, United Airlines 4,1)" in t
    assert f"Το {LL} είναι Pareto-dominated από το {SS}" in t and f"{LS}, {SL} και {SS}" in t
    assert "Μια ισορροπία Nash δεν είναι απαραίτητα Pareto-efficient." in t and f"Το {SS} δεν είναι ισορροπία" in t


# general rules, on synthetic games only
@pytest.mark.parametrize("name,a,efficient", [
    ("the largest sum is one of several efficient outcomes", (3, 3, 0, 5, 5, 0, 1, 1), ["(U,L)", "(U,R)", "(D,L)"]),
    ("a tie for one player and more for the other dominates", (2, 2, 2, 3, 0, 0, 1, 1), ["(U,R)"]),
    ("equal outcomes do not dominate each other", (2, 2, 2, 2, 0, 0, 1, 1), ["(U,L)", "(U,R)"]),
    ("all equal", (4,) * 8, ["(U,L)", "(U,R)", "(D,L)", "(D,R)"]),
    ("zero-sum: every outcome is efficient", (1, -1, -1, 1, -1, 1, 1, -1), ["(U,L)", "(U,R)", "(D,L)", "(D,R)"]),
])
def test_pareto_efficiency(name, a, efficient):
    assert G.solve(game(a))["pareto_efficient"] == efficient


def test_pareto_efficiency_against_its_definition_on_every_small_game():
    for a in itertools.product((0, 1, 2), repeat=8):
        if a[:4] > a[4:]:                         # the same game with its rows exchanged
            continue
        s = G.solve(game(a))
        pay = {k: tuple(v) for k, v in s["payoff_matrix"].items()}
        want = [x for x, (u, v) in pay.items() if not any(p >= u and q >= v and (p > u or q > v) for p, q in pay.values())]
        assert s["pareto_efficient"] == want and want, a
        assert set(s["max_joint_payoff"]["profiles"]) <= set(want), "the largest sum is always efficient, never the reverse"
        assert set(s["pareto_dominated"]) == set(pay) - set(want)


def test_an_efficient_outcome_need_not_have_the_largest_sum(q5):
    assert set(q5["pareto_efficient"]) > set(q5["max_joint_payoff"]["profiles"]) == {SS}


# 6 ---------------------------------------------------------------- the sum of payoffs is not welfare
def test_the_largest_sum_is_named_for_what_it_is(q5):
    top = q5["max_joint_payoff"]
    assert top["joint_payoff"] == F(46, 5) and top["includes"] == "profits_of_the_two_firms"
    assert top["excludes"] == ["consumer_surplus", "passenger_welfare", "external_effects", "general_social_welfare"]
    el, en = G.text(q5, True), G.text(q5, False)
    assert "μέγιστου αθροίσματος αποδοχών των δύο παικτών" in el and "maximises the sum of the two players’ payoffs" in en
    assert "Δεν περιλαμβάνει πλεόνασμα καταναλωτών, ευημερία των επιβατών, εξωτερικές επιπτώσεις ή τη γενική κοινωνική ευημερία." in el
    for sol in (q5, G.solve_question(Q3), G.solve(game((3, 3, 0, 5, 5, 0, 1, 1)))):
        assert not _WELFARE.search(G.text(sol, True) + G.text(sol, False) + json.dumps(G.to_json(sol), ensure_ascii=False))


# 7, 8 ------------------------------------------------------------- names, route, period, units, decimals
def test_names_route_period_and_units_are_carried_from_the_question(q5):
    j = G.to_json(q5)
    assert j["players"] == {"row": "American Airlines", "column": "United Airlines"} and j["route"] == "Σικάγο–Λος Άντζελες"
    assert j["period"] == {"quarter": "Q3 1985", "as_written": "τρίτο τρίμηνο 1985"} and j["payoff_unit"] == "εκατομμύρια δολάρια ΗΠΑ ανά τρίμηνο"
    assert j["labels"] == {L: "64 χιλιάδες επιβάτες ανά τρίμηνο", S: "48 χιλιάδες επιβάτες ανά τρίμηνο"}
    for piece in ("American Airlines", "United Airlines", "Σικάγο–Λος Άντζελες", "Q3 1985", *j["labels"].values(), j["payoff_unit"]):
        assert piece in G.text(q5, True)


def test_the_english_wording_is_read_too():
    s = G.solve_question(Q5_EN)
    assert (s["players"], s["route"], s["period"]["quarter"], s["payoff_unit"]) == (
        {"row": "American Airlines", "column": "United Airlines"}, "Chicago–Los Angeles", "Q3 1985", "million US dollars per quarter")
    assert s["pareto_efficient"] == ["(Large,Small)", "(Small,Large)", "(Small,Small)"] and EN in G.text(s, False) and "4.1" in G.text(s, False)


def test_what_is_not_declared_stays_empty_and_half_a_declaration_is_not_used():
    s = G.solve_question(Q3)
    assert (s["players"], s["route"], s["period"], s["payoff_unit"]) == (None, None, None, None)
    assert "Παίκτες:" not in G.text(s, True) and "η γραμμή" in G.text(s, True)
    assert G.solve_question("The row player is Airbus." + TABLE)["players"] is None
    assert G.solve_question("Q1 1990 or Q2 1991?" + TABLE)["period"] is None


def test_decimals_are_shown_as_they_were_given(q5):
    el, en, j = G.text(q5, True), G.text(q5, False), json.dumps(G.to_json(q5), ensure_ascii=False)
    for a in ("4,1", "4,6", "5,1", "3,8", "8,2", "8,9", "9,2"):
        assert a in el and a.replace(",", ".") in en and f'"{a.replace(",", ".")}"' in j
    assert not _FRACTION.search(re.sub(r"doi \S+", "", el + en)) and not _FRACTION.search(re.sub(r"doi [^\"]+", "", j))
    assert G.table(q5, True)[0] == {"American Airlines / United Airlines": L, L: "(4,1; 4,1)", S: "(5,1; 3,8)"}


def test_whole_number_games_keep_exact_fractions_and_an_endless_decimal_is_marked_as_rounded():
    assert "3/8" in G.text(G.solve_question(Q3), True)
    s = G.solve_question("payoffs (A,A) = (1.5, 2), (A,B) = (0.1, 0), (B,A) = (0, 0.7), (B,B) = (2.2, 1)")
    assert s["mixed_nash_equilibria"][0]["p_row_first"] == F(3, 23) and "≈0.1304" in G.text(s, False) and "≈0,1304" in G.text(s, True)
    assert G.to_json(s)["mixed_nash_equilibria"][0]["p_row_first"] == "3/23", "the record keeps the exact value"


@pytest.mark.parametrize("x,want", [(F(41, 10), "4.1"), (F(-3, 2), "-1.5"), (F(1, 80), "0.0125"), (F(300), "300"), (F(1, 3), None), (F(0), "0")])
def test_exact_decimals(x, want):
    assert G.decimal(x) == want


def test_strategy_definitions_on_one_line_end_where_the_next_one_starts():
    s = G.solve_question("U = launch now, D = do not launch. The payoffs are hypothetical." + TABLE.replace("A", "U").replace("B", "D"))
    assert s["labels"] == {"U": "launch now", "D": "do not launch"} and s["payoff_provenance"]["declared"] is True


# 9, 10, 11 -------------------------------------------------------- coverage
def answer_of(question, solution=None):
    r = {"skill_id": "user_game", "user_game": solution or G.solve_question(question), "state": {}, "sectors_used": []}
    c = COV.build(question, r, bool(re.search("[α-ω]", question)))
    return c, COV.review(c, {"verdict": "not_evaluated"}, c["language"] == "el")


def test_the_locked_question_is_complete_because_every_output_is_there():
    c, r = answer_of(Q5)
    assert c["outputs"]["requested"] == ["pure_nash_equilibria", "dominant_strategies", "mixed_nash_equilibria", "mixed_expected_payoffs", "pareto_efficient",
                                         "max_joint_payoff", "interpretation"]
    assert set(c["outputs"]["requested"]) <= set(c["outputs"]["delivered"]) and c["unmet_requests"] == []
    assert (c["coverage_status"], r["verdict"]) == ("complete", "sound") and COV.violations(c, r["verdict"]) == []


@pytest.mark.parametrize("field,item", [
    ("pareto_efficient", "pareto_efficient"), ("interpretation", "interpretation"), ("pure_nash_equilibria", "pure_nash_equilibria"),
    ("max_joint_payoff", "max_joint_payoff"), ("dominant_strategies", "dominant_strategies"),
])
def test_a_missing_supported_output_is_an_execution_defect(field, item):
    s = G.solve_question(Q5)
    del s[field]
    c, r = answer_of(Q5, s)
    (row,) = c["unmet_requests"]
    assert (row["item"], row["reason_code"], row["supported"], row["blocks_completion"], row["type"]) == (item, "EXECUTION_ERROR", True, True, "output")
    assert (c["coverage_status"], r["verdict"]) == ("incomplete_execution", "incomplete")
    assert COV.opening(c, True).startswith(COV.OPEN_EL) and CTX.OUTPUTS[item][0] in COV.opening(c, True)


def test_the_answer_of_30_december_would_now_be_incomplete():
    """That solver returned neither Pareto-efficient outcomes nor an interpretation, and called itself complete."""
    s = {k: v for k, v in G.solve_question(Q5).items() if k not in ("pareto_efficient", "pareto_dominated", "interpretation")}
    c, r = answer_of(Q5, s)
    assert {x["item"] for x in c["unmet_requests"]} == {"pareto_efficient", "interpretation"}
    assert (c["coverage_status"], r["verdict"]) == ("incomplete_execution", "incomplete")


@pytest.mark.parametrize("extra,item", [
    ("8. τη συσχετισμένη ισορροπία (correlated equilibrium).", "correlated_equilibrium"), ("8. το πλεόνασμα των καταναλωτών.", "welfare_analysis"),
    ("8. το κοινωνικά βέλτιστο αποτέλεσμα.", "welfare_analysis"), ("8. τη λύση αν το παίγνιο ήταν επαναλαμβανόμενο παίγνιο.", "repeated_game"),
    ("8. the Stackelberg outcome.", "sequential_game"),
])
def test_an_unsupported_method_is_disclosed_beside_a_finished_solution(extra, item):
    c, r = answer_of(f"{Q5}\n{extra}")
    (row,) = c["unmet_requests"]
    assert (row["item"], row["reason_code"], row["supported"], row["blocks_completion"]) == (item, "UNSUPPORTED_METHOD", False, False)
    assert (c["coverage_status"], r["verdict"]) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits")
    assert row["label"] in COV.opening(c, True) and row["label"] in COV.closing(c, True)


def test_an_unsupported_method_does_not_excuse_a_missing_supported_output():
    s = G.solve_question(Q5)
    del s["pareto_efficient"]
    c, r = answer_of(Q5 + "\n8. the correlated equilibrium.", s)
    assert (c["coverage_status"], r["verdict"]) == ("incomplete_execution", "incomplete") and len(c["unmet_requests"]) == 2


def test_a_method_the_question_rules_out_is_not_a_request():
    assert CTX.requested("Find the Nash equilibrium. Do not compute consumer surplus. Μην υπολογίσεις correlated equilibrium.") == (["pure_nash_equilibria", "mixed_nash_equilibria"], [])
    assert CTX.requested("Solve it.") == (list(CTX.OUTPUTS), []), "a question that names no output asks for all of them"


@pytest.mark.parametrize("edit,verdict,why", [
    (dict(unmet_requests=[{"item": "x", "reason_code": "UNSUPPORTED_METHOD", "supported": False, "explicit": True}]), "sound", "complete, with unmet requests"),
    (dict(coverage_status="complete_with_disclosed_limitations"), "sound", "sound, for complete_with_disclosed_limitations"),
    (dict(coverage_status="incomplete_execution"), "sound", "sound, for incomplete_execution"),
    (dict(coverage_status="incomplete_execution"), "sound_with_disclosed_limits", "sound_with_disclosed_limits, for incomplete_execution"),
    (dict(outputs={"requested": ["pareto_efficient"], "delivered": []}), "sound", "a requested output is neither delivered nor listed as unmet"),
])
def test_a_record_that_breaks_its_own_rules_is_named(edit, verdict, why):
    c, _ = answer_of(Q5)
    assert why in COV.violations({**c, **edit}, verdict)


def test_the_api_works_a_broken_record_out_again(world, monkeypatch):  # noqa: F811
    real = COV.build
    monkeypatch.setattr(COV, "build", lambda *a, **k: {**real(*a, **k), "unmet_requests": [
        {"item": "pareto_efficient", "label": "x", "type": "output", "reason_code": "EXECUTION_ERROR", "reason": "y", "supported": True, "explicit": True, "blocks_completion": True}]})
    monkeypatch.setattr(COV, "review", lambda c, *a, **k: {"verdict": "sound", "reasoning": ""} if c["coverage_status"] == "complete" else {"verdict": "incomplete", "reasoning": ""})
    b = world.ask(Q5)
    assert (b["coverage"]["coverage_status"], b["router_critic"]["verdict"]) == ("incomplete_execution", "incomplete")


# 12 --------------------------------------------------------------- the words against the structured record, through the API
def test_the_answer_and_its_record_say_the_same(world):  # noqa: F811
    b = world.ask(Q5)
    g, t = b["user_game"], b["text"]
    assert (b["skill_id"], b["coverage"]["coverage_status"], b["router_critic"]["verdict"]) == ("user_game", "complete", "sound")
    assert world.ran == [] and "chat_explain" not in world.llm.chat_agents and "skill_translate" not in world.llm.chat_agents, "no model writes or restates it"
    comma = lambda x: x.replace(".", ",")  # noqa: E731
    read = {f"({r},{c})": [x, y] for r, c, x, y in re.findall(r"• (\w+) απέναντι σε (\w+): \(([\d,]+); ([\d,]+)\)", t)}
    assert read == {k: [comma(x) for x in v] for k, v in g["payoff_matrix"].items()}
    assert f"Ισορροπίες Nash σε καθαρές στρατηγικές: {', '.join(f'({a},{c})' for a, c in g['pure_nash_equilibria'])}." in t
    assert f"Αποτελέσματα Pareto-efficient: {', '.join(g['pareto_efficient'])}." in t
    assert f"{g['max_joint_payoff']['profiles'][0]}, με άθροισμα {comma(g['max_joint_payoff']['joint_payoff'])} {g['payoff_unit']}" in t
    assert g["payoff_provenance"]["statement"]["el"] in t and all(x in t for x in (*g["players"].values(), g["route"], g["period"]["quarter"]))
    assert all(f"• {x}" in t for x in g["interpretation"]["el"])
    assert b["table"]["columns"][0] == "American Airlines / United Airlines" and b["table_units"] == {b["table"]["columns"][0]: g["payoff_unit"]}
    assert not (b["qa"] or {}).get("coverage_conflicts")


MIXED = """Λύσε το παίγνιο. Οι αποδοχές είναι υποθετικές μονάδες.
Α = πρότυπο της πρώτης επιχείρησης
Β = πρότυπο της δεύτερης επιχείρησης
(Α,Α) = (2,5; 1), (Α,Β) = (0; 0), (Β,Α) = (0; 0), (Β,Β) = (1; 2,5)
Δώσε όλες τις ισορροπίες Nash."""


@pytest.mark.parametrize("question,file", [(Q5, "user-game-answer.json"), (MIXED, "user-game-mixed.json")])
def test_the_interface_is_tested_on_this_very_answer(world, question, file):  # noqa: F811
    """src/test/user-game.test.tsx renders these fixtures. When an answer changes on purpose, write it again from the API."""
    path = Path(__file__).resolve().parents[2] / "src/test/fixtures" / file
    if not path.exists():
        pytest.skip("the engine alone, without the interface")
    kept = json.loads(path.read_text(encoding="utf-8"))
    b = world.ask(question)
    assert {k: b[k] for k in kept} == kept


def test_an_edited_record_no_longer_matches_a_text_written_from_the_original():
    s = G.solve_question(Q5)
    other = copy.deepcopy(s)
    other["pareto_efficient"] = [SS]
    assert G.text(s, True) != G.text(other, True), "the words come from the record"


# regression ------------------------------------------------------- what commit 8a9a47c computed for the same games
def _games():
    yield from itertools.product((0, 1), repeat=8)
    x = 20261230
    for _ in range(3000):
        a = []
        for _ in range(8):
            x = (x * 1103515245 + 12345) % 2 ** 31
            a.append(F((x >> 16) % 11 - 5, 1 + (x >> 24) % 3))
        yield tuple(a)


def equilibrium_digest(solver, joint):
    """SHA-256 of payoffs, best responses, dominance, every equilibrium and the sums, over 3,256 synthetic games."""
    h = hashlib.sha256()
    for a in _games():
        s = solver.solve(game(a))
        kept = {k: s[k] for k in ("payoff_matrix", "symmetric_game", "best_responses", "dominant_strategies", "pure_nash_equilibria", "equilibrium_continua", "degenerate",
                                  "every_profile_is_an_equilibrium", "joint_payoffs")}
        # the payoffs at the two ends of a continuum were added later; what was there before is compared as it was
        kept["equilibrium_continua"] = [{end: {k: v for k, v in c[end].items() if k != "expected_payoffs"} for end in ("from", "to")} for c in s["equilibrium_continua"]]
        kept["mixed"] = [{k: m[k] for k in ("p_row_first", "q_column_first", "expected_payoffs", "symmetric")} for m in s["mixed_nash_equilibria"]]
        kept["joint"] = [s[joint]["profiles"], s[joint]["joint_payoff"]]
        h.update(json.dumps(solver.to_json(kept), sort_keys=True).encode())
    return h.hexdigest()


def test_no_equilibrium_or_payoff_changed():
    assert equilibrium_digest(G, "max_joint_payoff") == BEFORE


BEFORE = "e527a81eb27fcc2e40a0f5131ddb081e43eb31cc2e1ec74d2c0d18c83f8af4dd"      # computed with the solver of 8a9a47c, where the last field was called social_optimum
