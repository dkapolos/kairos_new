"""The user's own 2x2 game: parser, exact solver, degenerate cases, and its separation from the fixed game."""
import itertools
from fractions import Fraction as F

import pytest

from kairos.core import user_game as G
from live_questions import Q1, Q2, Q3, Q4


def game(a, rows=("U", "D"), cols=("L", "R")):
    (r1, r2), (c1, c2) = rows, cols
    keys = [(r1, c1), (r1, c2), (r2, c1), (r2, c2)]
    return {"row_strategies": list(rows), "column_strategies": list(cols), "labels": {},
            "payoffs": {f"({r},{c})": [F(a[2 * i]), F(a[2 * i + 1])] for i, (r, c) in enumerate(keys)}}


# ------------------------------------------------------------------ the game of the thesis
def test_the_question_3_game():
    s = G.solve_question(Q3)
    assert s["provenance"] == "deterministic_user_game_solver" and s["status"] == "solved"
    assert s["row_strategies"] == s["column_strategies"] == ["I", "N"] and s["symmetric_game"] is True
    assert s["labels"]["N"].startswith("μη επένδυση") and s["labels"]["I"].startswith("επένδυση")
    assert s["pure_nash_equilibria"] == [["I", "I"], ["N", "N"]]
    assert s["dominant_strategies"] == {"row": {"strategy": None, "kind": "none"}, "column": {"strategy": None, "kind": "none"}}
    assert s["best_responses"] == {"row": {"I": ["I"], "N": ["N"]}, "column": {"I": ["I"], "N": ["N"]}}
    (m,) = s["mixed_nash_equilibria"]
    assert m["p_row_first"] == m["q_column_first"] == F(3, 8) and m["symmetric"] is True
    assert m["expected_payoffs"] == [F(17, 4), F(17, 4)]
    assert (s["max_joint_payoff"]["profiles"], s["max_joint_payoff"]["joint_payoff"]) == (["(I,I)"], 16)
    assert s["joint_payoffs"] == {"(I,I)": 16, "(I,N)": 5, "(N,I)": 5, "(N,N)": 10}
    assert s["degenerate"] is False and s["equilibrium_continua"] == []


def test_json_keeps_exact_fractions():
    j = G.to_json(G.solve_question(Q3))
    assert j["mixed_nash_equilibria"][0]["p_row_first"] == "3/8" and j["mixed_nash_equilibria"][0]["expected_payoffs"] == ["17/4", "17/4"]


@pytest.mark.parametrize("el", [True, False])
def test_the_text_states_the_solution_and_nothing_else(el):
    t = G.text(G.solve_question(Q3), el)
    for must in ("(I,I)", "(N,N)", "3/8", "5/8", "17/4", "16"):
        assert must in t
    assert "EXPAND" not in t and "ABANDON" not in t and ("υποθετικές" in t if el else "hypothetical" in t)


# ------------------------------------------------------------------ textbook games
@pytest.mark.parametrize("name,a,pure,dominant,mixed", [
    ("prisoner's dilemma", (3, 3, 0, 5, 5, 0, 1, 1), [["D", "R"]], ("D", "strict"), []),
    ("matching pennies", (1, -1, -1, 1, -1, 1, 1, -1), [], (None, "none"), [(F(1, 2), F(1, 2))]),
    ("battle of the sexes", (2, 1, 0, 0, 0, 0, 1, 2), [["U", "L"], ["D", "R"]], (None, "none"), [(F(2, 3), F(1, 3))]),
])
def test_known_games(name, a, pure, dominant, mixed):
    s = G.solve(game(a))
    assert s["pure_nash_equilibria"] == pure
    assert (s["dominant_strategies"]["row"]["strategy"], s["dominant_strategies"]["row"]["kind"]) == dominant
    assert [(m["p_row_first"], m["q_column_first"]) for m in s["mixed_nash_equilibria"]] == mixed


def test_weak_dominance_and_a_continuum_are_described_not_divided_by_zero():
    s = G.solve(game((1, 1, 1, 0, 1, 0, 0, 0)))
    assert s["dominant_strategies"]["row"] == {"strategy": "U", "kind": "weak"}
    assert s["degenerate"] is True and s["equilibrium_continua"]
    assert "συνεχές σύνολο" in G.text(s, True) and "continuum" in G.text(s, False)


def test_a_constant_game_makes_every_profile_an_equilibrium():
    s = G.solve(game((4,) * 8))
    assert s["every_profile_is_an_equilibrium"] is True and len(s["pure_nash_equilibria"]) == 4
    assert "κάθε συνδυασμός" in G.text(s, True)


def _is_equilibrium(a, p, q):
    u = lambda p, q: p * q * a[0] + p * (1 - q) * a[2] + (1 - p) * q * a[4] + (1 - p) * (1 - q) * a[6]  # noqa: E731
    v = lambda p, q: p * q * a[1] + p * (1 - q) * a[3] + (1 - p) * q * a[5] + (1 - p) * (1 - q) * a[7]  # noqa: E731
    return u(p, q) >= max(u(0, q), u(1, q)) and v(p, q) >= max(v(p, 0), v(p, 1))


def _reported(s, p, q):
    if s["every_profile_is_an_equilibrium"]:
        return True
    if p in (0, 1) and q in (0, 1) and ["U" if p == 1 else "D", "L" if q == 1 else "R"] in s["pure_nash_equilibria"]:
        return True
    if any((m["p_row_first"], m["q_column_first"]) == (p, q) for m in s["mixed_nash_equilibria"]):
        return True
    between = lambda x, a, b: min(a, b) <= x <= max(a, b)  # noqa: E731
    return any(between(p, c["from"]["p_row_first"], c["to"]["p_row_first"]) and between(q, c["from"]["q_column_first"], c["to"]["q_column_first"])
               for c in s["equilibrium_continua"])


def test_every_small_game_against_the_definition_of_equilibrium():
    """All 2x2 games with payoffs 0 or 1 (every degenerate pattern is among them), checked point by point on a grid."""
    grid = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]
    for a in itertools.product((0, 1), repeat=8):
        s = G.solve(game(a))
        for p in grid:
            for q in grid:
                assert _reported(s, p, q) == _is_equilibrium(a, p, q), (a, p, q)


# ------------------------------------------------------------------ parser
def test_spellings_are_read():
    s = G.solve_question("Solve this game. Payoffs: (Up, Left) = (1.5, 2), (Up,Right)=(0;0); (Down,Left): (0,0), (Down,Right) -> (1/2, -1)")
    assert s["payoff_matrix"]["(Up,Left)"] == [F(3, 2), 2] and s["payoff_matrix"]["(Down,Right)"] == [F(1, 2), -1]
    assert s["row_strategies"] == ["Up", "Down"] and s["column_strategies"] == ["Left", "Right"]


def test_decimal_commas_with_a_semicolon_between_payoffs():
    assert G.solve_question("αποδοχές (A,A) = (1,5; 2), (A,B) = (0; 0), (B,A) = (0; 0), (B,B) = (2,5; 1)")["payoff_matrix"]["(A,A)"] == [F(3, 2), 2]


@pytest.mark.parametrize("q,why", [
    ("payoffs (I,I) = (8,8), (I,N) = (2,3), (N,I) = (3,2)", "incomplete"),
    ("payoffs (I,I) = (8,8), (I,N) = (2,3), (N,I) = (3,2), (N,N) = (5,5), (I,I) = (1,1)", "two different"),
    ("payoffs (A,A)=(1,1), (A,B)=(1,2), (A,C)=(0,0), (B,A)=(2,1), (B,B)=(2,2), (B,C)=(1,1)", "2x2"),
])
def test_an_unreadable_table_is_refused_not_completed(q, why):
    s = G.solve_question(q)
    assert s["status"] == "unreadable" and why in s["error"]
    for el in (True, False):
        assert "Nash" not in G.text(s, el)


def test_questions_without_a_payoff_table_are_not_games():
    for q in (Q1, Q2, Q4, "What Nash equilibrium holds in sector M?", "Ποια στρατηγική ανταγωνισμού είναι βέλτιστη;"):
        assert G.solve_question(q) is None


# ------------------------------------------------------------------ separation from the fixed competition game
@pytest.mark.parametrize("crisis,profile,payoff", [      # values of commit b90550e
    (0.0, ("EXPAND", "EXPAND"), (1.0, 1.0)), (0.2, ("EXPAND", "EXPAND"), (0.2, 0.2)),
    (0.72, ("HOLD", "HOLD"), (0.2, 0.2)), (0.9, ("EXIT", "EXIT"), (1, 1)),
])
def test_the_fixed_game_is_unchanged(crisis, profile, payoff):
    from kairos.agents.strategy import agent_game_theory
    s = agent_game_theory({"nowcast": {"crisis_prob": {"GRC": crisis, "DEU": crisis}}, "log": []})
    assert s["game_theory"] == {"crisis_level": crisis, "nash_equilibria": [{"profile": profile, "payoff": payoff}]}


def test_routing_separates_the_two_games(no_network):
    from kairos.core import router
    assert router.route(Q3)["skill_id"] == "user_game"
    assert router.route("What Nash equilibrium and competitive stance hold in sector M?")["skill_id"] == "competition"


def test_the_catalogue_offers_the_solver_only_by_rule():
    from kairos.core.router import SKILL_BY_ID
    assert SKILL_BY_ID["user_game"].agents == [] and SKILL_BY_ID["user_game"].keywords == []
