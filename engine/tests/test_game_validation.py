"""Every game workflow against an independent oracle (``game_oracle.py``), and the reading of a payoff table.

The expected values come from the oracle or from the definitions, never from the application. All games here are synthetic
except the documented American Airlines and United Airlines one. Defects are numbered as in ``docs/game_validation.md``."""
import copy
import itertools
import json
import random
import re
from fractions import Fraction as F

import pytest

import game_oracle as O
from kairos.agents.strategy import agent_game_theory
from kairos.core import coverage as COV
from kairos.core import game_table as T
from kairos.core import greek_text
from kairos.core import user_game as G
from live_questions import Q1, Q1_ADAPTED, Q2, Q4, Q5
from test_live_question_regressions import world  # noqa: F401  (fixture)
from test_user_game import game

R, C = ("U", "D"), ("L", "R")
ZERO, ONE = F(0), F(1)


def name(x, rows=R, cols=C):
    return f"({rows[x[0]]},{cols[x[1]]})"


# ------------------------------------------------------------------ the oracle itself
def _definition(a, p, q):
    """An equilibrium by definition: neither player gets more from a pure strategy than from the mixture it plays."""
    u, v = O.expected(a, p, q)
    return all(O.expected(a, s, q)[0] <= u for s in (ZERO, ONE)) and all(O.expected(a, p, s)[1] <= v for s in (ZERO, ONE))


def test_the_oracle_agrees_with_the_definition_point_by_point():
    rnd = random.Random(1)
    games = [*itertools.product((0, 1), repeat=8), *([rnd.randint(-3, 3) for _ in range(8)] for _ in range(300))]
    for a in games:
        boxes = O.equilibrium_boxes(a)
        assert boxes, "every finite game has an equilibrium"
        for p, q in {*O.cells(boxes), *itertools.product([F(k, 6) for k in range(7)], repeat=2)}:
            assert O.contains(boxes, p, q) == _definition(a, p, q), (a, p, q)


def test_the_oracle_does_not_use_the_application():
    src = open(O.__file__, encoding="utf-8").read()
    assert not re.search(r"^\s*(?:from|import)\s+kairos", src, re.M)


# ------------------------------------------------------------------ the solver against the oracle
def _boxes(s):
    if s["every_profile_is_an_equilibrium"]:
        return [(ZERO, ONE, ZERO, ONE)]
    r1, c1 = s["row_strategies"][0], s["column_strategies"][0]
    out = [(F(int(r == r1)),) * 2 + (F(int(c == c1)),) * 2 for r, c in s["pure_nash_equilibria"]]
    out += [(m["p_row_first"],) * 2 + (m["q_column_first"],) * 2 for m in s["mixed_nash_equilibria"]]
    for k in s["equilibrium_continua"]:
        out.append((*sorted((k["from"]["p_row_first"], k["to"]["p_row_first"])), *sorted((k["from"]["q_column_first"], k["to"]["q_column_first"]))))
    return out


def check(a, rows=R, cols=C):
    """Every result of the application for one game against the oracle. Returns both."""
    g = game(a) if (rows, cols) == (R, C) else {
        "row_strategies": list(rows), "column_strategies": list(cols), "labels": {},
        "payoffs": {name(x, rows, cols): [F(a[2 * i]), F(a[2 * i + 1])] for i, x in enumerate(itertools.product((0, 1), repeat=2))}}
    before = copy.deepcopy(g)
    o, s = O.analyse(a), G.solve(g)
    n = lambda x: name(x, rows, cols)  # noqa: E731
    assert g == before, "the payoffs of the question are never changed"
    assert s["payoff_matrix"] == before["payoffs"]
    assert s["best_responses"] == {"row": {cols[j]: [rows[i] for i in v] for j, v in o["best_row"].items()},
                                   "column": {rows[i]: [cols[j] for j in v] for i, v in o["best_column"].items()}}
    for side, k, names in (("row", "dominant_row", rows), ("column", "dominant_column", cols)):
        st, kind = o[k]
        assert s["dominant_strategies"][side] == {"strategy": None if st is None else names[st], "kind": kind}
    assert s["pure_nash_equilibria"] == [[rows[i], cols[j]] for i, j in o["pure"]]
    assert O.same_set(o["boxes"], _boxes(s)), (a, o["boxes"], _boxes(s))
    assert sorted((m["p_row_first"], m["q_column_first"]) for m in s["mixed_nash_equilibria"]) == o["isolated_mixed"]
    for e in [*s["mixed_nash_equilibria"], *(k[end] for k in s["equilibrium_continua"] for end in ("from", "to"))]:
        p, q = e["p_row_first"], e["q_column_first"]
        assert 0 <= p <= 1 and 0 <= q <= 1 and e["expected_payoffs"] == O.expected(a, p, q)
    assert (s["degenerate"], s["every_profile_is_an_equilibrium"]) == (o["continuum"], o["everything"])
    assert s["pareto_efficient"] == [n(x) for x in o["pareto_efficient"]]
    assert s["pareto_dominated"] == {n(x): [n(y) for y in v] for x, v in o["dominators"].items()}
    assert s["joint_payoffs"] == {n(x): v for x, v in o["joint"].items()}
    assert (s["max_joint_payoff"]["profiles"], s["max_joint_payoff"]["joint_payoff"]) == ([n(x) for x in o["max_joint"][0]], o["max_joint"][1])
    e = s["equilibrium_summary"]
    finite = len(o["pure"]) + len(o["isolated_mixed"])
    assert e["kind"] == ("every_profile" if o["everything"] else "continuum" if o["continuum"] else "unique" if finite == 1 else "multiple")
    assert e["count"] == (None if o["continuum"] else finite) and e["pure"] == len(o["pure"])
    assert (e["completely_mixed"] != "none") == o["completely_mixed_exists"]
    assert set(G.delivered(s)) == set(G.CTX.OUTPUTS)
    return o, s


def words(o, s):
    """What the text says about the equilibria must be what the oracle found. In both languages, on the whole answer."""
    el, en = G.text(s, True), G.text(s, False)
    pure = ", ".join(G._table_name(x) for x in s["pure_nash_equilibria"])
    assert f"Pure-strategy Nash equilibria: {pure or 'none'}." in en and f"Ισορροπίες Nash σε καθαρές στρατηγικές: {pure or 'καμία'}." in el
    assert ("There is no completely mixed (interior) equilibrium" in en or "None of them is completely mixed" in en) == (not o["completely_mixed_exists"])
    assert ("Δεν υπάρχει πλήρως μικτή (εσωτερική) ισορροπία" in el or "Καμία από αυτές δεν είναι πλήρως μικτή" in el) == (not o["completely_mixed_exists"])
    assert ("Degenerate case" in en, "Εκφυλισμένη περίπτωση" in el) == (o["continuum"],) * 2
    if not o["pure"]:
        assert "There is one in mixed strategies" in en and "Υπάρχει όμως σε μικτές" in el
    for t in (el, en):
        assert "genuinely" not in t and "γνήσια" not in t and not re.search(r"\bnan\b|\binf\b|\bNone\b(?! of them)", t)
        assert not re.search(r"no Nash equilibrium(?! in pure)|καμία ισορροπία Nash|Δεν υπάρχει ισορροπία Nash(?! σε καθαρές)|social(?:ly)? optim|κοινωνικ\w+ βέλτιστ", t)
        assert not re.search(r"no (?:equilibrium in )?mixed|Δεν υπάρχει μικτή|Δεν υπάρχει ισορροπία σε μικτές", t), "a pure equilibrium is a special mixed one"
    assert not re.search(r"Το (?:\([^()]*\),? ?(?:και )?){2,}", el), "one article for several outcomes"
    if not o["continuum"]:
        n = len(o["pure"]) + len(o["isolated_mixed"])
        assert (re.search(r"exactly one Nash|only Nash equilibrium of the game", en) is not None) == (n == 1)
        assert n == 1 or f"The game has {n} Nash equilibria in all" in en and f"Το παίγνιο έχει συνολικά {n} ισορροπίες Nash" in el


def test_every_game_with_payoffs_minus_one_zero_one():
    """3^8 = 6,561 games: every pattern of ties, dominance and degeneracy is among them."""
    seen = 0
    for a in itertools.product((-1, 0, 1), repeat=8):
        words(*check(a))
        seen += 1
    assert seen == 6561


def test_random_games_with_whole_numbers_fractions_and_decimals():
    rnd = random.Random(20261230)
    for _ in range(3000):
        k, d = rnd.choice([1, 3, 10, 10 ** 6]), rnd.choice([1, 2, 7, 10, 1000])
        o, s = check([F(rnd.randint(-k, k), d) for _ in range(8)])
        for m in s["mixed_nash_equilibria"]:                                  # indifference, straight from the payoffs
            p, q = m["p_row_first"], m["q_column_first"]
            assert 0 < p < 1 and 0 < q < 1
        json.dumps(G.to_json(s))


# ------------------------------------------------------------------ named types, with their results written by hand
NAMED = [
    # name, payoffs, pure equilibria, completely mixed (p, q) or None, dominance (row, column), kind, efficient outcomes, outcomes with the largest sum
    ("prisoner's dilemma", (3, 3, 0, 5, 5, 0, 1, 1), ["DR"], None, ("strict", "strict"), "unique", ["UL", "UR", "DL"], ["UL"]),
    ("coordination", (2, 2, 0, 0, 0, 0, 1, 1), ["UL", "DR"], (F(1, 3), F(1, 3)), ("none", "none"), "multiple", ["UL"], ["UL"]),
    ("anti-coordination", (0, 0, 3, 1, 1, 3, 2, 2), ["UR", "DL"], (F(1, 2), F(1, 2)), ("none", "none"), "multiple", ["UR", "DL", "DR"], ["UR", "DL", "DR"]),
    ("battle of the sexes", (2, 1, 0, 0, 0, 0, 1, 2), ["UL", "DR"], (F(2, 3), F(1, 3)), ("none", "none"), "multiple", ["UL", "DR"], ["UL", "DR"]),
    ("matching pennies", (1, -1, -1, 1, -1, 1, 1, -1), [], (F(1, 2), F(1, 2)), ("none", "none"), "unique", ["UL", "UR", "DL", "DR"], ["UL", "UR", "DL", "DR"]),
    ("a unique pure equilibrium with dominance on one side only", (2, 1, 2, 0, 1, 0, 0, 1), ["UL"], None, ("strict", "none"), "unique", ["UL"], ["UL"]),
    ("no pure equilibrium, unequal probabilities", (3, 0, 0, 1, 0, 2, 1, 0), [], (F(2, 3), F(1, 4)), ("none", "none"), "unique", ["UL", "DL"], ["UL"]),
    ("a weakly dominant strategy for each player", (1, 1, 0, 0, 0, 0, 0, 0), ["UL", "DR"], None, ("weak", "weak"), "multiple", ["UL"], ["UL"]),
    ("a tie of best responses: one pure equilibrium, inside a continuum", (1, 1, 1, 0, 1, 0, 0, 1), ["UL"], None, ("weak", "none"), "continuum", ["UL"], ["UL"]),
    ("both players always indifferent", (4,) * 8, ["UL", "UR", "DL", "DR"], None, ("none", "none"), "every_profile", ["UL", "UR", "DL", "DR"], ["UL", "UR", "DL", "DR"]),
    ("a continuum", (1, 1, 1, 0, 0, 0, 1, 1), ["UL", "DR"], None, ("weak", "none"), "continuum", ["UL", "DR"], ["UL", "DR"]),
    ("zero-sum with a saddle point", (2, -2, 1, -1, 0, 0, -1, 1), ["UR"], None, ("strict", "strict"), "unique", ["UL", "UR", "DL", "DR"], ["UL", "UR", "DL", "DR"]),
    ("two outcomes with the largest sum", (4, 1, 0, 0, 0, 0, 1, 4), ["UL", "DR"], (F(4, 5), F(1, 5)), ("none", "none"), "multiple", ["UL", "DR"], ["UL", "DR"]),
    ("American Airlines and United Airlines", (F(41, 10), F(41, 10), F(51, 10), F(38, 10), F(38, 10), F(51, 10), F(46, 10), F(46, 10)),
     ["UL"], None, ("strict", "strict"), "unique", ["UR", "DL", "DR"], ["DR"]),
]


@pytest.mark.parametrize("label,a,pure,mixed,dominance,kind,efficient,top", NAMED, ids=[x[0] for x in NAMED])
def test_named_games(label, a, pure, mixed, dominance, kind, efficient, top):
    o, s = check(a)
    words(o, s)
    short = lambda xs: [x.replace("(", "").replace(")", "").replace(",", "") for x in xs]  # noqa: E731
    assert ["".join(x) for x in s["pure_nash_equilibria"]] == pure
    assert [(m["p_row_first"], m["q_column_first"]) for m in s["mixed_nash_equilibria"]] == ([mixed] if mixed else [])
    assert (s["dominant_strategies"]["row"]["kind"], s["dominant_strategies"]["column"]["kind"]) == dominance
    assert s["equilibrium_summary"]["kind"] == kind
    assert short(s["pareto_efficient"]) == efficient and short(s["max_joint_payoff"]["profiles"]) == top


def test_the_locked_question_end_to_end_against_the_oracle():
    s = G.solve_question(Q5)
    o = O.analyse([x for r in ("Μεγάλη", "Μικρή") for c in ("Μεγάλη", "Μικρή") for x in s["payoff_matrix"][f"({r},{c})"]])
    assert o["pure"] == [(0, 0)] and s["pure_nash_equilibria"] == [["Μεγάλη", "Μεγάλη"]] and o["dominant_row"] == o["dominant_column"] == (0, "strict")
    assert not o["completely_mixed_exists"] and s["equilibrium_summary"]["completely_mixed"] == "none"
    assert o["pareto_efficient"] == [(0, 1), (1, 0), (1, 1)] and o["dominators"] == {(0, 0): [(1, 1)]} and o["max_joint"] == ([(1, 1)], F(46, 5))
    words(o, s)


# ------------------------------------------------------------------ properties that need no expected value
def _view(s, rename=lambda x: x, swap=False):
    """The results as sets, with names mapped and, for a game with the players exchanged, the sides turned back."""
    cell = lambda x: tuple(rename(y) for y in (x.strip("()").split(",")[::-1] if swap else x.strip("()").split(",")))  # noqa: E731
    side = {"row": "column", "column": "row"} if swap else {"row": "row", "column": "column"}
    return {"pure": {cell(f"({r},{c})") for r, c in s["pure_nash_equilibria"]}, "efficient": {cell(x) for x in s["pareto_efficient"]},
            "dominated": {cell(x): {cell(y) for y in v} for x, v in s["pareto_dominated"].items()},
            "top": {cell(x) for x in s["max_joint_payoff"]["profiles"]}, "summary": {k: s["equilibrium_summary"][k] for k in ("kind", "count", "pure", "completely_mixed")},
            "dominant": {side[k]: (d["strategy"] and rename(d["strategy"]), d["kind"]) for k, d in s["dominant_strategies"].items()}}


def _random_games(n, seed):
    rnd = random.Random(seed)
    for _ in range(n):
        yield [F(rnd.randint(-4, 4), rnd.choice([1, 1, 2])) for _ in range(8)]


def test_new_names_and_another_order_of_strategies_change_nothing_else():
    for a in _random_games(400, 2):
        base = G.solve(game(a))
        flipped = [*a[4:], *a[:4]]                                            # the rows in the other order
        flipped = [flipped[i] for i in (2, 3, 0, 1, 6, 7, 4, 5)]              # and the columns
        _, other = check(flipped, ("beta", "alpha"), ("δύο", "ένα"))
        names = {"alpha": "U", "beta": "D", "ένα": "L", "δύο": "R"}
        assert _view(other, names.get) == _view(base)
        assert {(1 - m["p_row_first"], 1 - m["q_column_first"]) for m in other["mixed_nash_equilibria"]} == {(m["p_row_first"], m["q_column_first"]) for m in base["mixed_nash_equilibria"]}


def test_exchanging_the_players_exchanges_the_results():
    for a in _random_games(400, 3):
        base = G.solve(game(a))
        turned = [a[1], a[0], a[5], a[4], a[3], a[2], a[7], a[6]]
        _, other = check(turned, C, R)
        assert _view(other, swap=True) == _view(base)
        assert {(m["q_column_first"], m["p_row_first"], *m["expected_payoffs"][::-1]) for m in other["mixed_nash_equilibria"]} \
            == {(m["p_row_first"], m["q_column_first"], *m["expected_payoffs"]) for m in base["mixed_nash_equilibria"]}


def test_a_positive_affine_change_of_one_players_payoffs_keeps_every_equilibrium():
    rnd = random.Random(4)
    for a in _random_games(400, 5):
        k, b, who = F(rnd.randint(1, 9), rnd.randint(1, 4)), F(rnd.randint(-9, 9), 2), rnd.randint(0, 1)
        base, other = G.solve(game(a)), G.solve(game([k * x + b if i % 2 == who else x for i, x in enumerate(a)]))
        for f_ in ("best_responses", "dominant_strategies", "pure_nash_equilibria", "pareto_efficient", "pareto_dominated"):
            assert base[f_] == other[f_]
        assert O.same_set(_boxes(base), _boxes(other))


# ------------------------------------------------------------------ KAIROS's own fixed game
def _fixed(c):
    return agent_game_theory({"nowcast": {"crisis_prob": {"GRC": c}}, "log": []})["game_theory"]


def test_the_fixed_game_against_the_oracle_at_every_crisis_level():
    names, base, cost = ("EXPAND", "HOLD", "EXIT"), ((1, 3, 4), (0, 2, 3), (-1, 0, 1)), (F(4), F(5, 2), F(0))
    counts = set()
    for k in range(2001):
        c = F(k, 2000)
        u = [[F(base[i][j]) - cost[i] * c for j in range(3)] for i in range(3)]
        want = O.pure_equilibria(u, [[u[j][i] for j in range(3)] for i in range(3)])
        got = _fixed(float(c))["nash_equilibria"]
        assert [e["profile"] for e in got] == [(names[i], names[j]) for i, j in want], float(c)
        for e, (i, j) in zip(got, want):
            assert e["payoff"] == (pytest.approx(float(u[i][j]), abs=0.0051), pytest.approx(float(u[j][i]), abs=0.0051))
        counts.add(len(got))
    assert min(counts) >= 1, "an equilibrium in pure strategies exists at every level"


@pytest.mark.parametrize("c,n,one", [(0.2, 1, True), (0.6, 2, False)])
def test_19_the_words_on_the_fixed_game_say_whose_it_is_and_what_was_searched(c, n, one):
    from kairos.core.answer import summarize
    state = {"game_theory": _fixed(c), "competitive_rl": {"recommended_competitive_stance": "HOLD", "trained": True}}
    en = summarize({"skill_id": "competition", "state": state, "question": "What is the competitive stance in sector C?", "sectors_used": ["C"]})["text"]
    el = greek_text.competition(state, {"sectors_used": ["C"]})
    assert "KAIROS's own fixed game" in en and "mixed strategies were not searched" in en and ("one pure-strategy" if one else f"{n} pure-strategy") in en
    assert "Το σταθερό παίγνιο του KAIROS" in el and "Δεν αναζητήθηκαν ισορροπίες σε μικτές στρατηγικές" in el and ("μία ισορροπία" if one else f"{n} ισορροπίες") in el
    none = {**state, "game_theory": {"crisis_level": 0.1, "nash_equilibria": []}}
    assert "no Nash equilibrium in pure strategies" in summarize({"skill_id": "competition", "state": none, "question": "stance?", "sectors_used": ["C"]})["text"]
    assert "δεν έχει ισορροπία Nash σε καθαρές στρατηγικές" in greek_text.competition(none, {"sectors_used": ["C"]})


# ------------------------------------------------------------------ reading the table
EN, EL = "Solve this game. Payoffs: ", "Λύσε το παίγνιο. Οι αποδοχές: "


def table(aa="(3,3)", ab="(0,5)", ba="(5,0)", bb="(1,1)", sign=" = "):
    return f"(A,A){sign}{aa}, (A,B){sign}{ab}, (B,A){sign}{ba}, (B,B){sign}{bb}"


@pytest.mark.parametrize("q,cell,value", [
    (EN + table("(-1,-1)"), "(A,A)", (-1, -1)), (EN + table("(−2, –3)"), "(A,A)", (-2, -3)), (EN + table("(0,0)"), "(A,A)", (0, 0)), (EN + table("(+4, 2)"), "(A,A)", (4, 2)),
    (EN + table("(4.1, 3.8)"), "(A,A)", (F(41, 10), F(19, 5))), (EN + table("(4.1,3.8)"), "(A,A)", (F(41, 10), F(19, 5))), (EN + table("(.5, 1)"), "(A,A)", (F(1, 2), 1)),
    (EL + table("(4,1; 3,8)"), "(A,A)", (F(41, 10), F(19, 5))), (EL + table("(4,1, 3,8)"), "(A,A)", (F(41, 10), F(19, 5))), (EN + table("(4,1, 3,8)"), "(A,A)", (F(41, 10), F(19, 5))),
    (EL + table("(0, 2,5)"), "(A,A)", (0, F(5, 2))), (EN + table("(1/2, 3/4)"), "(A,A)", (F(1, 2), F(3, 4))), (EN + table("(1e6, 2.5E-3)"), "(A,A)", (10 ** 6, F(1, 400))),
    (EN + table("(1e300, 1e-300)"), "(A,A)", (10 ** 300, F(1, 10 ** 300))), (EN + table("(1" + "0" * 200 + ", 1)"), "(A,A)", (10 ** 200, 1)),
    (EN + table("(1,000,000, 2)"), "(A,A)", (10 ** 6, 2)), (EN + table("(1,234.5; 2)"), "(A,A)", (F(2469, 2), 2)), (EL + table("(1.234,5; 2)"), "(A,A)", (F(2469, 2), 2)),
    (EN + table("(1,250; 2,5)"), "(A,A)", (F(5, 4), F(5, 2))), (EN + table("(1,250; 2.5)"), "(A,A)", (1250, F(5, 2))), (EN + table("(1.250, 2)"), "(A,A)", (F(5, 4), 2)),
    (EN + "(A,A) = 3, 3; (A,B) = 0, 5; (B,A) = 5, 0; (B,B) = 1, 1. Find 2 things.", "(B,B)", (1, 1)), (EN + table("[3; 3]"), "(A,A)", (3, 3)), (EN + table(sign=" -> "), "(A,B)", (0, 5)),
])
def test_numbers_are_read_exactly(q, cell, value):
    assert G.solve_question(q)["payoff_matrix"][cell] == list(value)


BAD = [      # defect, question, problem, words of the message
    (1, EN + table("(1,2,3)"), "value_count", "(A,A) has 3 values"), (1, EN + table("(1, 2, 3)"), "value_count", "(A,A) has 3 values"), (1, EL + table("(1,5,2)"), "value_count", "(A,A) has 3 values"),
    (1, EN + table("(1,5,2,5)"), "value_count", "(A,A) has 4 values"), (1, EN + table("(1, 2,3)"), "ambiguous_number", "two or as three"),
    (2, EN + table("(1,000, 2,000)"), "ambiguous_number", "1.000 or as 1000"), (2, EL + table("(1.250; 2)"), "ambiguous_number", "1.250 or as 1250"),
    (2, EN + table("(1,250; 2,5)", "(1,000,000; 2)"), "ambiguous_number", "can be read as"),
    (3, EN + table("(1)"), "value_count", "(A,A) has one value"), (3, EN + table("()"), "value_count", "(A,A) has no value"), (3, EN + table("(1,)"), "value_count", "(A,A) has one value"),
    (3, EN + table("(NaN, 1)"), "not_finite", "“NaN” is not a finite number"), (3, EN + table("(1, inf)"), "not_finite", "“inf”"), (3, EN + table(ab="(0,-inf)"), "not_finite", "(A,B), “-inf”"),
    (3, EN + table("(∞, 1)"), "not_finite", "“∞”"), (3, EN + table("(x, 1)"), "not_a_number", "“x” is not a number"), (3, EN + table("NaN, 1"), "not_finite", "“NaN”"), (3, EN + table("high, low"), "not_a_number", "“high, low”"),
    (1, EN + table("(1 3, 5)"), "not_a_number", "“1 3” is not a number"), (1, EN + table("(5, 2)5"), "not_a_number", "“2)5”"), (1, EN + table("3,1 3"), "not_a_number", "“1 3”"),
    (1, EN + "(A,A) = 3, 3 4, (A,B) = 0, 5, (B,A) = 5, 0, (B,B) = 1, 1", "not_a_number", "“3 4”"), (2, EN + table("(1 000, 2)"), "not_a_number", "“1 000”"),
    (4, EN + table(*["(nan, nan)"] * 4), "not_finite", "(and 1 more)"), (4, EN + table("(high, high)", "(low, high)", "(high, low)", "(low, low)"), "not_a_number", "“high”"),
    (4, EN + table("(5%, 3%)", "(0%, 5%)", "(5%, 0%)", "(1%, 1%)"), "not_a_number", "“5%”"), (4, EN + table("($5, $3)", "($0, $5)", "($5, $0)", "($1, $1)"), "not_a_number", "“$5”"),
    (4, EN + "(A,A) = (3,3)", "incomplete", "1 of the four"), (4, "(A,A) = (3,3), (A,B) = (0,5)", "incomplete", "2 of the four"),
    (5, EN + "[[(3,3),(0,5)],[(5,0),(1,1)]]", "no_table", "no payoff table"), (5, "Find the Nash equilibrium: A = [[3,0],[5,1]], B = [[3,5],[0,1]]", "no_table", "no payoff table"),
    (5, "Solve the game.\n| | L | R |\n|---|---|---|\n| U | 3,3 | 0,5 |\n| D | 5,0 | 1,1 |", "no_table", "no payoff table"),
    (5, "Two firms play a game. If both cooperate the payoff is 3 each, if one defects it gets 5 and the other 0, if both defect 1 each. Find the equilibrium.", "no_table", "no payoff table"),
    (5, "Δύο επιχειρήσεις του κλάδου τροφίμων παίζουν ένα παίγνιο. Αν συνεργαστούν έχουν αποδοχή 3, αν μία αποκλίνει παίρνει 5 και η άλλη 0. Βρες την ισορροπία Nash.", "no_table", "no payoff table"),
    (5, "Solve the prisoner's dilemma.", "no_table", "no payoff table"), (5, "Λύσε το δίλημμα του φυλακισμένου και δώσε την ισορροπία Nash.", "no_table", "no payoff table"),
    (5, "Λύσε το δικό μου παίγνιο 2×2.", "no_table", "no payoff table"),
    (8, EN + table("(" + "9" * 5000 + ", 1)"), "too_long", "more than 400 digits"), (8, EN + table("(1e999999999, 1)"), "too_long", "more than 400 digits"),
    (9, EN + "\nA = attack\nA = abstain\nB = build\n" + table(), "ambiguous_label", "A is defined twice, as “attack” and as “abstain”"),
    (10, EN + "(a,A) = (3,3), (A,B) = (0,5), (B,A) = (5,0), (B,B) = (1,1)", "ambiguous_name", "upper and lower case"),
    (0, EN + "(A,A) = (3,3), (A,B) = (0,5), (B,A) = (5,0)", "incomplete", "no payoff for (B,B)"), (0, EN + table() + ", (A,A) = (2,2)", "contradiction", "two different payoffs"),
    (0, EN + table("(1/0, 1)"), "zero_denominator", "zero denominator"),
]
LARGER = [EN + ", ".join(f"({r},{c}) = (1,{i})" for i, (r, c) in enumerate(itertools.product("ABC", repeat=2))),
          EN + ", ".join(f"({','.join(x)}) = (1,2,3)" for x in itertools.product("AB", repeat=3))]


@pytest.mark.parametrize("defect,q,problem,said", BAD, ids=[f"{d}-{i}-{p}" for i, (d, _, p, _) in enumerate(BAD)])
def test_what_cannot_be_read_is_named_and_never_solved(world, defect, q, problem, said):  # noqa: F811
    s = G.solve_question(q)
    assert s and s["status"] == "unreadable" and "payoff_matrix" not in s, "a table is never completed or replaced"
    assert s["problem"] == problem and said in s["error"], s
    assert s["reason_code"] == "CLARIFICATION_REQUIRED" and s["error_el"] and not re.search(r"\b(?:outcome|payoff|strategy|number)\b", s["error_el"])
    world.llm.route_to = "competition"                                        # a model that would choose KAIROS's own game is not asked
    b = world.ask(q)
    assert b["skill_id"] == "user_game" and b["coverage"]["coverage_status"] == "clarification_required" and world.workflows() == set()
    assert b["router_critic"]["verdict"] == "not_evaluated" and [r["reason_code"] for r in b["coverage"]["unmet_requests"]] == ["CLARIFICATION_REQUIRED"]
    assert "EXPAND" not in b["text"] and "Nash" not in b["text"] and b["table"] is None and COV.violations(b["coverage"], b["router_critic"]["verdict"]) == []
    assert ("four outcomes" if "Solve" in q or "Find" in q or "four" in s["error"] and "Λύσε" not in q else "τέσσερα αποτελέσματα") in b["text"]


@pytest.mark.parametrize("q", LARGER)
def test_16_a_larger_game_is_an_unsupported_method_not_a_failed_run(world, q):  # noqa: F811
    b = world.ask(q)
    c = b["coverage"]
    assert c["coverage_status"] == "unsupported_request" and b["router_critic"]["verdict"] == "unsupported" and c["executed_workflows"] == []
    assert [(r["reason_code"], r["supported"]) for r in c["unmet_requests"]] == [("UNSUPPORTED_METHOD", False)] and "not cut down" in b["text"]


@pytest.mark.parametrize("names", [("64", "48"), ("Low price", "High price"), ("Χαμηλή τιμή", "Υψηλή τιμή"), ("N", "I"), ("α", "β"), ("Up-1", "Down.2"), ("Όχι", "Ναι")])
def test_6_strategies_keep_the_users_names(names):
    x, y = names
    s = G.solve_question(f"Solve this game. Payoffs: ({x}, {x}) = (3,3), ({x}, {y}) = (0,5), ({y}, {x}) = (5,0), ({y}, {y}) = (1,1)")
    assert s["row_strategies"] == s["column_strategies"] == [x, y] and s["pure_nash_equilibria"] == [[y, y]]


def test_10_names_that_look_the_same_are_one_name():
    s = G.solve_question(EN + "(A,A) = (3,3), (Α,B) = (0,5), (B,Α) = (5,0), (Β,B) = (1,1)")
    assert s["row_strategies"] == ["A", "B"] and s["pure_nash_equilibria"] == [["B", "B"]]


def test_a_strategy_called_n_is_never_a_sector(world):  # noqa: F811
    b = world.ask("Solve this game.\nN = no investment\nC = capacity\nPayoffs: (N,N) = (1,1), (N,C) = (0,2), (C,N) = (2,0), (C,C) = (0.5,0.5)")
    assert b["user_game"]["row_strategies"] == ["N", "C"] and b["sector"] is None and b["coverage"]["analyzed_sectors"] == [] and b["coverage"]["coverage_status"] == "complete"
    assert world.workflows() == set() and "N = no investment; C = capacity" in b["text"]


_CLEAN = re.compile(r"\s*([+-]?\d+(?:\.\d+)?)\s*[;,]\s*([+-]?\d+(?:\.\d+)?)\s*")


def test_a_corrupted_cell_is_read_with_every_digit_it_has_or_refused():
    """20,000 random edits of one cell. An answer may refuse the table; it may not drop, join or move a digit."""
    rnd, solved, refused = random.Random(99), 0, 0
    for _ in range(20000):
        greek = rnd.random() < 0.4
        cell = list(rnd.choice(["3,5; 3", "0; 5,25", "-1,5; 12"] if greek else ["3.5, 3", "0, 5", "-1.5; 12", "1200, 7"]))
        for _ in range(rnd.randint(1, 3)):
            i, act = rnd.randrange(len(cell) + 1), rnd.random()
            if act < 0.4:
                cell.insert(i, rnd.choice(" ,.;:|/-+eE0159xN%$=∞"))
            elif len(cell) > 1:
                cell[min(i, len(cell) - 1)] = rnd.choice(" ,.;0159-") if act < 0.7 else ""
        raw = "".join(cell)
        s = G.solve_question((EL if greek else EN) + table(f"({raw})"))
        exact = _CLEAN.fullmatch(raw)
        if exact and not greek and "," not in raw.replace(", ", ";", 1).replace(",", ";", 1):
            assert s["status"] == "solved" and s["payoff_matrix"]["(A,A)"] == [F(x) for x in exact.groups()], raw
        if s["status"] != "solved":
            refused += 1
            assert "(A,A)" in s["error"], raw
            continue
        solved += 1
        given = "".join(s["payoffs_as_written"]["(A,A)"])
        assert re.sub(r"\D", "", given) == re.sub(r"\D", "", re.sub(r"(?<!\d)\.(?=\d)", "0.", raw)), (raw, given)
        assert [v for k, v in s["payoff_matrix"].items() if k != "(A,A)"] == [[0, 5], [5, 0], [1, 1]]
    assert solved > 3000 and refused > 3000


def test_what_is_not_a_game_of_the_users_own_stays_where_it_was():
    for q in (Q1, Q1_ADAPTED, Q2, Q4, "What Nash equilibrium holds in sector M?", "Ποια στρατηγική ανταγωνισμού είναι βέλτιστη στον κλάδο C;",
              "Τι δείχνει το σταθερό παίγνιο του KAIROS για επίπεδα κρίσης 0.1, 0.5 και 0.9;", "What Nash equilibrium holds in sector M in 2024Q4 and 2025Q1 with crisis 0.5?",
              "According to (Perloff, 2006): 10.2202 is the DOI prefix. How resilient is sector C?", "Compare the video game sector in Greece and Germany for 2019, 2020 and 2021.",
              "We make mobile games. Where should we expand our game studio with 3 offices, 20 people and 5 titles?"):
        assert not T.wants_own_game(q), q


def test_reading_is_fast_on_long_and_hostile_input():
    import time
    for q in ("(" * 20000, "(A " * 8000 + EN, "(" + "a " * 20000 + EN, EN + "(A,A) = " + "1," * 20000, EN + table("(" + "1 " * 9000 + ")"), "Nash " + "1 " * 20000):
        t = time.perf_counter()
        G.solve_question(q)
        assert time.perf_counter() - t < 2, q[:30]


# ------------------------------------------------------------------ words and numbers
def test_8_and_11_no_number_is_too_large_or_too_close_to_a_whole_one():
    s = G.solve_question(EN + table("(1,1)", "(0,0)", "(0,0)", "(0.00003,0.00003)"))
    assert [m["p_row_first"] for m in s["mixed_nash_equilibria"]] == [F(3, 100003)]
    assert "p(A) ≈ 0.00003 and B with probability ≈0.99997" in G.text(s, False) and "≈0,99997" in G.text(s, True)
    for aa, bb in (("(1e300, 1.5)", "(1e-300,1)"), ("(2e399, 1.5)", "(1e399,1)")):
        s = G.solve_question(EN + table(aa, "(0,0)", "(0,0)", bb))
        o, _ = check([x for v in s["payoff_matrix"].values() for x in v])
        for el in (True, False):
            t = G.text(s, el)
            assert max(map(len, t.split())) < 60 and not re.search(r"probability ≈?[01](?:\.0+)?(?![\d.,]*[\de]| [+−])", t)
    for x in (F(1, 3 * 10 ** 40), 1 - F(1, 3 * 10 ** 40), F(10 ** 400, 3)):
        shown = G.show(x, {"number_format": "decimal"}, False)
        assert shown.startswith("≈") and shown.lstrip("≈") not in ("0", "1", "0.0000", "1.0000") and len(shown) < 30


def test_12_a_continuum_has_its_payoffs_and_is_not_delivered_without_them():
    _, s = check((1, 1, 1, 0, 0, 0, 1, 1))
    assert s["equilibrium_continua"][0]["to"] == {"p_row_first": F(1, 2), "q_column_first": 0, "expected_payoffs": [1, F(1, 2)]}
    assert "with expected payoffs 1 and 1/2" in G.text(s, False) and "με αναμενόμενες αποδοχές 1 και 1/2" in G.text(s, True)
    broken = copy.deepcopy(s)
    del broken["equilibrium_continua"][0]["to"]["expected_payoffs"]
    assert "mixed_expected_payoffs" not in G.delivered(broken)


def test_payoffs_change_linearly_along_a_continuum():
    for a in itertools.product((0, 1), repeat=8):
        s = G.solve(game(a))
        for k in s["equilibrium_continua"]:
            x, y = k["from"], k["to"]
            mid = O.expected(a, (x["p_row_first"] + y["p_row_first"]) / 2, (x["q_column_first"] + y["q_column_first"]) / 2)
            assert mid == [(m + n) / 2 for m, n in zip(x["expected_payoffs"], y["expected_payoffs"])]


def test_an_english_question_with_greek_symbols_is_answered_in_english():
    from kairos.core.text_qa import question_language
    assert question_language("Solve this game. Payoffs: (α,α) = (3,3), (α,β) = (0,5), (β,α) = (5,0), (β,β) = (1,1)") == "en"
    for q in ("Τι ισχύει;", "Λύσε το game", "Η KAIROS;", "NPV στον C;", "β;"):
        assert question_language(q) == "el", q


# ------------------------------------------------------------------ coverage: what was asked against what was computed
@pytest.mark.parametrize("ask,item", [
    ("Give the maximin strategies of each player.", "security_strategy"), ("Apply iterated elimination of dominated strategies.", "iterated_elimination"),
    ("Which strategies are rationalizable?", "iterated_elimination"), ("Give the Bayesian Nash equilibrium.", "incomplete_information"), ("What is the price of anarchy?", "price_of_anarchy"),
    ("Give the quantal response equilibrium.", "quantal_response"), ("Δώσε τις στρατηγικές maximin.", "security_strategy"),
    ("Κάνε διαδοχική απαλοιφή κυριαρχούμενων στρατηγικών.", "iterated_elimination"), ("Λύσε το και με ελλιπή πληροφόρηση.", "incomplete_information"),
])
def test_17_a_method_the_solver_does_not_have_is_never_complete(world, ask, item):  # noqa: F811
    b = world.ask(f"{EN}{table()}. Find the Nash equilibria. {ask}")
    c = b["coverage"]
    assert [(r["item"], r["reason_code"]) for r in c["unmet_requests"]] == [(item, "UNSUPPORTED_METHOD")]
    assert c["coverage_status"] == "complete_with_disclosed_limitations" and b["router_critic"]["verdict"] == "sound_with_disclosed_limits"
    assert c["unmet_requests"][0]["label"] in b["text"]


@pytest.mark.parametrize("ask,want", [
    ("Give all Nash equilibria.", ["pure_nash_equilibria", "mixed_nash_equilibria"]), ("Βρες τις ισορροπίες Nash.", ["pure_nash_equilibria", "mixed_nash_equilibria"]),
    ("Give the pure-strategy Nash equilibria.", ["pure_nash_equilibria"]), ("Δώσε μόνο τις ισορροπίες Nash σε καθαρές στρατηγικές.", ["pure_nash_equilibria"]),
    ("Give the Nash equilibria, not the mixed ones.", ["pure_nash_equilibria"]),
])
def test_23_all_equilibria_means_the_mixed_ones_too(ask, want):
    assert G.CTX.requested(f"{table()} {ask}")[0] == want


def test_a_prohibition_or_a_strategys_own_words_ask_for_nothing(world):  # noqa: F811
    for extra in ("Do not give the maximin strategies.", "\nA = bootstrap the firm\nB = iterated elimination of rivals\n"):
        b = world.ask(f"Solve this game. {extra} Payoffs: {table()}")
        assert b["coverage"]["unmet_requests"] == [] and b["coverage"]["coverage_status"] == "complete", extra


@pytest.mark.parametrize("ask,items", [
    ("What Nash equilibrium and competitive stance hold in sector M?", []),
    ("Find all the mixed-strategy Nash equilibria of the KAIROS competition game in sector M.", ["fixed_game_mixed_nash_equilibria"]),
    ("Give the Nash equilibrium of the competition game in sector M, its dominant strategies and the Pareto-efficient outcomes.", ["fixed_game_dominant_strategies", "fixed_game_pareto_efficient"]),
    ("Δώσε την ισορροπία Nash του ανταγωνισμού στον κλάδο M και τις ισορροπίες σε μικτές στρατηγικές.", ["fixed_game_mixed_nash_equilibria"]),
])
def test_18_the_fixed_game_is_complete_only_for_what_it_computes(world, ask, items):  # noqa: F811
    b = world.ask(ask)
    c = b["coverage"]
    assert b["skill_id"] == "competition" and [r["item"] for r in c["unmet_requests"]] == items
    assert (c["coverage_status"], b["router_critic"]["verdict"]) == (("complete_with_disclosed_limitations", "sound_with_disclosed_limits") if items else ("complete", "sound"))
    assert COV.violations(c, b["router_critic"]["verdict"]) == []


def test_a_missing_output_of_a_supported_kind_is_never_complete(world, monkeypatch):  # noqa: F811
    for field, item in (("pure_nash_equilibria", "pure_nash_equilibria"), ("equilibrium_continua", "mixed_nash_equilibria"), ("best_responses", "best_responses"), ("payoff_matrix", "payoff_matrix")):
        monkeypatch.setattr(G, "delivered", lambda sol, _f=field, _d=G.delivered: _d({**sol, _f: None}))
        b = world.ask(f"{EN}{table()}. Give the payoff matrix, the best responses, the pure and mixed Nash equilibria.")
        assert item in [r["item"] for r in b["coverage"]["unmet_requests"]] and b["coverage"]["coverage_status"] == "incomplete_execution"
        assert b["router_critic"]["verdict"] == "incomplete"
        monkeypatch.undo()


# ------------------------------------------------------------------ the answer of the API
def test_the_answer_carries_every_equilibrium_in_words_and_as_data(world):  # noqa: F811
    b = world.ask(EN + table("(1,-1)", "(-1,1)", "(-1,1)", "(1,-1)") + ". Give every Nash equilibrium.")
    lines = b["user_game"]["equilibrium_summary"]["lines"]["en"]
    assert all(x in b["text"] for x in lines) and "probability 1/2" in lines[0] and "only Nash equilibrium" in lines[1]
    assert b["user_game"]["mixed_nash_equilibria"][0]["expected_payoffs"] == ["0", "0"] and b["provenance"]


@pytest.mark.parametrize("q", [EN + table("(4.1, 4.1)", "(5.1, 3.8)", "(3.8, 5.1)", "(4.6, 4.6)"), EL + table("(4,1; 4,1)", "(5,1; 3,8)", "(3,8; 5,1)", "(4,6; 4,6)")])
def test_decimals_stay_decimals_in_both_languages(world, q):  # noqa: F811
    b = world.ask(q)
    assert not re.search(r"\d/\d", b["text"]) and ("4,1; 4,1" if "Λύσε" in q else "4.1, 4.1") in b["text"]
    assert b["user_game"]["payoff_matrix"]["(A,A)"] == ["4.1", "4.1"]
