"""A 2x2 game the USER wrote down, solved exactly by code.

This is not the ``competition`` workflow: that one solves KAIROS's own fixed EXPAND/HOLD/EXIT game and runs a
trained policy. Here the payoffs are the user's, nothing is estimated, and no language model takes part in
finding or restating the solution.

    (I,I) = (8,8)   (I,N) = (2,3)   (N,I) = (3,2)   (N,N) = (5,5)

``parse_game`` reads the four outcomes (row strategy first) and the names the question gives the strategies; the reading
itself is in ``core/game_table.py``. ``solve`` returns best responses, dominant strategies, every pure equilibrium, every
mixed equilibrium, the Pareto-efficient outcomes and the outcome with the largest sum of payoffs, in exact fractions.
Degenerate games (an indifferent player) have a continuum of equilibria: it is described by its exact end points and the
payoffs there, never divided by zero and never replaced by one point.

``equilibrium_summary`` keeps apart statements that are easily confused. A *completely mixed* (interior) equilibrium has
both players use both strategies with positive probability. A game without one can still have equilibria: every finite game
has at least one. A pure equilibrium is a special case of a mixed one, so "no completely mixed equilibrium" is never
shortened to "no mixed equilibrium".

An outcome A is Pareto-efficient when no other outcome B gives each player at least as much as A and at least one of
them strictly more. The comparison is over the four outcomes of the table. It is a different property from the
largest sum of payoffs, and neither says anything about people outside the game (consumers, third parties).

What the question declares about the game (players, route, period, unit, where the payoffs come from) is read by
``core/game_context.py`` and carried through unchanged. Numbers are shown the way the user wrote them: a game given in
decimals is reported in decimals, a game given in whole numbers or fractions in exact fractions.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

from . import game_context as CTX
from . import game_table as GT
from .game_table import GameError

PROVENANCE = "deterministic_user_game_solver"



def has_user_game(question: str) -> bool:
    """True when the question is about a game with payoffs of its own, complete and readable or not."""
    return GT.wants_own_game(question)


def parse_game(question: str) -> dict[str, Any] | None:
    """The user's game, or None when the question has none. Raises GameError for a table that is incomplete, contradictory,
    larger than 2x2, or has a cell that is not a pair of finite numbers: it is reported, never completed or cut down."""
    from .text_qa import text_language
    q = question or ""
    if not has_user_game(q):
        return None
    g = GT.read(q, text_language(q) == "el", CTX._UP)
    return {**g, "context": CTX.read(q, g["row_strategies"] + g["column_strategies"], g["labels"])}


def _mix(num: Fraction, den: Fraction) -> dict[str, Any]:
    """Solve num - den*p = 0 on [0,1]: {"kind": "all"|"none"|"point", "p": Fraction|None}."""
    if den == 0:
        return {"kind": "all" if num == 0 else "none", "p": None}
    p = num / den
    return {"kind": "point" if 0 <= p <= 1 else "none", "p": p if 0 <= p <= 1 else None}


def _response(p: Fraction, slope: Fraction, const: Fraction) -> tuple[Fraction, Fraction]:
    """Best-response set (an interval) of a player whose gain from the FIRST strategy is const + slope*p."""
    g = const + slope * p
    return (Fraction(0), Fraction(1)) if g == 0 else (Fraction(1), Fraction(1)) if g > 0 else (Fraction(0), Fraction(0))


def _above(b: list[Fraction], a: list[Fraction]) -> bool:
    """b Pareto-dominates a: no player gets less in b and at least one gets more."""
    return b[0] >= a[0] and b[1] >= a[1] and (b[0] > a[0] or b[1] > a[1])


def dominated_by(value: list[Fraction], outcomes: dict[str, list[Fraction]]) -> list[str]:
    """The outcomes of the table that Pareto-dominate a pair of payoffs. An empty list for an outcome means Pareto-efficient."""
    return [x for x, v in outcomes.items() if _above(v, value)]


def solve(game: dict[str, Any]) -> dict[str, Any]:
    """Every equilibrium of the 2x2 game, exactly. p = Pr(row plays its first strategy), q = Pr(column plays its first).
    ``game["context"]`` is what was declared about the game (game_context.read); without it nothing is declared."""
    r1, r2 = game["row_strategies"]
    c1, c2 = game["column_strategies"]
    U = {k: v[0] for k, v in game["payoffs"].items()}
    V = {k: v[1] for k, v in game["payoffs"].items()}
    k = lambda r, c: f"({r},{c})"  # noqa: E731
    best_row = {c: [r for r in (r1, r2) if U[k(r, c)] == max(U[k(r1, c)], U[k(r2, c)])] for c in (c1, c2)}
    best_col = {r: [c for c in (c1, c2) if V[k(r, c)] == max(V[k(r, c1)], V[k(r, c2)])] for r in (r1, r2)}

    def dominant(own: list[str], other: list[str], pay) -> dict[str, Any]:
        for s, t in (own, own[::-1]):
            diff = [pay(s, o) - pay(t, o) for o in other]
            if all(d > 0 for d in diff):
                return {"strategy": s, "kind": "strict"}
            if all(d >= 0 for d in diff) and any(d > 0 for d in diff):
                return {"strategy": s, "kind": "weak"}
        return {"strategy": None, "kind": "none"}

    dom = {"row": dominant([r1, r2], [c1, c2], lambda s, o: U[k(s, o)]),
           "column": dominant([c1, c2], [r1, r2], lambda s, o: V[k(o, s)])}
    pure = [[r, c] for r in (r1, r2) for c in (c1, c2) if r in best_row[c] and c in best_col[r]]

    # row's gain from r1 given q: A*q + B; column's gain from c1 given p: C*p + D
    A = (U[k(r1, c1)] - U[k(r2, c1)]) - (U[k(r1, c2)] - U[k(r2, c2)])
    B = U[k(r1, c2)] - U[k(r2, c2)]
    C = (V[k(r1, c1)] - V[k(r1, c2)]) - (V[k(r2, c1)] - V[k(r2, c2)])
    D = V[k(r2, c1)] - V[k(r2, c2)]
    q_star, p_star = _mix(-B, A), _mix(-D, C)

    def payoff(p: Fraction, q: Fraction) -> list[Fraction]:
        w = {k(r1, c1): p * q, k(r1, c2): p * (1 - q), k(r2, c1): (1 - p) * q, k(r2, c2): (1 - p) * (1 - q)}
        return [sum(w[x] * U[x] for x in w), sum(w[x] * V[x] for x in w)]

    # The set of equilibria is the intersection of two piecewise best-response graphs. Each graph changes only at its
    # own indifference point, so checking the finitely many corner/breakpoint combinations finds every isolated
    # equilibrium and the end points of every segment.
    zero, one = Fraction(0), Fraction(1)
    ps = sorted({zero, one} | ({p_star["p"]} if p_star["kind"] == "point" else set()))
    qs = sorted({zero, one} | ({q_star["p"]} if q_star["kind"] == "point" else set()))
    is_eq = lambda p, q: (_response(q, A, B)[0] <= p <= _response(q, A, B)[1]  # noqa: E731
                          and _response(p, C, D)[0] <= q <= _response(p, C, D)[1])
    points = [(p, q) for p in ps for q in qs if is_eq(p, q)]
    mid = lambda a, b: (a + b) / 2  # noqa: E731
    segments = []
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            if (a[0] == b[0] or a[1] == b[1]) and is_eq(mid(a[0], b[0]), mid(a[1], b[1])):
                between = [x for x in points if x not in (a, b) and x != a and x != b
                           and min(a[0], b[0]) <= x[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= x[1] <= max(a[1], b[1])]
                if not between:
                    segments.append((a, b))
    everything = A == B == C == D == 0
    mixed = []
    for p, q in points:
        if p in (zero, one) and q in (zero, one):
            continue
        if any((p, q) in s for s in segments):
            continue                              # an end point of a continuum is reported with the continuum
        mixed.append({"p_row_first": p, "q_column_first": q, "expected_payoffs": payoff(p, q)})
    symmetric_game = ([r1, r2] == [c1, c2] and all(U[k(a, b)] == V[k(b, a)] for a in (r1, r2) for b in (r1, r2)))
    total = {x: U[x] + V[x] for x in U}
    best = max(total.values())
    outcomes = {x: list(v) for x, v in game["payoffs"].items()}
    above = {x: dominated_by(v, outcomes) for x, v in outcomes.items()}
    context = game.get("context") or CTX.read("", [r1, r2, c1, c2])
    if context["payoff_provenance"]["type"] not in (*CTX.PROVENANCE_TYPES, None):
        raise ValueError(f"unknown payoff provenance {context['payoff_provenance']['type']!r}")
    written = game.get("payoffs_as_written") or {x: [f(y) for y in v] for x, v in outcomes.items()}
    sol = {
        "provenance": PROVENANCE, "status": "solved",
        "payoff_provenance": context["payoff_provenance"],
        "players": context["players"], "route": context["route"], "period": context["period"], "payoff_unit": context["payoff_unit"],
        "row_strategies": [r1, r2], "column_strategies": [c1, c2], "labels": dict(game.get("labels") or {}),
        "number_format": "decimal" if any("." in y or "e-" in y.lower() for v in written.values() for y in v) else "exact",
        "payoff_matrix": outcomes, "payoffs_as_written": written,
        "symmetric_game": symmetric_game,
        "best_responses": {"row": best_row, "column": best_col},
        "dominant_strategies": dom,
        "pure_nash_equilibria": pure,
        "mixed_nash_equilibria": [{**m, "symmetric": symmetric_game and m["p_row_first"] == m["q_column_first"],
                                   "pareto_dominated_by": dominated_by(m["expected_payoffs"], outcomes)} for m in mixed],
        "equilibrium_continua": [{"from": {"p_row_first": a[0], "q_column_first": a[1], "expected_payoffs": payoff(*a)},
                                  "to": {"p_row_first": b[0], "q_column_first": b[1], "expected_payoffs": payoff(*b)}} for a, b in segments],
        "degenerate": bool(segments) or everything, "every_profile_is_an_equilibrium": everything,
        "pareto_efficient": [x for x in outcomes if not above[x]],
        "pareto_dominated": {x: v for x, v in above.items() if v},
        "joint_payoffs": total,
        "max_joint_payoff": {"profiles": [x for x in total if total[x] == best], "joint_payoff": best, **_scope(context)},
    }
    sol["max_joint_payoff"]["shown"] = {"el": show(best, sol, True), "en": show(best, sol, False)}
    sol["equilibrium_summary"] = _summary(sol)
    return {**sol, "interpretation": {"el": _interpretation(sol, True), "en": _interpretation(sol, False)}}


def _summary(sol: dict[str, Any]) -> dict[str, Any]:
    """How many equilibria there are and of which kind. ``count`` is None for a continuum."""
    pure, mixed, continua = len(sol["pure_nash_equilibria"]), len(sol["mixed_nash_equilibria"]), sol["equilibrium_continua"]
    inside = lambda c, k: 0 < c["from"][k] + c["to"][k] < 2  # noqa: E731    (the middle of the segment)
    if sol["every_profile_is_an_equilibrium"]:
        kind, interior = "every_profile", "continuum"
    elif continua:
        kind = "continuum"
        interior = "continuum" if any(inside(c, "p_row_first") and inside(c, "q_column_first") for c in continua) else "one" if mixed else "none"
    else:
        kind, interior = "unique" if pure + mixed == 1 else "multiple", "one" if mixed else "none"
    out = {"kind": kind, "count": None if sol["degenerate"] else pure + mixed, "pure": pure, "completely_mixed": interior}
    return {**out, "lines": {"el": _equilibrium_lines(sol, out, True), "en": _equilibrium_lines(sol, out, False)}}


def _scope(context: dict[str, Any]) -> dict[str, Any]:
    """What the sum of the two payoffs adds up, and what it leaves out."""
    if context["payoff_measure"] != "profits":
        return {"includes": "payoffs_of_the_two_players", "excludes": ["third_parties", "general_social_welfare"], "scope": {
            "el": "Το άθροισμα περιλαμβάνει μόνο τις αποδοχές των δύο παικτών. Δεν μετρά επιπτώσεις σε τρίτους ή τη γενική κοινωνική ευημερία.",
            "en": "The sum includes only the payoffs of the two players. It does not measure effects on third parties or general social welfare."}}
    who = context["passengers"]
    return {"includes": "profits_of_the_two_firms",
            "excludes": ["consumer_surplus", *(["passenger_welfare"] if who else []), "external_effects", "general_social_welfare"], "scope": {
                "el": f"Το άθροισμα περιλαμβάνει μόνο τα κέρδη των δύο εταιρειών. Δεν περιλαμβάνει πλεόνασμα καταναλωτών, {'ευημερία των επιβατών, ' if who else ''}"
                      "εξωτερικές επιπτώσεις ή τη γενική κοινωνική ευημερία.",
                "en": f"The sum includes only the profits of the two firms. It does not include consumer surplus, {'passenger welfare, ' if who else ''}"
                      "external effects or general social welfare."}}


def unreadable(e: GameError) -> dict[str, Any]:
    """A game that was not solved, and why: something the user can complete or correct, or a size the solver does not take."""
    return {"provenance": PROVENANCE, "status": "unreadable", "error": str(e), "error_el": e.el, "problem": e.problem,
            "reason_code": "UNSUPPORTED_METHOD" if e.unsupported else "CLARIFICATION_REQUIRED"}


def solve_question(question: str) -> dict[str, Any] | None:
    """parse + solve; an unreadable table comes back as {"status": "unreadable", "error": ..., "reason_code": ...}."""
    try:
        g = parse_game(question)
    except GameError as e:
        return unreadable(e)
    return None if g is None else solve(g)


# --------------------------------------------------------------- numbers
def f(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def decimal(x: Fraction) -> str | None:
    """The exact decimal form ("4.1"), or None when it does not end."""
    d, places = x.denominator, 0
    while d % 10 == 0:
        d, places = d // 10, places + 1
    twos = fives = 0
    while d % 2 == 0:
        d, twos = d // 2, twos + 1
    while d % 5 == 0:
        d, fives = d // 5, fives + 1
    if d != 1:
        return None
    places += max(twos, fives)
    n = abs(x.numerator) * 10 ** places // x.denominator
    digits = str(n).rjust(places + 1, "0")
    return ("-" if x < 0 else "") + (digits[:-places] + "." + digits[-places:] if places else digits)


LONG = 24                                            # characters: a longer number is shown in scientific notation


def _rounded(x: Fraction, places: int) -> str:
    n, d = abs(x.numerator) * 10 ** places, x.denominator
    digits = str((2 * n + d) // (2 * d)).rjust(places + 1, "0")
    return ("-" if x < 0 else "") + digits[:-places] + "." + digits[-places:]


def _scientific(x: Fraction) -> tuple[str, bool]:
    """(six significant digits, with a power of ten where the number is very large or very small, whether that is exact)."""
    n = abs(x)
    power = len(str(n.numerator)) - len(str(n.denominator))
    if n < Fraction(10) ** power:
        power -= 1
    if -5 < power < 12:
        out = _rounded(x, max(1, 6 - power)).rstrip("0").rstrip(".")
        return out, Fraction(out) == x
    m = _rounded(n / Fraction(10) ** power, 5)
    if m.startswith("10."):
        m, power = "1.00000", power + 1
    m = m.rstrip("0").rstrip(".")
    return f"{'-' if x < 0 else ''}{m}e{power}", Fraction(m) * Fraction(10) ** power == n


def _shown(x: Fraction, sol: dict[str, Any], el: bool) -> tuple[str, bool]:
    """(the number as the reader sees it, whether it is exact). Decimals only for a game that was given in decimals.

    A decimal that does not end is rounded to four places, or to as many as it takes not to look like a whole number:
    a probability of 0.00003 is never shown as 0 or as 1."""
    out = f(x) if sol["number_format"] != "decimal" else decimal(x)
    exact = out is not None
    if exact and len(out) > LONG:                    # too long to read: a power of ten when it is exact, else rounded
        out, exact = _scientific(x)
        out = out if exact else None
    if out is None and abs(x) < 10 ** 12:
        places = 4
        while places < LONG and set(_rounded(x, places).split(".")[1]) == {"0"}:
            places += 1
        near = round(x)
        if places < LONG:
            out = _rounded(x, places) if places == 4 else _rounded(x, places + 3).rstrip("0")
        elif near:                                   # next to a whole number, and not it
            out = f"{near} {'+' if x > near else '−'} {_scientific(abs(x - near))[0]}"
    if out is None:
        out, exact = _scientific(x)
    return out.replace(".", ",") if el else out, exact


def show(x: Fraction, sol: dict[str, Any], el: bool) -> str:
    out, exact = _shown(x, sol, el)
    return out if exact else f"≈{out}"


def _equals(x: Fraction, sol: dict[str, Any], el: bool) -> str:
    out, exact = _shown(x, sol, el)
    return f"{'=' if exact else '≈'} {out}"


def cell(sol: dict[str, Any], profile: str, el: bool) -> str:
    """The two payoffs of an outcome as the user wrote them. A semicolon separates decimals written with a comma."""
    a, b = (x.replace(".", ",") if el else x for x in sol["payoffs_as_written"][profile])
    return f"({a}{';' if el and sol['number_format'] == 'decimal' else ','} {b})"


def to_json(v: Any, decimals: bool | None = None) -> Any:
    """Numbers as exact strings: "4.1" in a game given in decimals, "3/8" otherwise or when the decimal form does not end."""
    if decimals is None:
        decimals = isinstance(v, dict) and v.get("number_format") == "decimal"
    if isinstance(v, Fraction):
        return (decimal(v) if decimals else None) or f(v)
    if isinstance(v, dict):
        return {str(a): to_json(b, decimals) for a, b in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_json(x, decimals) for x in v]
    return v


# --------------------------------------------------------------- which outputs a solution really contains
def delivered(sol: dict[str, Any]) -> list[str]:
    """The outputs of ``game_context.OUTPUTS`` that are present and complete in the structured solution. An equilibrium
    that does not exist is an answer; a field that is missing or empty is not."""
    mixed, continua = sol.get("mixed_nash_equilibria"), sol.get("equilibrium_continua")
    dom, best, joint = (sol.get(k) or {} for k in ("dominant_strategies", "best_responses", "max_joint_payoff"))
    has_mixed = isinstance(mixed, list) and isinstance(continua, list)
    ok = {
        "payoff_matrix": len(sol.get("payoff_matrix") or {}) == 4,
        "best_responses": all(len(best.get(k) or {}) == 2 for k in ("row", "column")),
        "pure_nash_equilibria": isinstance(sol.get("pure_nash_equilibria"), list),
        "dominant_strategies": all((dom.get(k) or {}).get("kind") in ("strict", "weak", "none") for k in ("row", "column")),
        "mixed_nash_equilibria": has_mixed,
        "mixed_expected_payoffs": has_mixed and all(len(m.get("expected_payoffs") or []) == 2
                                                    for m in [*mixed, *(e for c in continua for e in (c.get("from") or {}, c.get("to") or {}))]),
        "pareto_efficient": bool(sol.get("pareto_efficient")) and isinstance(sol.get("pareto_dominated"), dict),
        "max_joint_payoff": bool(joint.get("profiles")) and joint.get("joint_payoff") is not None,
        "interpretation": all((sol.get("interpretation") or {}).get(k) for k in ("el", "en")),
    }
    return [k for k in CTX.OUTPUTS if ok[k]]


# --------------------------------------------------------------- words, written from the structured solution only
def _table_name(profile: list[str]) -> str:
    return f"({profile[0]},{profile[1]})"


def _names(sol: dict[str, Any], el: bool) -> tuple[str, str]:
    p = sol.get("players")
    return (p["row"], p["column"]) if p else ("η γραμμή", "η στήλη") if el else ("the row player", "the column player")


def _and(items: list[str], el: bool) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + (" και " if el else " and ") + items[-1]


def _the(items: list[str], el: bool) -> str:
    """The outcomes with their Greek article, "το (A,B)" or "τα (A,B) και (B,A)"."""
    return (("το " if len(items) == 1 else "τα ") if el else "") + _and(items, el)


def _equilibrium_lines(sol: dict[str, Any], summary: dict[str, Any], el: bool) -> list[str]:
    """Every equilibrium that is not a pure one, and how many there are in all. The answer and the interface print these."""
    row, col = _names(sol, el)
    (r1, r2), (c1, _) = sol["row_strategies"], sol["column_strategies"]
    n = lambda x: show(x, sol, el)  # noqa: E731
    pays = lambda e: f"{n(e['expected_payoffs'][0])} {'και' if el else 'and'} {n(e['expected_payoffs'][1])}"  # noqa: E731
    L: list[str] = []
    for x in sol["mixed_nash_equilibria"]:
        p, q = x["p_row_first"], x["q_column_first"]
        if x["symmetric"]:
            L.append(f"Συμμετρική ισορροπία σε μικτές στρατηγικές: κάθε παίκτης παίζει {r1} με πιθανότητα p({r1}) {_equals(p, sol, el)} και {r2} με "
                     f"πιθανότητα {n(1 - p)}. Αναμενόμενη αποδοχή κάθε παίκτη: {n(x['expected_payoffs'][0])}." if el else
                     f"Symmetric mixed-strategy equilibrium: each player plays {r1} with probability p({r1}) {_equals(p, sol, el)} and {r2} with "
                     f"probability {n(1 - p)}. Expected payoff of each player: {n(x['expected_payoffs'][0])}.")
        else:
            L.append(f"Ισορροπία σε μικτές στρατηγικές: {row} παίζει {r1} με πιθανότητα {n(p)}, {col} παίζει {c1} με πιθανότητα {n(q)}. "
                     f"Αναμενόμενες αποδοχές: {pays(x)}." if el else
                     f"Mixed-strategy equilibrium: {row} plays {r1} with probability {n(p)}, {col} plays {c1} with "
                     f"probability {n(q)}. Expected payoffs: {pays(x)}.")
    if summary["kind"] == "every_profile":
        return L + ["Εκφυλισμένη περίπτωση: και οι δύο παίκτες αδιαφορούν πάντα, άρα κάθε συνδυασμός στρατηγικών, καθαρών ή μικτών, είναι ισορροπία. "
                    "Οι αναμενόμενες αποδοχές είναι ο μέσος των τεσσάρων αποτελεσμάτων του πίνακα, σταθμισμένος με τις πιθανότητές τους." if el else
                    "Degenerate case: both players are always indifferent, so every profile, pure or mixed, is an equilibrium. "
                    "The expected payoffs are the average of the four outcomes of the table, weighted by their probabilities."]
    both = ("και οι δύο παίκτες δίνουν θετική πιθανότητα και στις δύο στρατηγικές τους" if el
            else "both players give positive probability to both of their strategies")
    if summary["kind"] == "continuum":
        at = lambda e: (f"(p={n(e['p_row_first'])}, q={n(e['q_column_first'])}), με αναμενόμενες αποδοχές {pays(e)}" if el  # noqa: E731
                        else f"(p={n(e['p_row_first'])}, q={n(e['q_column_first'])}), with expected payoffs {pays(e)}")
        L.append("Εκφυλισμένη περίπτωση: υπάρχει συνεχές σύνολο ισορροπιών, όχι ένα σημείο. " + " ".join(
            f"Από {at(c['from'])}, έως {at(c['to'])}." for c in sol["equilibrium_continua"])
            + f" Εδώ p είναι η πιθανότητα με την οποία {row} παίζει {r1} και q η πιθανότητα με την οποία {col} παίζει {c1}. Ανάμεσα στα άκρα οι αποδοχές μεταβάλλονται γραμμικά." if el else
            "Degenerate case: there is a continuum of equilibria, not a single point. " + " ".join(
                f"From {at(c['from'])}, to {at(c['to'])}." for c in sol["equilibrium_continua"])
            + f" Here p is the probability with which {row} plays {r1} and q the probability with which {col} plays {c1}. Between the end points the payoffs change linearly.")
        L.append((f"Μέσα στο σύνολο υπάρχουν και πλήρως μικτές (εσωτερικές) ισορροπίες, όπου {both}." if el
                  else f"The set also contains completely mixed (interior) equilibria, where {both}.") if summary["completely_mixed"] == "continuum" else
                 ("Καμία από αυτές δεν είναι πλήρως μικτή (εσωτερική): σε καθεμία τουλάχιστον ένας παίκτης παίζει μία μόνο στρατηγική." if el
                  else "None of them is completely mixed (interior): in each, at least one player uses a single strategy."))
        return L
    total, pure = summary["count"], [_table_name(x) for x in sol["pure_nash_equilibria"]]
    none = f"Δεν υπάρχει πλήρως μικτή (εσωτερική) ισορροπία, δηλαδή ισορροπία όπου {both}." if el else f"There is no completely mixed (interior) equilibrium, that is, one where {both}."
    if summary["completely_mixed"] == "none":
        L.append((f"Το παίγνιο έχει ακριβώς μία ισορροπία Nash, το {pure[0]}, σε καθαρές στρατηγικές. " if total == 1 else
                  f"Το παίγνιο έχει συνολικά {total} ισορροπίες Nash, όλες σε καθαρές στρατηγικές. ") + none if el else
                 (f"The game has exactly one Nash equilibrium, {pure[0]}, in pure strategies. " if total == 1 else
                  f"The game has {total} Nash equilibria in all, every one in pure strategies. ") + none)
    elif total == 1:
        L.append(f"Είναι η μοναδική ισορροπία Nash του παιγνίου και είναι πλήρως μικτή (εσωτερική): {both}." if el
                 else f"It is the only Nash equilibrium of the game and it is completely mixed (interior): {both}.")
    else:
        L.append(f"Το παίγνιο έχει συνολικά {total} ισορροπίες Nash: {len(pure)} σε καθαρές στρατηγικές και {total - len(pure)} πλήρως μικτή (εσωτερική)." if el
                 else f"The game has {total} Nash equilibria in all: {len(pure)} in pure strategies and {total - len(pure)} completely mixed (interior).")
    return L


def _interpretation(sol: dict[str, Any], el: bool) -> list[str]:
    """What the solution means and where it stops, sentence by sentence. Every number and name comes from ``sol``."""
    row, col = _names(sol, el)
    pure = [_table_name(x) for x in sol["pure_nash_equilibria"]]
    L: list[str] = []

    def values(x: str) -> str:
        a, b = (v.replace(".", ",") if el else v for v in sol["payoffs_as_written"][x])
        return f"{row} {a}, {col} {b}" if sol.get("players") else f"{a} {'και' if el else 'and'} {b}"

    if not pure:
        L.append("Δεν υπάρχει ισορροπία Nash σε καθαρές στρατηγικές. Υπάρχει όμως σε μικτές: κάθε παίκτης επιλέγει με πιθανότητες που αφήνουν τον άλλον "
                 "αδιάφορο ανάμεσα στις δύο στρατηγικές του." if el else
                 "There is no Nash equilibrium in pure strategies. There is one in mixed strategies: each player chooses with probabilities that leave the other "
                 "indifferent between its two strategies.")
    if sol["degenerate"]:
        L.append("Οι ισορροπίες είναι άπειρες, γιατί τουλάχιστον ένας παίκτης αδιαφορεί ανάμεσα στις στρατηγικές του. Η θεωρία δεν επιλέγει μία από αυτές." if el else
                 "There are infinitely many equilibria, because at least one player is indifferent between its strategies. The theory does not select one of them.")
    for x in pure:
        only = len(pure) == 1
        L.append((f"{'Η μοναδική ισορροπία' if only else 'Ισορροπία'} Nash σε καθαρές στρατηγικές είναι το {x} ({values(x)}): κανένας παίκτης δεν κερδίζει "
                  "περισσότερο αν αλλάξει μόνος του επιλογή.") if el else
                 f"{'The only Nash equilibrium' if only else 'A Nash equilibrium'} in pure strategies is {x} ({values(x)}): no player gains by changing its own choice alone.")
        above = sol["pareto_dominated"].get(x)
        if not above:
            L.append(f"Το {x} είναι Pareto-efficient." if el else f"{x} is Pareto-efficient.")
            continue
        L.append(f"Το {x} είναι Pareto-dominated από {_the([f'{y} ({values(y)})' for y in above], el)}." if el
                 else f"{x} is Pareto-dominated by {_and([f'{y} ({values(y)})' for y in above], el)}.")
        loose = [y for y in above if y not in pure]
        if loose:
            one = len(loose) == 1
            L.append((f"{'Το' if one else 'Τα'} {_and(loose, el)} δεν είναι {'ισορροπία' if one else 'ισορροπίες'}: τουλάχιστον ένας παίκτης κερδίζει περισσότερο αν αλλάξει "
                      f"μόνος του επιλογή. Το παίγνιο δεν περιέχει μηχανισμό συνεργασίας που να {'το' if one else 'τα'} εξασφαλίζει.") if el else
                     f"{_and(loose, el)} {'is not an equilibrium' if one else 'are not equilibria'}: at least one player gains by changing its own choice alone. "
                     f"The game contains no cooperation mechanism that would secure {'it' if one else 'them'}.")
    for m in sol["mixed_nash_equilibria"]:
        if m["pareto_dominated_by"]:
            L.append(f"Η ισορροπία σε μικτές στρατηγικές είναι Pareto-dominated από {_the(m['pareto_dominated_by'], el)}." if el
                     else f"The mixed-strategy equilibrium is Pareto-dominated by {_and(m['pareto_dominated_by'], el)}.")
    L.append(f"Pareto-efficient, μεταξύ των τεσσάρων συνδυασμών του πίνακα: {_and(sol['pareto_efficient'], el)}." if el
             else f"Pareto-efficient, among the four outcomes of the table: {_and(sol['pareto_efficient'], el)}.")
    L.append("Μια ισορροπία Nash δεν είναι απαραίτητα Pareto-efficient." if el else "A Nash equilibrium is not necessarily a Pareto-efficient outcome.")
    L.append("Όρια: στατικό παίγνιο μίας περιόδου, με πλήρη πληροφόρηση και μόνο τις αποδοχές της ερώτησης. Δεν προβλέπει τι έκαναν ή θα κάνουν οι παίκτες και "
             "δεν δείχνει αιτιακή σχέση." if el else
             "Limits: a static one-shot game with complete information and only the payoffs of the question. It does not predict what the players did or will do, "
             "and it shows no causal effect.")
    return L


def table(sol: dict[str, Any], el: bool = False) -> list[dict[str, str]]:
    p = sol.get("players")
    corner = f"{p['row']} / {p['column']}" if p else ""
    return [{corner: r, **{c: cell(sol, f"({r},{c})", el) for c in sol["column_strategies"]}} for r in sol["row_strategies"]]


def _setting(sol: dict[str, Any], el: bool) -> list[str]:
    """Players, route, period and strategies, for what the question declares."""
    L, p, when = [], sol["players"], sol["period"]
    if p:
        L.append(f"Παίκτες: {p['row']} (γραμμή) και {p['column']} (στήλη)." if el else f"Players: {p['row']} (row) and {p['column']} (column).")
    where = [f"{'Διαδρομή' if el else 'Route'}: {sol['route']}."] if sol["route"] else []
    if when:
        written = f" ({when['as_written']})" if el and when["as_written"].upper() != when["quarter"] else ""
        where.append(f"{'Περίοδος' if el else 'Period'}: {when['quarter']}{written}.")
    if where:
        L.append(" ".join(where))
    if sol["labels"]:
        names = dict.fromkeys([*sol["row_strategies"], *sol["column_strategies"]])
        L.append(("Στρατηγικές: " if el else "Strategies: ") + ("· " if el else "; ").join(f"{s} = {sol['labels'][s]}" for s in names if s in sol["labels"]) + ".")
    return L


def text(sol: dict[str, Any], el: bool) -> str:
    """The answer, written from the structured solution only."""
    if sol["status"] != "solved":
        why = (sol.get("error_el") if el else None) or sol["error"]
        if sol.get("reason_code") == "UNSUPPORTED_METHOD":
            return (f"Το παίγνιό σου δεν επιλύθηκε: {why}. Λύνονται παίγνια δύο παικτών με δύο στρατηγικές ο καθένας. Ο πίνακας δεν περικόπηκε και δεν χρησιμοποιήθηκε άλλο παίγνιο."
                    if el else f"Your game was not solved: {why}. The solver takes two players with two strategies each. The table was not cut down and no other game was used in its place.")
        return (f"Το παίγνιό σου δεν επιλύθηκε: {why}. Τίποτα δεν συμπληρώθηκε και δεν χρησιμοποιήθηκε άλλο παίγνιο. "
                "Γράψε και τα τέσσερα αποτελέσματα, με πεπερασμένους αριθμούς, στη μορφή (I,N) = (2,5; 3): πρώτα η στρατηγική και η αποδοχή της γραμμής, μετά της στήλης." if el else
                f"Your game was not solved: {why}. Nothing was filled in and no other game was used in its place. "
                "Write all four outcomes, with finite numbers, in the form (I,N) = (2.5; 3): the strategy and the payoff of the row player first, then those of the column player.")
    r1, r2 = sol["row_strategies"]
    c1, c2 = sol["column_strategies"]
    row, col = _names(sol, el)
    first = lambda s: s[:1].upper() + s[1:]  # noqa: E731
    dom, best, origin = sol["dominant_strategies"], sol["best_responses"], sol["payoff_provenance"]
    n = lambda x: show(x, sol, el)  # noqa: E731
    either, sep = (" ή ", "· ") if el else (" or ", "; ")
    unit = sol["payoff_unit"]
    L = ["Το παίγνιο που έδωσες επιλύθηκε με ντετερμινιστικό υπολογισμό και ακριβή αριθμητική." if el
         else "The game you gave was solved by deterministic code with exact arithmetic.", origin["statement"]["el" if el else "en"]]
    if origin["declared"] and origin["type"] in ("observed_monetary", "model_based_estimated") and origin["sources"]:
        L[-1] += (f" Πηγές που αναφέρει η ερώτηση: {', '.join(origin['sources'])}. Το KAIROS δεν τις έλεγξε." if el
                  else f" Sources named in the question: {', '.join(origin['sources'])}. KAIROS did not check them.")
    setting = _setting(sol, el)
    L += ["", *setting] if setting else []
    head = (f"Πίνακας αποδοχών{f', σε {unit}' if unit else ''} (πρώτα {row}, μετά {col}):" if el
            else f"Payoff matrix{f', in {unit}' if unit else ''} ({row} first, {col} second):")
    L += ["", head]
    L += [f"• {r} απέναντι σε {c}: {cell(sol, f'({r},{c})', el)}" if el else f"• {r} against {c}: {cell(sol, f'({r},{c})', el)}" for r in (r1, r2) for c in (c1, c2)]
    L += ["", "Βέλτιστες αποκρίσεις:" if el else "Best responses:"]
    against = "απέναντι σε" if el else "against"
    L += [f"• {first(row)}, {against} {c}: {either.join(best['row'][c])}." for c in (c1, c2)]
    L += [f"• {first(col)}, {against} {r}: {either.join(best['column'][r])}." for r in (r1, r2)]
    kinds = {"strict": "αυστηρά κυρίαρχη", "weak": "ασθενώς κυρίαρχη"} if el else {"strict": "strictly dominant", "weak": "weakly dominant"}
    if dom["row"]["strategy"] is None and dom["column"]["strategy"] is None:
        L += ["", "Κυρίαρχες στρατηγικές: καμία, για κανέναν παίκτη." if el else "Dominant strategies: none, for either player."]
    else:
        none = "καμία" if el else "none"
        L += ["", ("Κυρίαρχες στρατηγικές: " if el else "Dominant strategies: ") + sep.join(
            f"{who.removeprefix('η ' if el else 'the ')}: " + (f"{d['strategy']} ({kinds[d['kind']]})" if d["strategy"] else none)
            for who, d in ((row, dom["row"]), (col, dom["column"]))) + "."]
    pure = ", ".join(_table_name(x) for x in sol["pure_nash_equilibria"])
    L += ["", f"Ισορροπίες Nash σε καθαρές στρατηγικές: {pure or 'καμία'}." if el else f"Pure-strategy Nash equilibria: {pure or 'none'}."]
    L += sol["equilibrium_summary"]["lines"]["el" if el else "en"]

    L += ["", f"Αποτελέσματα Pareto-efficient: {', '.join(sol['pareto_efficient'])}." if el else f"Pareto-efficient outcomes: {', '.join(sol['pareto_efficient'])}."]
    L += [f"Pareto-dominated: το {x} από {_the(v, el)}." if el else f"Pareto-dominated: {x} by {_and(v, el)}." for x, v in sol["pareto_dominated"].items()]

    top = sol["max_joint_payoff"]
    many = len(top["profiles"]) > 1
    of = f" {unit}" if unit else ""
    L += ["", (f"{'Αποτελέσματα' if many else 'Αποτέλεσμα'} μέγιστου αθροίσματος αποδοχών των δύο παικτών: {_and(top['profiles'], el)}, με άθροισμα {n(top['joint_payoff'])}{of}. "
               "Όλα τα αθροίσματα: ") if el else
          (f"{'Outcomes that maximise' if many else 'Outcome that maximises'} the sum of the two players’ payoffs: {_and(top['profiles'], el)}, with a sum of "
           f"{n(top['joint_payoff'])}{of}. All sums: ")]
    L[-1] += sep.join(f"{x} → {n(v)}" for x, v in sol["joint_payoffs"].items()) + "."
    eqs = {_table_name(x) for x in sol["pure_nash_equilibria"]}
    hit = [x for x in top["profiles"] if x in eqs]
    if hit:
        one, open_ = len(hit) == 1, len(eqs) > 1
        L.append(f"{'Το' if one else 'Τα'} {_and(hit, el)} είναι και {'ισορροπία' if one else 'ισορροπίες'} Nash"
                 + (f"{', αλλά όχι η μόνη' if len(eqs) > len(hit) else ''}· η θεωρία δεν επιλέγει από μόνη της ποια θα προκύψει." if open_ else ".") if el else
                 f"{_and(hit, el)} {'is also a Nash equilibrium' if one else 'are also Nash equilibria'}"
                 + (f"{', but not the only one' if len(eqs) > len(hit) else ''}; the theory does not select which one will occur." if open_ else "."))
    else:
        L.append("Κανένα αποτέλεσμα μέγιστου αθροίσματος δεν είναι ισορροπία σε καθαρές στρατηγικές." if el
                 else "No outcome with the largest sum is an equilibrium in pure strategies.")
    L.append(top["scope"]["el" if el else "en"])

    L += ["", "Ερμηνεία:" if el else "Interpretation:"] + [f"• {x}" for x in sol["interpretation"]["el" if el else "en"]]
    L += ["", "Το σταθερό παίγνιο ανταγωνισμού του KAIROS και η εκπαιδευμένη πολιτική του δεν χρησιμοποιήθηκαν εδώ." if el
          else "KAIROS's own fixed competition game and its trained policy were not used here."]
    return "\n".join(L)
