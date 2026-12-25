"""A 2x2 game the USER wrote down, solved exactly by code.

This is not the ``competition`` workflow: that one solves KAIROS's own fixed EXPAND/HOLD/EXIT game and runs a
trained policy. Here the payoffs are the user's, nothing is estimated, and no language model takes part in
finding or restating the solution.

    (I,I) = (8,8)   (I,N) = (2,3)   (N,I) = (3,2)   (N,N) = (5,5)

``parse_game`` reads the four outcomes (row strategy first) and the names the question gives the strategies.
``solve`` returns best responses, dominant strategies, every pure equilibrium, every mixed equilibrium, and the
joint-payoff maximum, in exact fractions. Degenerate games (an indifferent player) have a continuum of
equilibria: it is described by its exact end points, never divided by zero and never replaced by one point.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

PROVENANCE = "deterministic_user_game_solver"

_NUM = r"[+\-−–]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?"
_NAME = r"[^\W\d_][\w'’-]{0,30}"
_OUTCOME = re.compile(rf"\(\s*({_NAME})\s*[,;/]\s*({_NAME})\s*\)\s*(?:=|:|->|→|≡|⇒)\s*\(?\s*({_NUM})\s*(?:;|,(?!\d)|,(?=\s*[\d+\-−–])|\s\|)\s*({_NUM})\s*\)?")
_CUE = re.compile(r"payoff|αποδοχ\w*|αποδόσ\w*|παίγνι\w*|παιγνί\w*|\bgame\b|nash|πίνακα\s+αποδ", re.I)


class GameError(ValueError):
    """The question contains a payoff table that cannot be read as a complete 2x2 game."""


def _frac(tok: str) -> Fraction:
    t = re.sub(r"\s+", "", tok).replace("−", "-").replace("–", "-").replace(",", ".").lstrip("+")
    if "/" in t:
        a, b = t.split("/")
        if Fraction(b) == 0:
            raise GameError("a payoff has a zero denominator")
        return Fraction(a) / Fraction(b)
    return Fraction(t)


def has_user_game(question: str) -> bool:
    """True when the question spells out payoffs per strategy profile (complete or not)."""
    q = question or ""
    return len(_OUTCOME.findall(q)) >= 2 and bool(_CUE.search(q) or len(_OUTCOME.findall(q)) >= 4)


def parse_game(question: str) -> dict[str, Any] | None:
    """The user's game, or None when the question has none. Raises GameError for an incomplete, contradictory
    or larger-than-2x2 table: it is reported, never completed or cut down."""
    q = question or ""
    if not has_user_game(q):
        return None
    cells: dict[tuple[str, str], tuple[Fraction, Fraction]] = {}
    rows: list[str] = []
    cols: list[str] = []
    for m in _OUTCOME.finditer(q):
        r, c = m.group(1), m.group(2)
        val = (_frac(m.group(3)), _frac(m.group(4)))
        if cells.get((r, c), val) != val:
            raise GameError(f"the outcome ({r},{c}) is given two different payoffs")
        cells[(r, c)] = val
        if r not in rows:
            rows.append(r)
        if c not in cols:
            cols.append(c)
    if set(rows) == set(cols):
        cols = list(rows)
    if len(rows) != 2 or len(cols) != 2:
        raise GameError(f"only 2x2 games are supported; the table names {len(rows)} row and {len(cols)} column strategies")
    missing = [f"({r},{c})" for r in rows for c in cols if (r, c) not in cells]
    if missing:
        raise GameError("the payoff table is incomplete: no payoff for " + ", ".join(missing))
    names: dict[str, str] = {}
    for s in dict.fromkeys(rows + cols):          # "I = invest in ...": the question's own wording, quoted back
        m = re.search(rf"(?<![\w(,]){re.escape(s)}[ \t]*(?::=|=|:)[ \t]*([^\n=()]{{2,160}})", q)
        if m:
            names[s] = m.group(1).strip().rstrip(" ,.;")
    return {"row_strategies": rows, "column_strategies": cols, "labels": names,
            "payoffs": {f"({r},{c})": [cells[(r, c)][0], cells[(r, c)][1]] for r in rows for c in cols}}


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


def solve(game: dict[str, Any]) -> dict[str, Any]:
    """Every equilibrium of the 2x2 game, exactly. p = Pr(row plays its first strategy), q = Pr(column plays its first)."""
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
    return {
        "provenance": PROVENANCE, "status": "solved",
        "payoffs_are": "hypothetical units supplied by the user; not estimated from data",
        "row_strategies": [r1, r2], "column_strategies": [c1, c2], "labels": dict(game.get("labels") or {}),
        "payoff_matrix": {x: list(game["payoffs"][x]) for x in game["payoffs"]},
        "symmetric_game": symmetric_game,
        "best_responses": {"row": best_row, "column": best_col},
        "dominant_strategies": dom,
        "pure_nash_equilibria": pure,
        "mixed_nash_equilibria": [{**m, "symmetric": symmetric_game and m["p_row_first"] == m["q_column_first"]} for m in mixed],
        "equilibrium_continua": [{"from": {"p_row_first": a[0], "q_column_first": a[1]}, "to": {"p_row_first": b[0], "q_column_first": b[1]}}
                                 for a, b in segments],
        "degenerate": bool(segments) or everything, "every_profile_is_an_equilibrium": everything,
        "joint_payoffs": total, "social_optimum": {"profiles": [x for x in total if total[x] == best], "joint_payoff": best},
    }


def solve_question(question: str) -> dict[str, Any] | None:
    """parse + solve; an unreadable table comes back as {"status": "unreadable", "error": ...}."""
    try:
        g = parse_game(question)
    except GameError as e:
        return {"provenance": PROVENANCE, "status": "unreadable", "error": str(e)}
    return None if g is None else solve(g)


# --------------------------------------------------------------- output
def f(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def to_json(v: Any) -> Any:
    """Fractions as exact strings ("3/8"); everything else unchanged."""
    if isinstance(v, Fraction):
        return f(v)
    if isinstance(v, dict):
        return {str(a): to_json(b) for a, b in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_json(x) for x in v]
    return v


def table(sol: dict[str, Any]) -> list[dict[str, str]]:
    m = sol["payoff_matrix"]
    return [{"": r, **{c: f"({f(m[f'({r},{c})'][0])}, {f(m[f'({r},{c})'][1])})" for c in sol["column_strategies"]}}
            for r in sol["row_strategies"]]


_UNREADABLE_EL = {
    "incomplete": "ο πίνακας αποδοχών δεν είναι πλήρης", "2x2": "υποστηρίζονται μόνο παίγνια 2×2",
    "two different": "το ίδιο αποτέλεσμα έχει δύο διαφορετικές αποδοχές", "zero denominator": "μια αποδοχή έχει μηδενικό παρονομαστή"}


def text(sol: dict[str, Any], el: bool) -> str:
    """The answer, written from the structured solution only."""
    if sol["status"] != "solved":
        if el:
            why = next((g for k, g in _UNREADABLE_EL.items() if k in sol["error"]), "ο πίνακας δεν διαβάζεται")
            return (f"Το παίγνιό σου δεν επιλύθηκε: {why} ({sol['error']}). Δεν συμπληρώθηκε και δεν αντικαταστάθηκε με άλλο παίγνιο. "
                    "Γράψε και τα τέσσερα αποτελέσματα στη μορφή (I,N) = (2,3).")
        return (f"Your game was not solved: {sol['error']}. Nothing was filled in and no other game was used in its place. "
                "Write all four outcomes in the form (I,N) = (2,3).")
    r1, r2 = sol["row_strategies"]
    c1, c2 = sol["column_strategies"]
    m, dom = sol["payoff_matrix"], sol["dominant_strategies"]
    cell = lambda r, c: f"({f(m[f'({r},{c})'][0])}, {f(m[f'({r},{c})'][1])})"  # noqa: E731
    L: list[str] = []
    if el:
        L.append("Το παίγνιο που έδωσες επιλύθηκε με ντετερμινιστικό υπολογισμό σε ακριβή κλάσματα. Οι αποδοχές είναι οι "
                 "υποθετικές μονάδες της ερώτησης, όχι εμπειρικά εκτιμήματα.")
        if sol["labels"]:
            L.append("Στρατηγικές: " + "· ".join(f"{s} = {sol['labels'][s]}" for s in dict.fromkeys([r1, r2, c1, c2]) if s in sol["labels"]) + ".")
        L += ["", "Πίνακας αποδοχών (πρώτα η επιχείρηση της γραμμής, μετά της στήλης):"]
        L += [f"• {r} απέναντι σε {c}: {cell(r, c)}" for r in (r1, r2) for c in (c1, c2)]
        L += ["", "Βέλτιστες αποκρίσεις:"]
        L += [f"• Αν η στήλη παίξει {c}, η γραμμή προτιμά {' ή '.join(sol['best_responses']['row'][c])}." for c in (c1, c2)]
        L += [f"• Αν η γραμμή παίξει {r}, η στήλη προτιμά {' ή '.join(sol['best_responses']['column'][r])}." for r in (r1, r2)]
        kinds = {"strict": "αυστηρά κυρίαρχη", "weak": "ασθενώς κυρίαρχη"}
        if dom["row"]["strategy"] is None and dom["column"]["strategy"] is None:
            L += ["", "Κυρίαρχες στρατηγικές: καμία, για κανέναν παίκτη."]
        else:
            L += ["", "Κυρίαρχες στρατηγικές: " + "· ".join(
                f"{who}: " + (f"{d['strategy']} ({kinds[d['kind']]})" if d["strategy"] else "καμία")
                for who, d in (("γραμμή", dom["row"]), ("στήλη", dom["column"]))) + "."]
        eq = ", ".join(f"({a},{b})" for a, b in sol["pure_nash_equilibria"])
        L += ["", f"Ισορροπίες Nash σε καθαρές στρατηγικές: {eq}." if eq else "Ισορροπίες Nash σε καθαρές στρατηγικές: καμία."]
        for x in sol["mixed_nash_equilibria"]:
            p, q, (u, v) = x["p_row_first"], x["q_column_first"], x["expected_payoffs"]
            if x["symmetric"]:
                L.append(f"Συμμετρική ισορροπία σε μικτές στρατηγικές: κάθε παίκτης παίζει {r1} με πιθανότητα p({r1}) = {f(p)} και {r2} με "
                         f"πιθανότητα {f(1 - p)}. Αναμενόμενη απόδοση κάθε παίκτη: {f(u)}.")
            else:
                L.append(f"Ισορροπία σε μικτές στρατηγικές: η γραμμή παίζει {r1} με πιθανότητα {f(p)}, η στήλη παίζει {c1} με πιθανότητα {f(q)}. "
                         f"Αναμενόμενες αποδόσεις: {f(u)} και {f(v)}.")
        if sol["every_profile_is_an_equilibrium"]:
            L.append("Εκφυλισμένη περίπτωση: και οι δύο παίκτες αδιαφορούν πάντα, άρα κάθε συνδυασμός στρατηγικών, καθαρών ή μικτών, είναι ισορροπία.")
        elif sol["equilibrium_continua"]:
            L.append("Εκφυλισμένη περίπτωση: υπάρχει συνεχές σύνολο ισορροπιών, όχι ένα σημείο. " + " ".join(
                f"Από (p={f(s['from']['p_row_first'])}, q={f(s['from']['q_column_first'])}) έως (p={f(s['to']['p_row_first'])}, "
                f"q={f(s['to']['q_column_first'])})." for s in sol["equilibrium_continua"])
                + f" Εδώ p είναι η πιθανότητα του {r1} για τη γραμμή και q του {c1} για τη στήλη.")
        elif not sol["mixed_nash_equilibria"]:
            L.append("Δεν υπάρχει ισορροπία σε γνήσια μικτές στρατηγικές.")
        so = sol["social_optimum"]
        L += ["", f"Μέγιστο κοινό άθροισμα αποδοχών: {f(so['joint_payoff'])}, στο " + " και στο ".join(so["profiles"]) + ". Αθροίσματα: "
              + "· ".join(f"{x} → {f(v)}" for x, v in sol["joint_payoffs"].items()) + "."]
        eqs = {f"({a},{b})" for a, b in sol["pure_nash_equilibria"]}
        hit = [x for x in so["profiles"] if x in eqs]
        if hit:
            L.append(f"Το {hit[0]} είναι και ισορροπία Nash" + (", αλλά όχι η μόνη· η θεωρία δεν επιλέγει από μόνη της ποια θα προκύψει."
                                                               if len(eqs) > 1 else "."))
        else:
            L.append("Το κοινωνικά βέλτιστο αποτέλεσμα δεν είναι ισορροπία σε καθαρές στρατηγικές.")
        L += ["", "Το σταθερό παίγνιο ανταγωνισμού του KAIROS και η εκπαιδευμένη πολιτική του δεν χρησιμοποιήθηκαν εδώ."]
        return "\n".join(L)
    L.append("The game you gave was solved by deterministic code in exact fractions. The payoffs are the hypothetical units of the "
             "question, not empirical estimates.")
    if sol["labels"]:
        L.append("Strategies: " + "; ".join(f"{s} = {sol['labels'][s]}" for s in dict.fromkeys([r1, r2, c1, c2]) if s in sol["labels"]) + ".")
    L += ["", "Payoff matrix (row player first, column player second):"]
    L += [f"• {r} against {c}: {cell(r, c)}" for r in (r1, r2) for c in (c1, c2)]
    L += ["", "Best responses:"]
    L += [f"• If the column player plays {c}, the row player prefers {' or '.join(sol['best_responses']['row'][c])}." for c in (c1, c2)]
    L += [f"• If the row player plays {r}, the column player prefers {' or '.join(sol['best_responses']['column'][r])}." for r in (r1, r2)]
    if dom["row"]["strategy"] is None and dom["column"]["strategy"] is None:
        L += ["", "Dominant strategies: none, for either player."]
    else:
        L += ["", "Dominant strategies: " + "; ".join(
            f"{who}: " + (f"{d['strategy']} ({d['kind']}ly dominant)" if d["kind"] != "weak" else f"{d['strategy']} (weakly dominant)")
            if d["strategy"] else f"{who}: none" for who, d in (("row player", dom["row"]), ("column player", dom["column"]))) + "."]
    eq = ", ".join(f"({a},{b})" for a, b in sol["pure_nash_equilibria"])
    L += ["", f"Pure-strategy Nash equilibria: {eq or 'none'}."]
    for x in sol["mixed_nash_equilibria"]:
        p, q, (u, v) = x["p_row_first"], x["q_column_first"], x["expected_payoffs"]
        if x["symmetric"]:
            L.append(f"Symmetric mixed-strategy equilibrium: each player plays {r1} with probability p({r1}) = {f(p)} and {r2} with "
                     f"probability {f(1 - p)}. Expected payoff of each player: {f(u)}.")
        else:
            L.append(f"Mixed-strategy equilibrium: the row player plays {r1} with probability {f(p)}, the column player plays {c1} with "
                     f"probability {f(q)}. Expected payoffs: {f(u)} and {f(v)}.")
    if sol["every_profile_is_an_equilibrium"]:
        L.append("Degenerate case: both players are always indifferent, so every profile, pure or mixed, is an equilibrium.")
    elif sol["equilibrium_continua"]:
        L.append("Degenerate case: there is a continuum of equilibria, not a single point. " + " ".join(
            f"From (p={f(s['from']['p_row_first'])}, q={f(s['from']['q_column_first'])}) to (p={f(s['to']['p_row_first'])}, "
            f"q={f(s['to']['q_column_first'])})." for s in sol["equilibrium_continua"])
            + f" Here p is the row player's probability of {r1} and q the column player's probability of {c1}.")
    elif not sol["mixed_nash_equilibria"]:
        L.append("There is no equilibrium in genuinely mixed strategies.")
    so = sol["social_optimum"]
    L += ["", f"Largest joint payoff: {f(so['joint_payoff'])}, at " + " and at ".join(so["profiles"]) + ". Sums: "
          + "; ".join(f"{x} → {f(v)}" for x, v in sol["joint_payoffs"].items()) + "."]
    L += ["", "KAIROS's own fixed competition game and its trained policy were not used here."]
    return "\n".join(L)
