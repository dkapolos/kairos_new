"""An independent solver for two-player games, used only to check the application.

It imports nothing from ``kairos`` and is built on another algorithm. The application looks at the corner and break points
of the two best-response graphs. This one enumerates supports: for every pair of supports (I, J) the condition on the
column player's mixture is "every strategy of I is a best reply", the condition on the row player's mixture is "every
strategy of J is a best reply", and the equilibria with these supports are the product of the two solution sets. The
union over all pairs is the whole equilibrium set, degenerate games included. All arithmetic is in exact fractions.

``analyse(a)`` takes the payoffs of a 2x2 game in the order (r1,c1) (r1,c2) (r2,c1) (r2,c2), row player first in each
pair, and returns the results. Strategies are 0 and 1. A mixture is the probability of strategy 0.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product

ZERO, ONE = F(0), F(1)


# ------------------------------------------------------------------ any size: pure equilibria by the definition
def pure_equilibria(u, v):
    """Pure Nash equilibria of an n x m bimatrix game: no single deviation pays."""
    n, m = len(u), len(u[0])
    return [(i, j) for i in range(n) for j in range(m)
            if not any(u[k][j] > u[i][j] for k in range(n)) and not any(v[i][k] > v[i][j] for k in range(m))]


# ------------------------------------------------------------------ 2x2: the whole equilibrium set
def _solutions(gain0, gain1, own, other):
    """Mixtures x of the opponent, inside the support ``other``, against which every strategy in ``own`` is a best reply.

    gain0 and gain1 are the advantage of own strategy 0 over 1 when the opponent plays strategy 0 or 1 for sure; against
    the mixture x it is x*gain0 + (1-x)*gain1. The answer is None or a closed interval (lo, hi) whose interior, or single
    point, belongs to the set."""
    if other == (0,):
        lo = hi = ONE
    elif other == (1,):
        lo = hi = ZERO
    else:
        lo, hi = ZERO, ONE
    at = lambda x: x * gain0 + (1 - x) * gain1  # noqa: E731
    fits = {(0,): lambda g: g >= 0, (1,): lambda g: g <= 0, (0, 1): lambda g: g == 0}[own]
    if lo == hi:
        return (lo, hi) if fits(at(lo)) else None
    if gain0 == gain1:                                    # the advantage does not depend on x
        return (lo, hi) if fits(gain0) else None
    root = gain1 / (gain1 - gain0)
    if own == (0, 1):
        return (root, root) if ZERO < root < ONE else None
    inside = [x for x in (root / 2 if root > 0 else F(1, 2), (1 + root) / 2 if root < 1 else F(1, 2))
              if ZERO < x < ONE and fits(at(x))]          # a sign on each side of the root decides which part is left
    if not inside:
        return None
    x = inside[0]
    if not ZERO < root < ONE:
        return (ZERO, ONE)
    return (root, ONE) if x > root else (ZERO, root)


def equilibrium_boxes(a):
    """The equilibrium set as a union of boxes [p_lo, p_hi] x [q_lo, q_hi]. Points and segments are degenerate boxes."""
    u, v = [F(x) for x in a[0::2]], [F(x) for x in a[1::2]]
    row = (u[0] - u[2], u[1] - u[3])                      # advantage of r1 over r2 against c1, against c2
    col = (v[0] - v[1], v[2] - v[3])                      # advantage of c1 over c2 against r1, against r2
    boxes = []
    for i, j in product(((0,), (1,), (0, 1)), repeat=2):
        q, p = _solutions(*row, i, j), _solutions(*col, j, i)
        if p and q:
            boxes.append((*p, *q))
    return boxes


def contains(boxes, p, q):
    return any(pl <= p <= ph and ql <= q <= qh for pl, ph, ql, qh in boxes)


def cells(*box_lists):
    """Finitely many points that decide whether unions of boxes are the same set: every break point and every midpoint."""
    def axis(k):
        xs = sorted({ZERO, ONE, *(b[k + d] for boxes in box_lists for b in boxes for d in (0, 1))})
        return xs + [(x + y) / 2 for x, y in zip(xs, xs[1:])]
    return list(product(axis(0), axis(2)))


def same_set(x, y):
    return all(contains(x, p, q) == contains(y, p, q) for p, q in cells(x, y))


def expected(a, p, q):
    """Expected payoffs, summed over the whole distribution of the four outcomes."""
    w = [p * q, p * (1 - q), (1 - p) * q, (1 - p) * (1 - q)]
    assert sum(w) == 1 and min(w) >= 0
    return [sum(x * F(y) for x, y in zip(w, a[0::2])), sum(x * F(y) for x, y in zip(w, a[1::2]))]


# ------------------------------------------------------------------ everything else, straight from the definitions
def _dominance(mine):
    """mine[s][o]: my payoff from strategy s against o. (strategy or None, "strict" | "weak" | "none")."""
    for s in (0, 1):
        t = 1 - s
        if mine[s][0] > mine[t][0] and mine[s][1] > mine[t][1]:
            return s, "strict"
    for s in (0, 1):
        t = 1 - s
        if mine[s][0] >= mine[t][0] and mine[s][1] >= mine[t][1] and mine[s] != mine[t]:
            return s, "weak"
    return None, "none"


def analyse(a):
    a = [F(x) for x in a]
    u, v = [[a[0], a[2]], [a[4], a[6]]], [[a[1], a[3]], [a[5], a[7]]]
    out = [(i, j) for i in (0, 1) for j in (0, 1)]
    pay = {(i, j): (u[i][j], v[i][j]) for i, j in out}
    boxes = equilibrium_boxes(a)
    points = {(b[0], b[2]) for b in boxes if b[0] == b[1] and b[2] == b[3]}
    wide = [b for b in boxes if b[0] < b[1] or b[2] < b[3]]
    isolated = {x for x in points if not contains(wide, *x)}
    above = {x: [y for y in out if all(m >= n for m, n in zip(pay[y], pay[x])) and pay[y] != pay[x]] for x in out}
    joint = {x: sum(pay[x]) for x in out}
    top = sorted(joint.values())[-1]
    return {
        "best_row": {j: [i for i in (0, 1) if u[i][j] == max(u[0][j], u[1][j])] for j in (0, 1)},
        "best_column": {i: [j for j in (0, 1) if v[i][j] == max(v[i])] for i in (0, 1)},
        "pure": pure_equilibria(u, v),
        "dominant_row": _dominance(u), "dominant_column": _dominance([[v[0][0], v[1][0]], [v[0][1], v[1][1]]]),
        "boxes": boxes,
        "isolated_mixed": sorted(x for x in isolated if ZERO < x[0] < ONE or ZERO < x[1] < ONE),
        "completely_mixed_exists": any((b[0] < b[1] or ZERO < b[0] < ONE) and (b[2] < b[3] or ZERO < b[2] < ONE) for b in boxes),
        "continuum": bool(wide), "everything": any(b == (ZERO, ONE, ZERO, ONE) for b in boxes),
        "pareto_efficient": [x for x in out if not above[x]], "dominators": {x: above[x] for x in out if above[x]},
        "joint": joint, "max_joint": ([x for x in out if joint[x] == top], top),
    }
