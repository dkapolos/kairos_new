"""Reading the payoff table of a game the user wrote down.

    (I,I) = (8,8)   (I,N) = (2,3)   (N,I) = (3,2)   (N,N) = (5,5)

A cell is read whole or refused: a third value, a word, "NaN", an infinite value or a number with two readings is an error
that names the cell. Nothing is dropped, filled in or guessed, because a wrong reading here gives a correct solution of
another game. ``wants_own_game`` says whether a question is about a game of its own at all, readable or not: such a
question never reaches KAIROS's own fixed competition game.

Numbers may be whole, decimal (point or comma), fractions, or in scientific notation. "1,250" is 1.25 or 1250: it is read
only when another payoff of the same table shows which of the two the comma means.
"""
from __future__ import annotations

import re
import unicodedata
from fractions import Fraction
from typing import Any

MAX_DIGITS = 400                                     # of one number, and the largest exponent: an answer stays readable


class GameError(ValueError):
    """The question has a payoff table, or asks for one to be solved, that cannot be read as a complete 2x2 game.

    ``problem`` is a stable name for the cause and ``unsupported`` tells a game of another size, which the solver cannot
    take, from a table that the user can complete or correct."""

    def __init__(self, en: str, el: str, problem: str, unsupported: bool = False):
        super().__init__(en)
        self.el, self.problem, self.unsupported = el, problem, unsupported


# ------------------------------------------------------------------ the notation
_WORD = r"[\w'’.%€$&+\-]"
NAME = rf"[^\W_]{_WORD}{{0,30}}(?:[ \t]+{_WORD}{{1,31}}){{0,5}}"
_QUOTED = rf"[\"'«“‘]?({NAME})[\"'»”’]?"
_SEP = r"\s*[,;/|]\s*"
_HEAD = re.compile(rf"\(\s*{_QUOTED}{_SEP}{_QUOTED}(?:{_SEP}{_QUOTED})?\s*\)\s*(?:=|:|->|→|≡|⇒)\s*")
_SIGN = r"[+\-−–]?"
_PLAIN = rf"{_SIGN}(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-−]?\d+)?(?:\s*/\s*\d+)?"
_BARE = re.compile(rf"{_PLAIN}(?:\s*[,;|]\s*{_PLAIN})*(?![\w%])")

_CUE = re.compile(r"payoff|αποδοχ\w*|αποδόσ\w*|παίγνι\w*|παιγνί\w*|\bgame\b|nash|equilibri|ισορροπί\w*|παίκτ\w*|\bplayers?\b|κυρίαρχ\w*\s+στρατηγικ|dominant\s+strateg", re.I)
_LOOKALIKE = str.maketrans("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧο", "ABEZHIKMNOPTYXo")


def fold(name: str) -> str:
    """One key for names that look the same: a Greek capital and its Latin twin, or two spacings."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", name)).strip().translate(_LOOKALIKE)


def _cells(q: str) -> list[dict[str, Any]]:
    """Every "(name, name) = ..." of the text with what follows the sign, unread."""
    out = []
    for m in _HEAD.finditer(q):
        i = m.end()
        opens = q[i:i + 1]
        if opens and opens in "([":
            stop = q.find(")" if opens == "(" else "]", i)
            line = q.find("\n", i)
            end = stop if stop >= 0 and (line < 0 or stop < line) else line if line >= 0 else len(q)
            raw, kind = q[i + 1:end], "pair"
            tail = re.match(r"[)\]][^\w\s(]*[\d.,]*\d", q[end:end + 40])       # "(5,2)5; 0)": the cell does not end where it closes
            raw += tail.group(0) if tail else ""
        else:
            b = _BARE.match(q, i)
            raw = b.group(0) if b else re.split(r"[(\n]", q[i:i + 200], maxsplit=1)[0].rstrip(" ,;|·.")
            tail = b and re.match(r"(?!\.\s)[^\w\n(]*[\d.,]*\d", q[b.end():b.end() + 40])      # "3,1 3": a number is left over
            raw += tail.group(0) if tail else ""
            kind = "pair" if b and re.search(r"[,;|]", raw) else "single" if b else "words"
        out.append({"names": [n for n in m.groups() if n], "raw": raw.strip(), "kind": kind})
    return out


def _outcomes(q: str) -> list[dict[str, Any]]:
    """The cells that belong to a payoff table. A citation "(Perloff, 2006): ..." or a description "(I,I) = both invest"
    beside the payoffs of the same outcome is not one of them."""
    cells = _cells(q)
    key = lambda c: tuple(fold(n) for n in c["names"])  # noqa: E731
    numeric = {key(c) for c in cells if c["kind"] == "pair" and re.search(r"\d", c["raw"])}
    known = {n for c in cells if c["kind"] == "pair" for n in key(c)}
    plain = [c for c in cells if c["kind"] != "pair" and (not known or set(key(c)) <= known)]
    keep_plain = bool(known) or len(plain) >= 2
    return [c for c in cells if (key(c) not in numeric or (c["kind"] == "pair" and re.search(r"\d", c["raw"])))
            and (c["kind"] == "pair" or (keep_plain and c in plain))]


# ------------------------------------------------------------------ is there a game of the user's own at all?
_YEAR = r"(?:19|20)\d\d"
_LOOSE = re.compile(rf"(?<![\w.,])(?!{_YEAR}\b){_SIGN}\d+(?:[.,]\d+)?(?![\w%]|\s*%)")
_PAIR = re.compile(rf"[(|\[]\s*(?!{_YEAR}\b){_SIGN}\d+(?:[.,]\d+)?\s*[,;]\s*(?!{_YEAR}\b){_SIGN}\d+(?:[.,]\d+)?\s*(?=[)|\]])")
_MATRIX = re.compile(rf"\[\s*[\[(]\s*{_SIGN}\d")
_GAME = re.compile(r"παίγνι\w*|παιγνί\w*|\bgame\b|\bnash\b", re.I)
_PAYOFF = re.compile(r"payoff\w*|αποδοχ\w*|αποδόσ\w*", re.I)
_EARNS = re.compile(r"\b(?:gets?|earns?|receives?|wins?|loses?|κερδίζ\w+|παίρν\w+|χάν\w+|λαμβάν\w+)\b", re.I)
_SOLVE = re.compile(r"\b(?:solve|find|compute|calculate|determine|give|λύσε|λύστε|επίλυσε|βρες|βρείτε|υπολόγισε|υπολογίστε|προσδιόρισε|δώσε)\b", re.I)
_CLASSIC = re.compile(r"prisoner'?s?[’']?s?\s+dilemma|δίλημμα\w*\s+(?:του\s+|των\s+)?(?:φυλακισμέν|κρατ[οού])\w*|battle\s+of\s+the\s+sexes|μάχη\w*\s+των\s+φύλων|matching\s+pennies"
                      r"|stag\s+hunt|hawk[- ]dove|game\s+of\s+chicken|κυνήγι\w*\s+(?:του\s+)?ελαφιού|rock[ ,-]+paper|πέτρα[ ,-]+ψαλίδι", re.I)
_TWO = r"2\s*[x×χ]\s*2"
_OWN = re.compile(rf"\buser_game\b|{_TWO}\s+(?:παίγνι|παιγνί|game\b)|(?:παίγνι\w*|παιγνί\w*|\bgame)\s+{_TWO}|δικό\s+μου\s+παίγνιο|(?:solve|λύσε)\s+(?:my|το)\s+(?:own\s+)?(?:game\b|παίγνι[οό]\s+μου)", re.I)
_FIXED = re.compile(r"\bEXPAND\b|\bEXIT\b|(?:σταθερό|δικό\s+του)\s+παίγνιο|(?:fixed|built[- ]in|KAIROS(?:'s|’s)?\s+(?:own\s+)?)(?:\s*competition)?\s+game", re.I)
_OTHER = re.compile(r"\bκλάδο[υςι]?\b|\bκλάδων\b|\bsectors?\b|\bworkflows?\b|\bροές\b", re.I)      # the question is about an economy, or about several analyses


def wants_own_game(question: str) -> bool:
    """Whether the question is about a game with payoffs of its own, readable or not.

    High precision: a question on competition in a sector, or on KAIROS's own fixed game, is not one."""
    q = question or ""
    cells = _outcomes(q)
    if len(cells) >= (1 if _CUE.search(q) else 4) or sum(c["kind"] == "pair" and len(_split(c["raw"])) == 2 and bool(re.search(r"\d", c["raw"])) for c in cells) >= 2:
        return True
    if _GAME.search(q) and _OWN.search(q):
        return True
    if (_GAME.search(q) or _PAYOFF.search(q)) and (_MATRIX.search(q) or len(_PAIR.findall(q)) >= 2):
        return True
    if _FIXED.search(q):
        return False
    other = bool(_OTHER.search(q))
    if _GAME.search(q):                              # payoffs described in prose; in a question about sectors, only where one sentence has them all
        prose = [x for x in re.split(r"(?<=[.;!?])\s+|\n+", q) if _PAYOFF.search(x) or _EARNS.search(x)]
        if any(len(_LOOSE.findall(x)) >= 3 for x in prose) or (prose and not other and len(_LOOSE.findall(q)) >= 3):
            return True
    return bool(_CLASSIC.search(q) and _SOLVE.search(q) and not other)


# ------------------------------------------------------------------ numbers
_DECIMAL = re.compile(rf"^({_SIGN})(\d*(?=\.)|\d+)([.,])(\d+)((?:[eE][+\-−]?\d+)?)$")
_WHOLE = re.compile(rf"^({_SIGN})(\d+)((?:[eE][+\-−]?\d+)?)$")
_GROUPED = (re.compile(rf"^({_SIGN})(\d{{1,3}}(?:,\d{{3}})+)(?:\.(\d+))?$"), re.compile(rf"^({_SIGN})(\d{{1,3}}(?:\.\d{{3}})+)(?:,(\d+))?$"))
_NAN = re.compile(rf"^{_SIGN}nan$", re.I)
_INFINITE = re.compile(rf"^{_SIGN}(?:inf|infinity|∞|άπειρο)$", re.I)


def _tidy(tok: str) -> str:
    """One spelling of the signs, without the spaces around them or a fraction bar. A space between digits stays, and is an error."""
    return re.sub(r"^([+\-−–])\s+", r"\1", re.sub(r"\s*/\s*", "/", tok.strip())).replace("−", "-").replace("–", "-").lstrip("+")


def _meaning(tokens: list[str], greek: bool) -> dict[str, str | None]:
    """What a comma and a point mean in this table, "decimal" or "group", from the numbers with one reading only."""
    seen: dict[str, set[str]] = {",": set(), ".": set()}
    for raw in tokens:
        for part in _tidy(raw).split("/"):
            for mark, other, rx in ((",", ".", _GROUPED[0]), (".", ",", _GROUPED[1])):
                m = rx.match(part)
                if m and (part.count(mark) > 1 or m.group(3)):
                    seen[mark].add("group")
                    if m.group(3):
                        seen[other].add("decimal")
            m = _DECIMAL.match(part)
            if m and (len(m.group(4)) != 3 or not 1 <= len(m.group(2)) <= 3 or m.group(2).startswith("0")):
                seen[m.group(3)].add("decimal")
    out: dict[str, str | None] = {}
    for mark, other in ((",", "."), (".", ",")):
        out[mark] = next(iter(seen[mark])) if len(seen[mark]) == 1 else "both" if seen[mark] else "group" if seen[other] == {"decimal"} else None
    if out["."] is None and not greek:
        out["."] = "decimal"                         # an English text writes 1.250 for one and a quarter
    return out


class _Bad(Exception):
    def __init__(self, problem: str, en: str, el: str):
        super().__init__(en)
        self.problem, self.el = problem, el


def _number(raw: str, marks: dict[str, str | None]) -> tuple[Fraction, str]:
    """(the exact value, the number as written, with a decimal point)."""
    t = _tidy(raw)
    shown = raw.strip() if len(raw.strip()) <= 40 else raw.strip()[:37] + "..."
    if _NAN.match(t) or _INFINITE.match(t):
        raise _Bad("not_finite", f"“{shown}” is not a finite number", f"το «{shown}» δεν είναι πεπερασμένος αριθμός")
    if "/" in t:
        a, _, b = t.partition("/")
        if "/" not in b and b:
            (x, xs), (y, ys) = _number(a, marks), _number(b, marks)
            if y == 0:
                raise _Bad("zero_denominator", "a payoff has a zero denominator", "μια αποδοχή έχει μηδενικό παρονομαστή")
            return x / y, f"{xs}/{ys}"
    whole, dec, grouped = _WHOLE.match(t), _DECIMAL.match(t), next((m for rx in _GROUPED for m in [rx.match(t)] if m), None)
    if whole or dec or grouped:
        mantissa, _, power = t.lower().partition("e")
        if len(mantissa) > MAX_DIGITS + 2 or len(power) > 5 or abs(int(power or 0)) > MAX_DIGITS:
            raise _Bad("too_long", f"“{shown}” has more than {MAX_DIGITS} digits", f"το «{shown}» έχει περισσότερα από {MAX_DIGITS} ψηφία")
    if whole:
        return Fraction(t), t
    if dec:
        sign, a, mark, b, e = dec.groups()
        three = len(b) == 3 and 1 <= len(a) <= 3 and not a.startswith("0") and not e
        means = marks.get(mark) if three else "decimal" if marks.get(mark) != "both" else "both"
        if means in (None, "both"):
            raise _Bad("ambiguous_number", f"“{shown}” can be read as {sign}{a}.{b} or as {sign}{a}{b}; write {sign}{a}{b} or {sign}{a}.{b.rstrip('0') or '0'}",
                       f"το «{shown}» διαβάζεται ως {sign}{a},{b} ή ως {sign}{a}{b}· γράψε {sign}{a}{b} ή {sign}{a},{b.rstrip('0') or '0'}")
        text = f"{sign}{a or '0'}.{b}{e}" if means == "decimal" else f"{sign}{a}{b}"
        return Fraction(text), text
    if grouped:
        text = grouped.group(1) + re.sub(r"[.,]", "", grouped.group(2)) + (f".{grouped.group(3)}" if grouped.group(3) else "")
        return Fraction(text), text
    raise _Bad("not_a_number", f"“{shown}” is not a number", f"το «{shown}» δεν είναι αριθμός")


def _split(raw: str) -> list[str]:
    """The values of one cell. A semicolon or a bar always separates; else a comma beside a space; else every comma."""
    if re.search(r"[;|]", raw):
        return [x.strip() for x in re.split(r"[;|]", raw)]
    if re.search(r"\s,|,\s", raw):
        return [x.strip() for x in re.split(r"\s+,\s*|,\s+", raw)]
    return [x.strip() for x in raw.split(",")]


def _count(n: int, where: str) -> _Bad:
    en, el = {0: ("no value", "καμία τιμή"), 1: ("one value", "μία τιμή")}.get(n, (f"{n} values", f"{n} τιμές"))
    return _Bad("value_count", f"the outcome {where} has {en} instead of two", f"το αποτέλεσμα {where} έχει {el} αντί για δύο")


# ------------------------------------------------------------------ the table
def _labels(q: str, names: dict[str, list[str]], upper: str) -> dict[str, str]:
    """"I = invest in ...": the question's own wording of each strategy, quoted back. Two different ones are not chosen between."""
    out: dict[str, str] = {}
    for s, spellings in names.items():
        any_of = "|".join(sorted((re.escape(x) for x in spellings), key=len, reverse=True))
        found: list[tuple[str, str]] = []
        for m in re.finditer(rf"(?<![\w(,.])(?:{any_of})[ \t]*(:=|=|:)[ \t]*([^\n=()]{{2,160}})", q):
            words = m.group(2)
            if q[m.end():m.end() + 1] == "=":        # "I = invest, N = do not invest" on one line: the next name is not part of this label
                words = re.sub(r"[\s,;.·]+(?:(?:και|and)\s+)?[^\W\d_][\w'’-]{0,30}\s*$", "", words)
            words = re.split(rf"(?<=\w\w\w)[.;]\s+(?=[{upper}])", words)[0].strip().rstrip(" ,.;:")      # nor is the sentence after it
            if words:
                found.append((m.group(1), words))
        if not found:
            continue
        out[s] = found[0][1]
        other = next((w for sign, w in found if sign != ":" and fold(w).lower() != fold(found[0][1]).lower()), None)
        if found[0][0] != ":" and other:
            raise GameError(f"the strategy {s} is defined twice, as “{found[0][1]}” and as “{other}”",
                            f"η στρατηγική {s} ορίζεται δύο φορές, ως «{found[0][1]}» και ως «{other}»", "ambiguous_label")
    return out


def read(question: str, greek: bool, upper: str) -> dict[str, Any]:
    """The table of a question for which ``wants_own_game`` holds. Raises GameError when it is not a complete 2x2 game."""
    q = question or ""
    cells = _outcomes(q)
    if not cells:
        raise GameError("no payoff table that can be read", "η ερώτηση δεν δίνει πίνακα αποδοχών που να διαβάζεται", "no_table")
    if any(len(c["names"]) == 3 for c in cells):
        raise GameError("only 2x2 games are supported; the table has three players", "υποστηρίζονται μόνο παίγνια 2×2· ο πίνακας έχει τρεις παίκτες", "players", True)
    spelled: dict[str, str] = {}                     # key -> the first spelling
    variants: dict[str, list[str]] = {}
    rows: list[str] = []
    cols: list[str] = []
    for c in cells:
        for n, side in zip(c["names"], (rows, cols)):
            name = spelled.setdefault(fold(n), re.sub(r"\s+", " ", n).strip())
            if n not in variants.setdefault(name, []):
                variants[name].append(n)
            if name not in side:
                side.append(name)
    if set(rows) == set(cols):
        cols = list(rows)
    if len(rows) > 2 or len(cols) > 2:
        same = [(x, y) for side in (rows, cols) for i, x in enumerate(side) for y in side[i + 1:] if x.casefold() == y.casefold()]
        if same:
            raise GameError(f"“{same[0][0]}” and “{same[0][1]}” differ only in upper and lower case, so the table names {len(rows)} row and {len(cols)} column strategies",
                            f"τα «{same[0][0]}» και «{same[0][1]}» διαφέρουν μόνο στα κεφαλαία, οπότε ο πίνακας έχει {len(rows)} στρατηγικές γραμμής και {len(cols)} στήλης", "ambiguous_name")
        raise GameError(f"only 2x2 games are supported; the table names {len(rows)} row and {len(cols)} column strategies",
                        f"υποστηρίζονται μόνο παίγνια 2×2· ο πίνακας έχει {len(rows)} στρατηγικές γραμμής και {len(cols)} στήλης", "size", True)

    split = [(c, _split(c["raw"]) if c["raw"] else []) for c in cells]
    marks = _meaning([v for _, vals in split if len(vals) == 2 for v in vals], greek)
    commas = [sum("," in v for v in vals) for _, vals in split if len(vals) == 2]
    decimal_comma = greek or 2 in commas or any(";" in c["raw"] and "," in c["raw"] for c in cells)
    value: dict[tuple[str, str], list[Fraction]] = {}
    written: dict[tuple[str, str], list[str]] = {}
    bad: list[_Bad] = []
    for c, vals in split:
        r, k = (spelled[fold(n)] for n in c["names"])
        where = f"({r},{k})"
        try:
            given = [v for v in vals if v]
            if c["kind"] == "words" and not re.search(r"\d", c["raw"]):
                given = vals = [c["raw"].rstrip(" ,;.·")] if c["raw"].strip(" ,;.·") else []
            if len(given) != 2 or len(vals) != 2:
                for v in given:
                    if not re.search(r"\d", v):
                        _number(v, marks)            # names what is wrong with a word or an infinite value first
                raise _count(len(given), where)
            loose = [v for v in vals if "," in v and not _GROUPED[0].match(_tidy(v))]
            if len(loose) == 1 and not decimal_comma and ";" not in c["raw"] and "|" not in c["raw"]:      # "(1, 2,3)" in an English text
                raise _Bad("ambiguous_number", f"the outcome {where} can be read as two or as three values; separate the two payoffs with a semicolon",
                           f"το αποτέλεσμα {where} διαβάζεται ως δύο ή ως τρεις τιμές· χώρισε τις δύο αποδοχές με το σύμβολο ;")
            pair = [_number(v, marks) for v in vals]
        except _Bad as e:
            if e.problem not in ("value_count",) and where not in str(e):
                e = _Bad(e.problem, f"in the outcome {where}, {e}", f"στο αποτέλεσμα {where}, {e.el}")
            bad.append(e)
            continue
        got = [p[0] for p in pair]
        if value.get((r, k), got) != got:
            raise GameError(f"the outcome {where} is given two different payoffs", f"το αποτέλεσμα {where} έχει δύο διαφορετικές αποδοχές", "contradiction")
        value[(r, k)] = got
        written.setdefault((r, k), [p[1] for p in pair])
    if bad:
        more = f" (and {len(bad) - 3} more)" if len(bad) > 3 else ""
        more_el = f" (και άλλα {len(bad) - 3})" if len(bad) > 3 else ""
        raise GameError("; ".join(str(e) for e in bad[:3]) + more, "· ".join(e.el for e in bad[:3]) + more_el, bad[0].problem)
    if len(rows) != 2 or len(cols) != 2:
        raise GameError(f"the payoff table is incomplete: it gives {len(value)} of the four outcomes", f"ο πίνακας αποδοχών δεν είναι πλήρης: δίνει {len(value)} από τα τέσσερα αποτελέσματα", "incomplete")
    missing = [f"({r},{c})" for r in rows for c in cols if (r, c) not in value]
    if missing:
        raise GameError("the payoff table is incomplete: no payoff for " + ", ".join(missing), "ο πίνακας αποδοχών δεν είναι πλήρης: λείπει η αποδοχή για " + ", ".join(missing), "incomplete")
    return {"row_strategies": rows, "column_strategies": cols, "labels": _labels(q, {n: variants[n] for n in dict.fromkeys(rows + cols)}, upper),
            "payoffs": {f"({r},{c})": value[(r, c)] for r in rows for c in cols},
            "payoffs_as_written": {f"({r},{c})": written[(r, c)] for r in rows for c in cols}}
