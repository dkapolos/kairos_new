"""Verdict composition and response-consistency rules for the executive answer.

The ranking (core/risk_scoring.py) says *where* value is largest; the policy layer
(Agent 8.5 option-exercise DQN, Agent 9.5 competitive MADDPG) says *what to do*.
Before this module the headline came from the ranking alone, so a sector the
policy layer wanted to ABANDON could still be announced as "Germany is the top
pick". Everything here is pure (DataFrames / strings in, dicts / lists out) so
it is unit-testable without running the pipeline.

  compose_verdict()          ranking + policy actions -> ONE stance (EXERCISE/HOLD/ABANDON)
                             and the headline sentence that states it
  views_summary()            absolute vs per-euro rankings, and which one the headline uses
  check_verdict_consistency()  narrative sentiment (recommend/enter) vs stance (abandon/exit)
  check_rca_consistency()    RCA may only be cited where the table shows it, and never
                             as having moved a ranking it does not enter
  money()/pct()              unit-explicit number formatting for prose
  missing_reason()           inline reason for every "—" in the ranking table
  flag_yoy()                 +/-100% YoY figures are flagged as possible data artifacts
"""
from __future__ import annotations
import re

import numpy as np
import pandas as pd

# EU KLEMS value added is in millions of national currency; npv_panel converts to EUR.
NPV_UNIT = "EUR million"
PAYBACK_HORIZON_Y = 20
YOY_ARTIFACT_PCT = 100.0

_EN_NAMES = {
    "AUT": "Austria", "BEL": "Belgium", "DNK": "Denmark", "FIN": "Finland", "DEU": "Germany",
    "NLD": "Netherlands", "SWE": "Sweden", "FRA": "France", "ITA": "Italy", "ESP": "Spain",
    "PRT": "Portugal", "GRC": "Greece", "BGR": "Bulgaria", "HRV": "Croatia",
    "CZE": "Czech Republic", "EST": "Estonia", "HUN": "Hungary", "LVA": "Latvia",
    "LTU": "Lithuania", "POL": "Poland", "ROU": "Romania", "SVK": "Slovakia", "SVN": "Slovenia",
}
# Greek stems (cover nominative/genitive/accusative): used only to find sentences about a country.
_EL_STEMS = {
    "AUT": "Αυστρ", "BEL": "Βελγ", "DNK": "Δανι", "FIN": "Φινλανδ", "DEU": "Γερμαν",
    "NLD": "Ολλανδ", "SWE": "Σουηδ", "FRA": "Γαλλ", "ITA": "Ιταλ", "ESP": "Ισπαν",
    "PRT": "Πορτογαλ", "GRC": "Ελλάδ|Ελλαδ", "BGR": "Βουλγαρ", "HRV": "Κροατ",
    "CZE": "Τσεχ", "EST": "Εσθον", "HUN": "Ουγγαρ", "LVA": "Λετον", "LTU": "Λιθουαν",
    "POL": "Πολων", "ROU": "Ρουμαν", "SVK": "Σλοβακ", "SVN": "Σλοβεν",
}


# --------------------------------------------------------------------------
# number formatting with units
# --------------------------------------------------------------------------
def money(x: float, unit: str = "million") -> str:
    """'€467.9 million' — never a bare '477.3'."""
    return f"{'-' if x < 0 else ''}€{abs(x):,.1f} {unit}"


def pct(x: float, nd: int = 1, signed: bool = False) -> str:
    """Fractions are always shown to one decimal everywhere (prose AND table), so the
    two can never round differently (21.9% vs 22%)."""
    if abs(x) < 0.5 * 10 ** (-(nd + 2)):
        x = 0.0                      # never print "-0.0%"
    return f"{x:+.{nd}%}" if signed else f"{x:.{nd}%}"


# --------------------------------------------------------------------------
# missing values carry a reason
# --------------------------------------------------------------------------
def missing_reason(metric: str, rca_available: bool = True) -> str:
    return {
        "payback_years": f"n/a — no recovery within the {PAYBACK_HORIZON_Y}-year horizon",
        "rca": "n/a (unavailable)" if not rca_available else "n/a (no data for this country)",
        "resilience": "n/a — no resilience score for this cell",
        "VaR5": "n/a — insufficient history for a growth-VaR",
        "ce_npv_per_eur": "n/a — no invested-capital figure",
    }.get(metric, "n/a")


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Replace every null metric cell with an inline reason (strings, so the column is
    display-only afterwards). Returns a copy."""
    d = df.copy()
    rca_any = "rca" in d and d["rca"].notna().any()
    for col in ("payback_years", "rca", "resilience", "VaR5", "ce_npv_per_eur", "rank_per_eur"):
        if col in d:
            d[col] = d[col].astype(object)
            mask = pd.isna(d[col])
            if col == "rank_per_eur":
                d.loc[mask, col] = ""    # unranked (gate-excluded): blank is the reason, see gate_reasons
            else:
                d.loc[mask, col] = missing_reason(col, rca_any)
    return d


# --------------------------------------------------------------------------
# YoY outliers
# --------------------------------------------------------------------------
def is_yoy_outlier(g: float | None) -> bool:
    return g is not None and g == g and abs(float(g)) > YOY_ARTIFACT_PCT


def flag_yoy(g: float) -> str:
    """'+39.9% YoY' or, beyond +/-100%, an inline artifact flag."""
    if is_yoy_outlier(g):
        return (f"{g:+.1f}% YoY [possible data artifact — beyond ±{YOY_ARTIFACT_PCT:.0f}%; "
                f"not used as trend evidence]")
    return f"{g:+.1f}% YoY"


def sanitize_yoy(entry: dict) -> dict:
    """Copy of a {..., 'yoy_growth_pct': x} record where an outlier x is moved to
    'yoy_artifact_pct' so no downstream narrative can read it as trend evidence."""
    if entry and is_yoy_outlier(entry.get("yoy_growth_pct")):
        e = dict(entry)
        e["yoy_artifact_pct"] = e.pop("yoy_growth_pct")
        e["yoy_note"] = "possible data artifact (beyond +/-100%): do not use as trend evidence"
        return e
    return entry


# --------------------------------------------------------------------------
# verdict composition
# --------------------------------------------------------------------------
def compose_verdict(ranking: pd.DataFrame, option_actions: dict | None = None,
                    competitive_stance: str | None = None) -> dict:
    """One stance, consistent with BOTH the ranking and the policy layer.

    `option_actions`: {country: {"action": EXERCISE|WAIT|ABANDON, ...}} (Agent 8.5).
    `competitive_stance`: sector-level label from Agent 9.5 ("DEFENSIVE EXIT" / "REDUCE + contingency").

    Defensive mode (stance ABANDON) when ANY of:
      - the #1 cell's prescribed option action is ABANDON;
      - the sector-level competitive stance is DEFENSIVE EXIT and the #1 cell's action is
        not EXERCISE (an explicit EXERCISE for the cell wins: the stance is then a
        sector-level pricing/output posture, reported as a caveat, not an entry verdict);
      - every gate-passing country has negative expected growth;
      - no country passes the risk gate.
    Else HOLD when the #1 cell's action is WAIT; else EXERCISE.
    """
    r = ranking
    ranked = r[r["rank"].notna()] if "rank" in r else r
    top = ranked.iloc[0] if len(ranked) else r.iloc[0]
    cell = str(top["country"])
    passed = r[r["passed"]] if "passed" in r else r
    action = ((option_actions or {}).get(cell) or {}).get("action")
    all_failed = bool(getattr(r, "attrs", {}).get("all_failed")) or (
        "passed" in r and not r["passed"].any())
    neg_growth = (not passed.empty) and bool((passed["exp_growth"] < 0).all())

    reasons: list[str] = []
    if all_failed:
        reasons.append("no country passes the risk gate")
    if neg_growth:
        reasons.append("expected growth is negative in every gate-passing country")
    if action == "ABANDON":
        reasons.append(f"the option-exercise policy prescribes ABANDON for {cell}")
    if competitive_stance == "DEFENSIVE EXIT" and action != "EXERCISE":
        reasons.append("the competitive simulation prescribes DEFENSIVE EXIT")
    defensive = bool(reasons)
    stance = "ABANDON" if defensive else ("HOLD" if action == "WAIT" else "EXERCISE")

    cp = float(top["crisis_prob"]) if "crisis_prob" in top else float("nan")
    facts = f"CE-NPV {money(float(top['ce_npv']))}, crisis probability {pct(cp)}"
    if stance == "ABANDON":
        headline = (f"VERDICT — stance ABANDON: the sector is in defensive mode across all markets; "
                    f"no entry is currently recommended. {cell} is the least-bad option if capital "
                    f"must be deployed ({facts}); the ranking below is conditional on that, not a "
                    f"list of recommended destinations. Why: {'; '.join(reasons)}.")
    elif stance == "HOLD":
        headline = (f"VERDICT — stance HOLD: no immediate entry. {cell} is the leading candidate "
                    f"({facts}), but the option-exercise policy says WAIT; revisit when it turns to "
                    f"EXERCISE.")
    else:
        basis = (f"the option-exercise policy prescribes EXERCISE for {cell}" if action == "EXERCISE"
                 else "no option-exercise prescription was computed, so this rests on the ranking alone")
        headline = (f"VERDICT — stance EXERCISE: {cell} is the top pick by risk-adjusted value "
                    f"({facts}); {basis}.")
        if competitive_stance == "DEFENSIVE EXIT":
            headline += (" Caveat: the sector-level competitive simulation points to DEFENSIVE EXIT "
                         "for pricing/output posture; that is not an entry verdict on this cell.")
    return {"stance": stance, "defensive": defensive, "cell": cell, "least_bad": cell if defensive else None,
            "option_action": action, "competitive_stance": competitive_stance,
            "reasons": reasons, "headline": headline,
            "ce_npv": float(top["ce_npv"]), "crisis_prob": cp}


def compose_scaleup_verdict(top: dict, home: str | None, timing_wait: bool, competitive_stance: str | None,
                            option_action: str | None, timing_detail: str = "") -> dict:
    """One stance for the scale-up / relocation answer (core/answer.py startup_scaleup), so the bottom line,
    the timing line and the policy layer cannot disagree.

    `top`: {"country", "option" (STAY & STRENGTHEN / EXPAND/RELOCATE / GREENFIELD), "net_score"}.
    ABANDON when the option-exercise policy says ABANDON for the chosen market; HOLD when timing says WAIT
    (or the policy says WAIT): the DIRECTION is right but capital should not be committed yet; else EXERCISE.
    A sector-level DEFENSIVE EXIT competitive stance is a pricing/output caveat, not an entry verdict."""
    cell, opt = str(top["country"]), str(top.get("option") or "")
    move = ("stay and strengthen in " + cell if opt.startswith("STAY") else
            f"{'expand/relocate to ' if opt.startswith('EXPAND') else 'produce in '}{cell}")
    net = f"net score {float(top['net_score']):+.2f} SD"
    if option_action == "ABANDON":
        stance, reasons = "ABANDON", [f"the option-exercise policy prescribes ABANDON for {cell}"]
        headline = (f"VERDICT — stance ABANDON: no commitment is currently recommended. {cell} is the least-bad "
                    f"direction if capital must be deployed ({move}; {net}); the ranking is conditional on that.")
    elif timing_wait or option_action == "WAIT":
        stance = "HOLD"
        reasons = ([f"timing: {timing_detail}"] if timing_detail else []) + (
            [f"the option-exercise policy says WAIT for {cell}"] if option_action == "WAIT" else [])
        headline = (f"VERDICT — stance HOLD: the best direction is to {move} ({net}), but timing says WAIT — "
                    f"strengthen the position before committing capital"
                    + (f" ({timing_detail})." if timing_detail else "."))
    else:
        stance, reasons = "EXERCISE", []
        headline = f"VERDICT — stance EXERCISE: {move} ({net}); timing supports acting now."
    if competitive_stance == "DEFENSIVE EXIT" and stance != "ABANDON":
        headline += (" Caveat: the sector-level competitive simulation points to DEFENSIVE EXIT for pricing/output "
                     "posture; that is not an entry verdict.")
    return {"stance": stance, "defensive": stance == "ABANDON", "cell": cell,
            "least_bad": cell if stance == "ABANDON" else None, "option_action": option_action,
            "competitive_stance": competitive_stance, "reasons": reasons, "headline": headline,
            "ce_npv": None, "crisis_prob": None}


def views_summary(ranking: pd.DataFrame, defensive: bool = False, n: int = 3) -> str:
    """Absolute ('largest opportunity') vs per-euro ('most efficient deployment') views
    side by side, and which one the headline conclusion relies on."""
    r = ranking
    ranked = r[r["rank"].notna()].sort_values("rank")
    lines = ["Two views of the same ranking. LARGEST OPPORTUNITY (absolute CE-NPV, favours big "
             "economies by construction): " + " > ".join(
                 f"{x.country} {money(x.ce_npv)}" for x in ranked.head(n).itertuples())]
    if "rank_per_eur" in r and r["rank_per_eur"].notna().any():
        eff = r[r["rank_per_eur"].notna()].sort_values("rank_per_eur")
        lines.append("MOST EFFICIENT DEPLOYMENT (CE-NPV per €1 invested): " + " > ".join(
            f"{x.country} €{x.ce_npv_per_eur:.2f}" for x in eff.head(n).itertuples()))
        a, e = str(ranked.iloc[0]["country"]), str(eff.iloc[0]["country"])
        rel = ("agree on the leader" if a == e else
               f"disagree: {a} is the largest opportunity, {e} the most efficient deployment")
        lines.append(f"The two views {rel}. The headline verdict relies on the absolute view"
                     + (" (the least-bad cell is chosen by size of risk-adjusted value, not efficiency)."
                        if defensive else "; the per-euro view is shown so size does not hide efficiency."))
    return "  ".join(lines)


# --------------------------------------------------------------------------
# consistency checks (return a list of human-readable violations; [] = pass)
# --------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?;·])\s+|\n+")

_RECOMMEND = re.compile(
    r"top (pick|choice)|recommended (destination|choice|market|option)|best (destination|choice|market|option)"
    r"|(is|are) recommended|we recommend|should (enter|invest)|attractive (destination|market)"
    r"|κορυφαί[αας] επιλογ|προτεινόμεν\w+ (προορισμ|επιλογ)|καλύτερ\w+ (επιλογ|προορισμ)|ιδανικ\w+ προορισμ"
    r"|προτείνεται|συνιστάται|συνιστούμε|προτείνουμε|πρέπει να επενδύσ", re.I)
_EXIT = re.compile(r"abandon|defensive exit|do not enter|exit the|withdraw"
                   r"|εγκατάλειψ|αμυντικ\w+ έξοδ|μην (μπείτε|επενδύσ)", re.I)
# sentences that qualify a recommendation phrase (least-bad / conditional / negated)
_HEDGE = re.compile(
    r"least[- ]bad|conditional|if capital must|if you must|not recommended|no entry|defensive mode"
    r"|not a list of recommended|μικρότερο κακό|υπό όρους|υπό προϋποθέσεις|αν (χρειαστεί|πρέπει)|εφόσον"
    r"|δεν (συνιστάται|προτείνεται)|αμυντικ\w+ λειτουργ|αμυντική λειτουργία", re.I)
_SECTOR_LEVEL = re.compile(r"sector[- ]level|competitive|ανταγωνιστικ|κλαδικ|σε επίπεδο τομέα", re.I)


def _mentions(sentence: str, cell: str) -> bool:
    if cell in sentence or _EN_NAMES.get(cell, "\0") in sentence:
        return True
    stem = _EL_STEMS.get(cell)
    return bool(stem and re.search(stem, sentence))


_NEGATION = re.compile(r"\b(not|no|never|neither|nor)\b|n't|\bδεν\b|\bμην\b|\bχωρίς\b", re.I)


def _affirms(sentence: str, pattern: re.Pattern) -> bool:
    """True if `pattern` matches the sentence in a non-negated position ('is the top pick'),
    False when each match is preceded by a negation ('does not represent a top pick')."""
    for m in pattern.finditer(sentence):
        if not _NEGATION.search(sentence[max(0, m.start() - 45): m.end()]):
            return True
    return False


def check_verdict_consistency(text: str, verdict: dict) -> list[str]:
    """Fail when the narrative's headline sentiment (recommend/enter) conflicts with the
    stance (abandon/exit) for the same cell, in either direction."""
    out: list[str] = []
    cell, stance = verdict["cell"], verdict["stance"]
    for s in _SENT_SPLIT.split(text or ""):
        s = s.strip()
        if not s:
            continue
        if stance == "ABANDON" and _affirms(s, _RECOMMEND) and not _HEDGE.search(s):
            out.append(f"narrative recommends entry while the verdict is ABANDON "
                       f"(no least-bad/conditional framing): “{s[:140]}”")
        elif stance == "EXERCISE" and _EXIT.search(s) and _mentions(s, cell) \
                and not _SECTOR_LEVEL.search(s) and not _HEDGE.search(s):
            out.append(f"narrative says abandon/exit for {cell} while the verdict is EXERCISE: “{s[:140]}”")
    return out


_RCA_CLAIM = re.compile(
    r"(?:RCA|comparative advantage)(?:[^.]|\.\d){0,200}?(tip(ped)?\b|actively used|was used|were used|explicitly used|shifted|"
    r"helped (tip|decide)|factor in the country choice|moved the ranking|changed the ranking)"
    r"|(tip(ped)?|shifted|moved|changed|decisive|decided)(?:[^.]|\.\d){0,120}?\bRCA\b"
    r"|RCA(?:[^.]|\.\d){0,200}?(έγειρε|πλάστιγγα|καθοριστικ|συνέβαλε|χρησιμοποιήθηκε|επηρέασε|διαφοροποιητ)"
    r"|(έγειρε|πλάστιγγα|καθοριστικ|συνέβαλε|επηρέασε)(?:[^.]|\.\d){0,160}?\bRCA\b|συγκριτικ\w+ πλεονέκτημα(?:[^.]|\.\d){0,200}?"
    r"(έγειρε|πλάστιγγα|καθοριστικ|συνέβαλε|χρησιμοποιήθηκε|επηρέασε|διαφοροποιητ)",
    re.I)
_RCA_WORD = r"(?:RCA|comparative advantage|συγκριτικ\w+ πλεονεκτ\w+)"
_RCA_NUM = re.compile(_RCA_WORD + r"[^0-9\n.]{0,70}?(\d+[.,]\d+)", re.I)   # RCA values are decimals
_RCA_NA_AS_REASON = re.compile(r"(because|due to|thanks to|driven by|outweigh|owing to|λόγω|εξαιτίας)[^.]*\b(RCA|comparative advantage)\b"
                               r"[^.]{0,30}\bn/a", re.I)
_RCA_NOT_A_VALUE = re.compile(r"weight|panel mean|\bmean\b|average|sensitiv|βάρος|βαρος|μέση|μεση|"
                              r"\bscore\b|blend|attractiveness|βαθμολογ|\bSD\b", re.I)
_RCA_NOT_USED = re.compile(r"no longer|not (used|enter|move|actively|tip|shift|influence)|does not|did not|doesn't|"
                           r"didn't|context only|for context|background context|purely (as|for)|merely|"
                           r"δεν (επηρεάζει|χρησιμοποιείται|εισέρχεται|επηρέασε|συνέβαλε)|χωρίς να (εισέρχεται|επηρεάζ)", re.I)


def check_rca_consistency(text: str, table_rca: dict[str, float | None],
                          rca_in_ranking: bool = False) -> list[str]:
    """RCA cited in prose must be visible in the table; it may be described as having
    influenced the ranking only if it actually enters it."""
    out: list[str] = []
    have = {c: v for c, v in (table_rca or {}).items() if v is not None and v == v}
    for s in _SENT_SPLIT.split(text or ""):
        if _RCA_NA_AS_REASON.search(s):
            out.append(f"cites an RCA that is n/a as a reason for the ranking: “{s.strip()[:140]}”")
        if _RCA_CLAIM.search(s) and not _RCA_NOT_USED.search(s):
            if not rca_in_ranking:
                out.append("narrative claims RCA influenced the ranking, but RCA does not enter the "
                           f"CE-NPV ranking: “{s.strip()[:140]}”")
            elif not have:
                out.append("narrative claims RCA influenced the ranking, but the table has no RCA "
                           f"values (n/a): “{s.strip()[:140]}”")
        for m in _RCA_NUM.finditer(s):
            if _RCA_NOT_A_VALUE.search(m.group(0)) or re.match(r"\s*(SD|τυπικ)", s[m.end():m.end() + 14]):
                continue            # "RCA weight 0.3", "treated as panel mean 1.01": parameters/imputations, not a country's RCA
            v = float(m.group(1).replace(",", "."))
            if not any(abs(v - x) < 0.006 for x in have.values()):
                out.append(f"narrative cites RCA {m.group(1)} but no country's RCA in the table matches"
                           + ("" if have else " (RCA is n/a in the table)"))
    return out
