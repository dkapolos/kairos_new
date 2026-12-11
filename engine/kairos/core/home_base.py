"""Home-base awareness for "where should I take my business?" questions.

Two option classes, never mixed silently:

  STAY & STRENGTHEN  home country, NO entry cost, + home_credit
  EXPAND/RELOCATE    each foreign market, minus its entry cost

  base_score(c) = z(RL allocation)_c + rca_weight * z(RCA)_c       (z over the whole panel)
  foreign:  net = base - (setup + regulatory + distribution + brand)
  home:     net = base + home_credit

All three terms are in SD units of the blend (see CFG docs in config.py). The
home country's structural advantage over a foreign market is therefore
home_credit + that market's entry cost; the output reports the break-even.

Question modes (read from the wording, stated in the answer):
  stay_vs_foreign  "where should I take the business" -> head-to-head
  expand_abroad    "expand abroad / new market / keep my base" -> foreign only

RCA is reported for every country. A country with no Eurostat SBS data is
shown as "n/a" and treated as the panel mean (neutral) in the blend, as before,
but never silently.
"""
from __future__ import annotations
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from .config import CFG

STAY, FOREIGN = "STAY & STRENGTHEN", "EXPAND/RELOCATE"
COMPONENTS = ("setup", "regulatory", "distribution", "brand")


# --------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------
def _norm(text: str) -> str:
    """lowercase + strip accents so Greek/EN matching ignores tonos."""
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


_BUSINESS = re.compile(
    r"\b(i|we)\s+(have|own|run|operate|founded|started)\b[^.?!;]{0,40}?"
    r"\b(company|business|firm|startup|start-up|factory|plant|dairy|brand|producer|shop|restaurant)\b"
    r"|\b(my|our)\s+(\w+\s+){0,2}(company|business|firm|startup|factory|plant)\b"
    r"|\b(we are|i am|i'm)\s+based\s+in\b|\bheadquartered\b"
    r"|εχω[^.;?!]{0,40}?(εταιρεια|εταιρια|επιχειρηση|μοναδα|εργοστασιο|βιοτεχνια)"
    r"|εχουμε[^.;?!]{0,40}?(εταιρεια|εταιρια|επιχειρηση|μοναδα|εργοστασιο)"
    r"|(εταιρεια|εταιρια|επιχειρηση|μοναδα)\s+μου|εδρευ|με εδρα")

# a country counts as HOME only right after a residence cue, so "expand in
# Germany" / "move to Denmark" never set the home country.
_HOME_PREFIX = re.compile(
    r"(company|business|firm|startup|factory|plant|dairy|brand|producer|based|located|"
    r"headquartered|operat\w+|from|εταιρεια|εταιρια|επιχειρηση|μοναδα|εργοστασιο|εδρα|"
    r"εδρευ\w*|βρισκεται|λειτουργ\w+)\s+(?:μου\s+)?(?:in|at|στην|στη|στο|σε|απο την|απο)?\s*$"
    # Greek: one genitive word may sit between noun and preposition ("εταιρεια γιαουρτιου στην")
    r"|(?:εταιρεια|εταιρια|επιχειρηση|μοναδα|εργοστασιο)\s+(?:μου\s+)?\S+\s+(?:στην|στη|στο|σε)\s*$")

# production / residence phrased as a verb ("I produce yogurt in Greece", "παράγω γιαούρτι στην Ελλάδα"),
# not as "my company in X". A modal right before the verb ("where should I produce in", "να παράγω")
# makes it a QUESTION about a location, not a statement of where the business is.
_RESIDENCE_VERB = re.compile(
    r"\b(?:i|we)\s+(?:currently\s+|already\s+)?(?:produce|make|manufacture|sell|operate|run|work|am|are|live)\b"
    r"|\b(?:παραγω|παραγουμε|δραστηριοποιουμαι|δραστηριοποιουμαστε|βρισκομαι|βρισκομαστε|ειμαι|ειμαστε)\b")
_MODAL_BEFORE = re.compile(r"(should|can|could|would|shall|do|will|where|which|how|to|if|when|what|να|μπορω|πρεπει)\s*$")
_HOME_VERB_PREFIX = re.compile(
    r"(?:produce|make|manufacture|sell|operate|run|work|am|are|live|based|located|"
    r"παραγω|παραγουμε|δραστηριοποιουμαι|δραστηριοποιουμαστε|βρισκομαι|βρισκομαστε|ειμαι|ειμαστε|εδρευω|εδρευουμε)"
    r"\b[^.;?!]{0,40}?\b(?:in|at|from|στην|στη|στο|σε|απο)\s*$")
_IS_IN_PREFIX = re.compile(
    r"(?:company|business|firm|startup|factory|plant|dairy|brand|shop|farm|"
    r"εταιρεια|εταιρια|επιχειρηση|εργοστασιο|μοναδα)\s+(?:μου\s+)?(?:is|are|was|ειναι|βρισκεται)\s+"
    r"(?:based\s+|located\s+|headquartered\s+)?(?:in|at|στην|στη|στο|σε)?\s*$")

_EXPAND_CUES = ("expand", "expansion", "abroad", "export", "new market", "additional market",
                "another market", "second market", "keep my base", "keep our base",
                "while keeping", "in addition", "επεκταση", "επεκτειν", "επεκταθ", "εξωτερικο",
                "εξαγω", "νεα αγορα", "νεες αγορες", "επιπλεον", "κρατωντας")


def _country_words() -> dict[str, str]:
    from .router import _COUNTRY_WORDS
    return {_norm(w): iso for w, iso in _COUNTRY_WORDS.items()}


def valid_country(code: str | None) -> str | None:
    from .router import _COUNTRY_WORDS
    if not code:
        return None
    c = code.strip().upper()
    if c in set(_COUNTRY_WORDS.values()):
        return c
    return _country_words().get(_norm(code.strip()))


def detect(question: str, home_country: str | None = None) -> dict:
    """{home_country, existing_business, mode, home_source}.
    An explicit `home_country` argument always wins over the wording."""
    q = _norm(question)
    # a first-person production/residence statement also marks an existing business ("I produce yogurt in
    # Greece"), unless a modal turns it into a question ("where should I produce ...")
    verb_stmt = any(not _MODAL_BEFORE.search(q[max(0, m.start() - 14):m.start()])
                    for m in _RESIDENCE_VERB.finditer(q))
    business = bool(_BUSINESS.search(q)) or verb_stmt
    home, source = valid_country(home_country), "argument" if home_country else None
    if home is None and business:
        for w, iso in _country_words().items():
            for m in re.finditer(re.escape(w), q):
                pre = q[max(0, m.start() - 60):m.start()]
                if (_HOME_PREFIX.search(pre[-40:]) or _IS_IN_PREFIX.search(pre) or
                        (verb_stmt and _HOME_VERB_PREFIX.search(pre))):
                    home, source = iso, "question"
                    break
            if home:
                break
    expand = any(c in q for c in _EXPAND_CUES)
    return {"home_country": home, "existing_business": business or home is not None,
            "mode": "expand_abroad" if expand else "stay_vs_foreign", "home_source": source}


def clarification_text(question: str) -> str:
    if re.search(r"[Ͱ-Ͽ]", question):
        return ("Σε ποια χώρα λειτουργεί ήδη η επιχείρησή σου; Γράψε την στο μήνυμα "
                "(π.χ. «η εταιρεία μου στην Ελλάδα») ώστε να συγκρίνω «μένω και "
                "ενισχύομαι» με επέκταση σε άλλη χώρα.")
    return ("Which country does your business already operate in? Name it in your message "
            "(e.g. “my company in Greece”) so I can compare staying and strengthening "
            "against moving or expanding elsewhere.")


# --------------------------------------------------------------------------
# entry-cost model
# --------------------------------------------------------------------------
def entry_cost(country: str) -> dict:
    """{setup, regulatory, distribution, brand, total} in SD units for entering
    `country` from outside. Defaults from CFG; JSON overrides per country."""
    parts = {"setup": CFG.entry_cost_setup, "regulatory": CFG.entry_cost_regulatory,
             "distribution": CFG.entry_cost_distribution, "brand": CFG.entry_cost_brand}
    try:
        ov = json.loads(CFG.entry_cost_overrides) if CFG.entry_cost_overrides else {}
    except ValueError:
        ov = {}
    parts.update({k: float(v) for k, v in (ov.get(country) or {}).items() if k in COMPONENTS})
    parts["total"] = sum(parts[k] for k in COMPONENTS)
    return parts


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 1e-9 else pd.Series(0.0, index=s.index)


def rca_label(rca: float | None, imputed: float | None = None) -> str:
    if rca is None or rca != rca:
        tail = f"; treated as panel mean {imputed:.2f} in the blend" if imputed is not None else ""
        return f"n/a (no Eurostat SBS data for this country{tail})"
    return f"{rca:.2f} ({'specialized, above 1' if rca > 1 else 'below 1: no specialization'})"


def score_options(df: pd.DataFrame, home: str | None, mode: str,
                  rca_weight: float | None = None, origin=None) -> pd.DataFrame:
    """`df` needs columns country, rl_allocation, rca (NaN = unavailable).
    Returns every country with base/entry/net score, its option class, rank and
    RCA status. In expand_abroad mode the home country is shown but unranked."""
    w = CFG.rca_weight if rca_weight is None else rca_weight
    if origin is not None:               # origin-tied product: specialisation is causal -> counts for more
        w = w * origin.rca_boost
    d = df.copy().reset_index(drop=True)
    rca = pd.to_numeric(d["rca"], errors="coerce")
    have = rca.notna().sum()
    mean_rca = float(rca.mean()) if have else None
    rca_used = have >= 2                     # one value alone has no spread to z-score
    base = _z(d["rl_allocation"].astype(float))
    if rca_used:
        base = base + w * _z(rca.fillna(mean_rca))
    d["base_score"] = base
    d["rca_status"] = [rca_label(r, mean_rca if rca_used else None) for r in rca]
    # No home country (no existing business): every market is greenfield for everyone,
    # a uniform entry cost would not change the ranking, so none is applied.
    d["option"] = np.where(d["country"] == home, STAY, FOREIGN if home else "GREENFIELD")
    ec = d["country"].map(lambda c: 0.0 if (c == home or home is None) else entry_cost(c)["total"])
    d["entry_cost"] = ec
    d["home_credit"] = np.where(d["country"] == home, CFG.home_credit, 0.0)
    if origin is not None:
        from .origin import adjustments
        d["origin_adj"] = adjustments(d["country"], origin)
    else:
        d["origin_adj"] = 0.0
    d["net_score"] = d["base_score"] - d["entry_cost"] + d["home_credit"] + d["origin_adj"]
    d = d.sort_values("net_score", ascending=False).reset_index(drop=True)
    ranked_mask = (d["country"] != home) if mode == "expand_abroad" else pd.Series(True, index=d.index)
    d["rank"] = np.where(ranked_mask, np.cumsum(ranked_mask), np.nan)
    d.attrs.update(rca_used=bool(rca_used), rca_weight=w, mean_rca=mean_rca, origin=origin)
    return d


def head_to_head(ranked: pd.DataFrame, home: str | None) -> dict | None:
    """Best foreign option vs STAY & STRENGTHEN, with the break-even entry cost."""
    if home is None or home not in set(ranked["country"]):
        return None
    h = ranked[ranked["country"] == home].iloc[0]
    f = ranked[ranked["country"] != home].iloc[0]
    margin = float(h["net_score"] - f["net_score"])          # >0: STAY wins
    # entry cost at which the best foreign market would just tie STAY
    breakeven = float((f["base_score"] + f["origin_adj"]) - (h["base_score"] + h["home_credit"] + h["origin_adj"]))
    return {"home": home, "best_foreign": f["country"], "stay_net": round(float(h["net_score"]), 3),
            "foreign_net": round(float(f["net_score"]), 3), "margin": round(margin, 3),
            "winner": STAY if margin > 0 else FOREIGN,
            "stay_base": round(float(h["base_score"]), 3), "foreign_base": round(float(f["base_score"]), 3),
            "foreign_entry_cost": round(float(f["entry_cost"]), 3), "home_credit": round(float(h["home_credit"]), 3),
            "stay_origin": round(float(h["origin_adj"]), 3), "foreign_origin": round(float(f["origin_adj"]), 3),
            "breakeven_entry_cost": round(breakeven, 3)}


def rca_sensitivity(df: pd.DataFrame, home: str | None, mode: str,
                    grid: tuple[float, ...] | None = None, origin=None) -> dict:
    """Re-rank at each RCA weight; find where the #1 option changes."""
    grid = tuple(grid or CFG.rca_weight_grid)
    top = lambda w: score_options(df, home, mode, w, origin)   # noqa: E731
    per_w = {}
    for w in grid:
        r = top(w)
        r = r[r["rank"].notna()]
        per_w[f"{w:g}"] = {"order": r["country"].tolist(), "winner": r.iloc[0]["country"],
                           "option": r.iloc[0]["option"]}
    # finer scan for the exact change points
    changes, prev = [], None
    for w in np.round(np.arange(0.0, 1.5001, 0.01), 2):
        r = top(float(w))
        r = r[r["rank"].notna()]
        win = r.iloc[0]["country"]
        if prev is not None and win != prev:
            changes.append({"rca_weight": float(w), "from": prev, "to": win})
        prev = win
    lo, hi = min(grid), max(grid)
    inside = [c for c in changes if lo <= c["rca_weight"] <= hi]
    default_w = CFG.rca_weight
    dr = top(default_w)
    default_winner = dr[dr["rank"] == 1].iloc[0]["country"]
    if inside:
        txt = ", ".join(f"{c['from']} -> {c['to']} at weight {c['rca_weight']:.2f}" for c in inside)
        verdict = (f"WEIGHT-SENSITIVE: the #1 changes inside the swept range [{lo:g}, {hi:g}] "
                   f"({txt}); {default_winner} is #1 at the default {default_w:g}, so do not read "
                   f"it as a single confident winner.")
    elif changes:
        txt = ", ".join(f"{c['from']} -> {c['to']} at {c['rca_weight']:.2f}" for c in changes)
        verdict = (f"STABLE across [{lo:g}, {hi:g}]: {default_winner} is #1 at every swept weight; "
                   f"it only changes outside that range ({txt}).")
    else:
        verdict = (f"STABLE: {default_winner} is #1 at every RCA weight from 0 to 1.5.")
    return {"grid": list(grid), "per_weight": per_w, "changes": changes, "default_winner": default_winner,
            "weight_sensitive": bool(inside), "verdict": verdict}


def missing_rca_scenarios(df: pd.DataFrame, home: str | None, mode: str, ranked: pd.DataFrame,
                          assumed: tuple[float, ...] = (0.5, 1.0, 1.5), top_n: int = 3, origin=None) -> dict:
    """For each top-ranked country with NO RCA data: who is #1 if its RCA were
    below / at / above 1? Shows whether the unknown value could change the call."""
    shown = ranked[ranked["rank"].notna()].head(top_n)
    out = {}
    for c in shown.loc[shown["rca"].isna(), "country"]:
        res = {}
        for a in assumed:
            d2 = df.copy()
            d2.loc[d2["country"] == c, "rca"] = a
            r = score_options(d2, home, mode, None, origin)
            res[f"{a:g}"] = r[r["rank"] == 1].iloc[0]["country"]
        out[c] = res
    return out


def bottom_line(h: dict | None, sens: dict, ranked: pd.DataFrame, missing: dict) -> str:
    """One sentence that states the call AND how much to trust it."""
    top = ranked[ranked["rank"] == 1].iloc[0]
    call = (f"{top['country']} ({top['option'].lower()})" if top["option"] != "GREENFIELD"
            else top["country"])
    flags = []
    if sens["weight_sensitive"]:
        c = sens["changes"][0]
        flags.append(f"weight-sensitive (the #1 changes {c['from']} -> {c['to']} at RCA weight {c['rca_weight']:.2f})")
    for c, res in missing.items():
        if len(set(res.values())) > 1:
            flags.append(f"dependent on {c}'s unknown RCA ({', '.join(f'{k}: {v}' for k, v in res.items())})")
    if h and h["winner"] == STAY and h["margin"] < 0.5:
        flags.append(f"a close call (margin {h['margin']:.2f} SD)")
    if flags:
        return f"Bottom line: {call} at default settings, but the result is " + " and ".join(flags) + " — not a single confident winner."
    return f"Bottom line: {call}, stable across the RCA-weight range and missing-RCA assumptions."


def evaluate(df: pd.DataFrame, home: str | None, mode: str, origin=None) -> dict:
    """Everything the startup_scaleup answer needs, in one call. `origin`: an origin.OriginRule when the
    question names an origin-tied product (core/origin.py)."""
    mode = mode if home else "stay_vs_foreign"
    ranked = score_options(df, home, mode, None, origin)
    without = score_options(df, home, mode) if origin is not None else None     # counterfactual: no premium
    h2h = head_to_head(ranked, home) if mode == "stay_vs_foreign" else None
    sens = rca_sensitivity(df, home, mode, origin=origin)
    missing = missing_rca_scenarios(df, home, mode, ranked, origin=origin)
    return {"home_country": home, "mode": mode if home else None, "ranked": ranked,
            "origin": origin, "ranked_without_origin": without,
            "head_to_head": h2h, "sensitivity": sens, "missing_rca_scenarios": missing,
            "bottom_line": bottom_line(h2h, sens, ranked, missing),
            "rca_used": ranked.attrs["rca_used"], "rca_weight": ranked.attrs["rca_weight"]}


def explain_head_to_head(h: dict) -> str:
    """The explicit recommendation logic, as text."""
    stay_w = h["winner"] == STAY
    foreign_w = not stay_w
    so, fo = h.get("stay_origin", 0.0), h.get("foreign_origin", 0.0)
    core = (f"Head-to-head: STAY & STRENGTHEN in {h['home']} scores {h['stay_net']:+.2f} "
            f"(attractiveness {h['stay_base']:+.2f} + home credit {h['home_credit']:+.2f}"
            + (f" {so:+.2f} origin" if so else "") + ", no entry cost) "
            f"vs best foreign option {h['best_foreign']} {h['foreign_net']:+.2f} "
            f"(attractiveness {h['foreign_base']:+.2f} - entry cost {h['foreign_entry_cost']:.2f}"
            + (f" {fo:+.2f} origin" if fo else "") + "). ")
    if stay_w:
        return core + (f"STAY wins by {h['margin']:.2f} SD: {h['best_foreign']}'s market advantage does not "
                       f"outweigh the cost of entering it from scratch. {h['best_foreign']} would only "
                       f"tie if its entry cost were at most {max(h['breakeven_entry_cost'], 0):.2f} "
                       f"(configured: {h['foreign_entry_cost']:.2f}).")
    return core + (f"{h['best_foreign']} wins by {-h['margin']:.2f} SD even after paying {h['foreign_entry_cost']:.2f} "
                   f"to enter and giving {h['home']} its home credit; STAY would only win if the combined "
                   f"home advantage were {-h['margin']:.2f} SD larger, i.e. entry cost of at least "
                   f"{h['breakeven_entry_cost']:.2f} (configured: {h['foreign_entry_cost']:.2f}).")


# --------------------------------------------------------------------------
# report (CLI):  python -m kairos.core.home_base [HOME_ISO3] ["question"]
# --------------------------------------------------------------------------
def report_markdown(ev: dict, focus: tuple[str, ...] = ()) -> str:
    r, sens, h = ev["ranked"], ev["sensitivity"], ev["head_to_head"]
    home = ev["home_country"]
    L = [f"home country: **{home}**, mode: **{ev['mode']}**, RCA weight {ev['rca_weight']:g}, "
         f"entry cost per foreign market {entry_cost(r[r['country'] != home].iloc[0]['country'])['total']:.2f} SD "
         f"(setup {CFG.entry_cost_setup} + regulatory {CFG.entry_cost_regulatory} + distribution "
         f"{CFG.entry_cost_distribution} + brand {CFG.entry_cost_brand}), home credit {CFG.home_credit} SD", ""]
    L += ["### (a) STAY & STRENGTHEN vs best foreign option", ""]
    L += [explain_head_to_head(h) if h else "(not applicable in expand_abroad mode)", ""]
    shown = r[r["country"].isin(focus)] if focus else r.head(5)
    L += ["| rank | country | option | alloc | growth | crisis p | attractiveness | entry cost | home credit | net score |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in shown.itertuples():
        L.append(f"| {'' if x.rank != x.rank else int(x.rank)} | {x.country} | {x.option} | {x.rl_allocation:.1%} | "
                 f"{x.growth:+.1%} | {x.crisis_prob:.0%} | {x.base_score:+.2f} | {x.entry_cost:.2f} | "
                 f"{CFG.home_credit if x.country == home else 0:.2f} | {x.net_score:+.2f} |")
    L += ["", "### (b) RCA for every country in the comparison", ""]
    L += [f"- **{x.country}**: {x.rca_status}" for x in (shown if focus else r.head(5)).itertuples()]
    for c, res in ev["missing_rca_scenarios"].items():
        L.append(f"- if {c}'s missing RCA were " + ", ".join(f"{k} -> #1 {v}" for k, v in res.items()))
    L += ["", "### (c) RCA-weight sensitivity", "", "| RCA weight | #1 | option | top 5 |", "|---|---|---|---|"]
    for w, v in sens["per_weight"].items():
        L.append(f"| {w} | {v['winner']} | {v['option']} | {' > '.join(v['order'][:5])} |")
    L += ["", "Change points of the #1 over weight 0-1.5: " + (", ".join(
        f"{c['from']} -> {c['to']} at **{c['rca_weight']:.2f}**" for c in sens["changes"]) or "none"),
          "", f"**{sens['verdict']}**", "", "### (d) Final recommendation logic", "", ev["bottom_line"], ""]
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    from .router import answer
    from .answer import summarize
    home = sys.argv[1] if len(sys.argv) > 1 else "GRC"
    q = sys.argv[2] if len(sys.argv) > 2 else "I have a yogurt company, where should I take the business to scale up?"
    res = answer(q, home_country=home)
    summarize(res)
    print(f"# KAIROS home-base evaluation\n\nquestion: {q}\n")
    print(report_markdown(res["state"]["option_evaluation"], focus=("DNK", "LVA", "GRC")))
