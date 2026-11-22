"""Product-origin & branding premium.

Some products take a material share of their market value from WHERE they are made. This module is a
small, extensible registry of such products and the scoring adjustment they imply in the home-base
comparison (core/home_base.py):

  origin country   : + premium_sd            (demand/price premium: branding + labelling protection)
  every other country, INCLUDING the user's home base if it is not the origin:
                     - abroad_discount_sd    (the product loses the origin claim and may face labelling
                                              restrictions when made there)
  effective RCA weight x rca_boost           (for origin-tied products the sector specialisation signal is
                                              causal, not incidental, so it counts for more in the blend)

All three are in the same units as the rest of the home-base score — SD of the allocation+RCA blend — and
are JUDGMENT DEFAULTS, not estimates (same convention as the entry-cost model; see config.py). The legal
facts in `basis` are the documented part; the magnitudes are assumptions you can override:

    KAIROS_ORIGIN_OVERRIDES='{"yogurt": {"premium_sd": 0.2, "abroad_discount_sd": 0.1, "rca_boost": 1.5}}'

The layer ADJUSTS the scoring; it never hard-codes a winner. If the origin country still loses, the output
says so and by how much (`explain()`), and shows where it would rank without the premium.
"""
from __future__ import annotations
import json
import re
import unicodedata
from dataclasses import dataclass, replace

import pandas as pd

from .config import CFG


@dataclass(frozen=True)
class OriginRule:
    key: str                      # registry key (also the override key)
    keywords: tuple[str, ...]     # whole-word, accent-insensitive
    origin: str                   # ISO3 of the origin country
    product: str                  # how the answer names it
    premium_sd: float
    abroad_discount_sd: float
    rca_boost: float
    basis: str                    # documented basis
    evidence: str                 # "legal" | "branding+legal" | "branding" | "assumption"


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", (t or "").casefold())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


REGISTRY: list[OriginRule] = [
    OriginRule("yogurt", ("greek yogurt", "greek yoghurt", "yogurt", "yoghurt", "γιαουρτι", "γιαουρτια"), "GRC", "yogurt",
               0.45, 0.20, 2.0,
               "branding + labelling: 'Greek yogurt' is a strong consumer brand; Greek law and national courts "
               "(e.g. the UK passing-off ruling Fage v Chobani) have restricted the 'Greek' label on yogurt made elsewhere",
               "branding+legal"),
    OriginRule("dairy", ("dairy", "γαλακτοκομικα"), "GRC", "dairy",
               0.20, 0.08, 1.5,
               "weak association only: generic dairy is not origin-tied, so the yogurt premium is roughly halved "
               "(registered because dairy RCA is a recurring Greek strength; override or remove if it does not fit)",
               "assumption"),
    OriginRule("feta", ("feta", "φετα"), "GRC", "feta", 0.70, 0.70, 2.0,
               "PDO: 'Feta' is a protected designation of origin in the EU (Reg. 1829/2002; upheld by the CJEU in 2005) "
               "— feta made outside Greece cannot be sold as feta in the EU", "legal"),
    OriginRule("ouzo", ("ouzo", "ουζο"), "GRC", "ouzo", 0.50, 0.50, 2.0,
               "protected geographical indication under the EU spirit-drinks regulation", "legal"),
    OriginRule("greek_olive_oil", ("greek olive oil", "kalamata", "ελαιολαδο", "ελληνικο ελαιολαδο"), "GRC", "olive oil",
               0.25, 0.15, 1.5,
               "PDO/PGI regional oils (e.g. Kalamata, Crete) and the 'Greek olive oil' brand; Spain and Italy are far "
               "larger producers, so the premium is moderate", "branding+legal"),
    OriginRule("parmigiano", ("parmigiano", "parmesan", "parmigiano reggiano", "παρμεζανα"), "ITA", "Parmigiano Reggiano",
               0.60, 0.60, 2.0, "PDO (EU): 'Parmigiano Reggiano' / 'Parmesan' protected; non-Italian product cannot use the name in the EU",
               "legal"),
    OriginRule("prosciutto_parma", ("prosciutto di parma", "parma ham"), "ITA", "Parma ham", 0.55, 0.55, 2.0,
               "PDO (EU) for Prosciutto di Parma", "legal"),
    OriginRule("champagne", ("champagne",), "FRA", "champagne", 0.80, 0.80, 2.0,
               "PDO (EU) and long-standing court enforcement of the 'Champagne' name", "legal"),
    OriginRule("port", ("port wine", "porto wine"), "PRT", "port wine", 0.60, 0.60, 2.0,
               "PDO (EU) 'Porto'; the name is protected", "legal"),
    OriginRule("iberico", ("jamon iberico", "iberico ham"), "ESP", "Iberian ham", 0.50, 0.40, 2.0,
               "protected designations for Iberian ham (e.g. Jamón de Huelva, Guijuelo)", "legal"),
]


def _with_overrides(rule: OriginRule) -> OriginRule:
    try:
        ov = json.loads(CFG.origin_overrides) if getattr(CFG, "origin_overrides", "") else {}
    except ValueError:
        ov = {}
    o = ov.get(rule.key) or {}
    return replace(rule, **{k: float(v) for k, v in o.items() if k in ("premium_sd", "abroad_discount_sd", "rca_boost")})


def register(rule: OriginRule) -> None:
    """Extend the registry at runtime (also how tests add a rule)."""
    REGISTRY[:] = [r for r in REGISTRY if r.key != rule.key] + [rule]


def detect(text: str) -> OriginRule | None:
    """The registry rule named by the question, longest keyword first so 'greek olive oil' beats 'olive oil'."""
    q = _norm(text)
    best, best_len = None, 0
    for r in REGISTRY:
        for kw in r.keywords:
            k = _norm(kw)
            if len(k) > best_len and re.search(rf"(?<!\w){re.escape(k)}\w{{0,2}}(?!\w)", q):
                best, best_len = r, len(k)
    return _with_overrides(best) if best else None


def adjustments(countries: pd.Series, rule: OriginRule) -> pd.Series:
    """Per-country score adjustment in SD units."""
    return countries.map(lambda c: rule.premium_sd if c == rule.origin else -rule.abroad_discount_sd)


# ---------------------------------------------------------------------------
# the explicit reasoning, never a bare verdict
# ---------------------------------------------------------------------------
def explain(rule: OriginRule, ranked: pd.DataFrame, without: pd.DataFrame | None, home: str | None,
            names: dict[str, str]) -> str:
    """ranked: home_base.score_options() WITH the premium; without: same WITHOUT it (for the counterfactual)."""
    nm = lambda c: names.get(c, c)                     # noqa: E731
    o = rule.origin
    shown = ranked[ranked["rank"].notna()].reset_index(drop=True)
    if o not in set(shown["country"]):
        return (f"Origin layer: {rule.product} is tied to {nm(o)} ({rule.basis}) but {nm(o)} is not among the "
                f"ranked options here, so no premium could be applied.")
    row = shown[shown["country"] == o].iloc[0]
    rank = int(shown.index[shown["country"] == o][0]) + 1
    top = shown.iloc[0]
    rca = row["rca_status"]
    head = (f"Origin premium for {rule.product} ({nm(o)}; {rule.evidence}; basis: {rule.basis}). Applied as judgment "
            f"defaults, not estimates: +{rule.premium_sd:.2f} SD to {nm(o)}, -{rule.abroad_discount_sd:.2f} SD to "
            f"producing {rule.product} anywhere else (the origin claim is lost and labelling may be restricted), "
            f"and the RCA weight x{rule.rca_boost:g} because for origin-tied products specialisation is causal.")
    macro = (f"{nm(o)}: allocation+RCA score {row['base_score']:+.2f} SD, origin premium {row['origin_adj']:+.2f} SD, "
             f"entry cost {-row['entry_cost'] if row['entry_cost'] else 0.0:+.2f} SD, home credit {row['home_credit']:+.2f} SD = net {row['net_score']:+.2f} SD "
             f"(RCA {rca}).")
    if without is not None:
        w = without[without["rank"].notna()].reset_index(drop=True)
        wr = int(w.index[w["country"] == o][0]) + 1 if o in set(w["country"]) else None
        cf = f" Without the premium {nm(o)} would rank #{wr}." if wr else ""
    else:
        cf = ""
    if rank == 1:
        second = shown.iloc[1]
        # name ONLY the factors that actually contributed: an RCA that is n/a is never cited as a reason
        rv = row.get("rca")
        factors = ["the origin premium (branding + labelling protection)"]
        if rv is not None and rv == rv:
            factors.append(f"its RCA of {float(rv):.2f}")
        elif row["base_score"] > 0:
            factors.append(f"its allocation score ({row['base_score']:+.2f} SD)")
        if row["home_credit"] > 0:
            factors.append("the home-base credit")
        because = factors[0] if len(factors) == 1 else ", ".join(factors[:-1]) + " and " + factors[-1]
        outweigh = (" which outweigh its macro/entry-cost penalty" if row["entry_cost"] > 0 else "")
        if outweigh and len(factors) == 1:
            outweigh = " which outweighs its macro/entry-cost penalty"
        why = (f"{nm(o)} ranks first for {rule.product} because of {because},{outweigh}; margin over #2 "
               f"{nm(second['country'])}: {row['net_score'] - second['net_score']:.2f} SD.{cf}").replace(",;", ";")
    else:
        why = (f"Even after the origin premium {nm(o)} ranks #{rank} for {rule.product}, behind {nm(top['country'])} by "
               f"{top['net_score'] - row['net_score']:.2f} SD (premium +{row['origin_adj']:.2f} SD, RCA {rca}); the layer "
               f"adjusts the scoring, it does not force the outcome.{cf}")
    return " ".join([head, macro, why])
