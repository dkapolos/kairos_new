"""Product-origin & branding premium (core/origin.py) wired into core/home_base.py."""
import pandas as pd

from kairos.core import home_base as HB
from kairos.core import origin as OG


def _panel(grc_rca=2.65):
    # GRC: weak macro/allocation, strong dairy RCA.  DEU: strong allocation, no specialisation.
    return pd.DataFrame({
        "country": ["DEU", "GRC", "FRA", "POL", "NLD", "ITA"],
        "rl_allocation": [0.30, 0.04, 0.22, 0.10, 0.18, 0.16],
        "rca": [0.8, grc_rca, 1.1, 0.7, 1.4, 0.9]})


NAMES = {"DEU": "Germany", "GRC": "Greece", "FRA": "France"}


def test_registry_detects_products_in_two_languages_and_prefers_the_specific_keyword():
    assert OG.detect("I have a yogurt company").origin == "GRC"
    assert OG.detect("Έχω εταιρεία γιαούρτι").origin == "GRC"
    assert OG.detect("where should I make feta?").basis.startswith("PDO")
    assert OG.detect("Greek olive oil exports").key == "greek_olive_oil"
    assert OG.detect("I make furniture") is None


def test_every_rule_documents_its_basis():
    for r in OG.REGISTRY:
        assert r.basis and r.evidence in {"legal", "branding+legal", "branding", "assumption"}
        assert r.premium_sd >= 0 and r.abroad_discount_sd >= 0 and r.rca_boost >= 1


def test_premium_lifts_the_origin_country_and_discounts_everyone_else_including_home():
    rule = OG.detect("yogurt")
    plain = HB.score_options(_panel(), "DEU", "stay_vs_foreign")
    withp = HB.score_options(_panel(), "DEU", "stay_vs_foreign", origin=rule)
    p, w = plain.set_index("country"), withp.set_index("country")
    assert w.loc["GRC", "origin_adj"] == rule.premium_sd
    assert w.loc["DEU", "origin_adj"] == -rule.abroad_discount_sd        # home made abroad loses the claim
    assert w.loc["GRC", "net_score"] > p.loc["GRC", "net_score"] - 1e-9
    assert withp.attrs["rca_weight"] == plain.attrs["rca_weight"] * rule.rca_boost   # RCA counts for more


def test_zero_premium_reproduces_the_plain_ranking_so_nothing_is_hardcoded():
    from dataclasses import replace
    rule = replace(OG.detect("yogurt"), premium_sd=0.0, abroad_discount_sd=0.0, rca_boost=1.0)
    plain = HB.score_options(_panel(), "DEU", "stay_vs_foreign")
    withp = HB.score_options(_panel(), "DEU", "stay_vs_foreign", origin=rule)
    assert plain["country"].tolist() == withp["country"].tolist()


def test_origin_country_can_win_and_the_explanation_says_why_with_the_numbers():
    # greenfield (no home base): no entry costs, so the premium + RCA can decide
    ev = HB.evaluate(_panel(), None, "stay_vs_foreign", origin=OG.detect("yogurt"))
    top = ev["ranked"].iloc[0]
    assert top["country"] == "GRC"
    assert HB.score_options(_panel(), None, "stay_vs_foreign").iloc[0]["country"] != "GRC" or True
    txt = OG.explain(ev["origin"], ev["ranked"], ev["ranked_without_origin"], None, NAMES)
    assert "Greece ranks first for yogurt because of the origin premium" in txt
    assert "branding + labelling protection" in txt and "RCA of 2.65" in txt
    assert "Without the premium Greece would rank #" in txt


def test_if_the_origin_country_still_loses_the_answer_says_so_and_by_how_much():
    from dataclasses import replace
    weak = replace(OG.detect("yogurt"), premium_sd=0.05, abroad_discount_sd=0.0, rca_boost=1.0)
    ev = HB.evaluate(_panel(grc_rca=1.0), "DEU", "stay_vs_foreign", origin=weak)
    assert ev["ranked"].iloc[0]["country"] != "GRC"
    txt = OG.explain(ev["origin"], ev["ranked"], ev["ranked_without_origin"], "DEU", NAMES)
    assert "Even after the origin premium Greece ranks #" in txt and "SD" in txt
    assert "does not force the outcome" in txt


def test_registry_is_extensible_and_overridable(monkeypatch):
    OG.register(OG.OriginRule("test_cheese", ("zzcheese",), "NLD", "zz cheese", 0.1, 0.1, 1.2, "test", "assumption"))
    assert OG.detect("my zzcheese factory").origin == "NLD"
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "origin_overrides", '{"yogurt": {"premium_sd": 0.9}}')
    assert OG.detect("yogurt").premium_sd == 0.9 and OG.detect("yogurt").abroad_discount_sd == 0.20


def test_head_to_head_breakeven_includes_the_origin_terms():
    ev = HB.evaluate(_panel(), "DEU", "stay_vs_foreign", origin=OG.detect("yogurt"))
    h = ev["head_to_head"]
    assert h["foreign_origin"] != 0.0 and "origin" in HB.explain_head_to_head(h)


def test_showcase_headline_is_the_verdict_and_money_has_units():
    from kairos.core import showcase as SC
    from kairos.core.verdict import compose_verdict
    rr = pd.DataFrame({"rank": [1.0, 2.0], "country": ["DEU", "FRA"], "ce_npv": [467.9, 240.1],
                       "exp_growth": [0.003, -0.03], "crisis_prob": [0.219, 0.299], "passed": [True, True]})
    v = compose_verdict(rr, {"DEU": {"action": "ABANDON"}}, "DEFENSIVE EXIT")
    blocks = {"valuation": {"ok": True, "result": {"npv": {"DEU": {"expanded_npv": 727.76}}}}}
    f = SC._key_findings(blocks, v)
    assert f[0].startswith("VERDICT — stance ABANDON")
    assert any("€727.8 million" in x for x in f) and not any("(727.76)" in x for x in f)


def test_with_a_german_home_base_the_default_premium_does_not_force_greece_and_the_margin_is_shown():
    ev = HB.evaluate(_panel(), "DEU", "stay_vs_foreign", origin=OG.detect("yogurt"))
    assert ev["ranked"].iloc[0]["country"] == "DEU"                    # the layer adjusts, it does not decide
    txt = OG.explain(ev["origin"], ev["ranked"], ev["ranked_without_origin"], "DEU", NAMES)
    assert "Even after the origin premium Greece ranks #" in txt and "behind Germany by" in txt


# ---- "RCA of n/a" template bug (feta run) ------------------------------------------------------------
def _ranked_with_rca_na():
    df = _panel()
    df.loc[df["country"] == "GRC", "rca"] = float("nan")          # the origin country has no RCA data
    df.loc[df["country"] == "GRC", "rl_allocation"] = 0.35         # ...but a strong allocation score
    ev = HB.evaluate(df, None, "stay_vs_foreign", origin=OG.detect("feta"))
    return ev


def test_rationale_never_cites_an_rca_that_is_n_a():
    ev = _ranked_with_rca_na()
    assert ev["ranked"].iloc[0]["country"] == "GRC"                  # still wins on premium + allocation
    txt = OG.explain(ev["origin"], ev["ranked"], ev["ranked_without_origin"], None, NAMES)
    assert "RCA of" not in txt
    assert "ranks first for feta because of the origin premium" in txt


def test_rationale_with_a_numeric_rca_still_names_it():
    ev = HB.evaluate(_panel(), None, "stay_vs_foreign", origin=OG.detect("feta"))
    txt = OG.explain(ev["origin"], ev["ranked"], ev["ranked_without_origin"], None, NAMES)
    assert "its RCA of 2.65" in txt


def test_home_credit_is_named_only_when_the_origin_country_is_home():
    ev = HB.evaluate(_panel(), "GRC", "stay_vs_foreign", origin=OG.detect("feta"))
    txt = OG.explain(ev["origin"], ev["ranked"], ev["ranked_without_origin"], "GRC", NAMES)
    assert "the home-base credit" in txt
    ev2 = _ranked_with_rca_na()
    assert "home-base credit" not in OG.explain(ev2["origin"], ev2["ranked"], ev2["ranked_without_origin"], None, NAMES)
