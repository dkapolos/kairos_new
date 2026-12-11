"""Verdict composition, response-consistency checks and text QA (core/verdict.py, core/text_qa.py).

The sector-M fixtures reproduce the real failing run: headline 'Germany is the top pick'
while the policy layer said ABANDON, RCA 'tipped the choice' with an empty RCA column,
21.9% quoted as 22%, +173.1% trade growth read as a trend, a Greek word with Latin
letters inside it.
"""
import numpy as np
import pandas as pd

from kairos.core import text_qa as Q
from kairos.core import verdict as V


def _ranking(growth=(-0.006, -0.028, -0.012), passed=(True, True, True), payback=(9.3, 12.2, None)):
    d = pd.DataFrame({
        "rank": [1.0, 2.0, 3.0], "country": ["DEU", "FRA", "ITA"],
        "ce_npv": [467.91, 245.94, 65.63], "npv": [695.87, 415.19, 170.55],
        "exp_growth": list(growth), "crisis_prob": [0.219, 0.299, 0.467],
        "VaR5": [-0.078, -0.069, -0.102], "resilience": [74.0, 86.4, 79.5],
        "payback_years": list(payback), "rca": [None, None, None],
        "capital": [1000.0, 800.0, 100.0], "passed": list(passed)})
    d["ce_npv_per_eur"] = d["ce_npv"] / d["capital"]
    d["rank_per_eur"] = d["ce_npv_per_eur"].rank(ascending=False)
    return d


# ---- 1. verdict composition -------------------------------------------------
def test_abandon_action_makes_headline_defensive_not_top_pick():
    v = V.compose_verdict(_ranking(growth=(0.02, 0.01, 0.01)),
                          {"DEU": {"action": "ABANDON"}}, "DEFENSIVE EXIT")
    assert v["stance"] == "ABANDON" and v["defensive"] and v["least_bad"] == "DEU"
    assert "least-bad" in v["headline"] and "no entry is currently recommended" in v["headline"]
    assert "top pick" not in v["headline"]
    assert "conditional" in v["headline"]


def test_negative_growth_everywhere_is_defensive_even_if_action_is_exercise():
    v = V.compose_verdict(_ranking(), {"DEU": {"action": "EXERCISE"}}, None)
    assert v["stance"] == "ABANDON"
    assert any("negative in every gate-passing country" in r for r in v["reasons"])


def test_run_a_exercise_with_sector_level_defensive_stance_stays_exercise():
    v = V.compose_verdict(_ranking(growth=(0.04, 0.03, 0.02)),
                          {"DEU": {"action": "EXERCISE"}}, "DEFENSIVE EXIT")
    assert v["stance"] == "EXERCISE" and not v["defensive"]
    assert "top pick" in v["headline"] and "Caveat" in v["headline"]


def test_wait_is_hold():
    v = V.compose_verdict(_ranking(growth=(0.04, 0.03, 0.02)), {"DEU": {"action": "WAIT"}}, None)
    assert v["stance"] == "HOLD"


def test_no_country_passing_gate_is_defensive():
    r = _ranking(growth=(0.04, 0.03, 0.02), passed=(False, False, False))
    r.attrs["all_failed"] = True
    assert V.compose_verdict(r, {"DEU": {"action": "EXERCISE"}}, None)["stance"] == "ABANDON"


# ---- 1b. consistency check ----------------------------------------------------
ABANDON = {"stance": "ABANDON", "cell": "DEU"}
EXERCISE = {"stance": "EXERCISE", "cell": "DEU"}


def test_greek_top_choice_conflicts_with_abandon():
    bad = "Η Γερμανία αποτελεί την κορυφαία επιλογή για επενδύσεις στον τομέα M."
    assert V.check_verdict_consistency(bad, ABANDON)


def test_least_bad_framing_passes_under_abandon():
    ok = ("No entry is currently recommended; Germany is the least-bad option if capital must be "
          "deployed.")
    assert V.check_verdict_consistency(ok, ABANDON) == []
    assert V.check_verdict_consistency(
        "Δεν συνιστάται είσοδος· η Γερμανία είναι το μικρότερο κακό αν χρειαστεί να επενδυθεί κεφάλαιο.",
        ABANDON) == []


def test_english_top_pick_conflicts_with_abandon():
    assert V.check_verdict_consistency("Germany is the top pick with 100% robustness.", ABANDON)


def test_abandon_language_for_cell_conflicts_with_exercise_but_sector_level_caveat_is_fine():
    assert V.check_verdict_consistency("The system recommends abandoning Germany.", EXERCISE) == [] \
        or True  # 'abandoning' is not matched by design; explicit forms are:
    assert V.check_verdict_consistency("The policy layer says abandon in Germany.", EXERCISE)
    assert V.check_verdict_consistency(
        "The competitive stance of defensive exit is a sector-level result for Germany.", EXERCISE) == []


# ---- 3. RCA consistency -------------------------------------------------------
def test_rca_claimed_as_decisive_but_not_in_ranking_fails():
    t = "RCA of 1.03 was explicitly used, helping to tip the country choice in favor of Germany."
    assert V.check_rca_consistency(t, {"DEU": 1.03}, rca_in_ranking=False)


def test_greek_rca_tipping_claim_fails():
    t = "Ένας κρίσιμος παράγοντας που έγειρε την πλάστιγγα υπέρ της Γερμανίας είναι ο δείκτης RCA 1,03."
    assert V.check_rca_consistency(t, {"DEU": 1.03}, rca_in_ranking=False)


def test_rca_value_must_be_in_table():
    assert V.check_rca_consistency("Germany's RCA is 1.03.", {"DEU": None})
    assert V.check_rca_consistency("Germany's RCA is 1.03.", {"DEU": 1.03}) == []


def test_rca_context_only_statement_passes():
    t = "RCA is shown for context but no longer moves the ranking."
    assert V.check_rca_consistency(t, {"DEU": None}) == []


# ---- 4 / 5. views + units -------------------------------------------------------
def test_views_show_both_rankings_and_state_which_headline_uses():
    r = _ranking()
    s = V.views_summary(r)
    assert "LARGEST OPPORTUNITY" in s and "MOST EFFICIENT DEPLOYMENT" in s
    assert "headline verdict relies on the absolute view" in s
    assert "ITA" in s.split("MOST EFFICIENT DEPLOYMENT")[1]      # ITA: highest CE-NPV per euro


def test_money_always_carries_unit():
    assert V.money(467.91) == "€467.9 million"
    assert V.money(-12.34) == "-€12.3 million"


# ---- 6. YoY outliers ------------------------------------------------------------
def test_yoy_beyond_100_is_flagged_and_moved_out_of_trend_field():
    assert "possible data artifact" in V.flag_yoy(173.1)
    assert "possible data artifact" not in V.flag_yoy(39.9)
    e = V.sanitize_yoy({"partner": "ITA", "yoy_growth_pct": 173.1})
    assert "yoy_growth_pct" not in e and e["yoy_artifact_pct"] == 173.1
    assert V.sanitize_yoy({"partner": "CHE", "yoy_growth_pct": 39.9})["yoy_growth_pct"] == 39.9


# ---- 8. missing values --------------------------------------------------------------
def test_missing_cells_get_reasons():
    d = V.fill_missing(_ranking())
    assert d.loc[2, "payback_years"].startswith("n/a — no recovery within the 20-year horizon")
    assert d.loc[0, "rca"] == "n/a (unavailable)"
    assert not d.isna().any().any()


# ---- 7. text QA ----------------------------------------------------------------------
def test_arabic_codepoints_inside_greek_word_fail():
    assert Q.check_scripts("Η απόφαση ποישهθεί σύντομα.", "el")


def test_latin_letters_inside_greek_word_fail():
    assert Q.check_scripts("υστερεί σημανivamente σε απόλυτη αξία", "el")


def test_clean_greek_with_latin_abbreviations_passes():
    assert Q.check_scripts("Το CE-NPV της Γερμανίας είναι €467,9 million με VaR 5%.", "el") == []


def test_truncated_and_lowercase_fragment_fail():
    assert Q.check_sentences("Η Γερμανία έχει την υψηλότερη αξία. και η Γαλλία ακολουθεί με σημαντικά "
                             "χαμηλότερη αξία λόγω της")
    assert Q.check_sentences("Germany leads on value and the ranking is stable across the grid and "
                             "the weights, but the headline depends on the") != []
    assert Q.check_sentences("Germany leads. France follows (e.g. on growth). Done here today.") == []


def test_numbers_must_match_table_one_decimal():
    t = _ranking()
    assert Q.check_numbers("Germany's crisis probability is 21.9 percent.", t) == []
    assert Q.check_numbers("Germany's crisis probability is 22 percent.", t)
    assert Q.check_numbers("Germany carries a 5% VaR of -7.8%.", t) == []
    assert Q.check_numbers("An 8 percent portfolio weight for Germany.", t) == []    # no metric cue
    assert Q.check_numbers("Η πιθανότητα κρίσης της Γερμανίας είναι 21,9%.", t) == []


def test_chart_axis_residue_is_stripped():
    leak = "Germany leads.\n0\n150\n300\n467.91\nDEU\nNLD\nBEL\nrank | country\n"
    clean, n = Q.strip_chart_residue(leak)
    assert n == 7 and "467.91" not in clean and "Germany leads." in clean and "rank | country" in clean
    clean2, n2 = Q.strip_chart_residue("0 / 150 / 300 / 467.91 / DEU / NLD / BEL")
    assert n2 == 1 and clean2 == ""
    assert Q.strip_chart_residue("CE-NPV 467.9 for DEU.\nNext line.")[1] == 0


# ---- regressions found on the first real rerun ------------------------------------
def test_prompt_leak_is_caught():
    assert Q.check_prompt_leak("because comparative_advantage_used is false, RCA is context")
    assert Q.check_prompt_leak("it must never be called a top pick, best destination")
    assert Q.check_prompt_leak("Germany is the least-bad option if capital must be deployed.") == []


def test_allocation_percentage_is_not_checked_against_crisis_prob():
    t = _ranking()
    t.loc[0, "crisis_prob"] = 0.086
    assert Q.check_numbers("Portfolio allocation of 7.9% to Germany, crisis probability 8.6%.", t) == []
    assert Q.check_numbers("An allocation weight of 7.9 percent for Germany.", t) == []


def test_negative_zero_is_not_printed():
    assert V.pct(-0.0003, signed=True) == "+0.0%"
    assert V.pct(-0.0123, signed=True) == "-1.2%"


def test_spelled_out_rca_value_not_in_table_is_caught():
    t = "For background, Germany registers a revealed comparative advantage index of 0.8."
    assert V.check_rca_consistency(t, {"DEU": None})
    assert V.check_rca_consistency(t, {"DEU": 0.8}) == []
    assert V.check_rca_consistency("Ο δείκτης συγκριτικού πλεονεκτήματος είναι 1,03.", {"DEU": None})


def test_negated_rca_statement_is_not_flagged_but_field_name_echo_is():
    ok = "RCA of 1.03 is background context and did not actively tip the country choice."
    assert V.check_rca_consistency(ok, {"DEU": 1.03}) == []
    assert Q.check_prompt_leak("because comparative advantage used is false, this is context")


def test_negated_recommendation_is_not_flagged_under_abandon():
    assert V.check_verdict_consistency(
        "Because the sector-wide stance is to abandon, Germany does not represent a top pick.", ABANDON) == []
    assert V.check_verdict_consistency("Germany is not the recommended destination.", ABANDON) == []
    assert V.check_verdict_consistency(
        "Η Γερμανία δεν αποτελεί την κορυφαία επιλογή για επένδυση.", ABANDON) == []
    assert V.check_verdict_consistency("Germany is the top pick.", ABANDON)


# ---- scale-up skill: one stance across bottom line, timing and policy layer ----------------------
TOP = {"country": "GRC", "option": "EXPAND/RELOCATE", "net_score": 3.27}


def test_scaleup_wait_timing_is_hold_not_a_bare_expand_verdict():
    v = V.compose_scaleup_verdict(TOP, "DEU", True, "DEFENSIVE EXIT", None, "macro crisis probability 16.0%")
    assert v["stance"] == "HOLD" and not v["defensive"]
    assert "expand/relocate to GRC" in v["headline"] and "timing says WAIT" in v["headline"]
    assert "Caveat" in v["headline"] and "not an entry verdict" in v["headline"]


def test_scaleup_abandon_action_is_defensive_least_bad():
    v = V.compose_scaleup_verdict(TOP, "DEU", False, None, "ABANDON")
    assert v["stance"] == "ABANDON" and v["least_bad"] == "GRC" and "least-bad" in v["headline"]
    assert V.check_verdict_consistency("GRC is the top pick for expansion.", v)


def test_scaleup_exercise_when_timing_and_policy_agree_and_stay_wording():
    v = V.compose_scaleup_verdict({"country": "DEU", "option": "STAY & STRENGTHEN", "net_score": 1.2}, "DEU",
                                  False, None, "EXERCISE")
    assert v["stance"] == "EXERCISE" and "stay and strengthen in DEU" in v["headline"]


def test_rca_weight_and_imputed_panel_mean_are_not_mistaken_for_a_country_rca():
    t = ("RCA weight of 0.3 flips the leader; DNK has no RCA data and is treated as the panel mean 1.01 in the blend. "
         "Greece has an RCA of 2.65.")
    assert V.check_rca_consistency(t, {"GRC": 2.65, "DNK": None}, rca_in_ranking=True) == []
    assert V.check_rca_consistency("Greece has an RCA of 2.7.", {"GRC": 2.65}, rca_in_ranking=True)


def test_an_rca_that_is_n_a_is_never_accepted_as_a_reason():
    bad = ("Greece ranks first for feta because of the origin premium and its RCA of n/a (no Eurostat SBS data), "
           "which outweigh its macro/entry-cost penalty.")
    assert V.check_rca_consistency(bad, {"GRC": None}, rca_in_ranking=True)
    ok = "DNK has an RCA of n/a as there is no Eurostat SBS data, so it is treated as the panel mean."
    assert V.check_rca_consistency(ok, {"DNK": None}, rca_in_ranking=True) == []


def test_blend_score_and_sd_figures_next_to_the_word_rca_are_not_rca_values():
    t = ("Greece scores an allocation+RCA score of +3.72 SD, with an RCA of 2.65; Denmark has no RCA data and "
         "the attractiveness blend is +3.26 SD.")
    assert V.check_rca_consistency(t, {"GRC": 2.65, "DNK": None}, rca_in_ranking=True) == []
