"""Home-base awareness: detection, entry costs, STAY vs EXPAND, RCA transparency/sensitivity.

    KAIROS_NO_LLM=1 KAIROS_DEVICE=cpu pytest -q tests/test_home_base.py
"""
import os
os.environ.setdefault("KAIROS_NO_LLM", "1")
os.environ.setdefault("KAIROS_DEVICE", "cpu")

import numpy as np
import pandas as pd

from kairos.core import home_base as HB
from kairos.core.config import CFG


def _panel(rows):
    return pd.DataFrame(rows, columns=["country", "rl_allocation", "rca"])


# the yogurt case's shape: DNK high allocation / no RCA, GRC low allocation / high RCA
YOGURT = _panel([("DNK", 0.17, np.nan), ("LVA", 0.11, 1.60), ("GRC", 0.07, 2.65),
                 ("ITA", 0.076, 1.15), ("DEU", 0.079, 0.73), ("FRA", 0.016, 1.83),
                 ("POL", 0.075, 1.05), ("HUN", 0.075, 0.55), ("LTU", 0.03, 2.06),
                 ("NLD", 0.04, np.nan), ("AUT", 0.017, 0.64), ("SWE", 0.017, 0.46)])


def test_detect_home_from_wording_greek_and_english():
    assert HB.detect("I have a yogurt company in Greece, where should I go?")["home_country"] == "GRC"
    assert HB.detect("Έχω μια εταιρεία γιαουρτιού στην Ελλάδα, πού να την πάω;")["home_country"] == "GRC"
    assert HB.detect("we are based in Germany and make cheese")["home_country"] == "DEU"


def test_detect_does_not_mistake_a_target_for_home():
    d = HB.detect("I have a yogurt company, should I expand in Germany?")
    assert d["existing_business"] and d["home_country"] is None
    d = HB.detect("which country for energy drink production")
    assert not d["existing_business"] and d["home_country"] is None


def test_explicit_argument_wins_and_is_validated():
    assert HB.detect("I have a company", home_country="grc")["home_country"] == "GRC"
    assert HB.detect("I have a company", home_country="Greece")["home_country"] == "GRC"
    assert HB.valid_country("XXX") is None


def test_mode_expand_abroad_vs_stay():
    assert HB.detect("I have a company in Greece, I want to expand abroad")["mode"] == "expand_abroad"
    assert HB.detect("Έχω εταιρεία στην Ελλάδα, επέκταση στο εξωτερικό")["mode"] == "expand_abroad"
    assert HB.detect("I have a company in Greece, where should I take it?")["mode"] == "stay_vs_foreign"


def test_entry_cost_default_and_override(monkeypatch):
    assert abs(HB.entry_cost("DNK")["total"] - 0.90) < 1e-9
    monkeypatch.setattr(CFG, "entry_cost_overrides", '{"DNK": {"regulatory": 0.05}}')
    assert abs(HB.entry_cost("DNK")["total"] - 0.80) < 1e-9
    assert abs(HB.entry_cost("LVA")["total"] - 0.90) < 1e-9


def test_home_has_zero_entry_cost_and_credit():
    r = HB.score_options(YOGURT, "GRC", "stay_vs_foreign").set_index("country")
    assert r.loc["GRC", "entry_cost"] == 0 and r.loc["GRC", "option"] == HB.STAY
    assert r.loc["DNK", "entry_cost"] > 0 and r.loc["DNK", "option"] == HB.FOREIGN
    assert abs(r.loc["GRC", "net_score"] - (r.loc["GRC", "base_score"] + CFG.home_credit)) < 1e-9
    assert abs(r.loc["DNK", "net_score"] - (r.loc["DNK", "base_score"] - r.loc["DNK", "entry_cost"])) < 1e-9


def test_no_home_means_no_entry_cost_applied():
    r = HB.score_options(YOGURT, None, "stay_vs_foreign")
    assert (r["entry_cost"] == 0).all() and (r["option"] == "GREENFIELD").all()


def test_expand_abroad_ranks_foreign_only():
    r = HB.score_options(YOGURT, "GRC", "expand_abroad")
    assert r.loc[r["country"] == "GRC", "rank"].isna().all()
    assert HB.evaluate(YOGURT, "GRC", "expand_abroad")["head_to_head"] is None


def test_rca_reported_for_every_country_including_missing():
    r = HB.score_options(YOGURT, "GRC", "stay_vs_foreign").set_index("country")
    assert (r["rca_status"].str.len() > 0).all()
    assert r.loc["DNK", "rca_status"].startswith("n/a")      # never silently omitted
    assert "specialized" in r.loc["GRC", "rca_status"]
    assert "below 1" in r.loc["DEU", "rca_status"]


def test_head_to_head_breakeven_is_consistent():
    r = HB.score_options(YOGURT, "GRC", "stay_vs_foreign")
    h = HB.head_to_head(r, "GRC")
    # at the break-even entry cost the best foreign option ties STAY exactly
    tie = h["foreign_base"] - h["breakeven_entry_cost"]
    assert abs(tie - h["stay_net"]) < 1e-3
    assert (h["winner"] == HB.STAY) == (h["margin"] > 0)


def test_rca_weight_sweep_reports_switchover_and_sensitivity():
    s = HB.rca_sensitivity(YOGURT, "GRC", "stay_vs_foreign", grid=(0.0, 0.5, 1.5))
    assert set(s["per_weight"]) == {"0", "0.5", "1.5"}
    # low weight: allocation dominates (DNK); high weight: RCA dominates (GRC stays)
    assert s["per_weight"]["0"]["winner"] == "DNK"
    assert s["per_weight"]["1.5"]["winner"] == "GRC"
    assert s["changes"] and s["weight_sensitive"]
    assert s["verdict"].startswith("WEIGHT-SENSITIVE")


def test_bottom_line_refuses_a_confident_winner_when_weight_sensitive():
    ev = HB.evaluate(YOGURT, "GRC", "stay_vs_foreign")
    if ev["sensitivity"]["weight_sensitive"]:
        assert "not a single confident winner" in ev["bottom_line"]


def test_missing_rca_scenarios_cover_unknown_top_country():
    ev = HB.evaluate(YOGURT, "GRC", "stay_vs_foreign")
    assert "DNK" in ev["missing_rca_scenarios"]
    assert set(ev["missing_rca_scenarios"]["DNK"]) == {"0.5", "1", "1.5"}
