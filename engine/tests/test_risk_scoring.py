"""Risk-adjusted scoring: CE_NPV, gate, unit check, sensitivity, FX.

    KAIROS_NO_LLM=1 KAIROS_DEVICE=cpu pytest -q tests/test_risk_scoring.py
"""
import os
os.environ.setdefault("KAIROS_NO_LLM", "1")
os.environ.setdefault("KAIROS_DEVICE", "cpu")

import numpy as np
import pandas as pd

from kairos.core import risk_scoring as R
from kairos.core.npv import npv_panel


def _df(rows):
    base = {"payback_years": 8.0, "exp_growth": 0.0, "VaR5": -0.1, "sc_risk": 20.0,
            "resilience": 80.0, "rca": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def _posture(ra=0.4, th=0.6, sw=0.5):
    return {"risk_appetite": ra, "time_horizon": th, "stakeholder": sw}


def test_posture_mapping():
    assert R.posture_lambda(0.0) == 0.0
    assert R.posture_lambda(1.0) > R.posture_lambda(0.4) > 0
    assert R.horizon_years(0.6) == 5          # legacy default horizon
    assert R.horizon_years(1.0) > R.horizon_years(0.2)


def test_risk_is_a_haircut_not_a_kill_switch():
    # A: 50x the NPV of B but far riskier (the bug's shape). A must stay #1 at
    # every risk appetite: the penalties are bounded, not multiplicative-to-zero.
    df = _df([{"country": "A", "npv": 1000.0, "crisis_prob": 0.44, "VaR5": -0.30, "sc_risk": 90.0},
              {"country": "B", "npv": 20.0, "crisis_prob": 0.05, "VaR5": -0.02, "sc_risk": 5.0}])
    for ra in (0.0, 0.4, 1.0):
        d = R.rank(df, _posture(ra), nash=-0.5)
        assert d.iloc[0]["country"] == "A"
        assert d.iloc[0]["ce_npv"] > 0


def test_ce_npv_positive_at_worst_case_posture():
    df = _df([{"country": "A", "npv": 100.0, "crisis_prob": 0.5, "VaR5": -0.9, "sc_risk": 100.0}])
    d = R.score(df, _posture(1.0, sw=1.0), nash=-1.0)
    assert 0 < d.iloc[0]["ce_npv"] <= 100.0 * 0.5


def test_risk_appetite_zero_is_pure_value():
    df = _df([{"country": "A", "npv": 100.0, "crisis_prob": 0.2, "VaR5": -0.4, "sc_risk": 0.0}])
    d = R.score(df, _posture(0.0), nash=0.0)
    assert d.iloc[0]["pen_var"] == 0.0
    assert abs(d.iloc[0]["ce_npv"] - 100.0 * 0.8) < 1e-9


def test_gate_excludes_even_the_best_ce_npv():
    df = _df([{"country": "BAD", "npv": 900.0, "crisis_prob": 0.56, "VaR5": -0.1},
              {"country": "LOWRES", "npv": 800.0, "crisis_prob": 0.1, "resilience": 10.0},
              {"country": "OK", "npv": 10.0, "crisis_prob": 0.1}])
    d = R.rank(df, _posture())
    assert d.iloc[0]["country"] == "OK" and d.iloc[0]["rank"] == 1
    ex = d[~d["passed"]].set_index("country")
    assert set(ex.index) == {"BAD", "LOWRES"} and ex["rank"].isna().all()
    assert "crisis prob" in ex.loc["BAD", "gate_reasons"]
    assert "resilience" in ex.loc["LOWRES", "gate_reasons"]


def test_gate_two_breaches_is_black():
    d = R.gate(_df([{"country": "X", "npv": 1.0, "crisis_prob": 0.55, "resilience": 5.0}]))
    assert d.iloc[0]["light"] == "BLACK"


def test_all_failed_gate_is_flagged():
    d = R.rank(_df([{"country": "X", "npv": 1.0, "crisis_prob": 0.9}]), _posture())
    assert d.attrs["all_failed"] and d.iloc[0]["rank"] == 1


def _npv_panel_inputs():
    # median needs a real euro-area peer group; HUN is in forint (VA/worker ~7500 vs ~90)
    panel = pd.DataFrame({"country": ["AUT", "BEL", "FIN", "HUN"],
                          "VA_Q": [7677.0, 9956.0, 3148.0, 938703.0],
                          "EMP": [88.6, 102.8, 39.5, 125.0]})
    cs = list(panel["country"])
    fc = {c: {"adjusted_growth": 0.01} for c in cs}
    now = {"crisis_prob": {"AUT": 0.17, "BEL": 0.29, "FIN": 0.21, "HUN": 0.44}}
    sc = {"by_country": {c: {"risk_score": 20.0} for c in cs}}
    ro = {c: {"expand_value": 0.1} for c in cs}
    return panel, fc, now, sc, ro


def test_npv_currency_normalization_and_unit_check():
    panel, fc, now, sc, ro = _npv_panel_inputs()
    raw = npv_panel(panel, fc, now, sc, ro, normalize_currency=False)
    eur = npv_panel(panel, fc, now, sc, ro, normalize_currency=True)
    # linear in the revenue base: native == EUR * fx
    assert abs(eur["HUN"]["expanded_npv_native"] / raw["HUN"]["expanded_npv"] - 1) < 1e-3
    assert eur["HUN"]["expanded_npv"] < raw["HUN"]["expanded_npv"] / 100
    assert eur["AUT"]["expanded_npv"] == raw["AUT"]["expanded_npv"]   # EUR country untouched

    bad = R.check_npv_units(raw, panel, factor=10)
    assert not bad["comparable"] and bad["warnings"]
    assert bad["va_per_worker_outliers_used"][0]["country"] == "HUN"
    good = R.check_npv_units(eur, panel, factor=10)
    assert good["comparable"] and good["currency_normalized"]
    assert good["va_per_worker_outliers_raw"][0]["country"] == "HUN"
    assert "HUN" in good["warnings"][0]


def _fake_state(npv):
    countries = list(npv)
    g = {"X": -0.10, "Y": 0.02}
    return {"sector": "ZZ", "panel": pd.DataFrame({"country": countries}), "panel_ts": None,
            "npv": npv, "forecast": {"annual_growth": g, "detail": {}},
            "nowcast": {"crisis_prob": {"X": 0.30, "Y": 0.10}},
            "supply_chain": {"risk_score": {"X": 20.0, "Y": 20.0}},
            "game_theory": {"nash_equilibria": []}, "real_options": {}}


def test_sensitivity_finds_switchover_and_reports_dependence():
    npv = {"X": {"expanded_npv": 100.0, "payback_years": 8.0},
           "Y": {"expanded_npv": 60.0, "payback_years": 8.0}}
    s = _fake_state(npv)
    out = R.sensitivity(s, npv_fn=lambda h: npv)
    assert out["per_risk_appetite"]["0"][0] == "X"
    assert out["per_risk_appetite"]["1"][0] == "Y"
    sw = out["switchover"]
    assert sw and sw["from"] == "X" and sw["to"] == "Y" and 0 < sw["risk_appetite"] < 1
    assert out["verdict"].startswith("PARAMETER-DEPENDENT")


def test_sensitivity_robust_when_one_country_dominates():
    npv = {"X": {"expanded_npv": 1000.0, "payback_years": 8.0},
           "Y": {"expanded_npv": 20.0, "payback_years": 8.0}}
    out = R.sensitivity(_fake_state(npv), npv_fn=lambda h: npv)
    assert out["switchover"] is None and out["verdict"].startswith("ROBUST")
