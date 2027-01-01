"""Regression tests for the nine behaviours observed in the live application on 2026-12-25.

Each test uses the exact question that exposed the behaviour (tests/live_questions.py) or the
smallest question with the same cause. Everything heavy is stubbed: no network, no hosted model,
no production job, no licensed data. The stub model behaves the way the hosted one did: it picks
``showcase`` / ``competition``, calls every choice "sound", garbles translations and solves games
on its own, so a test passes only if deterministic code decides.

docs/live_question_issues.md records, for each issue, the file, the function and the cause.
"""
import re

import numpy as np
import pandas as pd
import pytest

from kairos.core import capital_labour as CL
from kairos.core import coverage as COV
from kairos.core import llm as llm_mod
from kairos.core import nace, resilience_all as RA
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4
from test_capital_labour import ALL_FLAT, make_frame
from test_resilience_all import Recorder, probe_for

FOUR = ["C10-C12", "R-S", "M", "F"]
# the independently validated application values for the four sectors of question 4
R2 = {"C10-C12": 0.206, "R-S": 0.284, "M": 0.364, "F": 0.707}
AUTH = {"X-API-Key": "test-key"}


class StubLLM:
    """Always available, always confident, often wrong."""
    available = True
    model = "stub-model"
    route_to = "showcase"

    def __init__(self):
        self.chat_agents, self.json_agents = [], []

    def list_models(self):
        return [self.model]

    def json(self, system, user, temperature=0.1, agent="unknown", **kw):
        self.json_agents.append(agent)
        if agent == "router":
            return {"skill_id": self.route_to, "rationale": "stub choice"}
        return {"verdict": "sound", "reasoning": "stub: matches the request exactly"}

    def chat(self, system, user, temperature=0.2, agent="unknown", **kw):
        self.chat_agents.append(agent)
        if agent == "skill_translate":
            return "```\nΔιασυλαδική θεσμική ανθεκτικότητα. Α αυτά αποδεικνύουν το υπόδειγμα.\n```"
        if agent == "chat_explain":
            return "Η μοναδική ισορροπία Nash του παιγνίου είναι η (N,N)."
        return ""


def _nowcast(cp=0.2):
    c = ["GRC", "EST", "DEU"]
    return {"macro_crisis_prob": 0.4, "sources": ["stub"], "crisis_prob": {k: cp for k in c},
            "nowcast_growth": {k: 0.01 for k in c}, "alert_countries": [], "data_through": "2026-11-01"}


def _state(sector, quarter):
    panel = pd.DataFrame({"country": ["GRC", "EST", "DEU"], "voc": ["MME", "DME", "CME"]})
    sc = {c: {"hhi": 0.3, "risk_score": 40.0, "binding_tier": "Tier-1"} for c in panel["country"]}
    return {"sector": sector, "quarter": quarter, "panel": panel, "nowcast": _nowcast(), "log": [],
            "supply_chain": {"by_country": sc, "risk_score": {c: 40.0 for c in sc}, "bottlenecks": [], "recent_events": []},
            "forecast": {"annual_growth": {"GRC": -0.05, "EST": 0.02, "DEU": 0.01}, "detail": {}, "meta": {"model": "LSTM"}},
            "game_theory": {"crisis_level": 0.2, "nash_equilibria": [{"profile": ("HOLD", "HOLD"), "payoff": (1.5, 1.5)}]},
            "competitive_rl": {"recommended_competitive_stance": "DEFENSIVE EXIT", "trained": True},
            "transmission": {"amplification_vs_MME": {"CME": 1.4, "MME": 1.0, "DME": 3.6}, "by_country": {"GRC": 1.0, "EST": 3.6, "DEU": 1.4}},
            "npv": {c: {"expanded_npv": v, "static_npv": v, "option_premium_pct": 0.0, "payback_years": 8.6} for c, v in (("GRC", 9.7), ("EST", 4.1), ("DEU", 825.8))},
            "risk_ranking": _ranking(), "npv_check": {"warnings": [], "comparable": True}}


def _ranking():
    return pd.DataFrame([
        {"country": c, "rank": r, "light": light, "ce_npv": ce, "npv": npv, "exp_growth": g, "crisis_prob": cp, "VaR5": -0.07, "resilience": 60.0,
         "payback_years": 8.6, "gate_reasons": why, "passed": light != "BLACK", "capital": 100.0, "ce_npv_per_eur": ce / 100, "rank_per_eur": r}
        for c, r, light, ce, npv, g, cp, why in (("DEU", 1, "GREEN", 625.7, 825.8, 0.002, 0.156, ""), ("EST", 2, "YELLOW", 3.0, 4.1, 0.02, 0.2, ""),
                                                 ("GRC", np.nan, "BLACK", 1.0, 9.7, -0.05, 0.505, "crisis prob 50.5% > 50%"))])


BLOCKS = ("forecast", "nowcast", "supply_chain", "cross_sector", "valuation", "competition", "robustness",
          "source_diagnostic", "resilience_annual", "resilience_walkforward", "resilience_quarterly", "recovery",
          "governance", "cross_country", "convergence", "mc2_backtest", "mc3_bootstrap", "variable_analysis")


def showcase_blocks():
    """What each step of the showcase returns, in its real shape and with invented numbers: a step that returns nothing is a step
    without a result (core/coverage.py), so the stub must return something."""
    st = _state("M", "2026Q4")
    cp = {c: 0.4 for c in ("GRC", "EST", "DEU")}
    r = {
        "forecast": {"forecast": st["forecast"]}, "nowcast": {"nowcast": {**st["nowcast"], "crisis_prob": cp}}, "supply_chain": {"supply_chain": st["supply_chain"]},
        "cross_sector": {"cross_sector": {"sectors": ["C", "J", "K", "M"], "granger": [{"cause": "J", "effect": "M", "significant": True}], "spillover": {"overall": {"r2": 0.91}}}},
        "valuation": {"npv": st["npv"]}, "competition": {"game_theory": st["game_theory"], "competitive_rl": st["competitive_rl"]},
        "robustness": {"robustness": {
            "sector": "M", "country_for_timeseries": "EST", "fmols": {"betas": [0.21, 0.33], "n": 26, "r2": 0.95},
            "vecm": {"cointegration_vector": [1.0, -2.5, 0.7], "variables": ["VA_Q", "EMP", "I_GFCF"], "alpha_adjustment": [-0.11, 0.0, 0.0], "coint_rank": 1, "n": 27},
            "gmm": {"persistence_rho": 0.74, "pvalues": {"d_lag_dep": 0.03}, "n": 60}, "hansen": {"gamma_star": 1200.5, "regime_low_slope": 0.4, "regime_high_slope": 0.1, "f_stat": 12.3, "n": 81}}},
        "source_diagnostic": {"n_sources": 2, "keep": ["GDELT"], "table": [{"source": "GDELT", "unique_variance": 0.61}, {"source": "ESI", "unique_variance": 0.17}]},
        "resilience_annual": {"regression": {"r2": 0.364, "n": 23}, "most_resilient_voc": "CME"},
        "resilience_walkforward": {"mean_spearman_rho": 0.21, "folds": [{}, {}], "verdict": "weak generalization"},
        "resilience_quarterly": {"r2": 0.18, "n_observations": 88, "r2_ci_low": 0.05, "r2_ci_high": 0.52}, "recovery": {"r2": 0.09, "censored_share": 0.2},
        "governance": {"r2_governance_index": 0.13, "direction": "no clear direction", "year": 2019, "n_cells": 23, "indicators": ["a", "b"]},
        "cross_country": {"countries": ["GRC", "EST", "DEU"], "n_significant_links": 2, "n_years": 27, "network_leaders": [{"country": "DEU", "leads_n": 2}],
                          "top_bilateral": [{"a": "DEU", "b": "EST", "corr": 0.88}]},
        "convergence": {"verdict": "neither explains much", "delta_r2_voc_beyond_gdp": 0.01, "base_year": 2000, "n_cells": 23},
        "mc2_backtest": {"n_sims": 4000, "converged": True, "crisis_years": [2009, 2012, 2020], "metrics": {"detection_rate": {"mean": 0.64}, "fp_rate": {"mean": 0.05}}},
        "mc3_bootstrap": {"by_voc": {"CME": {"mean": 88.7, "ci_low": 82.0, "ci_high": 93.0}, "MME": {"mean": 66.1, "ci_low": 34.0, "ci_high": 84.0}}},
        "variable_analysis": {"pair": "VA_Q vs I_RD", "fe_loglog_elasticity": 0.31, "level_correlation": 0.96, "n_obs": 625, "n_countries": 24}}
    assert list(r) == list(BLOCKS)
    return {b: {"ok": True, "result": v} for b, v in r.items()}


@pytest.fixture
def world(no_network, monkeypatch, tmp_path):
    """The application with stubbed analytics; .ran lists what was actually executed, as (workflow, sector)."""
    from kairos import api
    from kairos.core import router, showcase, var_analysis
    from kairos.core.config import CFG
    from kairos.data import variables
    llm = StubLLM()
    monkeypatch.setattr(llm_mod, "_LLM", llm)
    for var in ("KAIROS_DATA_BUCKET", "KAIROS_STATE_BUCKET", "KAIROS_TASKS_QUEUE", "KAIROS_ALLSECTORS_WORKERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    ran = []

    def run_skill(skill_id, sector="M", quarter="2026Q4", state=None):
        ran.append((skill_id, sector))
        return _state(sector, quarter)

    def run_showcase(sector="M", quarter="2026Q4", live=True, on_progress=None):
        ran.append(("showcase", sector))
        return {"sector": sector, "blocks": showcase_blocks(), "key_findings": [],
                "summary": {"blocks_run": 18, "blocks_ok": 18, "blocks_failed": 0}}

    def analyze(codes, sector="C"):
        ran.append(("variable_analysis", sector))
        return {"pair": "VA_Q vs II_Q", "sector": sector, "n_obs": 100, "n_loglog": 100, "n_countries": 23, "years": "1995-2021", "level_correlation": 0.99,
                "growth_correlation": 0.6, "fe_loglog_elasticity": 0.8, "fe_within_r2": 0.939, "granger_pvalues": {}, "note": ""}

    rec = Recorder(overrides={c: {"r2": r} for c, r in R2.items()})

    def analyse_sector(sector):
        ran.append(("resilience_all", sector))
        return rec(sector)

    frame = make_frame({c: ALL_FLAT for c in list(nace.SECTIONS) + ["C10-C12", "R-S"]})
    real_cl = CL.run_capital_labour

    def run_cl(sectors=None, **kw):
        res = real_cl(sectors, **{**kw, "df": frame})
        ran.extend(("capital_labour", s) for s in res["requested_sectors"])
        return res

    def rl_evaluation(episodes=200, **kw):
        ran.append(("rl_evaluation", None))
        return {"episodes": episodes, "trained_policy": True, "best_baseline": "static_neutral", "statistically_clear": False,
                "returns": {"maddpg": {"mean": -3.914, "se": 0.007}, "random": {"mean": -4.248, "se": 0.026}, "static_neutral": {"mean": -3.929, "se": 0.007}},
                "verdict": "MADDPG beats the best baseline (static_neutral) by 0% (within noise)"}

    def diagnose_leading(news_sector="M", **kw):
        ran.append(("leading_diagnostic", news_sector))
        return {"results": [{"indicator": "OECD_CLI", "usable": True, "separation_sd": 0.62, "verdict": "LEADS (elevated pre-crisis)",
                             "scope": {"geography": "EA20", "sector": None, "aggregation_level": "aggregate", "months": 310, "period": ["2001-01-31", "2026-10-31"],
                                       "crises": ["2008 GFC", "2020 COVID", "2022 Energy"]}},
                            {"indicator": "NewsSentiment", "usable": False, "note": "too short"}],
                "best_indicator": "OECD_CLI", "best_separation": 0.62, "scope": {"aggregation_level": "aggregate", "geographies": ["EA20"], "sectors": []},
                "summary": "At least one leading indicator separates pre-crisis from calm."}

    def bootstrap_ci(sector, n_boot=400):
        ran.append(("bootstrap_mcs", sector))
        return {"by_voc": {"CME": {"mean": 88.9, "ci_low": 83.0, "ci_high": 93.2}, "MME": {"mean": 66.5, "ci_low": 33.3, "ci_high": 84.4}}}

    monkeypatch.setattr("kairos.rl.evaluate.rl_evaluation", rl_evaluation)
    monkeypatch.setattr("kairos.core.leading_diagnostic.diagnose_leading", diagnose_leading)
    monkeypatch.setattr("kairos.core.bootstrap_mcs.bootstrap_resilience_ci", bootstrap_ci)
    monkeypatch.setattr("kairos.core.bootstrap_mcs.mcs_forecast_methods", lambda sector, n_boot=300: {"mcs_models": ["ar1"], "eliminated": ["mean", "naive"]})
    monkeypatch.setattr("kairos.core.news_aggregator.fetch_now", lambda **kw: ran.append(("NEWS_WRITE", None)))
    monkeypatch.setattr(router, "run_skill", run_skill)
    monkeypatch.setattr(showcase, "run_showcase", run_showcase)
    monkeypatch.setattr(var_analysis, "analyze_variables", analyze)
    monkeypatch.setattr(variables, "list_variables", lambda: {"national": ["VA_Q", "GO_Q", "II_Q", "COMP", "EMP", "H_EMP"],
                                                              "capital": ["I_RD", "I_GFCF", "Iq_GFCF", "K_GFCF"]})
    monkeypatch.setattr(RA, "_default_analyze", analyse_sector)
    monkeypatch.setattr(RA, "_default_probe", lambda: probe_for())
    monkeypatch.setattr(CL, "run_capital_labour", run_cl)
    monkeypatch.setattr("kairos.agents.analytical.agent_setup", lambda s: s)
    monkeypatch.setattr(api, "_API_KEY", "test-key")
    api.limiter.reset()
    from fastapi.testclient import TestClient
    client = TestClient(api.app, raise_server_exceptions=True)

    class World:
        pass
    w = World()
    w.llm, w.ran, w.client, w.router = llm, ran, client, router

    def ask(question, **extra):
        r = client.post("/ask", headers=AUTH, json={"question": question, "quarter": "2026Q4", "live": False, **extra})
        assert r.status_code == 200, r.text
        return r.json()
    w.ask = ask
    w.workflows = lambda: {k for k, _ in ran}
    return w


# 1 ------------------------------------------------------------------ negation is not a sector choice
def test_issue_1_forbidding_the_silent_choice_of_only_m_does_not_select_m(world):
    assert world.router.extract_sectors("Μην επιλέξεις σιωπηρά μόνο τον κλάδο M.") == []
    b = world.ask(Q1)
    analysed = {s for _, s in world.ran if s}
    assert analysed != {"M"}, "only sector M was analysed although the question forbids exactly that"
    assert set(nace.SECTIONS) <= analysed
    assert set(b["coverage"]["analyzed_sectors"]) == analysed


# 2 ------------------------------------------------------------------ a strategy symbol is not a sector
def test_issue_2_the_strategy_symbol_n_is_not_sector_n(world):
    world.llm.route_to = "competition"
    assert world.router.extract_sectors(Q3) == []
    b = world.ask(Q3)
    assert "N" not in {s for _, s in world.ran} and b["sector"] != "N"
    assert b["coverage"]["analyzed_sectors"] == []


# 3 ------------------------------------------------------------------ announced sector == analysed sector
@pytest.mark.parametrize("question", [Q1, Q1_ADAPTED])
def test_issue_3_the_answer_never_announces_a_sector_that_was_not_analysed(world, question):
    b = world.ask(question)
    assert "τομέα D" not in b["text"] and "τομέας είναι D" not in b["text"]
    head = b["text"][:600]
    named = set(re.findall(r"(?:τομέα|τομέας είναι|κλάδο[ςυ]?|sector) ([A-S](?:\d\d)?(?:-[A-S]?\d*)?)\b", head))
    assert named <= set(b["coverage"]["analyzed_sectors"])


def test_issue_3_an_energy_price_in_a_scenario_does_not_name_the_energy_sector(world):
    world.llm.route_to = "forecast_growth"
    b = world.ask("Ποια είναι η πρόβλεψη ανάπτυξης στον κλάδο M αν αυξηθούν οι τιμές ενέργειας κατά 10%;")
    assert world.ran == [("forecast_growth", "M")]
    assert "τομέα D" not in b["text"] and "τομέας είναι D" not in b["text"]
    assert b["coverage"]["analyzed_sectors"] == ["M"]


# 4 ------------------------------------------------------------------ what did not run is declared
def test_issue_4_unexecuted_workflows_and_the_ignored_scenario_are_declared(world):
    b = world.ask(Q1)
    c = b["coverage"]
    assert {"resilience_all", "capital_labour", "showcase"} <= set(c["executed_workflows"])
    assert {i["value"] for i in c["scenario_inputs"]} == {20.0, 10.0}
    assert c["applied_scenario_inputs"] == [] and len(c["unapplied_scenario_inputs"]) == 2
    assert all(i["reason"] for i in c["unapplied_scenario_inputs"])
    missing = {n["workflow"]: n for n in c["not_executed"]}
    assert {"digital_twin", "news"} <= set(missing) and all(n["reason"] and n["reason_code"] in COV.CODES for n in missing.values())
    assert {missing[w]["reason_code"] for w in ("digital_twin", "twin_montecarlo", "news")} == {"SIDE_EFFECT_BLOCKED"}
    assert {i["reason_code"] for i in c["unapplied_scenario_inputs"]} == {"UNAPPLIED_SCENARIO"}
    assert c["coverage_status"] == "complete_with_disclosed_limitations"
    assert "20%" in b["text"] and "10%" in b["text"] and "δεν εφαρμόστηκ" in b["text"]


# 5 ------------------------------------------------------------------ supply chain before variable analysis
def test_issue_5_an_imported_input_cost_shock_runs_the_supply_chain_workflow(world):
    world.llm.route_to = "variable_analysis"
    b = world.ask(Q2)
    assert b["skill_id"] == "supply_chain_risk" and world.ran == [("supply_chain_risk", "C10-C12")]
    assert b["sector"] == "C10-C12" and b["rerouted_from"] is None
    c = b["coverage"]
    assert [i["value"] for i in c["unapplied_scenario_inputs"]] == [20.0] and c["coverage_status"] == "complete_with_disclosed_limitations"
    assert "δεν εφαρμόστηκ" in b["text"]


# 6 ------------------------------------------------------------------ the user's game is solved by code
def test_issue_6_the_users_game_is_solved_deterministically_and_kept_apart_from_the_fixed_game(world):
    world.llm.route_to = "competition"
    b = world.ask(Q3)
    g = b["user_game"]
    assert g["provenance"] == "deterministic_user_game_solver"
    assert sorted(map(tuple, g["pure_nash_equilibria"])) == [("I", "I"), ("N", "N")]
    assert world.workflows() == set(), "the fixed EXPAND/HOLD/EXIT game must not run in its place"
    assert "EXPAND" not in b["text"] and "DEFENSIVE EXIT" not in b["text"]
    assert "chat_explain" not in world.llm.chat_agents, "the model must not solve or restate the game"
    assert "3/8" in b["text"] and "17/4" in b["text"]


# 7 ------------------------------------------------------------------ "sound" needs full coverage
@pytest.mark.parametrize("question", [Q1, Q1_ADAPTED, Q2, Q4])
def test_issue_7_the_automatic_review_is_not_sound_when_something_requested_is_missing(world, question):
    b = world.ask(question)
    assert b["router_critic"]["verdict"] != "sound"
    assert b["router_critic"]["reasoning"]


def test_issue_7_question_4_runs_the_three_workflows_and_declares_the_missing_checks(world):
    b = world.ask(Q4)
    assert world.workflows() == {"resilience_all", "capital_labour", "variable_analysis"}
    assert [s for w, s in world.ran if w == "resilience_all"] == FOUR
    assert [s for w, s in world.ran if w == "capital_labour"] == FOUR
    assert [s for w, s in world.ran if w == "variable_analysis"] == [s for s in FOUR for _ in range(2)]      # investment beside employment, and beside hours
    missing = {n["workflow"]: n["reason_code"] for n in b["coverage"]["not_executed"]}
    assert {"hc3_standard_errors": "UNSUPPORTED_METHOD", "leave_one_out": "UNSUPPORTED_METHOD",
            "bootstrap_checks": "UNSUPPORTED_METHOD"} == missing
    assert b["coverage"]["coverage_status"] == "complete_with_disclosed_limitations"


# 8 ------------------------------------------------------------------ a forecast says what it rests on
def test_issue_8_a_forecast_answer_carries_provenance(world):
    world.llm.route_to = "forecast_growth"
    p = world.ask("Ποια είναι η πρόβλεψη ανάπτυξης στον κλάδο M;")["provenance"]
    for key in ("job_id", "request_id", "service_revision", "code_commit", "reference_quarter", "generated_at"):
        assert key in p
    assert p["reference_quarter"] == "2026Q4" and p["request_id"]


def test_issue_8_retraining_the_forecaster_on_the_same_inputs_gives_the_same_forecast(no_network, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from kairos.core import lstm_forecaster as LF
    from kairos.core.config import CFG
    from kairos.data import loader
    rng = np.random.default_rng(3)
    rows = []
    for i, c in enumerate(["GRC", "EST", "DEU", "FRA", "ITA", "ESP"]):
        va = 100 * np.cumprod(1 + rng.normal(0.02, 0.03, 26))
        rows += [{"country": c, "year": 1995 + k, "VA_Q": va[k], "EMP": 50 + k, "I_GFCF": 20 + k + i,
                  "CRISIS": int(1995 + k in (2009, 2020)), "voc": "MME"} for k in range(26)]
    panel = pd.DataFrame(rows)
    monkeypatch.setattr(loader, "load_panel", lambda sector="M": panel)
    monkeypatch.setenv("KAIROS_LSTM_USE_FDI", "0")
    out = []
    for run in ("a", "b"):                        # two fresh instances: no cached model in either
        d = tmp_path / run
        d.mkdir()
        monkeypatch.setattr(CFG, "out_dir", d)
        torch.manual_seed(hash(run) % 1000)       # whatever state the process happens to be in
        out.append(LF.forecast_panel_lstm(panel, nowcast={"crisis_prob": {}}, sector="M"))
    a, b = ({c: v["adjusted_growth"] for c, v in o.items() if c != "_meta"} for o in out)
    assert a == b


# 9 ------------------------------------------------------------------ Greek text is written, not translated
def test_issue_9_deterministic_greek_text_never_passes_through_the_translator(world):
    b = world.ask(Q4)
    assert "skill_translate" not in world.llm.chat_agents
    assert "Διασυλαδική" not in b["text"] and "```" not in b["text"] and "αποδεικνύ" not in b["text"]
    assert "Διακλαδική" in b["text"]
    for c, r2 in R2.items():
        assert f"{r2:.3f}".replace(".", ",") in b["text"], c
