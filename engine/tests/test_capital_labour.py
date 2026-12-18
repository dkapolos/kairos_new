"""Capital–labour co-movement, substitution status and automation interpretation.

Synthetic fixtures with KNOWN growth rates are used for every unit test; nothing licensed is committed.
A read-only validation against the real EU KLEMS workbooks runs only where they exist
(set KAIROS_KLEMS_TEST_DIR, or have them in the configured data directory) and is skipped otherwise.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kairos.core import capital_labour as CL
from kairos.core import llm as llm_mod
from kairos.core import nace
from kairos.core import resilience_all as RA

YEARS = range(2000, 2020)
COUNTRIES = [f"C{i:02d}" for i in range(8)]
ALL_FLAT = dict(capital=0.02, emp=-0.01, hours=-0.012, va=0.015, ict=0.06, nonict=0.01)


@pytest.fixture(autouse=True)
def isolated(no_network, monkeypatch, tmp_path):
    class _NoLLM:
        available = False
        model = "stub"

        def list_models(self):
            return []
    monkeypatch.setattr(llm_mod, "_LLM", _NoLLM())
    for var in ("KAIROS_DATA_BUCKET", "KAIROS_STATE_BUCKET", "KAIROS_TASKS_QUEUE"):
        monkeypatch.delenv(var, raising=False)
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)


def make_frame(spec, countries=COUNTRIES, years=YEARS, synthetic=None, ict_assets=True, user_cost=None, hours=True):
    """Long frame with exact exponential paths. spec: {sector: {capital, emp, hours, va, ict, nonict}} (growth/yr)."""
    rows = []
    synthetic = synthetic or {}
    for sector, g in spec.items():
        for ci, c in enumerate(countries):
            wob = 1 + 0.01 * ci                         # small level differences, same growth
            for y in years:
                t = y - years[0]
                r = {"sector": sector, "country": c, "year": y,
                     "Kq_GFCF": 100 * wob * np.exp(g["capital"] * t), "K_GFCF": 200 * wob * np.exp(g["capital"] * t),
                     "EMP": 50 * wob * np.exp(g["emp"] * t), "VA_Q": 80 * wob * np.exp(g["va"] * t),
                     "VA_CP": 90 * wob * np.exp(g["va"] * t), "COMP": 45 * wob * np.exp(g["va"] * t) * 0.9}
                if hours:
                    r["H_EMP"] = 1000 * wob * np.exp(g["hours"] * t)
                if ict_assets:
                    for a in CL.ICT_ASSETS:
                        r[f"Kq_{a}"] = 10 * wob * np.exp(g["ict"] * t)
                        r[f"K_{a}"] = 20 * wob * np.exp(g["ict"] * t)
                    for a in CL.NON_ICT_ASSETS:
                        r[f"Kq_{a}"] = 10 * wob * np.exp(g["nonict"] * t)
                r["_synthetic"] = (sector, c, y) in synthetic
                if user_cost is not None:
                    r["user_cost"] = user_cost(sector, c, y)
                rows.append(r)
    return pd.DataFrame(rows)


CATEGORY_SPEC = {
    "A": dict(ALL_FLAT) | dict(capital=0.03, emp=-0.02, hours=-0.025, va=0.02),             # capital up, labour down, output up
    "B": dict(ALL_FLAT) | dict(capital=0.03, emp=0.02, hours=0.02, va=0.03),                 # both up
    "C": dict(ALL_FLAT) | dict(capital=-0.02, emp=-0.02, hours=-0.02, va=-0.02),             # both down
    "D": dict(ALL_FLAT) | dict(capital=-0.02, emp=0.02, hours=0.02, va=0.01),                # capital down, labour up
    "E": dict(ALL_FLAT) | dict(capital=0.0004, emp=0.03, hours=0.03, va=0.01),               # capital flat -> indeterminate
    "F": dict(ALL_FLAT) | dict(capital=0.03, emp=-0.03, hours=-0.03, va=-0.02),              # capital up, labour down, OUTPUT DOWN
}


@pytest.fixture
def frame():
    return make_frame(CATEGORY_SPEC)


def run(frame, sectors=("A", "B", "C", "D", "E", "F"), **kw):
    return CL.run_capital_labour(list(sectors), df=frame, **kw)


# ------------------------------------------------------------- categories
@pytest.mark.parametrize("gk,gl,expected", [
    (0.02, -0.01, "capital_up_labour_down"), (0.02, 0.01, "capital_up_labour_up"),
    (-0.02, -0.01, "capital_down_labour_down"), (-0.02, 0.01, "capital_down_labour_up"),
    (0.0005, 0.01, "indeterminate"), (0.02, -0.0005, "indeterminate"), (None, 0.01, "indeterminate"),
    (float("nan"), 0.01, "indeterminate"),
])
def test_every_co_movement_category(gk, gl, expected):
    assert CL.classify(gk, gl) == expected


def test_each_category_is_assigned_from_known_growth_rates(frame):
    res = run(frame)
    got = {r["sector"]: r["co_movement"]["category"] for r in res["sectors"]}
    assert got == {"A": "capital_up_labour_down", "B": "capital_up_labour_up", "C": "capital_down_labour_down",
                   "D": "capital_down_labour_up", "E": "indeterminate", "F": "capital_up_labour_down"}
    assert res["classification"]["capital_up_labour_down"] == ["A", "F"]
    assert res["classification"]["capital_up_labour_up"] == ["B"]
    a = res["sectors"][0]["growth_per_year"]
    assert a["capital"] == pytest.approx(0.03, abs=1e-9) and a["employment"] == pytest.approx(-0.02, abs=1e-9)
    assert a["capital_per_worker"] == pytest.approx(0.05, abs=1e-9)          # g_K - g_EMP
    assert a["capital_per_hour"] == pytest.approx(0.055, abs=1e-9)           # g_K - g_H
    assert a["labour_productivity_per_hour"] == pytest.approx(0.045, abs=1e-9)
    assert a["ict_capital"] == pytest.approx(0.06, abs=1e-9) and a["non_ict_capital"] == pytest.approx(0.01, abs=1e-9)


def test_structured_output_carries_everything_the_workflow_promises(frame):
    r = run(frame)["sectors"][0]
    for key in ("sector", "name", "variables", "period", "sample", "growth_per_year", "co_movement", "uncertainty",
                "estimation_status", "warnings", "unsupported_interpretations", "evidence_class", "ict_capital_intensity",
                "automation_susceptibility"):
        assert key in r, key
    assert r["name"] == nace.SECTIONS["A"] and r["period"] == [2000, 2019]
    s = r["sample"]
    assert s["n_countries"] == 8 and s["n_observations_real"] == 8 * 20 and s["n_observations_synthetic"] == 0
    assert r["co_movement"]["kind"].startswith("descriptive co-movement; not an estimated substitution elasticity")
    assert r["estimation_status"] == CL.NOT_ESTIMABLE
    assert r["uncertainty"]["median_intervals"]["capital"] is not None
    assert all("causal effect" in u or "elasticity" in u or "automation" in u for u in r["unsupported_interpretations"])


# ------------------------------------------------- output decline vs automation
def test_output_decline_is_not_labelled_as_substitution_or_automation(frame):
    res = run(frame)
    f = {r["sector"]: r for r in res["sectors"]}
    # employment falls while real value added falls: flagged whether or not capital rises (C: capital also falls)
    assert f["F"]["co_movement"]["output_decline"] is True and f["C"]["co_movement"]["output_decline"] is True
    assert f["A"]["co_movement"]["output_decline"] is False and f["D"]["co_movement"]["output_decline"] is False
    assert any("output decline" in w and "not attributed to capital substitution" in w for w in f["F"]["warnings"])
    text = CL.synthesize(res)
    assert "Output declines. In sector C, sector F real value added falls alongside employment" in text
    assert "not attributed to capital substitution" in text
    flagged_part = text.split("Output declines.")[1].split("Three concepts")[0]
    assert "sector A" not in flagged_part and "automation" not in flagged_part
    assert CL.check_consistency(text, res) == []


def test_value_added_is_reported_beside_every_factor_change(frame):
    text = CL.synthesize(run(frame))
    lines = re.findall(r"sector \w \([^)]*\): capital .*?real value added [+-][\d.]+%", text)
    assert len(lines) == 6
    for line in lines:
        assert "real value added" in line and "employment" in line and "hours" in line


# ------------------------------------------------------ insufficient data
def test_a_sector_with_too_few_countries_returns_insufficient_data():
    fr = make_frame({"A": ALL_FLAT}, countries=COUNTRIES[:3])
    r = CL.run_capital_labour(["A"], df=fr)
    s = r["sectors"][0]
    assert s["status"] == "insufficient_data" and s["co_movement"] is None and s["estimation_status"] == CL.NOT_ESTIMABLE
    assert r["status"] == "failed" and r["classification"]["capital_up_labour_down"] == []
    assert "No capital–labour result is available" in CL.synthesize(r)


def test_countries_with_too_few_common_years_are_excluded_and_reported():
    fr = make_frame({"A": ALL_FLAT})
    fr.loc[(fr.country == "C00") & (fr.year > 2005), "H_EMP"] = np.nan          # hours missing -> not filled, not used
    s = CL.run_capital_labour(["A"], df=fr)["sectors"][0]
    assert s["sample"]["n_countries"] == 7 and "C00" not in s["sample"]["countries"]
    assert any("lack the required common years" in w for w in s["warnings"])


def test_missing_hours_series_means_no_result_not_a_substitute():
    fr = make_frame({"A": ALL_FLAT}, hours=False)
    assert CL.run_capital_labour(["A"], df=fr)["sectors"][0]["status"] == "insufficient_data"


def test_no_workbook_means_data_unavailable_and_never_synthetic_values():
    r = CL.run_capital_labour(["A", "M"], df=None)
    assert r["status"] == "failed" and {s["status"] for s in r["sectors"]} == {"data_unavailable"}
    assert r["data_audit"]["data_available"] is False
    assert "No synthetic values were substituted" in CL.synthesize(r)


def test_load_long_is_none_without_the_workbooks(tmp_path):
    assert CL.load_long(tmp_path) is None


def test_an_unsupported_code_is_failed_not_replaced(frame):
    r = CL.run_capital_labour(["A", "X99"], df=frame)
    assert r["status"] == "partial" and r["failed_sectors"][0]["sector"] == "X99"
    assert "PARTIAL" in CL.synthesize(r)


# ------------------------------------------------------------- substitution
def test_substitution_is_not_estimable_without_a_capital_user_cost(frame):
    res = run(frame)
    sub = res["substitution"]
    assert sub["status"] == "Not estimable with the available data" and sub["estimated"] is False
    assert sub["missing"] == ["capital_user_cost_or_rental_price"]
    assert "capital_quantity" in sub["present"] and "wage_(labour_compensation_per_hour)" in sub["present"]
    assert "Investment and employment alone cannot identify substitution" in sub["explanation"]
    text = CL.synthesize(res)
    assert "Not estimable with the available data" in text and "No substitution elasticity was estimated" in text
    assert all(s["estimation_status"] == CL.NOT_ESTIMABLE and s["substitution_estimate"] is None for s in res["sectors"])


def test_substitution_missing_list_names_every_absent_input():
    fr = make_frame({"A": ALL_FLAT}, hours=False).drop(columns=["COMP", "EMP"])
    sub = CL.substitution_status(CL.audit(fr), fr)
    assert {"labour_quantity", "wage_(labour_compensation_per_hour)", "capital_user_cost_or_rental_price"} <= set(sub["missing"])


def ces_frame(sigma=0.6, n_countries=12, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for ci in range(n_countries):
        a = rng.normal(0, 0.3)
        for y in range(2000, 2020):
            w, r = np.exp(0.03 * (y - 2000) + rng.normal(0, 0.05)), np.exp(rng.normal(0, 0.2))
            h = 1000.0
            rows.append({"sector": "A", "country": f"C{ci:02d}", "year": y, "H_EMP": h, "COMP": w * h, "user_cost": r,
                         "Kq_GFCF": h * np.exp(a + sigma * np.log(w / r) + rng.normal(0, 0.02)),
                         "EMP": 50.0, "VA_Q": 100.0})
    return pd.DataFrame(rows)


def test_the_substitution_estimator_recovers_a_known_elasticity_when_a_user_cost_exists():
    est = CL.estimate_substitution(ces_frame(0.6), "A")
    assert est["status"] == "estimated" and est["estimated"] is True
    assert est["sigma"] == pytest.approx(0.6, abs=0.05) and est["ci95"][0] < 0.6 < est["ci95"][1]
    assert est["n_countries"] == 12 and "endogenous" in " ".join(est["limitations"])
    assert est["identifying_assumption"]


def test_the_estimator_refuses_small_samples_and_missing_prices():
    assert CL.estimate_substitution(ces_frame(n_countries=4), "A")["status"] == CL.NOT_ESTIMABLE
    no_price = ces_frame().drop(columns=["user_cost"])
    assert CL.estimate_substitution(no_price, "A")["status"] == CL.NOT_ESTIMABLE


def test_estimation_status_follows_the_data_not_the_request():
    fr = make_frame({"A": ALL_FLAT}, user_cost=lambda s, c, y: 0.1 + 0.001 * (y - 2000) + 0.002 * COUNTRIES.index(c))
    res = CL.run_capital_labour(["A"], df=fr)
    assert res["substitution"]["status"] == "estimable"
    assert res["sectors"][0]["estimation_status"] in ("estimated", CL.NOT_ESTIMABLE)      # decided by the estimator's gates


# ------------------------------------------------------------------ ICT
def test_ict_and_non_ict_capital_are_separated_and_never_called_automation_potential(frame):
    res = run(frame)
    s = res["sectors"][0]["ict_capital_intensity"]
    assert s["growth_per_year"] == pytest.approx(0.06, abs=1e-9) and s["non_ict_growth_per_year"] == pytest.approx(0.01, abs=1e-9)
    assert s["ict_share_of_capital_stock_median"]["start"] == pytest.approx(60 / 200, abs=1e-9)
    assert s["label"] == "ICT-capital intensity and ICT-related co-movement; not automation potential"
    text = CL.synthesize(res)
    assert "ICT-capital intensity (not automation potential)" in text and "does not identify which sectors are amenable to automation" in text
    assert res["automation"]["status"] == "not_assessed"
    assert res["sectors"][0]["automation_susceptibility"]["status"] == "not_assessed"
    assert not re.search(r"(?<!not )(?<!no )automation potential", text.replace("not automation potential", ""))


def test_missing_ict_asset_series_is_reported_not_filled():
    fr = make_frame({"A": ALL_FLAT}, ict_assets=False)
    s = CL.run_capital_labour(["A"], df=fr)["sectors"][0]
    assert s["ict_capital_intensity"]["growth_per_year"] is None
    assert any("ICT capital could not be separated" in w for w in s["warnings"])
    assert CL.audit(fr)["ict_vs_non_ict"]["separable"] is False


def test_the_audit_lists_what_the_workbook_does_not_contain(frame):
    aud = CL.audit(frame)
    assert aud["capital"]["real_capital_stock_total"]["available"] and aud["labour"]["hours_worked"]["available"]
    assert aud["labour"]["employees"]["available"] is False                      # looked up, not assumed
    assert set(aud["not_in_workbook"]) == {"capital_services", "capital_compensation", "capital_user_cost",
                                           "labour_composition", "automation_proxies"}
    assert aud["capital"]["real_capital_stock_total"]["first_year"] == 2000


# --------------------------------------------------- synthetic exclusions
def test_synthetic_filled_sectors_are_exploratory_and_excluded_from_every_ranking():
    syn = {("B", "C01", y) for y in range(2000, 2004)}
    fr = make_frame(CATEGORY_SPEC, synthetic=syn)
    res = run(fr)
    b = next(r for r in res["sectors"] if r["sector"] == "B")
    assert b["evidence_class"] == "exploratory" and b["sample"]["n_observations_synthetic"] == 4
    assert "B" not in res["evidence"]["observed"] and "B" not in sum(res["classification"].values(), [])
    assert [e["sector"] for e in res["evidence"]["exploratory"]] == ["B"]
    assert "B" not in [x["sector"] for x in res["comparison"]["ranked_by_capital_per_hour_growth"]]
    text = CL.synthesize(res)
    assert "exploratory" in text and CL.check_consistency(text, res) == []
    ranked = re.findall(r"sector B \(", text.split("Exploratory sectors")[0])
    assert ranked == []                                                         # never listed in the observed classification


def test_ranking_and_correlation_use_only_observed_sectors(frame):
    cmp_ = run(frame)["comparison"]
    assert cmp_["n_sectors"] == 6 and cmp_["correlation"]["n"] == 6
    assert cmp_["ranked_by_capital_per_hour_growth"][0]["sector"] in ("A", "F")
    assert "not a substitution elasticity" in cmp_["correlation"]["interpretation"]


# --------------------------------------------------------- narrative checks
def test_every_number_in_the_narrative_matches_the_structured_result(frame):
    res = run(frame)
    text = CL.synthesize(res)
    by = {r["sector"]: r for r in res["sectors"]}
    seen = 0
    for m in re.finditer(r"sector (\w) \([^)]*\): capital ([+-][\d.]+)%, employment ([+-][\d.]+)%, hours ([+-][\d.]+)%, real value added ([+-][\d.]+)%", text):
        g = by[m.group(1)]["growth_per_year"]
        for val, key in zip(m.groups()[1:], ("capital", "employment", "hours", "value_added")):
            assert float(val) == pytest.approx(g[key] * 100, abs=0.006)
        seen += 1
    assert seen == 6
    assert CL.check_consistency(text, res) == []


def test_doctored_narratives_are_rejected(frame):
    res = run(frame)
    text = CL.synthesize(res)
    assert CL.check_consistency(text.replace("capital +3.00%", "capital +9.00%", 1), res)
    assert CL.check_consistency(text + "\nCapital investment caused the employment decline in sector A.", res)
    assert CL.check_consistency(text + "\nSector A is highly amenable to automation.", res)
    assert CL.check_consistency(text + "\nSector Z (Fishing) shows capital +1.00%.", res)
    assert CL.check_consistency(text.replace("Not estimable with the available data", "Estimated"), res)
    assert CL.check_consistency(text + "\nThe substitution elasticity is 0.8.", res)


def test_the_narrative_makes_no_unsupported_causal_or_automation_claims(frame):
    text = CL.synthesize(run(frame))
    assert not CL._CLAIMS.search(text) or all(CL._NEG.search(s) for s in CL._SENT.split(text) if CL._CLAIMS.search(s))
    assert "descriptive co-movements" in text and "not evidence of automation" in text
    assert "Technological automation susceptibility: not assessed" in text.replace("3. ", "").replace("3.", "") or \
        "3. Technological automation susceptibility: not assessed" in text


def test_unsupported_proxy_requests_are_acknowledged_not_answered(frame):
    res = run(frame)
    text = CL.synthesize(res, asks_proxy=True)
    assert "no such measure, so no statement about it is made" in text


# ------------------------------------------------- request reading / routing
QUESTIONS = {
    "In which sectors does capital investment coincide with a declining workforce?": "capital_up_labour_down",
    "In which sectors does capital investment coincide with rising employment?": "capital_up_labour_up",
    "What is the relationship between capital and labour substitution across sectors?": "substitution",
    "Which sectors appear amenable to automation and new technologies?": "automation",
}


@pytest.mark.parametrize("q,intent", QUESTIONS.items())
def test_the_four_user_questions_are_capital_labour_requests(q, intent):
    from kairos.core import router
    assert CL.is_capital_labour_request(q)
    assert router.route(q)["skill_id"] == "capital_labour"
    assert intent in CL.parse_request(q)["intents"]
    assert CL.parse_request(q)["sectors"] == [] and CL.parse_request(q)["scope"] == "sections"


@pytest.mark.parametrize("q", [
    "Compare crisis resilience across all sectors",
    "Which countries are most resilient in sector M?",
    "Do not rerun the analysis. Interpret the capital and labour results above.",
    "Where should I invest in IT services?",
    "What is the relationship between R&D investment and value added?",
    "How does automation affect crisis resilience in manufacturing?",
])
def test_other_requests_are_not_routed_to_capital_labour(q):
    from kairos.core import router
    assert router.route(q)["skill_id"] != "capital_labour"


def test_discussion_requests_win_over_capital_labour_wording():
    from kairos.core import router
    q = "Do not rerun the analysis. Write a deeper discussion of the capital and labour results from these results."
    assert router.route(q)["skill_id"] == "resilience_discussion"


@pytest.fixture
def router_env(frame_all, monkeypatch):
    from kairos.core import router
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: {"verdict": "not_evaluated"})
    monkeypatch.setattr(CL, "load_long", lambda *a, **k: frame_all)
    return router


@pytest.fixture
def frame_all():
    spec = {c: ALL_FLAT for c in list(nace.SECTIONS) + ["C10-C12"]}
    spec["F"] = CATEGORY_SPEC["F"]
    return make_frame(spec)


def test_single_sector_request(router_env):
    res = router_env.answer("Does capital investment coincide with a declining workforce in sector F?", quarter="2022Q1")
    cl = res["capital_labour"]
    assert res["skill_id"] == "capital_labour" and cl["requested_sectors"] == ["F"] and not res.get("needs_clarification")
    assert cl["sectors"][0]["co_movement"]["output_decline"] is True


def test_multi_sector_request_runs_exactly_the_sectors_named(router_env):
    res = router_env.answer("Where does capital investment coincide with a declining workforce in C10–C12, F and M?", quarter="2022Q1")
    assert res["capital_labour"]["requested_sectors"] == ["C10-C12", "F", "M"] and res["sectors_used"] == ["C10-C12", "F", "M"]


def test_all_sector_request_runs_every_section_by_default(router_env):
    res = router_env.answer("In which sectors does capital investment coincide with rising employment?", quarter="2022Q1")
    assert res["capital_labour"]["requested_sectors"] == list(nace.SECTIONS) and res["capital_labour"]["status"] == "complete"
    from kairos.core.answer import summarize
    summ = summarize(res)
    assert summ["capital_labour"]["mode"] == "capital_labour" and len(summ["table"]) == 19
    assert "descriptive co-movements" in summ["text"]


def test_unsupported_code_produces_a_clarification_and_runs_nothing(router_env, monkeypatch):
    monkeypatch.setattr(CL, "run_capital_labour", lambda *a, **k: pytest.fail("must not run"))
    res = router_env.answer("Does capital investment coincide with falling employment in X99 and M?", quarter="2022Q1")
    assert res["needs_clarification"] and res["slot"] == "sector_codes" and res["intended_skill"] == "capital_labour"
    assert "X99" in res["clarification"] and "will not substitute" in res["clarification"]


def test_the_discussion_route_never_recomputes_capital_labour(router_env, monkeypatch):
    monkeypatch.setattr(CL, "run_capital_labour", lambda *a, **k: pytest.fail("must not run"))
    monkeypatch.setattr(CL, "load_long", lambda *a, **k: pytest.fail("must not load"))
    res = router_env.answer("Do not rerun the analysis. Interpret the capital and labour results from these results.", quarter="2022Q1")
    assert res["needs_clarification"] and res["slot"] == "structured_results"


@pytest.fixture
def client(router_env, monkeypatch):
    from fastapi.testclient import TestClient
    from kairos import api
    monkeypatch.setattr(api, "_API_KEY", "test-key")
    api.limiter.reset()
    return TestClient(api.app, raise_server_exceptions=False)


AUTH = {"X-API-Key": "test-key"}


def test_api_returns_the_structured_result_and_passes_its_own_consistency_check(client):
    r = client.post("/ask", headers=AUTH, json={"question": "Which sectors appear amenable to automation and new technologies?",
                                                "explain": False})
    b = r.json()
    assert r.status_code == 200, r.text
    assert b["skill_id"] == "capital_labour" and b["sector"] is None and len(b["sectors"]) == 19
    assert b["capital_labour"]["substitution"]["status"] == "Not estimable with the available data"
    assert b["capital_labour"]["automation"]["status"] == "not_assessed"
    assert b["qa"]["kind"] == "capital_labour" and b["qa"]["passed"] is True
    assert "not assessed" in b["text"]


def test_api_sectors_flag_with_a_capital_labour_question_runs_capital_labour_not_resilience(client, monkeypatch):
    monkeypatch.setattr(RA, "run_all_sectors", lambda *a, **k: pytest.fail("resilience must not run"))
    b = client.post("/ask", headers=AUTH, json={"question": "capital and labour substitution", "sectors": ["M", "F"],
                                                "explain": False}).json()
    assert b["skill_id"] == "capital_labour" and b["capital_labour"]["requested_sectors"] == ["M", "F"]


def test_api_crisis_resilience_requests_are_unchanged(client, monkeypatch):
    from kairos.core import capital_labour as _CL
    monkeypatch.setattr(_CL, "run_capital_labour", lambda *a, **k: pytest.fail("capital-labour must not run"))
    monkeypatch.setattr(RA, "_default_analyze", lambda s: __import__("test_resilience_all").fake_raw(s))
    monkeypatch.setattr(RA, "_default_probe", lambda: __import__("test_resilience_all").probe_for())
    b = client.post("/ask", headers=AUTH, json={"question": "Compare crisis resilience across all sectors", "explain": False}).json()
    assert b["skill_id"] == "resilience_all"


# --------------------------------------------------- real workbook (read-only)
def _real_dir():
    for cand in (os.getenv("KAIROS_KLEMS_TEST_DIR"),):
        if cand and (Path(cand) / CL.NA_FILE).exists() and (Path(cand) / CL.CA_FILE).exists():
            return Path(cand)
    return None


@pytest.mark.skipif(_real_dir() is None, reason="EU KLEMS workbooks not available (set KAIROS_KLEMS_TEST_DIR)")
def test_real_workbook_read_only_validation():
    d = _real_dir()
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in (d / CL.NA_FILE, d / CL.CA_FILE)}
    df = CL.load_long(d)
    res = CL.run_capital_labour(None, scope="sections", df=df)
    assert {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in before} == before        # read-only
    aud = res["data_audit"]
    assert aud["capital"]["real_capital_stock_total"]["available"] and aud["labour"]["hours_worked"]["available"]
    assert aud["output"]["real_value_added"]["available"] and aud["labour"]["labour_compensation"]["available"]
    assert aud["investment"]["real_investment_IT"]["available"]
    assert res["substitution"]["status"] == CL.NOT_ESTIMABLE and res["substitution"]["missing"] == ["capital_user_cost_or_rental_price"]
    assert res["status"] == "complete" and len(res["evidence"]["observed"]) == 19
    assert all(s["sample"]["n_observations_synthetic"] == 0 and s["sample"]["n_countries"] >= CL.MIN_COUNTRIES for s in res["sectors"])
    assert all(s["estimation_status"] == CL.NOT_ESTIMABLE for s in res["sectors"])
    text = CL.synthesize(res)
    assert CL.check_consistency(text, res) == []
    assert not any(c in {"EU27", "EA19", "EU15"} for s in res["sectors"] for c in s["sample"]["countries"])


# ------------------------------------------ approximate ICT aggregates and their sensitivity check
def test_ict_aggregates_are_always_labelled_approximate(frame):
    res = run(frame)
    for r in res["sectors"]:
        ict = r["ict_capital_intensity"]
        assert ict["approximate"] is True and ict["approximation_note"].startswith("APPROXIMATE")
        assert "approximate" in r["variables"]["ict_capital"] and "approximate" in r["variables"]["non_ict_capital"]
    assert CL.audit(frame)["ict_vs_non_ict"]["aggregation"].startswith("sum of chain-linked asset volumes (an approximation")
    text = CL.synthesize(res)
    assert "APPROXIMATE aggregate" in text and "approximate" in text.split("ICT-capital intensity (not automation potential).")[1].lower()
    assert CL.check_consistency(text, res) == []


def test_an_unlabelled_ict_figure_is_rejected(frame):
    res = run(frame)
    assert CL.check_consistency(CL.synthesize(res) + "\nICT capital grows +6.00% in sector A.", res)


def _frame_with_diverging_aggregations():
    """IT capital is tiny in real volume but dominates the nominal weights, so summed and share-weighted growth differ."""
    fr = make_frame({"A": ALL_FLAT, "B": ALL_FLAT, "C": ALL_FLAT, "D": ALL_FLAT})
    for s in "ABCD":
        m = fr["sector"] == s
        t = fr.loc[m, "year"] - 2000
        fr.loc[m, "Kq_IT"] = 1000 * np.exp(0.01 * t)           # large real volume, slow growth
        fr.loc[m, "Kq_CT"] = 1 * np.exp(0.20 * t)              # tiny real volume, fast growth
        fr.loc[m, "Kq_Soft_DB"] = 1 * np.exp(0.20 * t)
        fr.loc[m, "K_IT"], fr.loc[m, "K_CT"], fr.loc[m, "K_Soft_DB"] = 1.0, 1000.0, 1000.0   # nominal weights: the opposite
    return fr


def test_a_ranking_that_depends_on_the_aggregation_is_not_reported():
    fr = _frame_with_diverging_aggregations()
    res = CL.run_capital_labour(list("ABCD"), df=fr)
    sens = [r["ict_capital_intensity"]["aggregation_sensitivity"] for r in res["sectors"]]
    assert all(s["checked"] and not s["agrees"] and s["max_abs_difference"] > CL.AGGREGATION_TOLERANCE for s in sens)
    text = CL.synthesize(res)
    assert "not robust to how asset volumes are aggregated" in text
    assert "fastest approximate" not in text and not re.search(r"ICT[^.\n]*[+-]\d+\.\d+%", text)


def test_a_robust_ict_ranking_is_reported_only_with_approximate_wording():
    spec = {c: ALL_FLAT | {"ict": g} for c, g in zip("ABCD", (0.02, 0.04, 0.06, 0.08))}
    res = CL.run_capital_labour(list("ABCD"), df=make_frame(spec))
    assert all(r["ict_capital_intensity"]["aggregation_sensitivity"]["agrees"] for r in res["sectors"])
    text = CL.synthesize(res)
    assert "the same three sectors have the fastest approximate ICT-capital growth: sector D" in text
    assert text.count("approximate") >= 4 and CL.check_consistency(text, res) == []
