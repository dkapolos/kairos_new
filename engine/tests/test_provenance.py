"""Run identifiers, deployed code, live-input provenance and the explanation of a forecast that moved."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from kairos.core import live_cache, nowcasting as N, obs, provenance as P
from kairos.core.config import CFG
from test_live_question_regressions import AUTH, world  # noqa: F401  (fixture)

MONTHS = pd.date_range("2004-01-31", periods=270, freq="ME")
FETCHERS = {"fetch_eurostat_sector": 1, "fetch_google_trends": 2, "fetch_gdelt_tone": 3, "fetch_unemployment": 4, "fetch_retail_trade": 5,
            "fetch_credit_spread": 6, "fetch_policy_uncertainty": 7, "fetch_ecb_ciss": 8, "fetch_imf_gdp_growth": None, "fetch_yahoo_volatility": 9}
COUNTRIES = ["GRC", "EST", "DEU", "FRA", "ITA", "ESP"]


def series(seed, scale=1.0):
    return pd.Series(100 + scale * np.cumsum(np.random.default_rng(seed).normal(0, 1, len(MONTHS))), index=MONTHS)


@pytest.fixture
def live(no_network, monkeypatch, tmp_path):
    """Fixed live inputs; tests replace single sources. Counts how often each source is fetched."""
    from kairos.core import leading_indicators as LI
    from kairos.core import news_aggregator as NA
    calls = {}
    data = {k: (None if s is None else series(s)) for k, s in FETCHERS.items()}
    data["fetch_yield_curve"] = series(10)

    def make(name):
        def fetch(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            v = data[name]
            return None if v is None else v.copy()
        return fetch
    for name in FETCHERS:
        monkeypatch.setattr(N, name, make(name))
    monkeypatch.setattr(LI, "fetch_yield_curve", make("fetch_yield_curve"))
    monkeypatch.setattr(NA, "fetch_news_signal", lambda *a, **k: None)
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    monkeypatch.setenv("KAIROS_LSTM_USE_FDI", "0")
    live_cache._CACHE.clear()

    class Live:
        pass
    out = Live()
    out.data, out.calls = data, calls
    return out


def panel():
    rng = np.random.default_rng(3)
    rows = []
    for i, c in enumerate(COUNTRIES):
        va = 100 * np.cumprod(1 + rng.normal(0.02, 0.03, 26))
        rows += [{"country": c, "year": 1995 + k, "VA_Q": va[k], "EMP": 50 + k, "I_GFCF": 20 + k + i, "CRISIS": int(1995 + k in (2009, 2020)),
                  "voc": ["MME", "DME", "CME"][i % 3], "CPI": 55 + i, "VDI": 0.1 * i, "tier1_concentration": 0.3 + 0.02 * i} for k in range(26)]
    return pd.DataFrame(rows)


@pytest.fixture
def forecast(live, monkeypatch):
    """The real nowcast -> projection -> LSTM path on a small fixed panel: forecast() -> state."""
    from kairos.agents.analytical import agent_forecast, agent_nowcasting
    from kairos.core.live_context import set_live
    from kairos.data import loader
    ts = panel()
    monkeypatch.setattr(loader, "load_panel", lambda sector="M": ts)

    def run():
        live_cache._CACHE.clear()
        set_live(True)
        with P.request_scope():
            s = {"sector": "M", "quarter": "2026Q4", "panel": ts[ts["year"] == 2020].reset_index(drop=True), "panel_ts": ts}
            return agent_forecast(agent_nowcasting(s))
    run.live = live
    return run


# ------------------------------------------------------------------ reproducibility and explanation
def test_fixed_inputs_reproduce_the_forecast_exactly(forecast):
    a, b = forecast(), forecast()
    assert a["forecast"]["annual_growth"] == b["forecast"]["annual_growth"]
    ra, rb = a["forecast"]["provenance"], b["forecast"]["provenance"]
    assert ra["inputs_sha256"] == rb["inputs_sha256"] and ra["result_sha256"] == rb["result_sha256"]
    assert ra["change"]["status"] == "no_previous_run" and rb["change"]["status"] == "same_result"


def test_a_change_in_one_live_source_is_named_and_split_exactly(forecast):
    a = forecast()
    s = forecast.live.data["fetch_retail_trade"]
    forecast.live.data["fetch_retail_trade"] = s.where(s.index < "2026-01-01", s - 60)       # only this source moves
    b = forecast()
    ch = b["forecast"]["provenance"]["change"]
    assert ch["status"] == "explained" and ch["by_country"]
    kinds = {c["input"]: c for c in ch["changed_inputs"]}
    assert kinds["live_series"]["sources"] == ["RetailTrade"] and "crisis_index" in kinds and "model_weights" not in kinds
    for c, d in ch["by_country"].items():
        assert d["old"] == a["forecast"]["annual_growth"][c] and d["new"] == b["forecast"]["annual_growth"][c]
        assert d["from_base_forecast"] == 0 and d["from_crisis_probability"] == pytest.approx(d["change"], abs=1.1e-4)
    t = P.forecast_text(b["forecast"]["provenance"], True, str)
    assert "Άλλαξαν οι είσοδοι" in t and "RetailTrade" in t and "δείκτης κρίσης" in t


def test_a_source_that_stops_answering_is_reported_as_missing(forecast):
    forecast()
    forecast.live.data["fetch_policy_uncertainty"] = None
    p = forecast()["forecast"]["provenance"]
    assert "PolicyUncertainty" in p["crisis_index"]["unavailable_sources"]
    ch = {c["input"]: c for c in p["change"]["changed_inputs"]}
    assert ch["crisis_sources"]["removed"] == ["PolicyUncertainty"]
    assert "Δεν απάντησαν σε αυτή την εκτέλεση: PolicyUncertainty, IMF_WEO" in P.forecast_text(p, True) or "PolicyUncertainty" in P.forecast_text(p, True)


def test_a_change_without_a_changed_input_is_called_unexplained_never_attributed():
    rec = {"computed_at": "2026-12-25T00:00:00+00:00", "crisis_index": {"value": 0.4, "source_as_of": "2026-11-30", "sources": ["A"], "unavailable_sources": []},
           "live_inputs": [], "model": {"name": "LSTM", "weights_sha256": "a"}, "fdi_countries": [], "panel_sha256": "p", "model_input_sha256": "w",
           "reference_quarter": "2026Q4", "by_country": {"GRC": {"growth": -0.052, "base": -0.04, "crisis_prob": 0.1}}}
    new = copy.deepcopy(rec)
    new["by_country"]["GRC"]["growth"] = -0.035
    new["change"] = P.explain_change(rec, new)
    assert new["change"]["status"] == "unexplained" and new["change"]["changed_inputs"] == []
    assert "παραμένει ανεξήγητη" in P.forecast_text(new, True, str) and "unexplained" in P.forecast_text(new, False, str)


def test_the_record_holds_what_the_specification_lists(forecast):
    p = forecast()["forecast"]["provenance"]
    assert p["reference_quarter"] == "2026Q4" and p["live"] is True and p["computed_at"].endswith("+00:00")
    assert p["crisis_index"]["value"] is not None and p["crisis_index"]["source_as_of"] and p["crisis_index"]["sources"]
    m = p["model"]
    assert m["name"] == "LSTM" and m["weights_sha256"] and m["config_hash"] and m["trained_at"] and m["seed"] is not None and m["crisis_weight"] == 0.12
    for i in p["live_inputs"]:
        assert i["source"] and i["last_observation"] and i["sha256"] and i["n_months"] >= 12
    assert p["panel_sha256"] and p["model_input_sha256"] and json.dumps(p)


def test_one_request_fetches_each_live_source_once_even_when_a_source_fails(forecast):
    from kairos.agents.analytical import agent_nowcasting
    from kairos.core.live_context import set_live
    set_live(True)
    ts = panel()
    base = {"sector": "M", "quarter": "2026Q4", "panel": ts[ts["year"] == 2020].reset_index(drop=True)}
    forecast.live.calls.clear()
    forecast.live.data["fetch_ecb_ciss"] = None          # a failure is not cached: it used to be retried by every step
    with P.request_scope():
        a, b = agent_nowcasting(dict(base)), agent_nowcasting(dict(base))
    assert a["nowcast"]["crisis_prob"] == b["nowcast"]["crisis_prob"]
    assert set(forecast.live.calls.values()) == {1}
    a["nowcast"]["crisis_prob"]["GRC"] = 9                # and the steps cannot edit each other's copy
    assert b["nowcast"]["crisis_prob"]["GRC"] != 9


def test_recording_never_costs_the_forecast(forecast, monkeypatch):
    monkeypatch.setattr(P, "register_forecast", lambda rec: (_ for _ in ()).throw(OSError("disk full")))
    s = forecast()
    assert s["forecast"]["annual_growth"] and s["forecast"]["provenance"] is None


# ------------------------------------------------------------------ deployed code and identifiers
def test_revision_and_commit_come_from_the_process_environment(monkeypatch):
    monkeypatch.setenv("K_REVISION", "kairos-api-00042-abc")
    monkeypatch.setenv("KAIROS_CODE_COMMIT", "B90550EFEE11409D1343A7B911AB4AA8A6325AF3")
    r = P.run_record("2026Q4")
    assert r["service_revision"] == "kairos-api-00042-abc" and r["code_commit"] == "b90550efee11409d1343a7b911ab4aa8a6325af3"
    assert r["code_commit_source"] == "image build"


@pytest.mark.parametrize("bad", ["https://evil.example/x", "a b", "kairos;rm", "", "K" * 80])
def test_a_malformed_revision_or_commit_is_unknown_not_echoed(monkeypatch, bad):
    from kairos.core import twin
    monkeypatch.setattr(twin, "_code_version", lambda: "unknown")
    monkeypatch.setenv("K_REVISION", bad)
    monkeypatch.setenv("KAIROS_CODE_COMMIT", bad)
    r = P.run_record("2026Q4")
    assert r["service_revision"] is None and r["code_commit"] is None and {"service_revision", "code_commit"} <= set(r["unavailable"])


def test_the_client_cannot_supply_a_revision(world, monkeypatch):  # noqa: F811
    monkeypatch.setenv("K_REVISION", "kairos-api-00042-abc")
    monkeypatch.setenv("KAIROS_SERVICE_URL", "https://internal-service.example.run.app")
    r = world.client.post("/ask", json={"question": "Compare crisis resilience across all sectors", "explain": False, "service_revision": "fake-1", "provenance": {"x": 1}},
                          headers={**AUTH, "Host": "fake-revision.example", "X-Kairos-Revision": "fake-2", "X-Request-ID": "client-id-1"})
    p = r.json()["provenance"]
    assert p["service_revision"] == "kairos-api-00042-abc"
    assert p["request_id"] == "client-id-1" and p["request_id_origin"] == "client"
    s = json.dumps(r.json())
    for leak in ("fake-1", "fake-2", "fake-revision", "internal-service", "run.app", "test-key"):
        assert leak not in s


def test_an_async_answer_names_its_job_and_the_request_that_created_it(world):  # noqa: F811
    import time
    r = world.client.post("/ask/async", headers=AUTH, json={"question": "Compare crisis resilience across all sectors", "explain": False})
    job, rid = r.json()["job_id"], r.headers["x-request-id"]
    for _ in range(200):
        j = world.client.get(f"/jobs/{job}", headers=AUTH).json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    p = j["result"]["provenance"]
    assert j["status"] == "done" and p["job_id"] == job and p["request_id"] == rid and p["request_id_origin"] == "server"
    assert "job_id" not in p["unavailable"] and obs.get_job_id() is None


def test_a_durable_worker_exposes_its_job_id_to_the_answer(monkeypatch):
    from kairos.core import jobs_durable as jd
    seen = []
    monkeypatch.setattr(jd, "_read", lambda j: ({"lease_owner": "o", "status": "running"}, 1))
    monkeypatch.setattr(jd, "_write", lambda *a: 2)
    monkeypatch.setattr(jd, "_release", lambda *a: None)
    jd._execute("job-7", {"payload": {}}, 1, "o", lambda payload, on_progress: seen.append(obs.get_job_id()) or {})
    assert seen == ["job-7"] and obs.get_job_id() is None


def test_an_answer_never_carries_caller_identity(world):  # noqa: F811
    b = world.client.post("/ask", json={"question": "Compare crisis resilience across all sectors", "explain": False},
                          headers={**AUTH, "X-Kairos-Caller": "a" * 32, "X-Forwarded-For": "203.0.113.9"}).text
    assert "a" * 32 not in b and "203.0.113.9" not in b


def test_the_build_records_the_commit_and_never_a_mutable_default():
    from pathlib import Path
    engine = Path(__file__).resolve().parents[1]
    if not (engine / "cloudbuild.yaml").exists():          # the image holds the package and the tests, not the build files
        pytest.skip("build files are not part of the image")
    docker, build = (engine / "Dockerfile").read_text(), (engine / "cloudbuild.yaml").read_text()
    assert 'ARG KAIROS_CODE_COMMIT=""' in docker and "ENV KAIROS_CODE_COMMIT=${KAIROS_CODE_COMMIT}" in docker
    assert "KAIROS_CODE_COMMIT=${_COMMIT}" in build and "_COMMIT: ''" in build


def test_a_crisis_index_from_the_synthetic_fallback_is_never_presented_as_live():
    rec = {"computed_at": "x", "reference_quarter": "2026Q4", "model": {"name": "LSTM", "weights_sha256": "a"}, "change": {"status": "no_previous_run"},
           "crisis_index": {"value": 0.415, "source_as_of": "2023-12-01", "sources": ["Eurostat", "synthetic(insufficient-overlap)"], "unavailable_sources": ["GDELT"]}}
    el, en = P.forecast_text(rec, True), P.forecast_text(rec, False)
    assert "από συνθετική σειρά, χωρίς επαρκή ζωντανά δεδομένα" in el and "2023-12-01" not in el and "GDELT" in el
    assert "from a synthetic series, without enough live data" in en
