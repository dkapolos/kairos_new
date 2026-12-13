"""All-sectors institutional-resilience analysis and cross-sector synthesis.

Synthetic fixtures only: the R² values used below (C10-C12 0.206, R-S 0.284, M 0.364 ...) are
TEST DATA, never production results. Nothing here touches the network, a data bucket, a model or
production state (the `isolated` fixture enforces that, and the default per-sector analysis is
replaced by a fake wherever the real one would read source data).
"""
import json
import threading
import time

import pytest

from kairos.core import llm as llm_mod
from kairos.core import nace, resilience_all as RA
from kairos.core.cancel import JobCancelled

EXAMPLE_R2 = {"C10-C12": 0.206, "R-S": 0.284, "M": 0.364}
COUNTRIES = [f"C{i:02d}" for i in range(23)]
VOCS = ["CME", "MME", "DME"]


@pytest.fixture(autouse=True)
def isolated(no_network, monkeypatch, tmp_path):
    """No network, no model, no bucket, no production state."""
    class _NoLLM:
        available = False
        model = "stub"

        def list_models(self):
            return []

    monkeypatch.setattr(llm_mod, "_LLM", _NoLLM())
    for var in ("KAIROS_DATA_BUCKET", "KAIROS_STATE_BUCKET", "KAIROS_TASKS_QUEUE", "KAIROS_ALLSECTORS_WORKERS"):
        monkeypatch.delenv(var, raising=False)
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)


def fake_raw(sector, r2=0.3, n_countries=23, with_pvalues=True, regression=True, base_dd=0.05):
    """The shape returned by the existing per-sector functions, with synthetic values."""
    rows = []
    for i, c in enumerate(COUNTRIES[:n_countries]):
        dd = round(base_dd + 0.002 * i, 4)
        rows.append({"country": c, "voc": VOCS[i % 3], "CPI": 60.0 + i, "ECI": 0.5 + i / 50,
                     "drawdown_2009": dd, "drawdown_2012": dd / 2, "drawdown_2020": dd * 1.5,
                     "mean_drawdown": dd, "resilience_score": round(100 - i * 4.0, 1)})
    reg = {}
    if regression:
        reg = {"r2": r2, "n": n_countries - 1,
               "coefficients": {"const": 1.0, "CPI": 0.2, "ECI": 0.1, "voc_MME": -3.0, "voc_DME": -5.0}}
        if with_pvalues:
            reg["pvalues"] = {"const": 0.5, "CPI": 0.04, "ECI": 0.3, "voc_MME": 0.2, "voc_DME": 0.1}
    return {
        "table": rows,
        "ranking": {"sector": sector, "most_resilient": rows[:10], "least_resilient": rows[-5:],
                    "n_cells": len(rows)},
        "voc": {"sector": sector, "voc_means": {"CME": {"mean": 80.0, "count": 8}},
                "most_resilient_voc": "CME", "least_resilient_voc": "DME", "regression": reg,
                "interpretation": "x"},
    }


class Recorder:
    """A fake per-sector analysis that records every call."""

    def __init__(self, overrides=None, fail=(), delay=0.0):
        self.calls = []
        self.overrides = overrides or {}
        self.fail = set(fail)
        self.delay = delay
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def __call__(self, sector):
        with self._lock:
            self.calls.append(sector)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if sector in self.fail:
                raise RuntimeError("boom secret=hunter2 path=/srv/private")
            kw = self.overrides.get(sector, {})
            return fake_raw(sector, **({"r2": 0.3} | kw))
        finally:
            with self._lock:
                self.active -= 1


def run(rec=None, sectors=None, **kw):
    rec = rec or Recorder()
    return RA.run_all_sectors(sectors, analyze=rec, probe=None, **kw), rec


def by_code(res):
    return {s["sector"]: s for s in res["sectors"]}


# ------------------------------------------------------------ orchestration
def test_every_supported_sector_runs_exactly_once():
    res, rec = run()
    assert sorted(rec.calls) == sorted(nace.SECTIONS)
    assert len(rec.calls) == len(set(rec.calls)) == 19
    assert res["requested_sectors"] == list(nace.SECTIONS)
    assert res["status"] == "complete" and res["complete"] is True
    assert [s["sector"] for s in res["sectors"]] == list(nace.SECTIONS)


def test_sector_list_comes_from_the_registry_not_a_copy(monkeypatch):
    from kairos.data.loader import NACE_SECTORS
    assert RA.supported_sectors() == list(nace.SECTIONS) and dict(nace.SECTIONS) == NACE_SECTORS
    monkeypatch.setitem(nace.SECTIONS, "Z", "Synthetic test sector")
    assert "Z" in RA.supported_sectors()
    _, rec = run()
    assert "Z" in rec.calls


def test_no_fallback_to_sector_m():
    res, rec = run(sectors=["C", "H"])
    assert rec.calls == ["C", "H"] and "M" not in rec.calls
    assert res["requested_sectors"] == ["C", "H"]
    res2, rec2 = run()
    assert rec2.calls.count("M") == 1 and len(res2["sectors"]) == 19


def test_unknown_sector_is_an_error_not_ignored():
    with pytest.raises(ValueError, match="unsupported sector"):
        RA.run_all_sectors(["M", "ZZ"], analyze=Recorder(), probe=None)
    with pytest.raises(ValueError):
        RA.run_all_sectors([], analyze=Recorder(), probe=None)


def test_subsector_bands_are_accepted_when_requested_explicitly():
    res, rec = run(sectors=["C10-C12", "R-S", "M"])
    assert rec.calls == ["C10-C12", "R-S", "M"]
    assert by_code(res)["C10-C12"]["name"].startswith("C10-C12 (within C")


def test_sector_identity_and_r2_mapping_are_preserved():
    rec = Recorder({c: {"r2": v} for c, v in EXAMPLE_R2.items()})
    res, _ = run(rec, sectors=list(EXAMPLE_R2))
    sec = by_code(res)
    for code, r2 in EXAMPLE_R2.items():
        assert sec[code]["sector"] == code
        assert sec[code]["explanatory_power"]["r2"] == r2
    rows = {r["sector"]: r["r2"] for r in res["comparison"]["table"]}
    assert rows == EXAMPLE_R2
    assert [r["sector"] for r in res["comparison"]["ranked_by_r2"]] == ["M", "R-S", "C10-C12"]


def test_each_sector_keeps_its_own_specification_and_results():
    rec = Recorder({"M": {"r2": 0.364}, "C": {"regression": False}, "H": {"n_countries": 15}})
    res, _ = run(rec, sectors=["M", "C", "H"])
    sec = by_code(res)
    assert sec["M"]["explanatory_power"]["specification"]["formula"] == (
        "resilience_score ~ CPI + ECI + voc_MME + voc_DME")
    assert sec["C"]["explanatory_power"]["r2"] is None and sec["C"]["explanatory_power"]["specification"]["formula"] is None
    assert sec["H"]["sample"]["n_countries"] == 15 and sec["M"]["sample"]["n_countries"] == 23
    assert res["comparison"]["heterogeneity"]["same_specification"] is True   # only M and H have one


def test_complete_country_table_not_just_ten_rows():
    res, _ = run(sectors=["M"])
    t = by_code(res)["M"]["country_table"]
    assert len(t) == 23 and [r["country"] for r in t] == COUNTRIES
    assert {"country", "voc", "mean_drawdown", "resilience_score", "drawdown_2009"} <= set(t[0])


def test_structured_fields_are_complete_and_json_serialisable():
    res, _ = run(sectors=["M"])
    m = by_code(res)["M"]
    for k in ("sector", "name", "status", "metric", "resilience_level", "explanatory_power", "uncertainty",
              "crises", "sample", "country_table", "most_resilient_countries", "least_resilient_countries",
              "voc_groups", "warnings"):
        assert k in m, k
    assert m["status"] == "completed" and m["name"] == nace.SECTIONS["M"]
    assert "min-max" in m["metric"]["definition"] and m["metric"]["level_measure"] == "mean_drawdown"
    assert [c["name"] for c in m["crises"]] == ["2008 GFC", "2012 EuroDebt", "2020 COVID"]
    assert m["crises"][0]["window"] == [2009, 2011] and all(c["covered"] for c in m["crises"])
    assert m["most_resilient_countries"][0]["country"] == COUNTRIES[0]
    assert m["least_resilient_countries"][0]["country"] == COUNTRIES[-1]          # worst first
    assert m["voc_groups"]["most_resilient"] == "CME"
    # R², level and uncertainty are separate concepts in separate fields
    assert m["explanatory_power"]["r2"] == 0.3 and m["resilience_level"]["mean_drawdown"] is not None
    assert m["uncertainty"]["pvalues"] and m["uncertainty"]["r2_confidence_interval"] is None
    json.dumps(res)


# ------------------------------------------------------------ partial failure
def test_partial_failure_keeps_successes_and_marks_the_response_partial():
    rec = Recorder(fail={"H"})
    res, _ = run(rec)
    assert res["status"] == "partial" and res["complete"] is False
    assert len(res["completed_sectors"]) == 18 and "H" not in res["completed_sectors"]
    sec = by_code(res)
    assert sec["H"]["status"] == "failed" and sec["M"]["status"] == "completed"
    assert res["failed_sectors"] == [{"sector": "H", "name": nace.SECTIONS["H"],
                                      "reason": "analysis error (RuntimeError)"}]
    text = res["synthesis"]["text"]
    assert "PARTIAL" in text and "not a complete all-sector analysis" in text
    assert "sector H" in text and RA.check_consistency(text, res) == []


def test_failure_reason_is_sanitized():
    res, _ = run(Recorder(fail={"H"}))
    blob = json.dumps(res)
    assert "hunter2" not in blob and "/srv/private" not in blob and "boom" not in blob


def test_sector_with_too_few_cells_is_failed_not_empty_complete():
    class Few(Recorder):
        def __call__(self, sector):
            raw = super().__call__(sector)
            if sector == "B":
                raw["voc"] = {"sector": "B", "error": "too few cells with data"}
            return raw
    res, _ = run(Few())
    assert by_code(res)["B"]["status"] == "failed" and by_code(res)["B"]["error"] == "too few cells with data"
    assert res["status"] == "partial"


def test_every_sector_failing_is_failed_not_partial():
    res, _ = run(Recorder(fail=set(nace.SECTIONS)))
    assert res["status"] == "failed" and res["completed_sectors"] == []
    assert "No requested sector could be analysed" in res["synthesis"]["text"]


def test_sector_without_source_data_is_failed_rather_than_synthetic(monkeypatch):
    from kairos.data import loader
    monkeypatch.setattr(loader, "_klems_sector_frame", lambda p, s: None)
    seen = []
    res = RA.run_all_sectors(["M", "C"], analyze=lambda s: seen.append(s) or fake_raw(s), probe=True)
    assert seen == [] and res["status"] == "failed"
    assert {f["reason"] for f in res["failed_sectors"]} == {"no source data for this sector"}


def test_partly_synthetic_panel_is_flagged(monkeypatch):
    import pandas as pd
    from kairos.data import loader
    frame = pd.DataFrame({"country": COUNTRIES[:20], "year": 2000, "VA_Q": 1.0})
    monkeypatch.setattr(loader, "_klems_sector_frame", lambda p, s: frame)
    monkeypatch.setattr(loader, "DEFAULT_COUNTRIES", COUNTRIES)
    res = RA.run_all_sectors(["M"], analyze=fake_raw, probe=True)
    w = by_code(res)["M"]["warnings"]
    assert any("20 of 23" in x and "synthetic" in x for x in w)


# ------------------------------------------------- missing fields / determinism
def test_missing_uncertainty_fields_are_reported_and_deterministic():
    rec = lambda: Recorder({"R-S": {"r2": 0.284, "with_pvalues": False}, "M": {"r2": 0.364}})
    a, _ = run(rec(), sectors=["M", "R-S"])
    b, _ = run(rec(), sectors=["M", "R-S"])
    assert a == b
    rs = by_code(a)["R-S"]
    assert rs["uncertainty"]["available"] is False and rs["uncertainty"]["pvalues"] is None
    assert "no uncertainty measures available for this sector" in rs["warnings"]
    assert by_code(a)["M"]["uncertainty"]["available"] is True
    assert "No uncertainty measures are available for sector R-S" in a["synthesis"]["text"]
    assert RA.check_consistency(a["synthesis"]["text"], a) == []


def test_sector_without_r2_is_stated_and_not_given_a_number():
    res, _ = run(Recorder({"M": {"r2": 0.364}, "C": {"regression": False}}), sectors=["M", "C"])
    text = res["synthesis"]["text"]
    assert "No R² is available for sector C" in text
    assert "sector C" in text and RA.check_consistency(text, res) == []
    assert any("not estimable" in w for w in by_code(res)["C"]["warnings"])


# -------------------------------------------------------------- concurrency
def test_sequential_by_default_and_concurrency_is_bounded():
    seq, rec1 = run(Recorder(delay=0.002))
    assert rec1.max_active == 1
    par, rec2 = run(Recorder(delay=0.03), max_workers=3)
    assert 2 <= rec2.max_active <= 3
    assert [s["sector"] for s in par["sectors"]] == list(nace.SECTIONS)        # order independent of timing
    assert par["sectors"] == seq["sectors"]
    huge, rec3 = run(Recorder(delay=0.03), max_workers=500)
    assert rec3.max_active <= RA.MAX_WORKERS_CAP and huge["execution"]["max_workers"] == RA.MAX_WORKERS_CAP


def test_worker_count_can_be_configured_but_stays_capped(monkeypatch):
    monkeypatch.setenv("KAIROS_ALLSECTORS_WORKERS", "2")
    _, rec = run(Recorder(delay=0.03))
    assert rec.max_active == 2
    monkeypatch.setenv("KAIROS_ALLSECTORS_WORKERS", "garbage")
    _, rec = run(Recorder())
    assert rec.max_active == 1


def test_cancellation_stops_before_the_next_sector():
    seen = []

    def progress(done, total, name):
        seen.append((done, total, name))
        if done == 2:
            raise JobCancelled("lease lost")
    rec = Recorder()
    with pytest.raises(JobCancelled):
        RA.run_all_sectors(analyze=rec, probe=None, on_progress=progress)
    assert rec.calls == ["A", "B"] and seen[0] == (0, 19, "sector A")


def test_cancellation_is_not_swallowed_as_a_sector_failure():
    def analyze(sector):
        raise JobCancelled("stop")
    with pytest.raises(JobCancelled):
        RA.run_all_sectors(["M"], analyze=analyze, probe=None)


def test_progress_reports_every_sector():
    seen = []
    run(on_progress=lambda d, t, n: seen.append((d, t)))
    assert seen[0] == (0, 19) and seen[-1] == (18, 19) and len(seen) == 19


# ------------------------------------------------ cross-sector narrative
def example_result(**over):
    rec = Recorder({"C10-C12": {"r2": 0.206, "base_dd": 0.08}, "R-S": {"r2": 0.284, "n_countries": 21, "base_dd": 0.05},
                    "M": {"r2": 0.364, "base_dd": 0.03}} | over)
    return run(rec, sectors=list(EXAMPLE_R2))[0]


def test_narrative_is_generated_from_and_consistent_with_the_structured_results():
    res = example_result()
    text = res["synthesis"]["text"]
    assert RA.check_consistency(text, res) == []
    for code, r2 in EXAMPLE_R2.items():
        assert f"sector {code}" in text and f"R²={r2:.3f}" in text
    line = next(l for l in text.splitlines() if l.startswith("- sector M ("))
    assert "R²=0.364" in line and "R²=0.206" not in line


def test_narrative_separates_levels_r2_and_sample_differences():
    text = example_result()["synthesis"]["text"]
    assert "Resilience levels" in text and "Explanatory power (R²)" in text and "Samples, crisis coverage" in text
    assert "It measures fit. It is not a resilience level, not a percentage increase and not causal evidence" in text
    assert "does not mean a more resilient sector" in text
    assert "normalised within each sector" in text
    assert "small and unequal samples" in text            # n differs between the sectors
    assert "do not establish causal mechanisms" in text
    # the R² ordering is only ever given together with what R² means
    assert text.index("Explanatory power (R²)") < text.index("The fit is highest")


def test_resilience_level_comes_from_drawdown_not_from_r2():
    # M has the highest R² but C10-C12 has the smallest drawdown: they must not be conflated
    res = example_result(**{"C10-C12": {"r2": 0.206, "base_dd": 0.01}, "M": {"r2": 0.364, "base_dd": 0.09}})
    assert res["comparison"]["ranked_by_resilience_level"][0]["sector"] == "C10-C12"
    assert res["comparison"]["ranked_by_r2"][0]["sector"] == "M"
    text = res["synthesis"]["text"]
    assert "smallest mean drawdown is in sector C10-C12" in text and "fit is highest in sector M" in text


def test_narrative_flags_differing_specifications_and_crisis_coverage():
    class Differ(Recorder):
        def __call__(self, sector):
            raw = super().__call__(sector)
            if sector == "M":
                for r in raw["table"]:
                    r["drawdown_2012"] = None                      # one crisis missing for M
                raw["voc"]["regression"]["coefficients"].pop("ECI")
            return raw
    res, _ = run(Differ(), sectors=["M", "C"])
    text = res["synthesis"]["text"]
    assert "specifications differ" in text and "Crisis coverage differs" in text
    assert any("not every crisis is covered" in w for w in by_code(res)["M"]["warnings"])
    assert RA.check_consistency(text, res) == []


def test_every_generated_number_is_traceable_to_the_structured_results():
    import re
    res = run()[0]
    text = res["synthesis"]["text"]
    allowed = {f"{s['explanatory_power']['r2']:.3f}" for s in res["sectors"]}
    assert set(re.findall(r"R²=(\d\.\d+)", text)) <= allowed
    assert RA.check_consistency(text, res) == []
    assert "mean drawdown" in text and "R²" in text


@pytest.mark.parametrize("mutate, expect", [
    (lambda t: t.replace("sector M (", "sector M (").replace("R²=0.364", "R²=0.206", 1), "wrong R² for sector M"),
    (lambda t: t + "\nSector R-S has R²=0.364.", "wrong R² for sector R-S"),
    (lambda t: t + "\nSector Q shows R²=0.300.", "not in the structured results"),
    (lambda t: t + "\nSector M (Manufacturing) is the most exposed.", "labels sector M with the name of sector C"),
    (lambda t: t + "\nMean R²=0.999 across the board.", "matches no sector"),
    (lambda t: t + "\nThe R² of 0.364 caused the resilience.", "causal"),
    (lambda t: t + "\nSector M has the highest R², so it is the most resilient sector.", "more or less resilient"),
    (lambda t: t + "\nSector M: mean drawdown 9.9%.", "wrong mean drawdown for sector M"),
    (lambda t: t + "\nSector M: regression n=5.", "wrong regression n for sector M"),
])
def test_narrative_with_wrong_sector_or_number_is_rejected(mutate, expect):
    res = example_result()
    text = res["synthesis"]["text"]
    assert RA.check_consistency(text, res) == []
    bad = RA.check_consistency(mutate(text), res)
    assert bad and any(expect in v for v in bad), bad


def test_swapped_r2_between_sectors_is_rejected():
    res = example_result()
    text = res["synthesis"]["text"]
    swapped = text.replace("R²=0.364", "R²=@").replace("R²=0.206", "R²=0.364").replace("R²=@", "R²=0.206")
    assert swapped != text and RA.check_consistency(swapped, res)


def test_a_partial_result_cannot_be_narrated_as_complete():
    res, _ = run(Recorder(fail={"H"}))
    claim = "All 19 requested sectors were analysed successfully."
    assert any("claims the all-sector analysis is complete" in v for v in RA.check_consistency(claim, res))
    assert any("does not state that the result is partial" in v
               for v in RA.check_consistency("Sector M has R²=0.300.", res))


def test_validate_narrative_applies_the_cross_sector_checks():
    from kairos.core.answer import validate_narrative
    res = example_result()
    ok = res["synthesis"]["text"]
    assert validate_narrative("q", ok, {"cross_sector_qa": res}) == []
    assert validate_narrative("q", ok + "\nSector M has R²=0.206.", {"cross_sector_qa": res})
    assert validate_narrative("q", "This is a plain sentence without a structured result.", {}) == []


# ------------------------------------------------------------------- diagram
def test_explanatory_diagram_is_present_and_conceptual():
    res = example_result()
    d, text = res["diagram"], res["synthesis"]["text"]
    labels = [n["label"] for n in d["nodes"]]
    assert labels[:4] == ["Sector structure & crisis type", "Shock exposure / transmission",
                          "Adaptive capacity", "Observed resilience (drawdown-based)"]
    kinds = {(e["from"], e["to"], e["kind"]) for e in d["edges"]}
    assert ("institutions", "capacity", "affects") in kinds and ("institutions", "shock", "may_moderate") in kinds
    assert ("structure", "shock", "leads_to") in kinds and ("capacity", "resilience", "leads_to") in kinds
    assert d["type"] == "conceptual" and "does not estimate" in d["note"]
    assert "flowchart" in d["mermaid"] and "may moderate" in d["mermaid"]
    pos = [text.index(x) for x in ("Sector structure & crisis type", "Shock exposure / transmission",
                                   "Adaptive capacity", "Observed resilience (drawdown-based)")]
    assert pos == sorted(pos)
    assert "affect adaptive capacity, and may moderate shock transmission" in text
    assert "conceptual diagram, not an estimated model" in text


def test_full_text_passes_the_existing_nace_label_check():
    # no sector label is ever paired with a different section's wording
    res = run()[0]
    assert nace.check_nace_facts(res["synthesis"]["text"]) == []


# ------------------------------------------------------- routing and the API
@pytest.fixture
def router_env(monkeypatch):
    from kairos.core import router
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: {"verdict": "not_evaluated"})
    monkeypatch.setattr(RA, "_default_analyze", Recorder())
    monkeypatch.setattr(RA, "_has_source_data", lambda s: (True, 23, 23))
    return router


@pytest.mark.parametrize("q", [
    "Compare crisis resilience across all sectors",
    "Which sectors withstand crises best? Run it for every sector.",
    "institutional resilience in all sectors please",
    "VoC resilience, sector-by-sector",
    "Ανθεκτικότητα σε όλους τους τομείς",
])
def test_multi_sector_resilience_requests_route_to_the_all_sectors_workflow(router_env, q):
    assert router_env.route(q)["skill_id"] == "resilience_all"


@pytest.mark.parametrize("q", [
    "Which countries are most resilient in sector M?",
    "institutional resilience for manufacturing",
])
def test_single_sector_resilience_still_routes_to_the_single_sector_workflow(router_env, q):
    assert router_env.route(q)["skill_id"] == "resilience"


def test_all_sector_wording_without_resilience_intent_is_not_hijacked(router_env):
    assert router_env.route("Where should I invest across all sectors?")["skill_id"] != "resilience_all"


def test_answer_runs_every_sector_and_never_the_single_sector_workflow(router_env, monkeypatch):
    from kairos.core import resilience as R
    for fn in ("resilience_ranking", "voc_explains_resilience", "cell_resilience"):
        monkeypatch.setattr(R, fn, lambda *a, **k: pytest.fail("single-sector workflow must not run"))
    rec = RA._default_analyze
    res = router_env.answer("Compare crisis resilience across all sectors", sector="M", quarter="2022Q1")
    assert res["skill_id"] == "resilience_all" and sorted(rec.calls) == sorted(nace.SECTIONS)
    assert res["sectors_used"] == list(nace.SECTIONS)
    assert not res.get("needs_clarification")
    from kairos.core.answer import summarize
    summ = summarize(res)
    assert summ["cross_sector"]["status"] == "complete" and len(summ["table"]) == 19


def test_forced_single_sector_skill_is_switched_for_an_all_sectors_question(router_env):
    res = router_env.answer("resilience for every sector", sector="M", skill_id="resilience", quarter="2022Q1")
    assert res["skill_id"] == "resilience_all" and len(RA._default_analyze.calls) == 19


def test_single_sector_request_is_unchanged(router_env):
    res = router_env.answer("Which countries are most resilient in sector M?", sector="M", quarter="2022Q1")
    assert res["skill_id"] == "resilience" and res["sectors_used"] == ["M"]
    assert "resilience_all" not in res and RA._default_analyze.calls == []
    from kairos.core.answer import summarize
    s = summarize(res)
    assert "sector M" in s["text"] and "cross_sector" not in s


@pytest.fixture
def client(router_env, monkeypatch):
    from fastapi.testclient import TestClient
    from kairos import api
    monkeypatch.setattr(api, "_API_KEY", "test-key")
    api.limiter.reset()
    return TestClient(api.app, raise_server_exceptions=False)


AUTH = {"X-API-Key": "test-key"}


def test_ask_all_sectors_flag_returns_the_structured_set(client):
    r = client.post("/ask", headers=AUTH, json={"question": "resilience", "all_sectors": True,
                                                "sector": "M", "explain": False})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["skill_id"] == "resilience_all"
    assert b["sector"] is None and b["requested_sector"] == "M"            # never "M" as the answered sector
    assert b["sectors"] == list(nace.SECTIONS) and len(RA._default_analyze.calls) == 19
    cs = b["cross_sector"]
    assert cs["status"] == "complete" and len(cs["sectors"]) == 19
    assert all(len(s["country_table"]) == 23 for s in cs["sectors"])
    assert cs["diagram"]["type"] == "conceptual" and "Adaptive capacity" in b["text"]
    assert len(b["table"]["rows"] if isinstance(b["table"], dict) and "rows" in b["table"] else b["table"]["data"]) == 19
    assert b["qa"]["kind"] == "cross_sector" and b["qa"]["passed"] is True


def test_ask_routes_an_all_sectors_question_without_the_flag(client):
    r = client.post("/ask", headers=AUTH, json={"question": "Compare crisis resilience across all sectors",
                                                "explain": False})
    b = r.json()
    assert r.status_code == 200 and b["skill_id"] == "resilience_all" and b["sector"] is None
    assert b["cross_sector"]["status"] == "complete" and not b.get("needs_clarification")


def test_ask_reports_a_partial_result_as_partial(client):
    RA._default_analyze.fail.add("H")
    b = client.post("/ask", headers=AUTH, json={"question": "resilience", "all_sectors": True,
                                                "explain": False}).json()
    assert b["cross_sector"]["status"] == "partial" and b["cross_sector"]["complete"] is False
    assert [f["sector"] for f in b["cross_sector"]["failed_sectors"]] == ["H"]
    assert "PARTIAL" in b["text"] and b["qa"]["passed"] is True


def test_ask_without_the_flag_keeps_the_existing_response_shape(client):
    r = client.post("/ask", headers=AUTH, json={"question": "Which countries are most resilient in sector M?",
                                                "sector": "M", "explain": False})
    b = r.json()
    assert r.status_code == 200 and b["skill_id"] == "resilience" and b["sector"] == "M"
    assert "cross_sector" not in b and "sectors" not in b


# ----------------------------------------- the real per-sector functions, unchanged
def test_default_analysis_wraps_the_existing_functions_without_changing_their_numbers(monkeypatch):
    """Uses the real resilience.py on a synthetic panel: the all-sector result carries exactly what
    the single-sector functions return (R², n, tables), and is JSON-serialisable."""
    import numpy as np
    import pandas as pd
    from kairos.core import resilience as R
    from kairos.data import loader

    def panel(sector="M", countries=None):
        rng = np.random.default_rng(len(sector))
        rows = []
        for i, c in enumerate(COUNTRIES):
            for y in range(1995, 2022):
                dip = {2009: 0.10, 2012: 0.04, 2020: 0.08}.get(y, 0) * (1 + 0.1 * i)
                rows.append({"country": c, "year": y, "voc": VOCS[i % 3], "VA_Q": 100 * (1 + 0.02 * (y - 1995)) * (1 - dip)
                             + rng.normal(0, 0.1), "ECI": 0.5 + i / 30 + (y - 1995) / 100})
        return pd.DataFrame(rows)

    cells = pd.DataFrame({"country": COUNTRIES, "CPI": [50.0 + 2 * i + (i % 3) * 5 for i in range(23)]})
    monkeypatch.setattr(R, "load_panel", panel)
    monkeypatch.setattr(loader, "load_cells", lambda sector, year=2021, **k: cells)
    res = RA.run_all_sectors(["M", "C"], probe=None)
    assert res["status"] == "complete"
    for code in ("M", "C"):
        direct_voc = R.voc_explains_resilience(code)
        direct_rank = R.resilience_ranking(code)
        s = by_code(res)[code]
        assert s["explanatory_power"]["r2"] == direct_voc["regression"]["r2"]
        assert s["explanatory_power"]["n_regression"] == direct_voc["regression"]["n"]
        assert s["uncertainty"]["pvalues"] == direct_voc["regression"]["pvalues"]
        assert len(s["country_table"]) == 23 > len(direct_rank["most_resilient"])
        assert [r["country"] for r in s["most_resilient_countries"]] == [
            r["country"] for r in direct_rank["most_resilient"][:3]]
        assert s["crises"][0]["n_countries"] == 23
    json.dumps(res)
    assert RA.check_consistency(res["synthesis"]["text"], res) == []
