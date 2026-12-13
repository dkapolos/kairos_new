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


def fake_raw(sector, r2=0.3, n_countries=23, with_pvalues=True, regression=True, base_dd=0.05, n_reg="default",
             countries=None):
    """The shape returned by the existing per-sector functions, with synthetic values."""
    rows = []
    for i, c in enumerate(countries or COUNTRIES[:n_countries]):
        dd = round(base_dd + 0.002 * i, 4)
        rows.append({"country": c, "voc": VOCS[i % 3], "CPI": 60.0 + i, "ECI": 0.5 + i / 50,
                     "drawdown_2009": dd, "drawdown_2012": dd / 2, "drawdown_2020": dd * 1.5,
                     "mean_drawdown": dd, "resilience_score": round(100 - i * 4.0, 1)})
    reg = {}
    if regression:
        reg = {"r2": r2, "n": n_countries - 1 if n_reg == "default" else n_reg,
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


def cov(source_rows=621, panel_rows=621, countries=23, in_windows=0, cpi_missing=(), eci_missing=()):
    """Synthetic data-coverage record, shaped like data_coverage.make_probe()'s output."""
    n = 23
    return {
        "source_rows": source_rows, "synthetic_rows": panel_rows - source_rows, "panel_rows": panel_rows,
        "row_coverage_ratio": round(source_rows / panel_rows, 4), "panel_years": [1995, 2021],
        "countries_in_panel": n, "countries_with_source": countries,
        "country_coverage_ratio": round(countries / n, 4), "countries_fully_observed": countries,
        "crisis_window_years": [2008, 2009, 2010, 2011, 2012, 2013, 2014, 2019, 2020, 2021],
        "synthetic_rows_in_crisis_windows": in_windows,
        "countries_with_synthetic_in_crisis_windows": ["C00"] * min(in_windows, 1),
        "covariates": {"CPI": {"countries_with_source": n - len(cpi_missing), "synthetic_countries": list(cpi_missing)},
                       "ECI": {"countries_with_source": n - len(eci_missing), "synthetic_countries": list(eci_missing)}},
        "synthetic_in_resilience_level": bool(in_windows),
        "synthetic_in_r2": bool(in_windows or cpi_missing or eci_missing),
    }


def probe_for(overrides=None):
    """A fake coverage probe: every sector fully observed unless overridden."""
    overrides = overrides or {}
    return lambda sector: overrides.get(sector, cov())


def run(rec=None, sectors=None, coverage=None, **kw):
    rec = rec or Recorder()
    kw.setdefault("probe", probe_for(coverage))
    return RA.run_all_sectors(sectors, analyze=rec, **kw), rec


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


def test_unsupported_codes_are_reported_not_analysed_or_substituted():
    res, rec = run(sectors=["M", "ZZ", "C10-C99"])
    assert rec.calls == ["M"]                                     # nothing dispatched for the unsupported codes
    assert res["requested_sectors"] == ["M", "ZZ", "C10-C99"] and res["status"] == "partial"
    assert [f["sector"] for f in res["unsupported_sectors"]] == ["ZZ", "C10-C99"]
    assert all(f["kind"] == "unsupported_code" for f in res["unsupported_sectors"])
    assert res["sector_coverage"]["unsupported"] == ["ZZ", "C10-C99"] and res["sector_coverage"]["executed"] == ["M"]
    sec = by_code(res)
    assert sec["ZZ"]["status"] == "failed" and sec["ZZ"]["level"] == "unsupported" and sec["ZZ"]["country_table"] == []
    assert "unsupported sector code" in res["synthesis"]["text"] and "PARTIAL" in res["synthesis"]["text"]


def test_hostile_codes_are_neutralised():
    res, rec = run(sectors=["M", "'; drop table--", "x" * 50])
    assert rec.calls == ["M"] and [f["sector"] for f in res["unsupported_sectors"]] == ["<invalid>"]


def test_empty_request_and_bad_scope_are_errors():
    with pytest.raises(ValueError):
        RA.run_all_sectors([], analyze=Recorder(), probe=None)
    with pytest.raises(ValueError):
        RA.run_all_sectors(None, scope="everything", analyze=Recorder(), probe=None)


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
                                      "reason": "analysis error (RuntimeError)",
                                      "kind": "analysis_error"}]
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


def test_sector_without_source_rows_is_failed_not_analysed_on_synthetic_data():
    seen = []
    res = RA.run_all_sectors(["M", "C10-C12"], analyze=lambda s: seen.append(s) or fake_raw(s),
                             probe=probe_for({"C10-C12": cov(source_rows=0, countries=0)}))
    assert seen == ["M"]                                           # never analysed
    f = by_code(res)["C10-C12"]
    assert f["status"] == "failed" and f["failure_kind"] == "no_source_data" and "no source data" in f["error"]
    assert f["data_coverage"]["source_rows"] == 0 and f["country_table"] == []
    assert res["status"] == "partial"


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
    assert "small and unequal samples" not in text        # no hardcoded small/unequal claim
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
    monkeypatch.setattr(RA, "_default_probe", lambda: probe_for())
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


# ======================================================================
# Sector coverage: sections, bands, and the C10-C12 / R-S / M trio
# ======================================================================
TRIO = ["C10-C12", "R-S", "M"]


def trio_result(**kw):
    rec = Recorder({"C10-C12": {"r2": 0.206, "base_dd": 0.08}, "R-S": {"r2": 0.284, "base_dd": 0.05},
                    "M": {"r2": 0.364, "base_dd": 0.03}})
    return run(rec, sectors=TRIO, **kw)


def test_default_scope_is_exactly_the_19_sections_and_bands_are_separate():
    sections, unsupported = RA.resolve_requested(None, "sections")
    assert sections == list("ABCDEFGHIJKLMNOPQRS") == list(nace.SECTIONS) and unsupported == []
    bands, _ = RA.resolve_requested(None, "bands")
    from kairos.core.router import _SUBSECTOR_CODES
    assert bands == sorted(_SUBSECTOR_CODES) and {"C10-C12", "R-S"} <= set(bands) and "M" not in bands
    both, _ = RA.resolve_requested(None, "all")
    assert both == sections + bands and len(set(both)) == len(both)


@pytest.mark.parametrize("scope, expected", [("sections", 19), ("bands", None), ("all", None)])
def test_each_scope_dispatches_every_code_exactly_once(scope, expected):
    res, rec = run(scope=scope)
    want = RA.resolve_requested(None, scope)[0]
    assert rec.calls == want and len(set(rec.calls)) == len(rec.calls) == (expected or len(want))
    assert res["scope"] == scope and res["status"] == "complete"
    sc = res["sector_coverage"]
    assert sc["sections"] + sc["bands"] == want and sc["executed"] == want and sc["unsupported"] == []


def test_c10_c12_r_s_and_m_are_separate_analyses_with_their_own_outputs():
    res, rec = trio_result()
    assert rec.calls == TRIO                                                  # three separate dispatches
    sec = by_code(res)
    assert [s["sector"] for s in res["sectors"]] == TRIO
    assert [sec[c]["level"] for c in TRIO] == ["band", "band", "section"]
    assert [sec[c]["covers_sections"] for c in TRIO] == [["C"], ["R", "S"], ["M"]]
    assert [sec[c]["explanatory_power"]["r2"] for c in TRIO] == [0.206, 0.284, 0.364]
    assert {r["sector"]: r["r2"] for r in res["comparison"]["table"]} == EXAMPLE_R2
    # not the top-level sector, not each other: names, tables and levels are each their own
    assert sec["C10-C12"]["name"].startswith("C10-C12 (within C") and sec["R-S"]["name"].startswith("R-S (within R")
    assert sec["M"]["name"] == nace.SECTIONS["M"]
    dds = [sec[c]["resilience_level"]["mean_drawdown"] for c in TRIO]
    assert len(set(dds)) == 3
    assert all(len(sec[c]["country_table"]) == 23 for c in TRIO)
    assert res["sector_coverage"]["bands"] == ["C10-C12", "R-S"] and res["sector_coverage"]["sections"] == ["M"]
    text = res["synthesis"]["text"]
    for code, r2 in EXAMPLE_R2.items():
        line = next(l for l in text.splitlines() if l.startswith(f"- sector {code} ("))
        assert f"R²={r2:.3f}" in line
    assert RA.check_consistency(text, res) == []


def test_trio_inside_the_all_scope_keeps_distinct_outputs_and_flags_overlaps():
    res, rec = run(Recorder({"C10-C12": {"r2": 0.206}, "R-S": {"r2": 0.284}, "M": {"r2": 0.364}, "C": {"r2": 0.111}}),
                   scope="all")
    sec = by_code(res)
    assert sec["C10-C12"]["explanatory_power"]["r2"] == 0.206 and sec["C"]["explanatory_power"]["r2"] == 0.111
    assert sec["R-S"]["explanatory_power"]["r2"] == 0.284 and sec["M"]["explanatory_power"]["r2"] == 0.364
    pairs = res["comparison"]["heterogeneity"]["overlapping_sectors"]
    assert ["C", "C10-C12"] in pairs and ["R", "R-S"] in pairs and ["S", "R-S"] in pairs
    text = res["synthesis"]["text"]
    assert "pairs of the compared sectors overlap" in text and "not independent observations" in text
    assert RA.check_consistency(text, res) == []


def test_covered_sections_of_bands():
    assert RA.covered_sections("C10-C12") == ["C"] and RA.covered_sections("R-S") == ["R", "S"]
    assert RA.covered_sections("O-Q") == ["O", "P", "Q"] and RA.covered_sections("L68A") == ["L"]
    assert RA.covered_sections("M") == ["M"] and RA.covered_sections("D-E") == ["D", "E"]


def test_a_band_without_workbook_rows_is_reported_not_substituted_by_its_section():
    res, rec = run(sectors=TRIO, coverage={"R-S": cov(source_rows=0, countries=0)})
    assert rec.calls == ["C10-C12", "M"]                         # R-S neither analysed nor swapped for R or S
    f = by_code(res)["R-S"]
    assert f["status"] == "failed" and f["failure_kind"] == "no_source_data" and f["level"] == "band"
    assert "R" not in rec.calls and "S" not in rec.calls
    assert res["status"] == "partial" and "sector R-S" in res["synthesis"]["text"]


# ======================================================================
# Synthetic-filled observations
# ======================================================================
def test_every_sector_reports_source_rows_synthetic_rows_and_country_coverage():
    res, _ = run(sectors=["M"], coverage={"M": cov(source_rows=600, panel_rows=621, countries=22)})
    c = by_code(res)["M"]["data_coverage"]
    assert c["source_rows"] == 600 and c["synthetic_rows"] == 21 and c["panel_rows"] == 621
    assert c["row_coverage_ratio"] == round(600 / 621, 4)
    assert c["countries_with_source"] == 22 and c["countries_in_panel"] == 23
    assert c["country_coverage_ratio"] == round(22 / 23, 4)
    assert {"synthetic_in_resilience_level", "synthetic_in_r2", "covariates"} <= set(c)


def test_synthetic_rows_outside_the_crisis_windows_are_counted_but_do_not_enter_the_result():
    res, _ = run(sectors=["M"], coverage={"M": cov(source_rows=600, panel_rows=621, in_windows=0)})
    m = by_code(res)["M"]
    assert m["data_coverage"]["synthetic_rows"] == 21 and m["data_coverage"]["synthetic_in_r2"] is False
    assert m["evidence_class"] == "observed" and res["comparison"]["table"][0]["sector"] == "M"
    assert any("21 synthetic-filled" in w for w in m["warnings"])           # still disclosed


@pytest.mark.parametrize("c, why", [
    (cov(source_rows=590, panel_rows=621, countries=22, in_windows=3), "synthetic-filled value-added rows in the crisis"),
    (cov(cpi_missing=["C01"]), "synthetic CPI value"),
    (cov(eci_missing=["C02", "C03"]), "synthetic ECI value"),
])
def test_partly_synthetic_sectors_are_exploratory_with_their_output_preserved(c, why):
    res, _ = run(sectors=["M", "R-S", "C10-C12"], coverage={"R-S": c})
    rs = by_code(res)["R-S"]
    assert rs["status"] == "completed" and rs["evidence_class"] == "exploratory"
    assert any(why in r for r in rs["evidence_reasons"])
    assert len(rs["country_table"]) == 23 and rs["explanatory_power"]["r2"] == 0.3        # preserved
    assert any(w.startswith("exploratory:") for w in rs["warnings"])
    # excluded from every comparison and ranking, listed separately
    assert [r["sector"] for r in res["comparison"]["table"]] == ["M", "C10-C12"]
    assert "R-S" not in {r["sector"] for r in res["comparison"]["ranked_by_r2"]}
    assert "R-S" not in {r["sector"] for r in res["comparison"]["ranked_by_resilience_level"]}
    assert res["evidence"]["exploratory"][0]["sector"] == "R-S" and res["exploratory_results"][0]["sector"] == "R-S"
    assert res["evidence"]["observed"] == ["M", "C10-C12"]


def test_narrative_keeps_exploratory_sectors_out_of_the_comparison_and_says_why():
    # R-S has the best drawdown and the highest R²: it must still not appear in any comparison
    rec = Recorder({"R-S": {"r2": 0.900, "base_dd": 0.001}, "M": {"r2": 0.364, "base_dd": 0.03},
                    "C10-C12": {"r2": 0.206, "base_dd": 0.08}})
    res, _ = run(rec, sectors=TRIO, coverage={"R-S": cov(source_rows=590, panel_rows=621, in_windows=3)})
    text = res["synthesis"]["text"]
    assert "1 rest partly on synthetic-filled values" in text and "2 sectors rest entirely on real source" in text
    assert "smallest mean drawdown is in sector M" in text and "largest in sector C10-C12" in text
    assert "fit is highest in sector M" in text
    head, _, tail = text.partition("Exploratory results")
    assert "sector R-S" in tail and "exploratory" in tail and "excluded from every comparison" in text
    comparative = head.split("Per sector (fully observed):")[0]
    assert "sector R-S" not in comparative and "R²=0.900" not in comparative
    assert "synthetic-filled value-added rows in the crisis windows" in tail
    assert RA.check_consistency(text, res) == []


def test_ranking_an_exploratory_sector_or_hiding_the_limitation_is_rejected():
    rec = Recorder({"R-S": {"r2": 0.900}, "M": {"r2": 0.364}})
    res, _ = run(rec, sectors=["M", "R-S"], coverage={"R-S": cov(source_rows=590, panel_rows=621, in_windows=3)})
    text = res["synthesis"]["text"]
    assert RA.check_consistency(text, res) == []
    bad = RA.check_consistency(text + "\nSector R-S is the most resilient sector overall.", res)
    assert any("uses exploratory sector R-S" in v for v in bad)
    stripped = text.replace("exploratory", "separate").replace("synthetic", "filled")
    assert any("does not disclose" in v for v in RA.check_consistency(stripped, res))


def test_without_provenance_nothing_is_assumed_observed():
    res = RA.run_all_sectors(["M", "C"], analyze=Recorder(), probe=None)
    assert {s["evidence_class"] for s in res["sectors"]} == {"exploratory"}
    assert res["sectors"][0]["evidence_reasons"] == ["data provenance was not assessed"]
    assert res["comparison"]["table"] == []
    assert "No sector rests entirely on observed data, so no comparative conclusion is drawn." in res["synthesis"]["text"]
    assert RA.check_consistency(res["synthesis"]["text"], res) == []


def test_a_single_observed_sector_is_not_compared_with_anything():
    res, _ = run(sectors=["M", "R-S"], coverage={"R-S": cov(cpi_missing=["C01"])})
    text = res["synthesis"]["text"]
    assert "Only sector M is fully observed" in text and "no comparison between sectors is made" in text
    assert "fit is highest" not in text and RA.check_consistency(text, res) == []


def test_source_row_counts_in_the_text_are_validated():
    res, _ = run(sectors=["M"], coverage={"M": cov(source_rows=600, panel_rows=621)})
    text = res["synthesis"]["text"]
    assert "source rows 600 of 621" in text and RA.check_consistency(text, res) == []
    assert any("wrong source-row count" in v for v in RA.check_consistency(text.replace("600 of 621", "620 of 621"), res))


# --- the real probe, checked against what load_panel actually does -------------------
def test_data_coverage_probe_matches_what_the_panel_loader_really_substitutes(monkeypatch):
    import pandas as pd
    from kairos.core import data_coverage as DC
    from kairos.core.config import CFG
    from kairos.data import loader as L
    ctry = ["AAA", "BBB", "CCC"]
    rows = [{"country": "AAA", "year": y, "VA_Q": 1.0, "EMP": 1.0} for y in range(1995, 2022)]
    rows += [{"country": "BBB", "year": y, "VA_Q": 1.0, "EMP": 1.0} for y in range(1995, 2022) if y not in (2011, 2012, 2013)]
    frame = pd.DataFrame(rows)                                    # CCC: no rows at all
    monkeypatch.setattr(L, "_klems_sector_frame", lambda path, sector: frame)
    monkeypatch.setattr(L, "DEFAULT_COUNTRIES", ctry)
    monkeypatch.setattr(L, "_load_cpi", lambda d, year: {"AAA": 50.0, "BBB": 55.0})
    eci = pd.DataFrame({"iso3": ctry, "year": [2021, 2021, 2020], "eci_hs12": [1.0, 1.1, 1.2]})
    monkeypatch.setattr(L, "_read_csv", lambda path: eci if "eci" in str(path) else None)

    c = DC.make_probe()("X")
    panel = L.load_panel("X", countries=ctry)
    really_real = int((panel["VA_Q"] == 1.0).sum())                 # synthetic values are ~1e4, real ones are 1.0
    assert c["panel_rows"] == len(panel) == 81
    assert c["source_rows"] == really_real == 51 and c["synthetic_rows"] == 30
    assert c["row_coverage_ratio"] == round(51 / 81, 4)
    assert c["countries_with_source"] == 2 and c["country_coverage_ratio"] == round(2 / 3, 4)
    assert c["countries_fully_observed"] == 1
    # crisis windows 2008-2014 and 2019-2021: BBB lacks 2011-2013, CCC lacks all 10 years
    assert c["synthetic_rows_in_crisis_windows"] == 13
    assert c["countries_with_synthetic_in_crisis_windows"] == ["BBB", "CCC"]
    assert c["covariates"]["CPI"]["synthetic_countries"] == ["CCC"]
    assert c["covariates"]["ECI"]["synthetic_countries"] == ["CCC"]       # CCC's only ECI row is 2020, panel ends 2021
    assert c["synthetic_in_resilience_level"] is True and c["synthetic_in_r2"] is True
    assert DC.classify(c)[0] == "exploratory"


def test_data_coverage_of_a_fully_observed_panel_is_observed(monkeypatch):
    import pandas as pd
    from kairos.core import data_coverage as DC
    from kairos.data import loader as L
    ctry = ["AAA", "BBB"]
    frame = pd.DataFrame([{"country": c, "year": y, "VA_Q": 1.0} for c in ctry for y in range(1995, 2022)])
    monkeypatch.setattr(L, "_klems_sector_frame", lambda path, sector: frame)
    monkeypatch.setattr(L, "DEFAULT_COUNTRIES", ctry)
    monkeypatch.setattr(L, "_load_cpi", lambda d, year: {"AAA": 50.0, "BBB": 55.0})
    monkeypatch.setattr(L, "_read_csv", lambda path: pd.DataFrame(
        {"iso3": ctry, "year": [2021, 2021], "eci_hs12": [1.0, 1.1]}) if "eci" in str(path) else None)
    c = DC.make_probe()("X")
    assert c["synthetic_rows"] == 0 and c["row_coverage_ratio"] == 1.0 and c["synthetic_in_r2"] is False
    assert DC.classify(c) == ("observed", [])


# --- API surface ---------------------------------------------------------------------
def test_ask_with_an_explicit_sector_list_runs_the_trio_separately(client):
    r = client.post("/ask", headers=AUTH, json={"question": "resilience", "sectors": TRIO, "explain": False})
    assert r.status_code == 200, r.text
    b = r.json()
    cs = b["cross_sector"]
    assert RA._default_analyze.calls == TRIO and b["sectors"] == TRIO and b["sector"] is None
    assert cs["requested_sectors"] == TRIO and cs["scope"] == "explicit" and cs["status"] == "complete"
    assert [s["level"] for s in cs["sectors"]] == ["band", "band", "section"]
    assert cs["sector_coverage"] == {"sections": ["M"], "bands": ["C10-C12", "R-S"], "unsupported": [],
                                     "executed": TRIO}


def test_ask_scope_all_runs_sections_and_bands(client):
    b = client.post("/ask", headers=AUTH, json={"question": "resilience", "all_sectors": True,
                                                "sector_scope": "all", "explain": False}).json()
    want = RA.resolve_requested(None, "all")[0]
    assert RA._default_analyze.calls == want and b["cross_sector"]["scope"] == "all"
    assert len(want) > 19 and {"C10-C12", "R-S", "M"} <= set(b["sectors"])


def test_ask_reports_an_unsupported_code_explicitly(client):
    b = client.post("/ask", headers=AUTH, json={"question": "resilience", "sectors": ["M", "Z9"],
                                                "explain": False}).json()
    cs = b["cross_sector"]
    assert RA._default_analyze.calls == ["M"] and cs["status"] == "partial"
    assert cs["unsupported_sectors"][0]["sector"] == "Z9" and "PARTIAL" in b["text"]


@pytest.mark.parametrize("payload", [
    {"question": "q", "sector_scope": "all"},                       # scope without the mode
    {"question": "q", "all_sectors": True, "sector_scope": "nonsense"},
    {"question": "q", "sectors": []},
    {"question": "q", "sectors": ["M"] * 61},
])
def test_invalid_scope_requests_are_rejected_not_defaulted(client, payload):
    assert client.post("/ask", headers=AUTH, json=payload).status_code == 422


def test_requests_without_the_new_fields_are_unaffected(client):
    from kairos import api
    req = api.AskRequest(question="x")
    assert req.all_sectors is False and req.sectors is None and req.sector_scope == "sections"
    b = client.post("/ask", headers=AUTH, json={"question": "Which countries are most resilient in sector M?",
                                                "sector": "M", "explain": False}).json()
    assert b["skill_id"] == "resilience" and b["sector"] == "M" and "cross_sector" not in b and "sectors" not in b


def test_many_overlaps_are_summarised_in_the_narrative_but_kept_in_the_structured_result():
    """Found with the real workbook: scope=all compares 40 sectors and 85 overlapping pairs, which the
    narrative used to spell out in one 85-pair sentence."""
    res, _ = run(scope="all")
    pairs = res["comparison"]["heterogeneity"]["overlapping_sectors"]
    assert len(pairs) > getattr(RA, "MAX_OVERLAPS_LISTED", 6)
    text = res["synthesis"]["text"]
    assert f"{len(pairs)} pairs of the compared sectors overlap" in text
    assert "sector C and sector C10-C12" not in text                      # not spelled out
    assert ["C", "C10-C12"] in pairs                                      # but all of it is in the structured result
    assert max(len(l) for l in text.splitlines()) < 600
    assert RA.check_consistency(text, res) == []


def test_async_ask_carries_the_sector_list_and_reports_progress(client):
    import time
    r = client.post("/ask/async", headers=AUTH, json={"question": "resilience", "sectors": TRIO, "explain": False})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    for _ in range(300):
        job = client.get(f"/jobs/{jid}", headers=AUTH).json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.02)
    assert job["status"] == "done", job
    cs = job["result"]["cross_sector"]
    assert [s["sector"] for s in cs["sectors"]] == TRIO and cs["status"] == "complete"
    assert RA._default_analyze.calls == TRIO


def test_a_few_overlaps_are_still_spelled_out():
    res, _ = run(sectors=["C", "C10-C12", "M"])
    text = res["synthesis"]["text"]
    assert "overlap and are not independent observations: sector C and sector C10-C12." in text
    assert RA.check_consistency(text, res) == []


# ------------------------------------------------ sample-size wording
def sample_text(overrides, sectors=("C10-C12", "R-S", "M")):
    return run(Recorder(overrides), sectors=list(sectors))[0]["synthesis"]["text"]


def sample_line(text):
    return " ".join(l for l in text.splitlines() if "sample size" in l)


CAVEAT = "No confidence intervals for R² are reported."


def test_equal_sample_sizes_three_sector_case_is_not_called_unequal():
    ov = {c: {"r2": r, "n_reg": 23} for c, r in EXAMPLE_R2.items()}
    res = run(Recorder(ov), sectors=list(EXAMPLE_R2))[0]
    text = res["synthesis"]["text"]
    assert ("All sector regressions have the same sample size (n = 23). " + CAVEAT) in text
    assert "unequal" not in text and "23 countries in every sector" not in text
    assert "R² is the share of cross-country variation" in text and "not causal evidence" in text
    assert RA.check_consistency(text, res) == []


def test_equal_sizes_with_identical_country_tables_may_say_same_countries():
    assert "same countries" in sample_text({c: {"n_reg": 23} for c in EXAMPLE_R2})


def test_unequal_sample_sizes_report_actual_values():
    ov = {"C10-C12": {"n_reg": 22}, "R-S": {"n_reg": 20}, "M": {"n_reg": 22}}
    line = sample_line(sample_text(ov))
    assert "differ" in line
    assert "C10-C12 n = 22" in line and "R-S n = 20" in line and "M n = 22" in line
    assert "20 to 22" in line
    assert "same sample size" not in line and "small" not in line


def test_missing_sample_sizes_infer_nothing():
    text = sample_text({c: {"n_reg": None} for c in EXAMPLE_R2})
    line = sample_line(text)
    assert "not available" in line
    assert "same sample size" not in text and "differ" not in line and "unequal" not in text
    assert "same countries" not in text


def test_partially_missing_sample_sizes_do_not_claim_equality():
    ov = {"C10-C12": {"n_reg": 23}, "R-S": {"n_reg": None}, "M": {"n_reg": 23}}
    line = sample_line(sample_text(ov))
    assert "same sample size" not in line
    assert "C10-C12 n = 23" in line and "R-S" in line and "not available" in line


def test_equal_sizes_with_different_country_identities_are_not_called_the_same_countries():
    other = [f"X{i:02d}" for i in range(23)]
    ov = {"C10-C12": {"n_reg": 23}, "R-S": {"n_reg": 23, "countries": other}, "M": {"n_reg": 23}}
    text = sample_text(ov)
    assert "same sample size (n = 23)" in text
    assert "do not mean the same countries" in text
    assert "same countries." not in text.replace("do not mean the same countries.", "")
