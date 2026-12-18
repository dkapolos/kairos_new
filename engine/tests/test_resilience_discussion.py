"""Discussion-only interpretation of existing structured resilience results.

Synthetic fixtures only (the R² values are TEST DATA). Every test runs without network, model, bucket
or production state, and most install tripwires on every computational resilience entry point to prove
a discussion request never runs an analysis.
"""
import re

import pytest

from kairos.core import llm as llm_mod
from kairos.core import resilience_all as RA
from kairos.core import resilience_discussion as RD

import test_resilience_all as T          # the shared synthetic fixtures (Recorder, probe_for, ...)

SECTORS = ["C10-C12", "R-S", "M"]
R2 = {"C10-C12": 0.206, "R-S": 0.284, "M": 0.364}

DISCUSSION_QUESTIONS = [
    "Do not rerun the analysis. Using only the structured results above, write a deeper discussion.",
    "Write a deeper discussion from these results.",
    "Interpret the existing sector-level R² findings.",
    "Propose testable hypotheses from the current output.",
    "Do not rerun the analysis. Compare crisis resilience across all sectors and interpret it.",
]
FRESH_QUESTIONS = [
    "Compare crisis resilience across all sectors",
    "Which countries are most resilient in sector M?",
    "Compare crisis resilience across C10–C12, R–S and M",
    "Where should I invest in IT services?",
    "Is the R² for sector M reliable?",
]


@pytest.fixture(autouse=True)
def isolated(no_network, monkeypatch, tmp_path):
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


def structured(sectors=SECTORS, overrides=None, coverage=None, fail=()):
    rec = T.Recorder(overrides={s: {"r2": R2.get(s, 0.3)} | (overrides or {}).get(s, {}) for s in sectors}, fail=fail)
    return RA.run_all_sectors(sectors, analyze=rec, probe=T.probe_for(coverage))


@pytest.fixture
def built():
    """The structured results, produced BEFORE the tripwires are armed (producing them is the analysis)."""
    return structured()


@pytest.fixture
def tripwires(built, monkeypatch):
    """Every computational resilience entry point, data loader, job function and HTTP client fails the test."""
    from kairos.core import data_coverage as DC, jobs, resilience as R
    from kairos.data import loader

    def boom(name):
        def f(*a, **k):
            pytest.fail(f"{name} must not be called by a discussion-only request")
        return f
    for mod, names in ((RA, ("run_all_sectors", "_default_analyze", "_default_probe", "_run_one", "assemble")),
                       (R, ("resilience_ranking", "voc_explains_resilience", "cell_resilience")),
                       (DC, ("make_probe",)),
                       (loader, ("load_panel", "load_cells")),
                       (jobs, ("submit", "create_job"))):
        for n in names:
            if hasattr(mod, n):
                monkeypatch.setattr(mod, n, boom(f"{mod.__name__}.{n}"))
    from kairos import api
    monkeypatch.setattr(api, "_create_job_or_429", boom("api._create_job_or_429"))
    from kairos.core import router
    monkeypatch.setattr(router, "critique_skill_choice", boom("router.critique_skill_choice"))
    return None


# ------------------------------------------------------------------ intent
@pytest.mark.parametrize("q", DISCUSSION_QUESTIONS)
def test_discussion_requests_are_recognised(q):
    assert RD.is_discussion_request(q)


@pytest.mark.parametrize("q", FRESH_QUESTIONS)
def test_fresh_analysis_requests_are_not_discussion_requests(q):
    assert not RD.is_discussion_request(q)


@pytest.mark.parametrize("q", DISCUSSION_QUESTIONS)
def test_router_sends_discussion_requests_to_the_discussion_route_not_resilience_all(q):
    from kairos.core import router
    assert router.route(q)["skill_id"] == "resilience_discussion"


def test_the_discussion_route_beats_all_sectors_wording():
    from kairos.core import router
    q = "Do not rerun the analysis. Across all sectors, interpret the resilience results."
    assert router.route(q)["skill_id"] == "resilience_discussion"
    assert router.route("Compare crisis resilience across all sectors")["skill_id"] == "resilience_all"


# ----------------------------------------------------- no recomputation, no I/O
def test_discussion_answer_runs_no_analysis_no_loader_no_job_no_critic(tripwires, built):
    from kairos.core import router
    res = router.answer(DISCUSSION_QUESTIONS[0], quarter="2022Q1", context=built)
    assert res["skill_id"] == "resilience_discussion" and not res.get("needs_clarification")
    assert res["agents_run"] == [] and res["state"] == {}
    assert res["resilience_discussion"]["text"].startswith("Discussion of the existing resilience results")


def test_missing_structured_results_produce_a_clarification_and_no_rerun(tripwires):
    from kairos.core import router
    res = router.answer(DISCUSSION_QUESTIONS[0], quarter="2022Q1")
    assert res["needs_clarification"] and res["slot"] == "structured_results"
    assert "not rerun" in res["clarification"] or "have not run" in res["clarification"]
    assert res.get("resilience_discussion") is None


@pytest.mark.parametrize("ctx", [{}, {"sectors": []}, {"sectors": "x"}, {"cross_sector": {"sectors": [{"junk": 1}]}}, 17,
                                 {"sectors": [{"sector": "M", "status": "failed", "error": "no data"}]}])
def test_unusable_structured_results_are_treated_as_missing(ctx):
    assert RD.discuss("Write a deeper discussion from these results.", ctx)["status"] == "needs_input"


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from kairos import api
    from kairos.core import router
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: {"verdict": "not_evaluated"})
    monkeypatch.setattr(RA, "_default_analyze", T.Recorder())
    monkeypatch.setattr(RA, "_default_probe", lambda: T.probe_for())
    monkeypatch.setattr(api, "_API_KEY", "test-key")
    api.limiter.reset()
    return TestClient(api.app, raise_server_exceptions=False)


AUTH = {"X-API-Key": "test-key"}


def test_api_discussion_with_supplied_results_runs_nothing_and_creates_no_job(client, monkeypatch):
    ctx = structured()
    from kairos import api
    from kairos.core import data_coverage as DC, jobs
    rec = RA._default_analyze
    monkeypatch.setattr(api, "_create_job_or_429", lambda *a, **k: pytest.fail("a job must not be created"))
    monkeypatch.setattr(jobs, "submit", lambda *a, **k: pytest.fail("a job must not be submitted"))
    monkeypatch.setattr(DC, "make_probe", lambda *a, **k: pytest.fail("data coverage must not be probed"))
    r = client.post("/ask", headers=AUTH, json={"question": DISCUSSION_QUESTIONS[0], "explain": False,
                                                "resilience_context": ctx})
    b = r.json()
    assert r.status_code == 200, r.text
    assert b["skill_id"] == "resilience_discussion" and b["sector"] is None
    assert b["discussion"]["analysis_rerun"] is False and rec.calls == []
    assert b["qa"]["kind"] == "discussion" and b["qa"]["passed"] is True
    assert "Hypothesis" in b["text"]


def test_api_discussion_beats_the_all_sectors_flag(client):
    r = client.post("/ask", headers=AUTH, json={"question": DISCUSSION_QUESTIONS[0], "all_sectors": True,
                                                "explain": False})
    b = r.json()
    assert b["skill_id"] == "clarify" and b["needs_clarification"] and b["slot"] == "structured_results"
    assert RA._default_analyze.calls == []                 # the flag did not trigger a run


def test_api_without_results_asks_for_them(client):
    b = client.post("/ask", headers=AUTH, json={"question": "Write a deeper discussion from these results.",
                                                "explain": False}).json()
    assert b["needs_clarification"] and "structured resilience results" in b["text"]
    assert RA._default_analyze.calls == []


def test_session_keeps_the_latest_results_so_a_followup_needs_no_resend(client):
    first = client.post("/ask", headers=AUTH, json={"question": "Compare crisis resilience across all sectors",
                                                    "explain": False}).json()
    assert first["skill_id"] == "resilience_all" and len(RA._default_analyze.calls) == 19
    n_calls = len(RA._default_analyze.calls)
    second = client.post("/ask", headers=AUTH, json={"question": DISCUSSION_QUESTIONS[0], "explain": False,
                                                     "session": first["session"]}).json()
    assert second["skill_id"] == "resilience_discussion"
    assert len(RA._default_analyze.calls) == n_calls                       # nothing was rerun
    assert second["qa"]["passed"] is True
    assert second["session"]["resilience_results"]["sectors"]              # still available for the next turn


# ------------------------------------------------------ content and numbers
def numbers_by_sector(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"- sector (\S+) \(.*?\): mean drawdown ([\d.]+)%, R²=([\d.]+)(?:, regression n=(\d+))?", line)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)), int(m.group(4)) if m.group(4) else None)
    return out


def test_every_number_matches_the_structured_results():
    ctx = structured()
    text = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    got = numbers_by_sector(text)
    assert set(got) == set(SECTORS)
    for s in ctx["sectors"]:
        dd, r2, n = got[s["sector"]]
        assert r2 == pytest.approx(s["explanatory_power"]["r2"], abs=5e-4)
        assert dd == pytest.approx(s["resilience_level"]["mean_drawdown"] * 100, abs=0.051)
        assert n == s["explanatory_power"]["n_regression"]
    assert RD.check_discussion(text, ctx) == []
    # no R² that is absent from the structured results appears anywhere in the text
    allowed = {f"{R2[s]:.3f}" for s in SECTORS}
    assert set(re.findall(r"R²=(\d\.\d+)", text)) <= allowed


def test_a_doctored_number_is_caught():
    ctx = structured()
    good = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    assert any("wrong R²" in v for v in RD.check_discussion(good.replace("R²=0.364", "R²=0.512"), ctx))
    assert any("regression n" in v for v in RD.check_discussion(good.replace("regression n=22", "regression n=19", 1), ctx))
    assert any("not in the structured results" in v for v in RD.check_discussion(good + "\nsector K (Financial) R²=0.4.", ctx))


def test_levels_fit_hypotheses_and_findings_are_separated_and_r2_is_never_resilience():
    text = RD.discuss(DISCUSSION_QUESTIONS[1], structured())["text"]
    assert "Resilience level" in text and "in-sample" in text and "theoretical hypotheses" in text
    assert "Empirical findings" in text and "(theoretical, not evidence)" in text
    assert "not resilience, not causal importance and not a percentage improvement" in text
    assert not re.search(r"R²[^.\n]{0,60}\b(percent(age)? (increase|improvement)|causes?|drives)\b", text, re.I)
    assert RD.check_discussion(text, structured()) == []


def test_at_most_two_labelled_hypotheses_per_sector_each_with_variable_and_test():
    text = RD.discuss(DISCUSSION_QUESTIONS[1], structured())["text"]
    for code in SECTORS:
        lines = [l for l in text.splitlines() if l.startswith(f"- Hypothesis {code}.")]
        assert 1 <= len(lines) <= 2
        for l in lines:
            assert "(a hypothesis, not a finding)" in l and "Observable:" in l and "Test:" in l


def test_every_library_entry_is_complete_and_capped():
    for sec, ms in RD.HYPOTHESES.items():
        assert sec in RA.supported_sectors() and 1 <= len(ms) <= RD.MAX_MECHANISMS
        for m in ms:
            assert m["mechanism"] and m["observable"] and m["test"]
    for code in RA.supported_sectors() + RA.supported_bands():
        mechs, _ = RD.mechanisms_for(code)
        assert len(mechs) <= RD.MAX_MECHANISMS


def test_unsupported_mechanisms_are_rejected_as_evidence():
    ctx = structured()
    base = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    bad_evidence = base + "\nThe evidence shows that tourism dependence causes the sector M drawdown."
    assert RD.check_discussion(bad_evidence, ctx)
    unlabeled = base.replace("(a hypothesis, not a finding)", "(established)", 1)
    assert any("not labelled" in v or "library" in v for v in RD.check_discussion(unlabeled, ctx))
    invented = re.sub(r"(- Hypothesis M\.1 \(a hypothesis, not a finding\): ).*?(\. Observable:)",
                      r"\1robots replaced the workers\2", base, count=1)
    assert any("not in the hypothesis library" in v for v in RD.check_discussion(invented, ctx))
    assert not RD.check_discussion(base, ctx)


def test_no_citations_news_exercise_labels_or_unrequested_sectors():
    text = RD.discuss("Interpret the existing sector-level R² findings for sector M.", structured())["text"]
    assert not re.search(r"EXERCISE|https?://|\([A-Z][a-z]+(?: et al\.)?,? (19|20)\d\d\)", text)
    assert "sector M" in text and "sector C10-C12" not in text and "sector R-S" not in text
    assert "sector R " not in text and "sector A " not in text                # R² is not read as sector R


def test_requested_sector_missing_from_the_results_is_reported_not_invented():
    d = RD.discuss("Discuss sector K from these results.", structured())
    assert "Not in the structured results" in d["text"] and "sector K" in d["text"]
    assert d["sectors"] == [] and "Hypothesis K." not in d["text"]
    d2 = RD.discuss("Discuss sectors M and X99 from these results.", structured())
    assert d2["sectors"] == ["M"] and "X99" in d2["text"]


def test_all_sectors_present_in_the_results_are_discussed_when_none_is_named():
    d = RD.discuss(DISCUSSION_QUESTIONS[1], structured())
    assert d["sectors"] == SECTORS


def test_synthetic_filled_sectors_are_excluded_from_the_interpretation():
    cov = {"R-S": T.cov(source_rows=300, in_windows=3)}
    ctx = structured(coverage=cov)
    d = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)
    assert "R-S" not in d["sectors"] and "exploratory" in d["text"] and "synthetic-filled" in d["text"]
    assert "Hypothesis R-S." not in d["text"]
    assert RD.check_discussion(d["text"], ctx) == []


def test_partial_results_are_flagged_and_failed_sectors_are_not_discussed():
    ctx = structured(fail=("M",))
    d = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)
    assert "PARTIAL" in d["text"] and d["sectors"] == ["C10-C12", "R-S"]
    assert "Hypothesis M." not in d["text"]
    assert RD.check_discussion(d["text"], ctx) == []


# -------------------------------------------------------------- sample sizes
def test_equal_sample_sizes_are_described_as_equal_without_claiming_identical_countries():
    ctx = structured()                                    # n_regression = 22 for every sector
    text = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    assert "same sample size (n = 22)" in text and "differ" not in text.split("4. Statistical limitations.")[1].split("Restricted")[0]
    assert "do not mean the same countries" in text or "not taken to mean the same countries" in text or \
        "country lists in the supplied results are identical" in text
    assert "countries are identical" not in text


def test_equal_sample_sizes_with_verified_identical_country_lists_say_so():
    text = RD.discuss(DISCUSSION_QUESTIONS[1], structured())["text"]
    assert "country lists in the supplied results are identical" in text      # full tables list the same 23 countries


def test_equal_sample_sizes_from_different_countries_do_not_claim_the_same_countries():
    other = [f"X{i:02d}" for i in range(23)]
    ctx = structured(overrides={"M": {"countries": other}})
    text = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    assert "same sample size" in text and "do not mean the same countries" in text


def test_digest_without_country_lists_never_claims_identical_countries():
    dg = RD.digest(structured())
    for s in dg["sectors"]:
        s.pop("countries", None)
    text = RD.discuss(DISCUSSION_QUESTIONS[1], dg)["text"]
    assert "same sample size" in text and "Country identities are not part of the supplied results" in text
    assert "identical" not in text


def test_unequal_sample_sizes_are_described_as_unequal():
    ctx = structured(overrides={"M": {"n_reg": 15}, "R-S": {"n_reg": 19}})
    text = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    assert "sample sizes differ between sectors" in text and "range 15 to 22" in text
    assert "same sample size" not in text
    assert RD.check_discussion(text, ctx) == []


def test_wrong_equal_or_unequal_wording_is_caught():
    eq, ne = structured(), structured(overrides={"M": {"n_reg": 15}})
    t_eq, t_ne = RD.discuss(DISCUSSION_QUESTIONS[1], eq)["text"], RD.discuss(DISCUSSION_QUESTIONS[1], ne)["text"]
    assert RD.check_discussion(t_eq.replace("same sample size (n = 22)", "sample sizes differ (n = 22)"), eq)
    assert RD.check_discussion(t_ne + "\nAll sector regressions have the same sample size (n = 22).", ne)


def test_missing_sample_sizes_make_no_equality_statement():
    ctx = structured(overrides={"M": {"n_reg": None}})
    text = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    assert "available only for some sectors" in text and "no statement is made about whether they are equal" in text
    assert "same sample size" not in text


# -------------------------------------------------- limitations and agenda
def test_statistical_limitations_are_all_addressed():
    text = RD.discuss(DISCUSSION_QUESTIONS[1], structured())["text"]
    for needle in ("Restricted outcome variance", "Outliers and leverage", "no confidence interval for R²",
                   "Crisis-specific effects", "Comparing in-sample R² across small samples is risky"):
        assert needle in text
    assert "no leverage or influence diagnostics" in text           # it does not pretend to have them


def test_extended_agenda_contains_hypotheses_specification_and_sensitivity():
    text = RD.discuss("Propose testable hypotheses from the current output.", structured())["text"]
    tail = text.split("5. Extended empirical agenda")[1]
    for needle in ("H1 (", "H2 (", "H3 (", "country-sector-crisis panel", "country, sector and crisis fixed effects",
                   "interactions", "Parsimony for small samples", "leave-one-country-out", "bootstrap",
                   "adjusted R²", "out-of-sample"):
        assert needle in tail, needle
    assert text.rstrip().splitlines()[-1].startswith("Explanatory measures")      # the agenda is the finish


def test_text_contains_no_numbers_beyond_the_structured_values_and_labels():
    ctx = structured()
    text = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    allowed = {"0", "1", "2", "3", "4", "5", "100"}      # section numbers and the 0-100 scale
    for s in ctx["sectors"]:
        allowed |= {f"{s['explanatory_power']['r2']:.3f}", f"{s['resilience_level']['mean_drawdown'] * 100:.1f}",
                    str(s["sample"]["n_countries"]), str(s["sample"]["n_crises_covered"])}
        allowed |= {x for x in re.findall(r"\d+", s["sector"])}
        allowed.add(str(s["explanatory_power"]["n_regression"]))
        allowed |= {str(s["data_coverage"][k]) for k in ("source_rows", "panel_rows")}
        allowed |= {f"{s['resilience_level'][k] * 100:.1f}" for k in ("min_drawdown", "max_drawdown")}
    stripped = re.sub(r"\b[A-Z]\d*(?:\.\d)?\b|\b[A-Z]\d+-[A-Z]\d+\b|H\d", " ", text)
    stripped = re.sub(r"sector\s+\S+|R\s*²|[\d.]+%", lambda m: m.group(0) if "%" in m.group(0) or "R" in m.group(0) else " ", stripped)
    for num in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])", stripped):
        assert num in allowed, f"unexplained number {num}"


def test_the_digest_is_small_json_safe_and_reproduces_the_same_discussion():
    import json
    ctx = structured()
    dg = RD.digest(ctx)
    json.dumps(dg)
    assert len(json.dumps(dg)) < 5000
    a = RD.discuss(DISCUSSION_QUESTIONS[1], ctx)["text"]
    b = RD.discuss(DISCUSSION_QUESTIONS[1], dg)["text"]
    assert numbers_by_sector(a) == numbers_by_sector(b)
    assert RD.check_discussion(b, dg) == []


def test_module_imports_no_computation_or_io_layer():
    import ast
    import inspect
    src = inspect.getsource(RD)
    mods = {n.module or "" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)} | \
           {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    assert not mods & {"requests", "urllib", "socket", "httpx", "pandas", "numpy"}
    assert not any(m.endswith(("loader", "jobs", "data_coverage", "llm", "persist")) for m in mods)


# ------------------------------------- the real UI request path (/ask/async + job polling)
def ui_ask(client, question, session):
    """Exactly what src/components/kairos/App.jsx sends through the /api/kairos proxy: {question, quarter, live, session?}."""
    body = {"question": question, "quarter": "2022Q1", "live": False, **({"session": session} if session else {})}
    r = client.post("/ask/async", headers=AUTH, json=body)
    assert r.status_code in (200, 202), r.text
    j = r.json()
    if j.get("result") is not None:                       # the UI's `result ?? await pollJob(job_id)`
        return j, j["result"]
    import time
    for _ in range(200):
        job = client.get(f"/jobs/{j['job_id']}", headers=AUTH).json()
        if job["status"] == "done":
            return j, job["result"]
        assert job["status"] != "error", job
        time.sleep(0.05)
    pytest.fail("job did not finish")


def test_ui_path_multi_sector_then_discussion_only_followup_recomputes_nothing(client, monkeypatch):
    from kairos import api
    from kairos.core import data_coverage as DC, jobs
    from kairos.data import loader
    from kairos.core import resilience as R
    monkeypatch.setattr(RA, "_default_analyze", T.Recorder(overrides={s: {"r2": R2[s]} for s in SECTORS}))
    # 1. multi-sector result through the UI's own path (a job), free text, no flags
    j1, first = ui_ask(client, "Compare crisis resilience across C10–C12, R–S and M", None)
    assert j1["job_id"] and first["skill_id"] == "resilience_all"
    assert first["cross_sector"]["requested_sectors"] == SECTORS
    session = first["session"]                                 # the UI stores `d.session` and echoes it back
    ran_before = list(RA._default_analyze.calls)
    assert sorted(ran_before) == sorted(SECTORS)

    # 2. the exact follow-up; from here on every computational path and the job queue fail the test
    created = []
    real_create = api._create_job_or_429
    monkeypatch.setattr(api, "_create_job_or_429", lambda *a, **k: created.append(a) or pytest.fail("a job was created"))
    monkeypatch.setattr(jobs, "submit", lambda *a, **k: pytest.fail("a job was submitted"))
    monkeypatch.setattr(jobs, "create_job", lambda *a, **k: pytest.fail("a job was created"))
    for mod, names in ((RA, ("run_all_sectors", "_default_analyze", "_default_probe", "_run_one")),
                       (DC, ("make_probe",)), (loader, ("load_panel", "load_cells")),
                       (R, ("resilience_ranking", "voc_explains_resilience", "cell_resilience"))):
        for n in names:
            monkeypatch.setattr(mod, n, lambda *a, _n=n, **k: pytest.fail(f"{_n} must not run"))
    from kairos.core import router
    monkeypatch.setattr(router, "critique_skill_choice", lambda *a, **k: pytest.fail("no model call"))
    class _TripLLM:                                    # reading the model name is fine; any generation is not
        available = False
        model = "stub"

        def list_models(self):
            return []

        def chat(self, *a, **k):
            pytest.fail("no analytical model call")

        def json(self, *a, **k):
            pytest.fail("no analytical model call")
    monkeypatch.setattr(llm_mod, "_LLM", _TripLLM())

    followup = ("Do not rerun the analysis. Using only the structured results above, write the deeper discussion "
                "and three testable hypotheses.")
    j2, second = ui_ask(client, followup, session)

    assert j2["job_id"] is None and j2["inline"] is True and created == []          # no job, nothing to poll
    assert second["skill_id"] == "resilience_discussion" and second["sector"] is None
    assert second["discussion"]["analysis_rerun"] is False and second["discussion"]["sectors"] == SECTORS
    assert second["qa"]["passed"] is True
    text = second["text"]
    assert text.startswith("Discussion of the existing resilience results") and "Cross-sector institutional resilience" not in text
    assert "Three testable hypotheses" in text and "H1 (" in text and "H3 (" in text and "Hypothesis M.1" in text
    # every sector/R² mapping equals the first answer's structured result
    first_r2 = {s["sector"]: s["explanatory_power"]["r2"] for s in first["cross_sector"]["sectors"]}
    assert numbers_by_sector(text).keys() == set(SECTORS)
    for code, (_, r2, n) in numbers_by_sector(text).items():
        assert r2 == pytest.approx(first_r2[code], abs=5e-4) == pytest.approx(R2[code], abs=5e-4)
    assert RA._default_analyze is not None and second["session"]["resilience_results"]["sectors"]   # kept for the next turn
    assert real_create is not None


def test_ui_path_discussion_without_session_results_is_an_inline_clarification(client, monkeypatch):
    from kairos import api
    monkeypatch.setattr(api, "_create_job_or_429", lambda *a, **k: pytest.fail("a job was created"))
    j, res = ui_ask(client, DISCUSSION_QUESTIONS[0], None)
    assert j["job_id"] is None and res["needs_clarification"] and RA._default_analyze.calls == []


def test_ordinary_async_questions_still_create_a_job(client):
    j, res = ui_ask(client, "Compare crisis resilience across C10–C12, R–S and M", None)
    assert j["job_id"] and "result" not in j and res["skill_id"] == "resilience_all"
