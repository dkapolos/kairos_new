"""Minimal smoke test — runs without LLM, on CPU.

    KAIROS_NO_LLM=1 KAIROS_DEVICE=cpu pytest -q
"""
import os
os.environ.setdefault("KAIROS_NO_LLM", "1")
os.environ.setdefault("KAIROS_DEVICE", "cpu")

import numpy as np

from kairos.core.config import CFG
from kairos.core.graph import run_orchestration
from kairos.rl.train import train_maddpg
from kairos.rl.market_env import MarketEnv


def test_env_step():
    env = MarketEnv(n_agents=3, max_steps=4)
    obs = env.reset()
    assert len(obs) == 3 and obs[0].shape[0] == env.obs_dim
    import numpy as np
    o, r, d, info = env.step(np.zeros((3, env.act_dim), dtype="float32"))
    assert r.shape == (3,)


def test_maddpg_trains_quickly(tmp_path, monkeypatch):
    # train_maddpg() saves to CFG.out_dir / "maddpg_policy.pt" — the SAME path
    # agent_competitive_rl() reads at inference time. Without redirecting
    # out_dir here, this 5-episode (near-untrained) smoke-test policy would
    # silently overwrite a real, properly-trained production policy on every
    # `pytest` run.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    algo = train_maddpg(episodes=5, n_agents=3)
    assert (algo.device is not None)


def test_orchestration_produces_recommendation():
    s = run_orchestration("M", "2022Q1")
    rec = s["recommendation"]
    assert "decision_cell" in rec
    assert "expanded_npv" in rec
    assert len(s["log"]) >= 10


def test_crisis_validation():
    from kairos.validation import run_validation
    summ = run_validation("M", verbose=False)
    assert "total_value_uplift_pct" in summ
    assert len(summ["crises"]) == 3
    assert summ["avg_lead_gain_months"] > 0


def test_real_econometrics():
    from kairos.data.loader import load_panel
    from kairos.core import econometrics as E
    p = load_panel("M")
    reg = E.production_regression(p)
    assert "overall" in reg and 0 <= reg["overall"]["r2"] <= 1
    tr = E.transmission_by_voc(p)
    assert "amplification_vs_MME" in tr


def test_real_forecast_supplychain_npv_xai():
    from kairos.data.loader import load_cells, load_panel
    from kairos.core.forecasting import forecast_panel
    from kairos.core.supply_chain import supply_chain_analysis
    from kairos.core.npv import npv_panel
    from kairos.core.xai import explain
    from kairos.agents.strategy import agent_real_options
    from kairos.core.state import new_state

    cells = load_cells("M", 2021)
    panel_ts = load_panel("M")
    nc = {"crisis_prob": {c: 0.3 for c in cells.country}}
    fc = forecast_panel(panel_ts, nowcast=nc)
    assert all("adjusted_growth" in v for v in fc.values())

    sc = supply_chain_analysis(cells, nc)
    assert "by_country" in sc and all(0 <= v["hhi"] <= 1 for v in sc["by_country"].values())

    # real options needs a state path; build minimal
    st = new_state("M", "2021"); st["panel"] = cells
    st["nowcast"] = nc; st["forecast"] = {"annual_growth": {c: 0.02 for c in cells.country}}
    agent_real_options(st)
    npv = npv_panel(cells, fc, nc, sc, st["real_options"])
    assert all("expanded_npv" in v for v in npv.values())

    ex = explain(cells, nc, sc, fc, npv)
    assert ex["attribution_method"] in {"shap", "permutation"}
    assert ex["top_cell"] in list(cells.country)


def test_router_and_answer():
    from kairos.core.router import route, answer, SKILL_BY_ID
    from kairos.core.answer import summarize
    r = route("Where is supply-chain risk highest?")
    assert r["skill_id"] in SKILL_BY_ID
    res = answer("what is the crisis probability now?", "M", "2022Q1")
    summ = summarize(res)
    assert isinstance(summ["text"], str) and len(summ["text"]) > 0
    assert res["agents_run"][0] == "setup"


def test_lstm_forecaster():
    from kairos.data.loader import load_panel
    from kairos.core.lstm_forecaster import forecast_panel_lstm
    p = load_panel("C")
    fc = forecast_panel_lstm(p, nowcast={"crisis_prob": {}}, sector="C")
    assert "_meta" in fc
    # at least some country forecasts present
    assert any(k != "_meta" for k in fc)
    detail = {k: v for k, v in fc.items() if k != "_meta"}
    assert all("interval_80" in v for v in detail.values())

    # second call for the same sector should hit the persisted cache, not retrain
    fc2 = forecast_panel_lstm(p, nowcast={"crisis_prob": {}}, sector="C")
    assert fc2["_meta"]["cached"] is True


def test_cross_sector():
    from kairos.core.cross_sector import cross_sector_analysis
    r = cross_sector_analysis(["M", "J"], target="M")
    assert "correlation" in r and "granger" in r and "spillover" in r
    assert r["correlation"]["matrix"]["M"]["M"] == 1.0


def test_sector_extraction():
    from kairos.core.router import extract_sectors
    assert "M" in extract_sectors("spillovers between sector M and J")
    assert "C" in extract_sectors("how does manufacturing affect finance")


def test_build_vs_buy_routes_to_full_recommendation():
    # Greenfield-vs-M&A questions have exactly one skill that can answer them
    # honestly (full_recommendation, via fdi.py's real net-FDI-flow signal +
    # its "no public greenfield-vs-M&A split exists" caveat) — a hard
    # precedence rule in route() sends them there directly, bypassing the LLM
    # router entirely (checked before any LLM call, so this is safe under
    # KAIROS_NO_LLM=1 too).
    from kairos.core.router import route
    for q in ("Should I do a greenfield investment or an acquisition?",
              "Αξίζει να στήσω από το μηδέν ή να κάνω εξαγορά;",
              "Is this an M&A opportunity or a brownfield build?"):
        r = route(q)
        assert r["skill_id"] == "full_recommendation"
        assert r["source"] == "rule"


def test_build_vs_buy_rule_respects_exclude():
    from kairos.core.router import route
    r = route("Should I do a greenfield investment or an acquisition?",
              exclude=frozenset({"full_recommendation"}))
    assert r["skill_id"] != "full_recommendation"


def test_answer_reroutes_once_when_critic_flags_mismatch(monkeypatch):
    # router_critic used to be pure transparency metadata — computed and
    # shown, never acted on, so a question the critic itself flagged as a
    # skill mismatch still got answered by the wrong skill. answer() now
    # retries once (excluding the rejected skill) and switches only if the
    # retry isn't itself flagged "questionable" — this test forces that
    # branch with mocks so it needs no live LLM/network call.
    import kairos.core.router as router_mod

    def fake_route(question, exclude=frozenset()):
        if "crisis_nowcast" not in exclude:
            return {"skill_id": "crisis_nowcast", "rationale": "first pick", "source": "llm"}
        return {"skill_id": "forecast_growth", "rationale": "retry pick", "source": "llm"}

    def fake_critique(question, decision, skill_title="", skill_description=""):
        if decision["skill_id"] == "crisis_nowcast":
            return {"verdict": "questionable", "reasoning": "mismatched skill"}
        return {"verdict": "sound", "reasoning": "fits"}

    def fake_run_skill(skill_id, sector="M", quarter="2022Q1", state=None):
        return {"log": [], "skill_id_ran": skill_id}

    monkeypatch.setattr(router_mod, "route", fake_route)
    monkeypatch.setattr(router_mod, "critique_skill_choice", fake_critique)
    monkeypatch.setattr(router_mod, "run_skill", fake_run_skill)

    res = router_mod.answer("Should I acquire or build from scratch?", "M", "2022Q1")
    assert res["skill_id"] == "forecast_growth"
    assert res["rerouted_from"] == {"skill_id": "crisis_nowcast",
                                    "skill_title": "Crisis early-warning (nowcasting)",
                                    "reasoning": "mismatched skill"}
    assert res["router_critic"]["verdict"] == "sound"


def test_answer_does_not_flip_flop_between_two_questionable_skills(monkeypatch):
    # If the retry is ALSO flagged "questionable", answer() must keep the
    # ORIGINAL pick rather than switching to an equally-rejected one — exactly
    # one extra LLM round-trip either way, never a loop.
    import kairos.core.router as router_mod

    def fake_route(question, exclude=frozenset()):
        if "crisis_nowcast" not in exclude:
            return {"skill_id": "crisis_nowcast", "rationale": "first pick", "source": "llm"}
        return {"skill_id": "forecast_growth", "rationale": "retry pick", "source": "llm"}

    def fake_critique(question, decision, skill_title="", skill_description=""):
        return {"verdict": "questionable", "reasoning": "neither fits well"}

    def fake_run_skill(skill_id, sector="M", quarter="2022Q1", state=None):
        return {"log": [], "skill_id_ran": skill_id}

    monkeypatch.setattr(router_mod, "route", fake_route)
    monkeypatch.setattr(router_mod, "critique_skill_choice", fake_critique)
    monkeypatch.setattr(router_mod, "run_skill", fake_run_skill)

    res = router_mod.answer("An ambiguous question.", "M", "2022Q1")
    assert res["skill_id"] == "crisis_nowcast"
    assert res["rerouted_from"] is None


def test_fmols_beats_ols_under_endogeneity():
    """FMOLS's whole point is correcting the bias plain OLS has when a
    regressor is endogenous (correlated with the equation error) in a
    cointegrated system. On a known-truth synthetic DGP with that endogeneity
    baked in, FMOLS should land closer to the true beta than OLS does. This
    pins down correctness of the bias-correction math (Phillips-Hansen 1990),
    which has no off-the-shelf reference implementation to test against."""
    import numpy as np
    from kairos.core.advanced_econ import fmols

    def simulate(n, true_beta, seed, endog_phi=0.6, rho_u=0.5):
        rng = np.random.default_rng(seed)
        v = rng.normal(0, 1, size=(n, len(true_beta)))
        eta = rng.normal(0, 1, size=n)
        e = endog_phi * v[:, 0] + np.sqrt(1 - endog_phi ** 2) * eta
        u = np.zeros(n)
        for t in range(1, n):
            u[t] = rho_u * u[t - 1] + e[t]
        x = np.cumsum(v, axis=0)
        y = 2.0 + x @ np.array(true_beta) + u
        return y, x

    true_beta = np.array([0.6, -0.3])
    ols_err, fm_err = [], []
    for r in range(60):
        y, x = simulate(200, true_beta, seed=42 + r)
        out = fmols(y, x)
        fm_err.append(np.array(out["betas"]) - true_beta)
        ols_err.append(np.array(out["betas_ols"]) - true_beta)
    ols_rmse = np.sqrt((np.array(ols_err) ** 2).mean())
    fm_rmse = np.sqrt((np.array(fm_err) ** 2).mean())
    assert fm_rmse < ols_rmse


def test_advanced_econometrics():
    import numpy as np
    from kairos.data.loader import load_panel
    from kairos.core import advanced_econ as AE
    p = load_panel("C")
    c = p[p.country == p[p.year == p.year.max()].iloc[0]["country"]].sort_values("year")
    y = np.log(c["VA_Q"].to_numpy())
    X = np.column_stack([np.log(c["EMP"].to_numpy()), np.log(c["I_GFCF"].to_numpy())])
    assert "betas" in AE.fmols(y, X)
    assert "cointegration_vector" in AE.vecm(c, ["VA_Q", "EMP", "I_GFCF"])
    assert "persistence_rho" in AE.gmm_arellano_bond(p, "VA_Q", ["EMP", "I_GFCF"])
    assert "gamma_star" in AE.hansen_threshold(p, "VA_Q", "EMP", "I_GFCF")


def test_robustness_suite_and_router():
    from kairos.core.advanced_econ import robustness_suite
    from kairos.core.router import route, SKILL_BY_ID
    r = robustness_suite("M")
    assert all(k in r for k in ["fmols", "vecm", "gmm", "hansen"])
    dec = route("run a Hansen threshold and GMM robustness check")
    assert dec["skill_id"] in SKILL_BY_ID


def test_mc1_dgp_generators():
    from kairos.core.dgp import generate_all, DGP_LABELS
    samples = generate_all(samples_per_dgp=3)
    assert len(samples) == 7 * 3
    assert {s["label"] for s in samples} == set(DGP_LABELS)


def test_mc1_selection_accuracy():
    from kairos.core.dgp_select import benchmark
    r = benchmark(samples_per_dgp=20, selector="rule")
    # rule selector should beat chance (1/7 = .14) comfortably
    assert r["overall_accuracy"] > 0.6
    assert set(r["per_class_accuracy"]) == set(r["labels"])


def test_diffusion_generator(tmp_path, monkeypatch):
    # Small, fast train (not the production defaults) so this stays a smoke
    # test; redirect out_dir so it doesn't clobber a real cached model.
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    import numpy as np
    from kairos.core.diffusion_dgp import train_diffusion_generator, diffusion_generate, SEQ_LEN, LABEL
    trained = train_diffusion_generator(samples_per_dgp=10, epochs=20, batch_size=32)
    assert (tmp_path / "diffusion_dgp.pt").exists()
    assert trained["meta"]["config_hash"]

    samples = diffusion_generate(n_samples=3, seed=1)
    assert len(samples) == 3
    for s in samples:
        assert s["label"] == LABEL
        assert s["y"].shape == (SEQ_LEN,)
        assert s["X"].shape == (SEQ_LEN, 1)
        assert np.isfinite(s["y"]).all() and np.isfinite(s["X"]).all()


def test_benchmark_novelty(tmp_path, monkeypatch):
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    # pre-train small/fast so benchmark_novelty's implicit autotrain doesn't
    # fall back to the slow production defaults
    from kairos.core.diffusion_dgp import train_diffusion_generator
    train_diffusion_generator(samples_per_dgp=10, epochs=20, batch_size=32)

    from kairos.core.dgp_select import benchmark_novelty, DGP_LABELS
    r = benchmark_novelty(n_samples=10, selector="rule", seed=1)
    assert set(r["label_distribution"]) == set(DGP_LABELS)
    assert sum(r["label_distribution"].values()) == 10
    assert r["most_common_label"] in DGP_LABELS


def test_nowcast_backtest():
    from kairos.core.nowcasting import backtest_lead_time
    r = backtest_lead_time(live=False, sector="C")
    assert "detection_rate" in r and "per_crisis" in r
    assert "false_positive_rate" in r
    assert len(r["per_crisis"]) == 3


def test_leading_diagnostic_includes_news_sentiment(monkeypatch):
    import pandas as pd
    from kairos.core import leading_diagnostic as LD

    # not enough history yet -> reported unusable, not crashed/faked
    import kairos.core.news_aggregator as NA
    monkeypatch.setattr(NA, "fetch_news_signal", lambda sector, min_months=12: None)
    r = LD.diagnose_leading(news_sector="M")
    news_row = next(x for x in r["results"] if x["indicator"] == "NewsSentiment")
    assert news_row["usable"] is False

    # >=12 months of a clearly negative-before-crisis series -> usable and
    # correctly oriented (news_sentiment is pro-cyclical: high = healthy).
    idx = pd.date_range("2007-01-01", periods=24, freq="ME")
    vals = [0.3] * 24
    onset_pos = idx.get_indexer([pd.Timestamp("2008-09-01")], method="nearest")[0]
    for i in range(max(0, onset_pos - 6), onset_pos):
        vals[i] = -0.8
    s = pd.Series(vals, index=idx)
    monkeypatch.setattr(NA, "fetch_news_signal", lambda sector, min_months=12: s)
    r2 = LD.diagnose_leading(news_sector="M")
    news_row2 = next(x for x in r2["results"] if x["indicator"] == "NewsSentiment")
    assert news_row2["usable"] is True
    assert news_row2["separation_sd"] > 0


def test_leading_diagnostic_logic():
    import pandas as pd, numpy as np
    from kairos.core.leading_diagnostic import evaluate_indicator
    idx = pd.date_range("2000-01-01", periods=300, freq="ME")
    s = pd.Series(100 + np.random.RandomState(0).randn(300) * 0.5, index=idx)
    for onset in ["2008-09", "2020-03", "2022-02"]:
        o = idx.get_indexer([pd.Timestamp(onset)], method="nearest")[0]
        s.iloc[max(0, o - 9):o] -= 8
    r = evaluate_indicator("OECD_CLI", s)
    assert r["usable"] and r["separation_sd"] > 0.5  # detects a true leader


def test_resilience_scoring():
    from kairos.core.resilience import cell_resilience, voc_explains_resilience
    df = cell_resilience("J")
    assert "resilience_score" in df.columns and len(df) > 5
    v = voc_explains_resilience("J")
    assert "voc_means" in v and "most_resilient_voc" in v


def test_resilience_router():
    from kairos.core.router import route, SKILL_BY_ID
    dec = route("which countries are most resilient to crises in ICT?")
    assert dec["skill_id"] in SKILL_BY_ID


def test_leading_diagnostic_reachable_end_to_end():
    # This is the actual chat-facing path (kairos/dashboard/chat.py,
    # frontend/, kairos/api.py all go through router.answer() +
    # answer.summarize()) — a user must be able to reach the diagnostic by
    # asking, not just call diagnose_leading() directly as a library import.
    from kairos.core.router import route, answer, SKILL_BY_ID
    from kairos.core.answer import summarize

    dec = route("which leading indicator predicts a crisis?")
    assert dec["skill_id"] == "leading_diagnostic"
    assert "leading_diagnostic" in SKILL_BY_ID

    res = answer("which leading indicator predicts a crisis?", "M", "2022Q1")
    assert res["skill_id"] == "leading_diagnostic"
    summ = summarize(res)
    assert summ["text"]
    assert summ["table"] is not None and not summ["table"].empty
    if summ["chart"] is not None:
        col, df = summ["chart"]
        label_col = next((c for c in df.columns if c != col), None)
        assert label_col is not None
        df.set_index(label_col)[col]  # must not raise (chat.py's chart renderer)


def test_resilience_and_voc():
    from kairos.core.resilience import resilience_ranking, voc_explains_resilience
    r = resilience_ranking("C", top=3)
    assert "most_resilient" in r and len(r["most_resilient"]) <= 3
    v = voc_explains_resilience("C")
    assert "voc_means" in v and "regression" in v


def test_walk_forward_resilience():
    from kairos.core.resilience import walk_forward_resilience
    r = walk_forward_resilience("M")
    assert "mean_spearman_rho" in r and "folds" in r


def test_mc3_bootstrap_mcs():
    from kairos.core.bootstrap_mcs import bootstrap_resilience_ci, model_confidence_set
    import pandas as pd, numpy as np
    ci = bootstrap_resilience_ci("M", n_boot=200)
    assert "by_voc" in ci
    rng = np.random.RandomState(0)
    losses = pd.DataFrame({"a": rng.rand(40)*0.1, "b": rng.rand(40)*0.1,
                           "c": rng.rand(40)*0.5})  # c is worst
    r = model_confidence_set(losses, alpha=0.1, n_boot=200)
    assert "mcs_models" in r and r["n_in_mcs"] >= 1


def test_quarterly_resilience_logic():
    import pandas as pd, numpy as np
    from kairos.core import quarterly_resilience as QR
    from kairos.data.loader import VOC
    quarters = pd.period_range("2005Q1", "2023Q4", freq="Q").to_timestamp()
    rows = []
    for geo, iso in list(QR.GEO_TO_ISO3.items())[:10]:
        va = 100 + np.cumsum(np.random.RandomState(1).randn(len(quarters)) * 0.4)
        for q, v in zip(quarters, va):
            rows.append({"country": iso, "quarter": q, "va": v})
    QR.fetch_quarterly_va = lambda sector="C": pd.DataFrame(rows)
    r = QR.quarterly_voc_test("C")
    assert "r2" in r and r["n_observations"] > 20


def test_mc2_backtest_runs():
    from kairos.core.mc2_backtest import mc2_crisis_backtest
    r = mc2_crisis_backtest("C", tol=0.05, max_sims=200, batch=100)
    assert "metrics" in r and r["n_sims"] >= 100
    assert 0 <= r["metrics"]["detection_rate"]["mean"] <= 1


def test_twin_save_is_atomic_under_concurrent_load(tmp_path, monkeypatch):
    # Regression test for TWO reproduced-live races, both hit by real
    # concurrent /twin/sync + /twin traffic against the actual FastAPI app
    # (not just direct function calls):
    #   1. A plain path.write_text() in save() truncates the file before
    #      writing, so a concurrent load() could observe a partially-written
    #      file and raise json.JSONDecodeError (~4000 such errors in a few
    #      seconds of stress testing before the fix).
    #   2. The first fix's temp filename was keyed by os.getpid() — but
    #      FastAPI runs concurrent requests as different THREADS of the same
    #      worker process, so two concurrent /twin/sync calls for the same
    #      (sector, quarter) picked the identical temp path; one's
    #      os.replace() succeeded and the other's then raised
    #      FileNotFoundError. Caught via a real HTTP load test against the
    #      running API, not by any direct-call unit test — hence this test
    #      uses several concurrent WRITER threads (not just one writer),
    #      which is what actually exercises that collision.
    # save() now uses tempfile.mkstemp(), unique per call regardless of
    # thread/process.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    import threading
    from datetime import datetime, timezone
    from kairos.core import twin as TW

    cells = {f"C{i:03d}": {"crisis_prob": 0.1, "nowcast_growth": 0.02,
                           "supply_risk": 40.0, "hhi": 0.3, "binding_tier": "Tier-1",
                           "voc": "MME", "CPI": 60.0} for i in range(150)}

    def make_twin(i):
        t = TW.TwinState(
            sector="M", quarter="2022Q1",
            vintage=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            macro={"crisis_probability": 0.1, "activity_index": 1.0, "latest_factor_z": 0.0,
                  "alert": False, "n_months": 24, "as_of_requested": None,
                  "data_through": None, "sources": ["synthetic"]},
            cells=cells,
            provenance={"twin_version": 1, "code_version": "x", "live": False,
                       "n_cells": len(cells), "sources": ["synthetic"], "bottlenecks": []},
        )
        t.snapshot_id = f"snap-{i}"
        return t

    errors = []
    stop = threading.Event()

    def writer(wid):
        i = 0
        while not stop.is_set():
            try:
                TW.save(make_twin(f"{wid}-{i}"))
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
            i += 1

    def reader():
        while not stop.is_set():
            try:
                TW.load("M", "2022Q1")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    threads = ([threading.Thread(target=writer, args=(w,)) for w in range(4)]
              + [threading.Thread(target=reader) for _ in range(6)])
    for t in threads:
        t.start()
    import time
    time.sleep(1.5)
    stop.set()
    for t in threads:
        t.join()

    assert errors == [], f"torn-write race reproduced: {errors[:3]}"


def test_news_state_write_is_atomic_under_concurrent_reads(tmp_path, monkeypatch):
    # Same class of bug/fix as the twin test above, applied to
    # news_aggregator.py's state.json (written at the end of every refresh()
    # — the hourly background loop and a manual POST /news/refresh both
    # write it). Reads the file directly (bypassing refresh_state()'s own
    # try/except) so a torn write shows up as a raised JSONDecodeError here
    # rather than being silently swallowed into a misleading None.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    import threading
    import time
    import json as _json
    from kairos.core import news_aggregator as NA

    path = NA._state_path()
    errors = []
    stop = threading.Event()

    def writer(wid):
        i = 0
        while not stop.is_set():
            try:
                NA._atomic_write_text(path, _json.dumps({"w": wid, "i": i}, indent=2))
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
            i += 1

    def reader():
        while not stop.is_set():
            if path.exists():
                try:
                    _json.loads(path.read_text())
                except Exception as e:  # noqa: BLE001
                    errors.append(repr(e))

    # Multiple concurrent WRITER threads (not just one), matching the hourly
    # background refresh racing a manual POST /news/refresh: this is what
    # caught twin.py's equivalent pid-keyed-tempfile collision bug (see that
    # test's docstring) that a single-writer test would have missed.
    threads = ([threading.Thread(target=writer, args=(w,)) for w in range(4)]
              + [threading.Thread(target=reader) for _ in range(6)])
    for t in threads:
        t.start()
    time.sleep(1.5)
    stop.set()
    for t in threads:
        t.join()

    assert errors == [], f"torn-write race reproduced: {errors[:3]}"


def test_twin_sync_persist_and_snapshot_stability(tmp_path, monkeypatch, no_network):
    # Redirect out_dir like test_maddpg_trains_quickly does: without it these
    # syncs would write real vintages into outputs/twin/ and append to the
    # sector's history log on every pytest run.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW

    t = TW.sync("M", "2022Q1", live=False)
    assert t.snapshot_id and len(t.cells) > 5
    assert TW.twin_path("M", "2022Q1").exists()

    # snapshot_id is a content address over the state only — re-syncing an
    # unchanged world must reproduce it, even though `vintage` moved.
    t2 = TW.sync("M", "2022Q1", live=False)
    assert t2.snapshot_id == t.snapshot_id
    assert TW.diff(t, t2)["identical"] is True

    back = TW.load("M", "2022Q1")
    assert back is not None and back.snapshot_id == t.snapshot_id
    assert back.cells == t.cells

    hist = TW.history("M")
    assert len(hist) == 2 and hist[0]["changed"] is True and hist[1]["changed"] is False


def test_twin_projection_matches_live_agent_path():
    """The twin and agent_nowcasting must never disagree about a cell's state —
    they share project_cells(), and this is the invariant that guarantees it."""
    from kairos.agents.analytical import agent_setup, agent_nowcasting
    from kairos.core.state import new_state
    from kairos.core.twin import project_cells

    s = agent_nowcasting(agent_setup(new_state("M", "2022Q1")))
    proj = project_cells(s["panel"], s["nowcast"]["macro_crisis_prob"], "M", "2022Q1")
    assert proj["crisis_prob"] == s["nowcast"]["crisis_prob"]
    assert proj["nowcast_growth"] == s["nowcast"]["nowcast_growth"]
    assert proj["alert_countries"] == s["nowcast"]["alert_countries"]


def test_twin_simulate_is_a_pure_counterfactual(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW

    t = TW.sync("M", "2022Q1", live=False)
    before = {c: v["crisis_prob"] for c, v in t.cells.items()}

    r = TW.simulate(t, crisis_prob_delta=0.3)
    assert r["mean_d_crisis_prob"] > 0
    # baseline and shocked share the RNG seed, so every cell moves by the same
    # amount as the macro shock passes through the 0.5 loading — no resampling noise
    assert all(row["d_crisis_prob"] > 0 for row in r["cells"])
    assert {c: v["crisis_prob"] for c, v in t.cells.items()} == before  # unmutated

    # a structural shock restricted to one cell must not move the others
    one = TW.simulate(t, concentration_delta=0.2, countries=["DEU"])
    moved = [row["country"] for row in one["cells"] if row["d_crisis_prob"] != 0]
    assert moved == ["DEU"]
    assert "error" in TW.simulate(t, cpi_delta=1.0, countries=["XXX"])


def test_twin_simulate_network_diffusion_spreads_idio_shock(tmp_path, monkeypatch):
    # An idiosyncratic shock aimed at one country should also nudge whichever
    # countries it significantly Granger-leads (cross_country.py, demeaned
    # against the common EU cycle) — network_diffusion=False must reproduce
    # the pre-diffusion behavior exactly (shock confined to the named country).
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW

    t = TW.sync("M", "2022Q1", live=False)
    source = next(iter(t.cells))

    off = TW.simulate(t, idio_crisis_prob_delta={source: 0.4}, network_diffusion=False)
    assert off["network_diffusion"]["edges_fired"] == []
    moved_off = {row["country"] for row in off["cells"] if row["d_crisis_prob"] != 0}
    assert moved_off <= {source}   # empty or exactly the shocked country, never anyone else

    on = TW.simulate(t, idio_crisis_prob_delta={source: 0.4}, network_diffusion=True)
    assert on["shock"]["idio_crisis_prob_delta"] == {source: 0.4}   # direct shock unchanged
    edges = on["network_diffusion"]["edges_fired"]
    if edges:   # a real Granger link exists for this source in this sector
        neighbour = edges[0]["effect"]
        assert neighbour != source
        row = next(r for r in on["cells"] if r["country"] == neighbour)
        assert row["d_crisis_prob"] != 0   # the neighbour actually moved
        # damping caps how much of the source's own shock a neighbour absorbs
        assert abs(on["network_diffusion"]["propagated_delta"][neighbour]) <= 0.35 * 0.4 + 1e-9


def test_twin_watch_once_logs_and_notifies_new_alert(tmp_path, monkeypatch, no_network):
    # watch_once() re-syncs and, only when a country newly crosses into alert
    # relative to the PREVIOUS vintage for the same quarter, must (a) append
    # one line to alerts_<sector>.jsonl and (b) best-effort POST it to a
    # webhook — never raise even if the webhook is unreachable.
    import copy
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW

    baseline = TW.sync("M", "2022Q1", live=False)
    bumped = copy.deepcopy(baseline)
    country = next(iter(bumped.cells))
    bumped.cells[country]["crisis_prob"] = 0.95   # force it over ALERT_THRESHOLD
    bumped.snapshot_id = bumped.compute_snapshot_id()

    monkeypatch.setattr(TW, "load", lambda sector, quarter=None: baseline)
    monkeypatch.setattr(TW, "sync", lambda sector, quarter=None, live=None, persist=True: bumped)
    posted = []
    monkeypatch.setattr(TW, "_post_webhook", lambda url, payload: posted.append(payload))

    r = TW.watch_once("M", "2022Q1", live=False, webhook_url="http://example.invalid/hook")
    assert r["changed"] is True
    assert r["alert_event"] is not None and country in r["alert_event"]["entered_alert"]
    assert len(posted) == 1 and posted[0] == r["alert_event"]

    log = TW.alerts("M")
    assert len(log) == 1 and log[0]["entered_alert"] == [country]

    # no webhook configured -> no attempt, but the alert still persists
    posted.clear()
    r2 = TW.watch_once("M", "2022Q1", live=False, webhook_url=None)
    assert len(posted) == 0
    assert len(TW.alerts("M")) == 2


def test_twin_portfolio_cross_sector_view(tmp_path, monkeypatch):
    # A country on alert in 2+ sectors at the same quarter must surface in
    # cross_sector_alert_countries; a sector with no stored twin must show up
    # in sectors_missing rather than failing the whole call.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW

    t_m = TW.sync("M", "2022Q1", live=False)
    t_c = TW.sync("C", "2022Q1", live=False)
    shared = next(iter(t_m.cells))
    for t in (t_m, t_c):
        t.cells[shared]["crisis_prob"] = 0.9
        t.snapshot_id = t.compute_snapshot_id()
        TW.save(t)

    pf = TW.portfolio(["M", "C", "G"], "2022Q1")
    assert set(pf["sectors_covered"]) == {"M", "C"}
    assert pf["sectors_missing"] == ["G"]
    assert pf["eu_mean_macro_crisis_prob"] is not None
    hits = {r["country"]: r["n_sectors_on_alert"] for r in pf["cross_sector_alert_countries"]}
    assert hits.get(shared) == 2


def test_twin_calibration_reports_unusable_then_scores_a_real_vintage(tmp_path, monkeypatch):
    # No stored vintage -> honest usable=False, never a fabricated metric.
    # A vintage from a year the real panel already covers both ends of (year
    # and year-1) must score against the realized annual VA_Q growth.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    from kairos.core import twin_calibration as TWC

    empty = TWC.growth_calibration("M")
    assert empty["usable"] is False and empty["n_observations"] == 0

    TW.sync("M", "2018Q1", live=False)
    g = TWC.growth_calibration("M")
    assert g["usable"] is True and g["n_observations"] > 0
    assert g["mae"] >= 0.0
    assert 0.0 <= g["sign_accuracy"] <= 1.0

    cp = TWC.crisis_prob_calibration("M")
    assert cp["usable"] is True and cp["n_observations"] == g["n_observations"]
    assert 0.0 <= cp["brier_score"] <= 1.0
    assert cp["reliability_curve"]   # at least one bucket


def test_news_aggregator_refresh_dedup_and_context(tmp_path, monkeypatch):
    # Isolate outputs/news/ like every other persisted-store test above, and
    # avoid real network calls — stub the fetchers so this is a pure
    # persistence/dedup/context test, not an integration test of Google
    # News/GDELT/ECB RSS being reachable right now.
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import news_aggregator as NA

    monkeypatch.setattr(NA, "FEEDS", [])
    monkeypatch.setattr(NA, "INSTITUTION_QUERIES", [])
    monkeypatch.setattr(NA, "fetch_google_news",
                        lambda query, max_records=20: [
                            {"url": "https://example.com/1", "title": "ECB holds rates",
                             "source": "Reuters", "published": "",
                             "snippet": "ECB kept rates unchanged."},
                        ])
    monkeypatch.setattr(NA, "fetch_gdelt_articles", lambda *a, **k: [])

    state = NA.refresh(sectors=["M"], gdelt_queries=0)
    assert state["n_new"] == 1 and state["n_total_stored"] == 1

    # same article on a second refresh -> deduped by URL hash, no growth
    state2 = NA.refresh(sectors=["M"], gdelt_queries=0)
    assert state2["n_new"] == 0 and state2["n_total_stored"] == 1

    ctx = NA.get_news_context(sector="M")
    assert len(ctx) == 1 and ctx[0]["title"] == "ECB holds rates"
    text = NA.news_context_text(sector="M")
    assert "ECB holds rates" in text and "unverified" in text
    assert NA.refresh_state()["n_total_stored"] == 1


def test_news_signal_needs_history(tmp_path, monkeypatch):
    # fetch_news_signal must return None (not crash, not a short/noisy
    # series) until enough distinct calendar months have accumulated — same
    # "honest None" contract as every fetcher in nowcasting.py.
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import news_aggregator as NA
    import time

    assert NA.fetch_news_signal("M") is None  # nothing stored at all

    now = time.time()
    recs = [{
        "id": f"id{i}", "url": f"https://x/{i}", "title": "t", "source": "s",
        "source_kind": "sector_press", "sector_hint": "M", "published": "",
        "fetched_at": "", "fetched_at_epoch": now - i * 30 * 86400,  # ~15 months of history
        "snippet": "", "relevant": True, "sectors": ["M"], "countries": [],
        "event_type": "other", "sentiment": 0.2, "summary": "t", "extracted": True,
    } for i in range(15)]
    NA._append_records(recs)
    s = NA.fetch_news_signal("M")
    assert s is not None and len(s) >= 12


def test_news_skill_end_to_end(tmp_path, monkeypatch):
    # Pin the router's choice so this deterministically exercises both
    # router.py's "news" branch and answer.py's "news" summarize branch,
    # regardless of how keyword/LLM routing would actually score this
    # question — that routing accuracy is a separate concern already covered
    # by test_resilience_router-style tests elsewhere in this file.
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    import kairos.core.router as R
    monkeypatch.setattr(R, "route", lambda q: {"skill_id": "news", "rationale": "test",
                                               "source": "test"})
    from kairos.core.answer import summarize
    res = R.answer("news test", "M", "2022Q1")
    assert res["skill_id"] == "news"
    summ = summarize(res)
    assert "No recent stored news" in summ["text"]  # empty store in tmp_path


def test_translate_deterministic_text_noop_without_llm():
    # KAIROS_NO_LLM=1 is set module-wide at the top of this file, so
    # get_llm().available is False here — translate_deterministic_text()
    # must fall back to returning the text unchanged (never raise, never
    # block) exactly like every other LLM-optional path in this codebase.
    from kairos.core.answer import translate_deterministic_text
    text = "RL evaluation (200 paired episodes): maddpg 0.766+/-0.005"
    assert translate_deterministic_text("Ελληνική ερώτηση", text) == text
    assert translate_deterministic_text("Ελληνική ερώτηση", "") == ""


def test_assemble_keeps_short_source_without_truncating_long_history(monkeypatch):
    # Regression test for two real bugs fixed together: (1) eurostat==1.1.1's
    # get_data_df() does not accept a `timeout` kwarg, so every Eurostat-
    # backed fetcher silently returned None on every live call (caught by a
    # broad except); (2) the source-coverage filter measured completeness
    # against the FULL union date range rather than each column's own span,
    # so a genuinely complete but short-history source (e.g. Google Trends,
    # live only since ~2021) was dropped outright. Verified live this meant
    # _assemble(live=True) only ever kept 3 of up to 9-10 successfully-
    # fetched sources. This test isolates just the anchor/auxiliary split
    # fix (no network calls): a short-but-real "auxiliary" source must
    # survive into the panel WITHOUT shrinking the panel's start date away
    # from a long-history "anchor" source.
    import pandas as pd
    from kairos.core import nowcasting as N
    from kairos.core import leading_indicators as LI
    from kairos.core import news_aggregator as NA

    long_idx = pd.date_range("1994-01-31", periods=380, freq="ME")
    long_series = pd.Series(np.sin(np.arange(len(long_idx)) / 7.0) + 1.0, index=long_idx)
    short_idx = pd.date_range("2021-01-31", periods=60, freq="ME")
    short_series = pd.Series(np.cos(np.arange(len(short_idx)) / 5.0) + 2.0, index=short_idx)

    monkeypatch.setattr(N, "fetch_eurostat_sector", lambda sector, geo="EU27_2020": None)
    monkeypatch.setattr(N, "fetch_eurostat_monthly", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_google_trends", lambda *a, **k: short_series)
    monkeypatch.setattr(N, "fetch_gdelt_tone", lambda *a, **k: None)
    monkeypatch.setattr(LI, "fetch_yield_curve", lambda *a, **k: long_series)
    monkeypatch.setattr(N, "fetch_unemployment", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_retail_trade", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_credit_spread", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_policy_uncertainty", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_ecb_ciss", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_imf_gdp_growth", lambda *a, **k: None)
    monkeypatch.setattr(N, "fetch_yahoo_volatility", lambda *a, **k: None)
    monkeypatch.setattr(NA, "fetch_news_signal", lambda *a, **k: None)

    df, sources = N._assemble(live=True, sector="M")
    assert "GoogleTrends" in sources and "YieldCurve" in sources
    assert df.index.min() <= pd.Timestamp("1994-06-30")   # long source's start, not 2021
    assert df["trends"].notna().all()                     # mean-imputed, no gaps
    assert df["yield_curve"].notna().all()


def test_supply_chain_recent_events_are_informational_only(tmp_path, monkeypatch):
    # recent_events must be sourced from the news store when a sector is
    # given, but must NEVER change risk_score/hhi/bullwhip — those stay a
    # deterministic function of (VoC, crisis_prob, CPI) with a fixed rng
    # seed, auditable independent of whatever happens to be in the news feed.
    from kairos.core.config import CFG
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.data.loader import load_cells
    from kairos.core.supply_chain import supply_chain_analysis
    from kairos.core import news_aggregator as NA

    cells = load_cells("M", 2021)
    nc = {"crisis_prob": {c: 0.3 for c in cells.country}}

    without_sector = supply_chain_analysis(cells, nc)
    assert without_sector["recent_events"] == []

    import time
    NA._append_records([{
        "id": "sc1", "url": "https://x/sc1", "title": "Port strike disrupts EU shipping",
        "source": "Reuters", "source_kind": "sector_press", "sector_hint": "M",
        "published": "", "fetched_at": "", "fetched_at_epoch": time.time(),
        "snippet": "", "relevant": True, "sectors": ["M"], "countries": [],
        "event_type": "supply_chain", "sentiment": -0.6,
        "summary": "Port strike disrupts EU shipping", "extracted": True,
    }])
    with_sector = supply_chain_analysis(cells, nc, sector="M")
    assert len(with_sector["recent_events"]) == 1
    assert with_sector["recent_events"][0]["title"] == "Port strike disrupts EU shipping"
    # same rng seed + same inputs -> byte-identical scores regardless of news
    assert with_sector["by_country"] == without_sector["by_country"]
    assert with_sector["bottlenecks"] == without_sector["bottlenecks"]


def test_twin_diff_includes_news_context(tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    from kairos.core import news_aggregator as NA
    import time

    t1 = TW.sync("M", "2022Q1", live=False)
    NA._append_records([{
        "id": "n1", "url": "https://x/n1", "title": "ECB signals steady rates",
        "source": "Reuters", "source_kind": "sector_press", "sector_hint": "M",
        "published": "", "fetched_at": "", "fetched_at_epoch": time.time(),
        "snippet": "", "relevant": True, "sectors": ["M"], "countries": [],
        "event_type": "other", "sentiment": 0.1,
        "summary": "ECB signals steady rates", "extracted": True,
    }])
    t2 = TW.sync("M", "2022Q1", live=False, persist=False)
    d = TW.diff(t1, t2)
    assert any(a["title"] == "ECB signals steady rates" for a in d["news_context"])


def test_cross_country_news_sentiment_comovement(tmp_path, monkeypatch):
    # Honest-diagnostic contract: a country with no country-tagged articles
    # yet must be reported as missing, never silently dropped or guessed at;
    # two countries with enough overlapping monthly history get a plain
    # correlation, never a Granger-causality claim (see the module docstring
    # for why — LLM-tagged per-country volume is too sparse for a lag test).
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    import time
    from kairos.core import news_aggregator as NA
    from kairos.core.cross_country import news_sentiment_comovement

    now = time.time()
    recs = []
    for i in range(8):
        epoch = now - i * 30 * 86400
        sentiment = 0.1 * (i - 4)  # varies across months, avoids a zero-variance/NaN corr
        recs.append({
            "id": f"deu{i}", "url": f"https://x/deu{i}", "title": "t", "source": "s",
            "source_kind": "macro_press", "sector_hint": None, "published": "",
            "fetched_at": "", "fetched_at_epoch": epoch,
            "snippet": "", "relevant": True, "sectors": [], "countries": ["DEU"],
            "event_type": "other", "sentiment": sentiment, "summary": "t", "extracted": True,
        })
        recs.append({
            "id": f"fra{i}", "url": f"https://x/fra{i}", "title": "t", "source": "s",
            "source_kind": "macro_press", "sector_hint": None, "published": "",
            "fetched_at": "", "fetched_at_epoch": epoch,
            "snippet": "", "relevant": True, "sectors": [], "countries": ["FRA"],
            "event_type": "other", "sentiment": -sentiment, "summary": "t", "extracted": True,
        })
    NA._append_records(recs)

    r = news_sentiment_comovement(["DEU", "FRA", "ITA"], min_months=6)
    assert set(r["countries_with_signal"]) == {"DEU", "FRA"}
    assert r["countries_missing"] == ["ITA"]
    assert len(r["pairs"]) == 1
    assert r["pairs"][0]["a"] == "DEU" and r["pairs"][0]["b"] == "FRA"


def test_cross_country_spillovers_includes_news_sentiment_key():
    from kairos.core.cross_country import cross_country_spillovers
    r = cross_country_spillovers("C")
    assert "news_sentiment" in r
    assert "pairs" in r["news_sentiment"]


# ---------------------------------------------------------------------------
# Source credibility tiering + citation enforcement (news_aggregator.py)
# ---------------------------------------------------------------------------

def test_news_source_credibility_tiering_and_citations(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import news_aggregator as NA

    monkeypatch.setattr(NA, "FEEDS", [])
    monkeypatch.setattr(NA, "INSTITUTION_QUERIES", [])
    monkeypatch.setattr(NA, "fetch_google_news",
                        lambda query, max_records=20: [
                            {"url": "https://example.com/blog", "title": "Some hot take",
                             "source": "some-blog.com", "published": "",
                             "snippet": "opinion piece"},
                            {"url": "https://example.com/reuters", "title": "ECB holds rates",
                             "source": "Reuters", "published": "",
                             "snippet": "ECB kept rates unchanged."},
                        ])
    monkeypatch.setattr(NA, "fetch_gdelt_articles", lambda *a, **k: [])

    NA.refresh(sectors=["M"], gdelt_queries=0)
    ctx = NA.get_news_context(sector="M")
    assert len(ctx) == 2
    # tier 1 (Reuters) sorts before tier 3 (unknown blog)
    assert ctx[0]["title"] == "ECB holds rates" and ctx[0]["credibility_tier"] == 1
    assert ctx[1]["credibility_tier"] == 3

    text = NA.news_context_text(sector="M")
    assert "[n1]" in text and "[n2]" in text and "tier 1" in text


# ---------------------------------------------------------------------------
# RL agents — env step shape + "trains quickly" smoke tests
# ---------------------------------------------------------------------------

def test_attention_env_step():
    from kairos.rl.attention_env import AttentionEnv
    env = AttentionEnv(sector="M", max_steps=4)
    obs = env.reset()
    assert obs.shape[0] == env.obs_dim
    o2, r, d, info = env.step(np.zeros(env.act_dim, dtype="float32"))
    assert isinstance(r, float) and "weights" in info


def test_sac_attention_trains_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.train_attention import train_sac_attention
    algo = train_sac_attention(episodes=5, sector="M")
    assert algo.device is not None
    assert (tmp_path / "sac_data_attention_policy.pt").exists()


def test_supply_chain_env_step():
    from kairos.rl.supply_chain_env import SupplyChainPolicyEnv
    env = SupplyChainPolicyEnv(voc="MME", max_steps=4)
    obs = env.reset()
    assert obs.shape[0] == env.obs_dim
    o2, r, d, info = env.step(np.zeros(env.act_dim, dtype="float32"))
    assert isinstance(r, float) and "risk_score" in info


def test_sac_supply_chain_trains_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.train_supply_chain import train_sac_supply_chain
    algo = train_sac_supply_chain(episodes=5)
    assert algo.device is not None
    assert (tmp_path / "sac_supply_chain_policy.pt").exists()


def test_portfolio_env_step_action_sums_to_one_over_active():
    from kairos.rl.portfolio_env import PortfolioEnv
    growth = {"AUT": 0.02, "BEL": 0.01, "DEU": -0.01}
    crisis = {"AUT": 0.2, "BEL": 0.3, "DEU": 0.4}
    risk = {"AUT": 10.0, "BEL": 20.0, "DEU": 30.0}
    env = PortfolioEnv(growth, crisis, risk, max_steps=3)
    obs = env.reset()
    assert obs.shape[0] == env.obs_dim
    raw = env.active.copy()  # uniform-over-active raw weights
    o2, r, d, info = env.step(raw)
    assert abs(info["weights"].sum() - 1.0) < 1e-6
    assert isinstance(r, float)


def test_ppo_portfolio_trains_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.train_portfolio import train_ppo_portfolio
    algo = train_ppo_portfolio(episodes=5)
    assert algo.device is not None
    assert (tmp_path / "ppo_portfolio_policy.pt").exists()


def test_explanation_env_step():
    from kairos.rl.explanation_env import ExplanationEnv
    env = ExplanationEnv()
    obs = env.reset()
    assert obs.shape[0] == env.obs_dim
    assert env.n_actions == 32
    o2, r, d, info = env.step(31)   # all elements included
    assert d is True and "selected_elements" in info
    assert len(info["selected_elements"]) == 5


def test_dqn_explanation_trains_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.train_explanation import train_dqn_explanation
    algo = train_dqn_explanation(episodes=5)
    assert algo.device is not None
    assert (tmp_path / "dqn_explanation_policy.pt").exists()


def test_option_exercise_env_step():
    from kairos.rl.option_exercise_env import OptionExerciseEnv
    env = OptionExerciseEnv(S0=1.0, sigma=0.3, steps=4)
    obs = env.reset()
    assert obs.shape[0] == env.obs_dim
    assert env.n_actions == 3
    o2, r, d, info = env.step(2)   # WAIT
    assert d is False
    o2, r, d, info = env.step(0)   # EXERCISE
    assert d is True and info["action"] == "EXERCISE"


def test_dqn_option_exercise_trains_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.train_option_exercise import train_dqn_option_exercise
    algo = train_dqn_option_exercise(episodes=5)
    assert algo.device is not None
    assert (tmp_path / "dqn_option_exercise_policy.pt").exists()


# ---------------------------------------------------------------------------
# RL agents — evaluate() smoke tests (shape only, no convergence claim)
# ---------------------------------------------------------------------------

def test_evaluate_data_attention_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.evaluate_attention import evaluate_data_attention
    r = evaluate_data_attention(episodes=5, sector="M")
    assert "verdict" in r and "returns" in r


def test_evaluate_supply_chain_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.evaluate_supply_chain import evaluate_supply_chain
    r = evaluate_supply_chain(episodes=5)
    assert "verdict" in r and "returns" in r


def test_evaluate_portfolio_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.evaluate_portfolio import evaluate_portfolio
    r = evaluate_portfolio(episodes=5)
    assert "verdict" in r and "returns" in r


def test_evaluate_explanation_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.evaluate_explanation import evaluate_explanation
    r = evaluate_explanation(episodes=10)
    assert "verdict" in r and "returns" in r


def test_evaluate_option_exercise_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.rl.evaluate_option_exercise import evaluate_option_exercise
    r = evaluate_option_exercise(episodes=10)
    assert "verdict" in r and "returns" in r and "pct_of_optimal_captured" in r


# ---------------------------------------------------------------------------
# Full pipeline wiring — every new RL agent's state key survives LangGraph
# ---------------------------------------------------------------------------

def test_orchestration_wires_all_new_rl_agents(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    for var in ["KAIROS_RL_AUTOTRAIN_EPISODES", "KAIROS_RL_AUTOTRAIN_EPISODES_DATA_ATTENTION",
                "KAIROS_RL_AUTOTRAIN_EPISODES_SUPPLY_CHAIN",
                "KAIROS_RL_AUTOTRAIN_EPISODES_PORTFOLIO",
                "KAIROS_RL_AUTOTRAIN_EPISODES_EXPLANATION",
                "KAIROS_RL_AUTOTRAIN_EPISODES_OPTION_EXERCISE"]:
        monkeypatch.setenv(var, "5")
    s = run_orchestration("M", "2022Q1")
    for key in ["data_attention", "supply_chain_rl", "portfolio_rl",
                "option_exercise_rl", "explanation_policy"]:
        assert key in s and s[key]
    assert "selected_elements" in s["explanation_policy"]
    assert len(s["log"]) >= 15


# ---------------------------------------------------------------------------
# Twin batch Monte Carlo
# ---------------------------------------------------------------------------

def test_project_cells_seed_offset_changes_noise_only(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    t = TW.sync("M", "2022Q1", live=False)
    panel = t.to_panel()
    p0 = TW.project_cells(panel, 0.3, "M", "2022Q1", seed_offset=0)
    p1 = TW.project_cells(panel, 0.3, "M", "2022Q1", seed_offset=1)
    assert p0["crisis_prob"] != p1["crisis_prob"]
    p0b = TW.project_cells(panel, 0.3, "M", "2022Q1")   # default unchanged
    assert p0b["crisis_prob"] == p0["crisis_prob"]


def test_twin_montecarlo_skill_routes_and_answers(tmp_path, monkeypatch):
    # Pin the router's choice (same pattern as test_news_skill_end_to_end)
    # so this deterministically exercises the new twin_montecarlo branch in
    # both router.answer() and answer.summarize(), regardless of routing
    # accuracy — that's a separate concern.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    import kairos.core.router as R
    TW.sync("M", "2022Q1", live=False)
    monkeypatch.setattr(R, "route", lambda q: {"skill_id": "twin_montecarlo",
                                               "rationale": "test", "source": "test"})
    res = R.answer("run 20 scenarios of Monte Carlo on the twin", "M", "2022Q1")
    assert res["skill_id"] == "twin_montecarlo"
    mc = res["twin_mc"]
    assert mc["n_scenarios"] == 20   # parsed "20 scenarios" out of the question
    from kairos.core.answer import summarize
    summ = summarize(res)
    assert "Monte Carlo" in summ["text"]
    assert not summ["table"].empty
    assert {"country", "crisis_prob_point", "ci_low", "ci_high",
            "p_newly_on_alert"} <= set(summ["table"].columns)


def test_twin_montecarlo_idio_phrasing_turns_on_idiosyncratic_shocks(tmp_path, monkeypatch):
    # "μια χώρα" / "ασύμμετρα" phrasing must switch idio_prob on with the
    # router's fixed default strength, and that must be visible end-to-end:
    # in shock_distribution, in the answer text, and as an extra table column.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    import kairos.core.router as R
    TW.sync("M", "2022Q1", live=False)
    monkeypatch.setattr(R, "route", lambda q: {"skill_id": "twin_montecarlo",
                                               "rationale": "test", "source": "test"})
    res = R.answer("Δώσε ασύμμετρα σενάρια Monte Carlo, μια χώρα, 30 σενάρια", "M", "2022Q1")
    mc = res["twin_mc"]
    assert mc["n_scenarios"] == 30
    assert mc["shock_distribution"]["idio"]["prob"] == 0.15
    assert all("p_idio_shock_realized" in v for v in mc["cells"].values())
    from kairos.core.answer import summarize
    summ = summarize(res)
    assert "idiosyncratic" in summ["text"]
    assert "p_idio_shock_realized" in summ["table"].columns


def test_simulate_batch_shape_and_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    from kairos.core import twin_mc as TWMC
    t = TW.sync("M", "2022Q1", live=False)
    r = TWMC.simulate_batch(t, n_scenarios=20, crisis_prob_delta_mean=0.2,
                            crisis_prob_delta_sd=0.1)
    assert r["n_scenarios"] == 20
    for c, v in r["cells"].items():
        cp = v["crisis_prob_shocked"]
        assert {"point", "ci_low", "ci_high", "n_boot"} <= set(cp)
        assert cp["ci_low"] <= cp["point"] <= cp["ci_high"]


def test_simulate_batch_idio_shock_defaults_off_and_widens_bands(tmp_path, monkeypatch):
    # idio_prob=0.0 (the default) must reproduce pre-existing behavior
    # exactly: no idio key in shock_distribution, no p_idio_shock_realized
    # on any cell. idio_prob>0 must (a) report a per-country realized
    # fraction near the target probability and (b) widen the crisis-prob
    # confidence band relative to the same seed/params with idio off, since
    # it adds a genuinely new source of scenario-to-scenario variance.
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import twin as TW
    from kairos.core import twin_mc as TWMC
    t = TW.sync("M", "2022Q1", live=False)

    off = TWMC.simulate_batch(t, n_scenarios=150, crisis_prob_delta_sd=0.05, seed=1)
    assert off["shock_distribution"]["idio"] is None
    assert all("p_idio_shock_realized" not in v for v in off["cells"].values())

    on = TWMC.simulate_batch(t, n_scenarios=150, crisis_prob_delta_sd=0.05, seed=1,
                             idio_prob=0.3, idio_crisis_prob_delta_mean=0.3,
                             idio_crisis_prob_delta_sd=0.05)
    assert on["shock_distribution"]["idio"]["prob"] == 0.3
    realized = [v["p_idio_shock_realized"] for v in on["cells"].values()]
    assert realized and all(0.0 <= p <= 1.0 for p in realized)
    assert abs(sum(realized) / len(realized) - 0.3) < 0.15   # near target, sampling noise

    # idio only perturbs PER-CELL projections (project_cells), never the
    # single macro crisis_prob_shocked scalar (base_cp + crisis_prob_delta,
    # no per-country term at all) — so the width check must be per-country.
    def _avg_width(res):
        widths = [v["crisis_prob_shocked"]["ci_high"] - v["crisis_prob_shocked"]["ci_low"]
                 for v in res["cells"].values()]
        return sum(widths) / len(widths)
    assert _avg_width(on) > _avg_width(off)


def test_compare_attention_vs_dfm_shape(tmp_path, monkeypatch):
    # tmp_path has no checkpoint, so this exercises the untrained-policy path
    # (rl_policy_trained=False) — a schema/shape check, not a correctness
    # check on the RL side; see attention_vs_dfm.py for the real, trained
    # live=True comparison and its honest result (RL matches DFM's 1/3
    # detection rate but with a shorter lead time, so it is NOT wired into
    # production crisis_probability).
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.validation.attention_vs_dfm import compare_attention_vs_dfm
    r = compare_attention_vs_dfm(sector="M", live=False)
    assert r["rl_policy_trained"] is False
    for side in ("dfm", "rl_attention"):
        d = r[side]
        assert d["crises_in_sample"] >= 1
        assert len(d["per_crisis"]) == 3
        if d["detection_rate"] is not None:
            assert 0.0 <= d["detection_rate"] <= 1.0


def test_twin_snapshot_id_covers_the_live_comparative_context(tmp_path, monkeypatch, no_network):
    """Root cause of the intermittent snapshot-stability failure, made deterministic.

    live=False still reads Eurostat/FDI comparative context (by design); a source
    that answers one sync but not the next changes the state, hence the id. With
    the same sources both times the id is stable; with a source dropping out it is
    not — exactly what a rate-limited network did to two back-to-back syncs."""
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    from kairos.core import comparative_advantage as CA, twin as TW

    country = next(iter(TW.sync("M", "2022Q1", live=False, persist=False).cells))   # a real panel country
    answer = {"by_country": {country: {"rca": 1.25, "sector_va_year": 2021}}}
    monkeypatch.setattr(CA, "sector_specialization", lambda *a, **k: answer)
    a = TW.sync("M", "2022Q1", live=False)
    b = TW.sync("M", "2022Q1", live=False)
    assert a.snapshot_id == b.snapshot_id and a.cells[country]["rca"] == 1.25      # stable world -> same id

    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("rate limited")                                  # second sync: source gone
        return answer
    monkeypatch.setattr(CA, "sector_specialization", flaky)
    c = TW.sync("M", "2022Q1", live=False)
    d = TW.sync("M", "2022Q1", live=False)
    assert "rca" in c.cells[country] and "rca" not in d.cells[country]
    assert c.snapshot_id != d.snapshot_id                                       # a source dropping out changes the id
