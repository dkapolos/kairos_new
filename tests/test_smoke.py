"""Minimal smoke test — runs without LLM, on CPU.

    KAIROS_NO_LLM=1 KAIROS_DEVICE=cpu pytest -q
"""
import os
os.environ.setdefault("KAIROS_NO_LLM", "1")
os.environ.setdefault("KAIROS_DEVICE", "cpu")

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


def test_twin_sync_persist_and_snapshot_stability(tmp_path, monkeypatch):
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
