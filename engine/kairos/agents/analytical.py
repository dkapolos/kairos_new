"""Analytical agents (0, 1, 1.5, 2, 3, 4, 5).

Each is a plain function: state -> state. They write results under a namespaced
key and append a human-readable line to state['log']. Where an LLM adds value
(narrative reasoning, model choice rationale) we ask Ollama/Qwen but always have
a deterministic fallback so the graph runs without the LLM.
"""
from __future__ import annotations
import os
import zlib
import numpy as np

from ..core.state import KairosState
from ..core.llm import get_llm
from ..core.twin import project_cells
from ..data.loader import load_cells


def _log(s: KairosState, msg: str):
    s.setdefault("log", []).append(msg)


# --- Agent 0: Strategic Intelligence Setup ---
def agent_setup(s: KairosState) -> KairosState:
    panel = load_cells(sector=s["sector"])
    s["panel"] = panel
    s["cells"] = panel.to_dict("records")
    s["setup"] = {
        "n_cells": len(panel),
        "countries": panel["country"].tolist(),
        "voc_mix": panel["voc"].value_counts().to_dict(),
        "watchlist": panel.sort_values("tier1_concentration", ascending=False)
                          .head(5)["country"].tolist(),
    }
    _log(s, f"[Agent 0] Setup: {len(panel)} cells, watchlist={s['setup']['watchlist']}")
    return s


# --- Agent 1: Data Foundation / diagnostics (real ADF + regression) ---
def agent_diagnostics(s: KairosState) -> KairosState:
    from ..data.loader import load_panel
    from ..core import econometrics as E
    panel_ts = load_panel(sector=s["sector"])
    s["panel_ts"] = panel_ts
    stat = E.stationarity(panel_ts)
    reg = E.production_regression(panel_ts)
    s["diagnostics"] = {
        "stationarity": stat,
        "production_regression": reg,
        "overall_r2": reg["overall"]["r2"],
        "crisis_beta": reg["overall"]["beta_CRISIS"],
        "crisis_p": reg["overall"]["p_CRISIS"],
    }
    _log(s, f"[Agent 1] Diagnostics: R2={reg['overall']['r2']}, "
            f"CRISIS beta={reg['overall']['beta_CRISIS']} (p={reg['overall']['p_CRISIS']})")
    return s


# --- Agent 1.5: Nowcasting engine (real DFM + per-cell adjustment) ---
def agent_nowcasting(s: KairosState) -> KairosState:
    from ..core import nowcasting as N
    from ..core.live_context import get_live
    live = get_live()
    as_of = N._parse_quarter(s.get("quarter"))
    # sector-specific nowcast; one per request, so every step of an answer rests on the same live inputs
    from ..core.provenance import shared
    nc = shared(("nowcast", live, s["sector"], str(as_of)), lambda: N.nowcast(live=live, sector=s["sector"], as_of=as_of))
    s["nowcast_macro"] = nc
    macro_cp = nc["crisis_probability"]

    # per-cell crisis prob: macro factor modulated by concentration, institutions,
    # VoC distance. The projection itself lives in core/twin.py (project_cells)
    # because the digital twin stores exactly this state — keeping one
    # implementation means a twin vintage and a live agent run can never
    # disagree about what a cell's crisis probability is.
    proj = project_cells(s["panel"], macro_cp, s["sector"], s["quarter"])
    s["nowcast"] = {
        "macro_crisis_prob": macro_cp,
        "sources": nc["sources"],
        "as_of_requested": nc.get("as_of_requested"),
        "data_through": nc.get("data_through"),
        "inputs": nc.get("inputs") or [],
        **{k: nc.get(k) or [] for k in ("unavailable_sources", "excluded_sources", "reused_sources")},
        **proj,
    }
    _log(s, f"[Agent 1.5] Nowcast (sources={nc['sources']}, macro CP={macro_cp}) "
            f"alerts: {s['nowcast']['alert_countries']}")
    return s


# --- Agent 1.6: RL data-source attention (SAC) ---
def agent_data_attention_rl(s: KairosState) -> KairosState:
    """Learn a per-month attention distribution over nowcasting.py's leading-
    indicator sources, rewarded for a composite that rises before known
    crises and stays flat in calm months — see rl/attention_env.py. Rolled
    out deterministically over the MOST RECENT window (not a random training
    slice) so the reported weights reflect current conditions.

    Conditioned on the SAME live/offline mode as the rest of this request
    (get_live(), matching agent_nowcasting) rather than always training
    offline: AttentionEnv's offline mode is a tiny synthetic fallback (one
    embedded COVID-shaped dip, 2-3 of 12 sources ever present — see its
    docstring), not real history, so a policy trained on it has never
    actually seen most of the sources or two of the three named crises. A
    live-trained policy sees real distributions the offline one never did,
    so the two get SEPARATE checkpoint files rather than silently
    overwriting/mismatching each other."""
    from ..core.config import CFG
    from ..core.live_context import get_live
    from ..rl.attention_env import AttentionEnv, SOURCES
    from ..rl.sac import SAC

    live = get_live()
    env = AttentionEnv(sector=s["sector"], live=live)
    algo = SAC(env.obs_dim, env.act_dim)
    path = CFG.out_dir / ("sac_data_attention_policy_live.pt" if live
                          else "sac_data_attention_policy.pt")
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        try:
            from ..rl.train_attention import train_sac_attention
            _log(s, f"[Agent 1.6] No policy found — auto-training SAC data-attention "
                    f"(live={live}, one-off)…")
            train_sac_attention(
                episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES_DATA_ATTENTION", "300")),
                sector=s["sector"], live=live)
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    obs = env.reset(start=max(0, env.n_months - env.max_steps))
    final_weights = np.zeros(env.act_dim)
    composite_latest = 0.0
    done = False
    while not done:
        act = algo.act(obs, deterministic=True)
        obs, _rew, done, info = env.step(act)
        final_weights = info["weights"]
        composite_latest = info["composite_z"]
    source_weights = {src: round(float(w), 4) for src, w in zip(SOURCES, final_weights)}

    s["data_attention"] = {
        "trained": trained,
        "source_weights": source_weights,
        "composite_z_latest": round(float(composite_latest), 3),
    }
    _log(s, f"[Agent 1.6] Data-attention {'(trained)' if trained else '(UNTRAINED)'} "
            f"top source: {max(source_weights, key=source_weights.get)}")
    return s


# --- Agent 2: AI model selection (LLM-assisted) ---
def agent_model_selection(s: KairosState) -> KairosState:
    llm = get_llm()
    fallback = {"method": "VAR-LSTM hybrid",
                "reason": "volatile regime + panel structure favors a hybrid"}
    if llm.available:
        diag = s["diagnostics"]
        out = llm.json(
            system="You are an econometric model-selection agent. Pick one forecasting "
                   "method for an EU sector-country panel and justify briefly.",
            user=f"Diagnostics: {diag}. Alerts: {s['nowcast']['alert_countries']}. "
                 'Return {"method": "...", "reason": "..."}.',
            agent="model_selection",
        )
        s["model_choice"] = out or fallback
    else:
        s["model_choice"] = fallback
    _log(s, f"[Agent 2] Model: {s['model_choice']['method']}")
    return s


def _forecast_provenance(s: KairosState, panel_ts, detail: dict, meta: dict) -> dict | None:
    """Record what this forecast rested on. Bookkeeping only: a failure here must never cost the forecast."""
    from ..core import provenance as P
    from ..core.config import CFG
    from ..core.live_context import get_live
    try:
        weights = CFG.out_dir / f"lstm_forecaster_{s['sector']}.pt" if meta.get("model") == "LSTM" else None
        return P.register_forecast(P.forecast_record(s["sector"], s["quarter"], get_live(), panel_ts, s["nowcast"], detail, meta, weights))
    except Exception:  # noqa: BLE001
        from ..core.obs import fields, get_logger
        get_logger("provenance").warning("forecast provenance not recorded", exc_info=True, extra=fields(sector=s.get("sector")))
        return None


# --- Agent 3: Predictive intelligence (LSTM forecaster, AR fallback) ---
def agent_forecast(s: KairosState) -> KairosState:
    import os
    panel_ts = s.get("panel_ts")
    if panel_ts is None:
        from ..data.loader import load_panel
        panel_ts = load_panel(sector=s["sector"]); s["panel_ts"] = panel_ts
    use_lstm = os.getenv("KAIROS_FORECAST", "lstm").lower() == "lstm"
    if use_lstm:
        from ..core.lstm_forecaster import forecast_panel_lstm
        fc = forecast_panel_lstm(panel_ts, nowcast=s["nowcast"], sector=s["sector"])
        meta = fc.pop("_meta", {"model": "LSTM"})
    else:
        from ..core.forecasting import forecast_panel
        fc = forecast_panel(panel_ts, nowcast=s["nowcast"])
        meta = {"model": "AR(p)"}
    s["forecast"] = {"annual_growth": {c: v["adjusted_growth"] for c, v in fc.items()},
                     "detail": fc, "meta": meta}
    s["forecast"]["provenance"] = _forecast_provenance(s, panel_ts, fc, meta)
    cache_note = (" · cached" if meta.get("cached") else " · freshly trained") if "cached" in meta else ""
    rmse_note = f", backtest RMSE={meta['val_rmse']}" if meta.get("val_rmse") is not None else ""
    _log(s, f"[Agent 3] Forecast ({meta.get('model')}, device={meta.get('device','-')}"
            f"{cache_note}{rmse_note}) generated")
    return s


# --- Agent 4: Supply-chain intelligence (real HHI + bullwhip cascade) ---
def agent_supply_chain(s: KairosState) -> KairosState:
    from ..core.supply_chain import supply_chain_analysis
    sc = supply_chain_analysis(s["panel"], s["nowcast"], sector=s["sector"])
    s["supply_chain"] = {
        "by_country": sc["by_country"],
        "risk_score": {c: v["risk_score"] for c, v in sc["by_country"].items()},
        "bottlenecks": sc["bottlenecks"],
        "recent_events": sc["recent_events"],
    }
    _log(s, f"[Agent 4] Supply-chain bottlenecks (HHI+bullwhip): {sc['bottlenecks']}")
    return s


# --- Agent 4.5: RL supply-chain mitigation policy (SAC) ---
def agent_supply_chain_rl(s: KairosState) -> KairosState:
    """Loop the trained per-cell SAC mitigation policy over every country in
    the panel — same 'per-cell loop around a trained single-entity policy'
    pattern agent_real_options/agent_npv use for their own math. crisis_bias
    conditions on the real nowcast, same mapping agent_competitive_rl uses."""
    from ..core.config import CFG
    from ..rl.supply_chain_env import SupplyChainPolicyEnv
    from ..rl.sac import SAC

    probe_env = SupplyChainPolicyEnv()
    algo = SAC(probe_env.obs_dim, probe_env.act_dim)
    path = CFG.out_dir / "sac_supply_chain_policy.pt"
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        try:
            from ..rl.train_supply_chain import train_sac_supply_chain
            _log(s, "[Agent 4.5] No policy found — auto-training SAC supply-chain policy "
                    "(one-off)…")
            train_sac_supply_chain(
                episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES_SUPPLY_CHAIN", "300")))
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    macro_cp = float((s.get("nowcast") or {}).get("macro_crisis_prob", 0.3))
    crisis_bias = float(np.clip(2 * (macro_cp - 0.3), -0.3, 0.3))
    by_country = {}
    for _, row in s["panel"].iterrows():
        c, voc, cpi = row["country"], row["voc"], float(row["CPI"])
        seed = zlib.crc32(f"{s['sector']}{s['quarter']}{c}".encode()) % (2 ** 31)
        env = SupplyChainPolicyEnv(voc=voc, seed=seed, crisis_bias=crisis_bias, cpi=cpi)
        obs = env.reset()
        act = algo.act(obs, deterministic=True)
        _obs2, _rew, _done, info = env.step(act)
        stance = ("DIVERSIFY" if info["diversify"] > 0.6 else
                  "BUFFER" if info["buffer"] > 0.6 else
                  "ACCEPT_RISK" if info["accept_risk"] > 0.6 else "BALANCED")
        by_country[c] = {"diversify": round(float(info["diversify"]), 3),
                         "buffer": round(float(info["buffer"]), 3),
                         "accept_risk": round(float(info["accept_risk"]), 3),
                         "recommended_stance": stance}
    s["supply_chain_rl"] = {"trained": trained, "by_country": by_country}
    _log(s, f"[Agent 4.5] Supply-chain RL policy {'(trained)' if trained else '(UNTRAINED)'} "
            f"computed for {len(by_country)} countries")
    return s


# --- Agent 5: Crisis transmission (real VoC elasticity) ---
def agent_transmission(s: KairosState) -> KairosState:
    from ..core import econometrics as E
    panel_ts = s.get("panel_ts")
    if panel_ts is None:
        from ..data.loader import load_panel
        panel_ts = load_panel(sector=s["sector"]); s["panel_ts"] = panel_ts
    tr = E.transmission_by_voc(panel_ts)
    p = s["panel"]
    amp_map = tr["amplification_vs_MME"]
    s["transmission"] = {
        "crisis_elasticity": tr["crisis_elasticity"],
        "amplification_vs_MME": amp_map,
        "by_country": {c: amp_map.get(s["panel"].loc[s["panel"].country==c,"voc"].iloc[0], 1.0)
                       for c in p["country"]},
    }
    _log(s, f"[Agent 5] Transmission amplification (vs MME): {amp_map}")
    return s
