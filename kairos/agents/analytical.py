"""Analytical agents (0, 1, 1.5, 2, 3, 4, 5).

Each is a plain function: state -> state. They write results under a namespaced
key and append a human-readable line to state['log']. Where an LLM adds value
(narrative reasoning, model choice rationale) we ask Ollama/Qwen but always have
a deterministic fallback so the graph runs without the LLM.
"""
from __future__ import annotations
import zlib
import numpy as np

from ..core.state import KairosState
from ..core.llm import get_llm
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
    nc = N.nowcast(live=live, sector=s["sector"], as_of=as_of)   # sector-specific nowcast
    s["nowcast_macro"] = nc
    macro_cp = nc["crisis_probability"]

    p = s["panel"]
    # zlib.crc32, NOT the builtin hash(): Python randomizes str hashing per
    # process (PYTHONHASHSEED) by default, so the same quarter string used to
    # seed different noise on every process restart — breaking "same question,
    # same quarter -> same numbers" across server restarts or multiple workers.
    # Seed on sector+quarter (not quarter alone) so two sectors nowcast in the
    # same quarter don't get an identical noise vector — see
    # agent_competitive_rl's identical reasoning/fix in decision.py.
    rng = np.random.default_rng(zlib.crc32(f"{s['sector']}{s['quarter']}".encode()))
    conc = p["tier1_concentration"].to_numpy()
    cpi = p["CPI"].to_numpy() / 100
    vdi = p["VDI"].to_numpy()
    vdi_n = (vdi - vdi.min()) / (vdi.max() - vdi.min() + 1e-9)
    # per-cell crisis prob: macro factor modulated by concentration, institutions, VoC distance
    crisis_prob = np.clip(
        0.5 * macro_cp + 0.3 * conc - 0.2 * cpi + 0.2 * vdi_n
        + rng.normal(0, 0.03, len(p)), 0, 1)
    nowcast_growth = np.clip(0.02 - 0.10 * crisis_prob + rng.normal(0, 0.01, len(p)), -0.2, 0.1)
    s["nowcast"] = {
        "macro_crisis_prob": macro_cp,
        "sources": nc["sources"],
        "as_of_requested": nc.get("as_of_requested"),
        "data_through": nc.get("data_through"),
        "crisis_prob": dict(zip(p["country"], crisis_prob.round(3))),
        "nowcast_growth": dict(zip(p["country"], nowcast_growth.round(4))),
        "alert_countries": p["country"][crisis_prob > 0.55].tolist(),
    }
    _log(s, f"[Agent 1.5] Nowcast (sources={nc['sources']}, macro CP={macro_cp}) "
            f"alerts: {s['nowcast']['alert_countries']}")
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
    cache_note = (" · cached" if meta.get("cached") else " · freshly trained") if "cached" in meta else ""
    rmse_note = f", backtest RMSE={meta['val_rmse']}" if meta.get("val_rmse") is not None else ""
    _log(s, f"[Agent 3] Forecast ({meta.get('model')}, device={meta.get('device','-')}"
            f"{cache_note}{rmse_note}) generated")
    return s


# --- Agent 4: Supply-chain intelligence (real HHI + bullwhip cascade) ---
def agent_supply_chain(s: KairosState) -> KairosState:
    from ..core.supply_chain import supply_chain_analysis
    sc = supply_chain_analysis(s["panel"], s["nowcast"])
    s["supply_chain"] = {
        "by_country": sc["by_country"],
        "risk_score": {c: v["risk_score"] for c, v in sc["by_country"].items()},
        "bottlenecks": sc["bottlenecks"],
    }
    _log(s, f"[Agent 4] Supply-chain bottlenecks (HHI+bullwhip): {sc['bottlenecks']}")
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
