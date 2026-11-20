"""The shared state object that flows through the agent graph.

LangGraph passes a dict-like state between nodes; we use a TypedDict so each
agent reads what it needs and writes its results back under a namespaced key.
"""
from __future__ import annotations
from typing import Any, TypedDict
import pandas as pd


def current_quarter() -> str:
    """"2026Q3"-style label for right now. The single shared source of truth
    for every "quarter" default across the CLI/API/dashboards/frontend — see
    nowcasting.py's as_of truncation for why this matters: once a "quarter"
    actually selects which data to use (rather than being decorative), a
    stale hardcoded default would silently return old data instead of the
    latest for every caller that doesn't set one explicitly."""
    now = pd.Timestamp.now()
    return f"{now.year}Q{(now.month - 1) // 3 + 1}"


class KairosState(TypedDict, total=False):
    # --- inputs ---
    sector: str                 # e.g. "M" (KIBS), or an EU KLEMS sub-sector band ("C10-C12")
    quarter: str                # e.g. "2022Q1"
    ceo_posture: dict[str, float]  # risk_appetite, time_horizon, stakeholder
    home_country: str | None       # ISO3 of the user's existing operation (None = greenfield question)
    question_mode: str | None      # "stay_vs_foreign" | "expand_abroad" (None when no home country)
    option_evaluation: dict[str, Any]  # home_base.evaluate(): STAY vs EXPAND ranking, RCA sensitivity
    rca_nace_class: str | None  # optional FINER product-level SBS code than `sector` for
                                # agent_xai's comparative-advantage read (router.extract_rca_hint)

    # --- data layer ---
    panel: Any                  # pd.DataFrame of cells (country x sector x year)
    panel_ts: Any                # pd.DataFrame time-series panel (country x year), set by
                                 # agent_diagnostics/agent_forecast/agent_transmission.
                                 # MUST be declared here: LangGraph's compiled StateGraph
                                 # (graph.py) only carries keys present in this TypedDict
                                 # schema between nodes — any key an agent writes that isn't
                                 # declared is silently dropped when run through
                                 # run_orchestration(), even though it survives fine through
                                 # the router's manual run_skill() loop (router.py), which
                                 # doesn't do schema-based state merging. This bit us for
                                 # real: panel_ts and nowcast_macro were both being written
                                 # but silently lost on the graph path only.
    cells: list[dict[str, Any]] # per sector-country cell with features

    # --- agent outputs (namespaced) ---
    setup: dict[str, Any]           # Agent 0
    diagnostics: dict[str, Any]     # Agent 1
    nowcast_macro: dict[str, Any]   # Agent 1.5 (macro-level nowcast, set by agent_nowcasting
                                    # before per-cell adjustment — see note on panel_ts above)
    nowcast: dict[str, Any]         # Agent 1.5
    data_attention: dict[str, Any]  # Agent 1.6 (RL data-source attention, SAC)
    model_choice: dict[str, Any]    # Agent 2
    forecast: dict[str, Any]        # Agent 3
    portfolio_rl: dict[str, Any]    # Agent 3.5 (RL portfolio/allocation optimizer, PPO)
    supply_chain: dict[str, Any]    # Agent 4
    supply_chain_rl: dict[str, Any] # Agent 4.5 (RL supply-chain mitigation policy, SAC)
    transmission: dict[str, Any]    # Agent 5
    real_options: dict[str, Any]    # Agent 8
    option_exercise_rl: dict[str, Any]  # Agent 8.5 (RL optimal-stopping exercise policy, DQN)
    game_theory: dict[str, Any]     # Agent 9 (static Nash)
    competitive_rl: dict[str, Any]  # Agent 9.5 (MADDPG)
    npv: dict[str, Any]             # Agent 10
    risk_ranking: Any               # Agent 10: DataFrame, gate + CE_NPV rank (core/risk_scoring.py)
    npv_check: dict[str, Any]       # Agent 10: cross-country NPV unit/scale consistency check
    sensitivity: dict[str, Any]     # Agent 10: posture sweep, switchover point, robustness verdict
    xai: dict[str, Any]             # Agent 7.5/7.6
    comparative_advantage: dict[str, float] | None  # {country: RCA} for this sector, Agent 7.5/7.6
    business_demography: dict[str, dict] | None  # {country: {birth/death rate}}, Agent 7.5/7.6
    explanation_policy: dict[str, Any]  # Agent 7.6 (RL explanation-element selection, DQN)
    critic: dict[str, Any]          # independent LLM review of key agent decisions

    # --- final ---
    recommendation: dict[str, Any]  # Agent 11 (executive output)
    log: list[str]                  # human-readable trace


def new_state(sector: str, quarter: str,
              ceo_posture: dict[str, float] | None = None,
              home_country: str | None = None,
              question_mode: str | None = None) -> KairosState:
    return KairosState(
        sector=sector,
        quarter=quarter,
        home_country=home_country,
        question_mode=question_mode,
        ceo_posture=ceo_posture or {"risk_appetite": 0.4, "time_horizon": 0.6,
                                    "stakeholder": 0.5},
        log=[],
    )
