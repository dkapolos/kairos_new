"""The shared state object that flows through the agent graph.

LangGraph passes a dict-like state between nodes; we use a TypedDict so each
agent reads what it needs and writes its results back under a namespaced key.
"""
from __future__ import annotations
from typing import Any, TypedDict
import pandas as pd


class KairosState(TypedDict, total=False):
    # --- inputs ---
    sector: str                 # e.g. "M" (KIBS)
    quarter: str                # e.g. "2022Q1"
    ceo_posture: dict[str, float]  # risk_appetite, time_horizon, stakeholder

    # --- data layer ---
    panel: Any                  # pd.DataFrame of cells (country x sector x year)
    cells: list[dict[str, Any]] # per sector-country cell with features

    # --- agent outputs (namespaced) ---
    setup: dict[str, Any]           # Agent 0
    diagnostics: dict[str, Any]     # Agent 1
    nowcast: dict[str, Any]         # Agent 1.5
    model_choice: dict[str, Any]    # Agent 2
    forecast: dict[str, Any]        # Agent 3
    supply_chain: dict[str, Any]    # Agent 4
    transmission: dict[str, Any]    # Agent 5
    real_options: dict[str, Any]    # Agent 8
    game_theory: dict[str, Any]     # Agent 9 (static Nash)
    competitive_rl: dict[str, Any]  # Agent 9.5 (MADDPG)
    npv: dict[str, Any]             # Agent 10
    xai: dict[str, Any]             # Agent 7.5/7.6

    # --- final ---
    recommendation: dict[str, Any]  # Agent 11 (executive output)
    log: list[str]                  # human-readable trace


def new_state(sector: str, quarter: str,
              ceo_posture: dict[str, float] | None = None) -> KairosState:
    return KairosState(
        sector=sector,
        quarter=quarter,
        ceo_posture=ceo_posture or {"risk_appetite": 0.4, "time_horizon": 0.6,
                                    "stakeholder": 0.5},
        log=[],
    )
