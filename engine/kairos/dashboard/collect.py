"""Collect a full decision cycle into one structured dict for dashboards/exports."""
from __future__ import annotations
import numpy as np
import pandas as pd

from ..core.graph import run_orchestration
from ..core.state import current_quarter


def collect(sector: str = "M", quarter: str | None = None) -> dict:
    # quarter's default must be resolved per-call, not baked in at import
    # time as a function-default expression would (current_quarter() would
    # then freeze at whatever quarter the process started in — see api.py's
    # default_factory=current_quarter for the same fix applied there).
    quarter = quarter or current_quarter()
    s = run_orchestration(sector, quarter)
    panel = s["panel"]

    fc_detail = s.get("forecast", {}).get("detail", {})
    cells = []
    for _, r in panel.iterrows():
        c = r["country"]
        cells.append({
            "country": c,
            "voc": r["voc"],
            "crisis_prob": s["nowcast"]["crisis_prob"].get(c),
            "growth": s["forecast"]["annual_growth"].get(c),
            "growth_interval_80": fc_detail.get(c, {}).get("interval_80"),
            "sc_risk": s["supply_chain"]["risk_score"].get(c),
            "hhi": s["supply_chain"]["by_country"].get(c, {}).get("hhi"),
            "static_npv": s["npv"].get(c, {}).get("static_npv"),
            "expanded_npv": s["npv"].get(c, {}).get("expanded_npv"),
            "option_premium_pct": s["npv"].get(c, {}).get("option_premium_pct"),
            "wacc": s["npv"].get(c, {}).get("wacc"),
        })

    return {
        "sector": sector,
        "quarter": quarter,
        "recommendation": s.get("recommendation", {}),
        "cells": cells,
        "diagnostics": {
            "overall_r2": s["diagnostics"].get("overall_r2"),
            "crisis_beta": s["diagnostics"].get("crisis_beta"),
            "crisis_p": s["diagnostics"].get("crisis_p"),
            "production_regression": s["diagnostics"].get("production_regression"),
        },
        "transmission": s.get("transmission", {}),
        "supply_chain_bottlenecks": s.get("supply_chain", {}).get("bottlenecks", []),
        "supply_chain_recent_events": s.get("supply_chain", {}).get("recent_events", []),
        "nowcast_macro": s.get("nowcast_macro", {}),
        "game_theory": s.get("game_theory", {}),
        "competitive_rl": s.get("competitive_rl", {}),
        "xai": s.get("xai", {}),
        "model_choice": s.get("model_choice", {}),
        "critic": s.get("critic", {}),
        "forecast_meta": s.get("forecast", {}).get("meta", {}),
        "log": s.get("log", []),
    }
