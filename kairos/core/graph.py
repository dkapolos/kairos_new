"""LangGraph orchestration of the agent network.

Builds a StateGraph wiring the agents in dependency order. If langgraph is not
installed for any reason, a simple sequential fallback runs the same nodes so the
project still works.
"""
from __future__ import annotations
from .state import KairosState, new_state

from ..agents.analytical import (
    agent_setup, agent_diagnostics, agent_nowcasting,
    agent_model_selection, agent_forecast, agent_supply_chain, agent_transmission,
)
from ..agents.strategy import agent_real_options, agent_game_theory
from ..agents.decision import (
    agent_competitive_rl, agent_npv, agent_xai, agent_output,
)

# ordered pipeline (node name -> function)
PIPELINE = [
    ("setup", agent_setup),
    ("diagnostics", agent_diagnostics),
    ("nowcasting", agent_nowcasting),
    ("model_selection", agent_model_selection),
    ("forecast", agent_forecast),
    ("supply_chain", agent_supply_chain),
    ("transmission", agent_transmission),
    ("real_options", agent_real_options),
    ("game_theory", agent_game_theory),
    ("competitive_rl", agent_competitive_rl),
    ("npv", agent_npv),
    ("xai", agent_xai),
    ("output", agent_output),
]


def build_graph():
    """Return a compiled LangGraph app, or None to signal fallback mode."""
    try:
        from langgraph.graph import StateGraph, END
    except Exception:
        return None
    g = StateGraph(KairosState)
    for name, fn in PIPELINE:
        g.add_node(name, fn)
    g.set_entry_point(PIPELINE[0][0])
    for (a, _), (b, _) in zip(PIPELINE, PIPELINE[1:]):
        g.add_edge(a, b)
    g.add_edge(PIPELINE[-1][0], END)
    return g.compile()


def run_orchestration(sector: str, quarter: str,
                      ceo_posture: dict | None = None) -> KairosState:
    state = new_state(sector, quarter, ceo_posture)
    app = build_graph()
    if app is not None:
        return app.invoke(state)
    # fallback: run sequentially
    for _, fn in PIPELINE:
        state = fn(state)
    return state
