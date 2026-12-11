"""LangGraph orchestration of the agent network.

Builds a StateGraph wiring the agents in dependency order. If langgraph is not
installed for any reason, a simple sequential fallback runs the same nodes so the
project still works.
"""
from __future__ import annotations
from .state import KairosState, new_state

from ..agents.analytical import (
    agent_setup, agent_diagnostics, agent_nowcasting, agent_data_attention_rl,
    agent_model_selection, agent_forecast, agent_supply_chain, agent_supply_chain_rl,
    agent_transmission,
)
from ..agents.strategy import agent_real_options, agent_option_exercise_rl, agent_game_theory
from ..agents.decision import (
    agent_portfolio_rl, agent_competitive_rl, agent_npv, agent_xai,
    agent_explanation_rl, agent_output,
)
from ..agents.critic import agent_model_selection_critic, agent_output_critic

# ordered pipeline (node name -> function). The two "*_critic" nodes are
# independent LLM reviews of the decision made by the node right before them
# (see kairos/agents/critic.py) — they don't change state other agents read,
# they just annotate state["critic"] so a bad LLM call is flagged, not just run.
#
# RL agent placement is dependency-driven, not just "near its domain agent":
#   - data_attention_rl (1.6) sits right after nowcasting, which is the data
#     it annotates.
#   - supply_chain_rl (4.5) and portfolio_rl (3.5) both need supply_chain's
#     output (risk_score feeds both the mitigation-policy obs and the
#     portfolio-env risk penalty), so both sit after it.
#   - option_exercise_rl (8.5) needs real_options' per-cell S0/sigma.
#   - explanation_policy (7.6) needs xai's attribution/counterfactual to
#     exist (runs AFTER xai) but must decide what to narrate BEFORE the
#     narrative is written (runs BEFORE output) — "choosing what to explain"
#     depends on there being something to choose from.
PIPELINE = [
    ("setup", agent_setup),
    ("diagnostics", agent_diagnostics),
    ("nowcasting", agent_nowcasting),
    ("data_attention_rl", agent_data_attention_rl),
    ("model_selection", agent_model_selection),
    ("model_selection_critic", agent_model_selection_critic),
    ("forecast", agent_forecast),
    ("supply_chain", agent_supply_chain),
    ("supply_chain_rl", agent_supply_chain_rl),
    ("portfolio_rl", agent_portfolio_rl),
    ("transmission", agent_transmission),
    ("real_options", agent_real_options),
    ("option_exercise_rl", agent_option_exercise_rl),
    ("game_theory", agent_game_theory),
    ("competitive_rl", agent_competitive_rl),
    ("npv", agent_npv),
    ("xai", agent_xai),
    ("explanation_policy", agent_explanation_rl),
    ("output", agent_output),
    ("output_critic", agent_output_critic),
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
