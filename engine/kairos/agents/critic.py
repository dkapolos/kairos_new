"""LLM 'critic' nodes: independently review another agent's decision and flag
whether it looks sound. This is what turns LangSmith visibility (see
kairos/core/llm.py) into an actual correctness check rather than just a log —
each critic call is tagged separately so it shows up right next to the
decision it's reviewing. Same deterministic-fallback discipline as every other
agent: if the LLM is off, we say so instead of guessing.
"""
from __future__ import annotations
from typing import Any

from ..core.state import KairosState
from ..core.llm import get_llm


def _log(s: KairosState, msg: str):
    s.setdefault("log", []).append(msg)


def _fallback(reason: str) -> dict[str, Any]:
    return {"verdict": "not_evaluated", "reasoning": reason}


def _verdict(out: dict[str, Any] | None) -> dict[str, Any]:
    if out and out.get("verdict") in {"sound", "questionable"} and out.get("reasoning"):
        return {"verdict": out["verdict"], "reasoning": out["reasoning"]}
    return _fallback("LLM returned no usable verdict.")


# --- Critic for Agent 2 (model selection) ---
def agent_model_selection_critic(s: KairosState) -> KairosState:
    llm = get_llm()
    choice = s.get("model_choice", {})
    diag = s.get("diagnostics", {})
    if llm.available:
        out = llm.json(
            system="You are an independent reviewer auditing an econometric "
                   "model-selection decision for an EU sector-country panel. "
                   "Judge ONLY whether the chosen method is a reasonable fit for "
                   "the diagnostics given. Be skeptical, not agreeable — if the "
                   "reasoning doesn't follow from the diagnostics, say so.",
            user=f"Diagnostics: {diag}. Chosen method: {choice.get('method')}. "
                 f"Stated reason: {choice.get('reason')}. "
                 'Return {"verdict": "sound"|"questionable", "reasoning": "<one sentence>"}.',
            agent="critic:model_selection",
        )
        verdict = _verdict(out)
    else:
        verdict = _fallback("LLM unavailable — automatic review skipped.")
    s.setdefault("critic", {})["model_selection"] = verdict
    _log(s, f"[Critic] Model-selection review: {verdict['verdict']} — {verdict['reasoning']}")
    return s


# --- Critic for Agent 11 (executive narrative) ---
def agent_output_critic(s: KairosState) -> KairosState:
    llm = get_llm()
    rec = s.get("recommendation", {})
    if llm.available:
        out = llm.json(
            system="You are an independent reviewer auditing an executive "
                   "narrative written by another AI agent for a CEO briefing. "
                   "Check it only uses the numbers provided, doesn't invent user "
                   "preferences or a risk profile, doesn't use false urgency "
                   "('immediately', 'must'), and is consistent with the "
                   "underlying data. Be skeptical, not agreeable.",
            user=f"Underlying numbers: {rec}. Narrative to review: "
                 f"{rec.get('narrative')}. "
                 'Return {"verdict": "sound"|"questionable", "reasoning": "<one sentence>"}.',
            agent="critic:output_narrative",
        )
        verdict = _verdict(out)
    else:
        verdict = _fallback("LLM unavailable — automatic review skipped.")
    s.setdefault("critic", {})["output_narrative"] = verdict
    _log(s, f"[Critic] Narrative review: {verdict['verdict']} — {verdict['reasoning']}")
    return s


# --- Critic for the chat router's skill choice (not a graph node — called
# directly from router.answer(), since routing happens before any graph runs) ---
def critique_skill_choice(question: str, decision: dict[str, Any],
                          skill_title: str = "", skill_description: str = "") -> dict[str, Any]:
    llm = get_llm()
    if not llm.available:
        return _fallback("LLM unavailable — automatic review skipped.")
    out = llm.json(
        system="You are an independent reviewer auditing which analysis skill a "
               "router chose to answer a user's question. Judge ONLY whether the "
               "chosen skill actually answers what was asked, based on what the "
               "skill actually DOES (its title/description below) — not on what "
               "its internal id name might suggest in isolation. Be skeptical.",
        user=f'User question: "{question}". Chosen skill: {decision.get("skill_id")} '
             f'— "{skill_title}": {skill_description}. '
             f'Stated rationale: {decision.get("rationale")}. '
             'Return {"verdict": "sound"|"questionable", "reasoning": "<one sentence>"}.',
        agent="critic:router",
    )
    return _verdict(out)
