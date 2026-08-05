"""Agent 9.5 (MADDPG inference), 10 (NPV), 7.5/7.6 (XAI), 11 (Executive output)."""
from __future__ import annotations
import os
import zlib
import numpy as np

from ..core.state import KairosState
from ..core.config import CFG
from ..core.llm import get_llm
from ..rl.market_env import MarketEnv
from ..rl.maddpg import MADDPG


def _log(s, m): s.setdefault("log", []).append(m)


# --- Agent 9.5: Multi-Agent Competitive RL inference ---
def agent_competitive_rl(s: KairosState) -> KairosState:
    """Roll out the trained MADDPG policy under the current crisis regime to
    predict the competitive equilibrium. Falls back to 'untrained' note if no
    policy file exists yet.

    crisis_bias conditions the simulated market on the REAL live nowcast for
    this sector/quarter (via macro_crisis_prob), and the env seed is derived
    from sector+quarter — previously both were hardcoded (bias=0, seed=7),
    so this agent returned an IDENTICAL recommendation for every sector,
    country and quarter regardless of the actual question asked."""
    macro_cp = float((s.get("nowcast") or {}).get("macro_crisis_prob", 0.3))
    crisis_bias = float(np.clip(2 * (macro_cp - 0.3), -0.3, 0.3))
    # zlib.crc32, not the builtin hash(): reproducible across process
    # restarts/workers (see agent_nowcasting's identical reasoning).
    seed = zlib.crc32(f"{s['sector']}{s['quarter']}".encode()) % (2 ** 31)
    env = MarketEnv(n_agents=3, seed=seed, crisis_bias=crisis_bias)
    algo = MADDPG(3, env.obs_dim, env.act_dim)
    path = CFG.out_dir / "maddpg_policy.pt"
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        # First-use auto-training: a short run so a non-technical user never hits
        # an UNTRAINED policy. A full run via `train-maddpg` is still better.
        try:
            from ..rl.train import train_maddpg
            _log(s, "[Agent 9.5] No policy found — auto-training MADDPG (one-off, ~2-3 min)…")
            train_maddpg(episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES", "1200")),
                         n_agents=3)
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    obs = env.reset()
    traj = []
    done = False
    while not done:
        act = algo.act(obs, noise=0.0)
        obs, rew, done, info = env.step(act)
        traj.append({"crisis": round(info["crisis"], 3),
                     "kairos_reward": round(float(rew[0]), 3),
                     "shares": [round(float(x), 3) for x in info["share"]],
                     "kairos_action": [round(float(x), 3) for x in act[0]]})
    total = float(np.sum([t["kairos_reward"] for t in traj]))
    # map the learned KAIROS action at peak crisis to a strategic label
    peak = max(traj, key=lambda t: t["crisis"])
    label = ("REDUCE + contingency" if peak["kairos_reward"] >= 0 else "DEFENSIVE EXIT")
    # decode the raw [-1,1] action at peak crisis into the same economic
    # quantities MarketEnv.step() uses internally, so the recommendation
    # carries real numbers instead of only a 2-way label.
    a0, a1, a2 = peak["kairos_action"]
    peak_actions = {"price_index": round(1.0 + 0.5 * a0, 3),
                    "output_index": round(0.5 + 0.5 * (a1 + 1), 3),
                    "rnd_investment": round((a2 + 1) / 2, 3)}
    s["competitive_rl"] = {
        "trained": trained,
        "kairos_total_reward": round(total, 3),
        "peak_crisis": peak["crisis"],
        "crisis_bias_applied": round(crisis_bias, 3),
        "recommended_competitive_stance": label,
        "peak_actions": peak_actions,
        "trajectory_len": len(traj),
    }
    _log(s, f"[Agent 9.5] MADDPG {'(trained)' if trained else '(UNTRAINED — run train-maddpg)'}"
            f" (crisis_bias={crisis_bias:+.2f} from nowcast) → stance: {label}, "
            f"total reward {total:.2f}")
    return s


# --- Agent 10: NPV quantifier (real DCF with risk-adjusted WACC) ---
def agent_npv(s: KairosState) -> KairosState:
    from ..core.npv import npv_panel
    out = npv_panel(s["panel"], s["forecast"].get("detail", {}),
                    s["nowcast"], s["supply_chain"], s["real_options"])
    s["npv"] = out
    _log(s, "[Agent 10] DCF NPV (risk-adjusted WACC + terminal value) computed")
    return s


# --- Agent 7.5/7.6: XAI (real surrogate model + SHAP/permutation) ---
def agent_xai(s: KairosState) -> KairosState:
    from ..core.xai import explain
    ex = explain(s["panel"], s["nowcast"], s["supply_chain"],
                 s["forecast"].get("detail", {}), s["npv"])
    cf = ex.get("counterfactual")
    # counterfactual is now about the best NON-top-quartile cell, not top_cell
    # itself (see xai.py) — top_cell is already the max, so a counterfactual
    # about it was structurally always trivial ("no change needed").
    if not cf:
        cf_text = "Every cell is already top-quartile (panel too small to compare)."
    elif "note" in cf:
        cf_text = f"{cf['cell']}: {cf['note']}."
    else:
        cf_text = (f"If {cf['feature']} moved from {cf['from']} to {cf['to']} "
                   f"(Δ={cf['abs_change']}), {cf['cell']} would enter the top quartile.")
    s["xai"] = {"top_cell": ex["top_cell"], "attribution": ex["attribution"],
                "attribution_method": ex["attribution_method"],
                "surrogate_r2_insample": ex["surrogate_r2_insample"],
                "surrogate_r2_cv": ex["surrogate_r2_cv"], "cv_method": ex["cv_method"],
                "top_drivers": ex["top_drivers"],
                "counterfactual": cf_text}
    _log(s, f"[Agent 7.5/7.6] XAI ({ex['attribution_method']}, "
            f"R² in-sample={ex['surrogate_r2_insample']}, CV={ex['surrogate_r2_cv']}) "
            f"for {ex['top_cell']}; drivers={ex['top_drivers']}")
    return s


# --- Agent 11: Executive output (LLM narrative + structured recommendation) ---
def agent_output(s: KairosState) -> KairosState:
    best = s["xai"]["top_cell"]
    rec = {
        "decision_cell": best,
        "competitive_stance": s["competitive_rl"]["recommended_competitive_stance"],
        "expanded_npv": s["npv"][best]["expanded_npv"],
        "option_premium_pct": s["npv"][best]["option_premium_pct"],
        "crisis_prob": s["nowcast"]["crisis_prob"][best],
        "supply_chain_risk": s["supply_chain"]["risk_score"][best],
        "nash": s["game_theory"]["nash_equilibria"],
        "counterfactual": s["xai"]["counterfactual"],
    }

    llm = get_llm()
    if llm.available:
        narrative = llm.chat(
            system="You are KAIROS, a strategic decision-support system briefing a CEO. "
                   "Write a 4-6 sentence executive narrative about the FOCUS CELL only. "
                   "Honesty rules: (1) NEVER claim the user stated preferences or a risk "
                   "profile — the posture numbers are system defaults unless the user set "
                   "them; (2) no false urgency ('immediately', 'must'); frame as a "
                   "recommendation with reasoning, not an order; (3) note this is one "
                   "focus cell — the per-country table covers alternatives; (4) use only "
                   "the numbers given. No markdown headers.",
            user=f"Focus-cell recommendation data: {rec}. "
                 f"System default posture parameters (NOT user-stated): {s['ceo_posture']}.",
            temperature=0.3,
            agent="output_narrative",
        )
        rec["narrative"] = narrative.strip() or _fallback_narrative(rec)
    else:
        rec["narrative"] = _fallback_narrative(rec)

    s["recommendation"] = rec
    _log(s, f"[Agent 11] Executive recommendation ready for cell {best}")
    return s


def _fallback_narrative(rec: dict) -> str:
    return (f"For sector cell {rec['decision_cell']}, KAIROS recommends a "
            f"'{rec['competitive_stance']}' stance. Expanded NPV is "
            f"{rec['expanded_npv']} with a {rec['option_premium_pct']}% option premium "
            f"over the static case. Crisis probability is {rec['crisis_prob']} and "
            f"supply-chain risk {rec['supply_chain_risk']}/100. {rec['counterfactual']}")
