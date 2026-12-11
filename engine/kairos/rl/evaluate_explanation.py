"""Evaluation harness for the DQN explanation-element policy (Agent 7.6)."""
from __future__ import annotations
import numpy as np
from ..core.config import CFG
from .explanation_env import ExplanationEnv, N_ELEMENTS
from .dqn import DQN

_ALL = (1 << N_ELEMENTS) - 1
_SHAP_PLUS_CF = 0b00011  # bits 0 (shap_top_feature) + 1 (counterfactual)


def evaluate_explanation(episodes: int = 200, seed0: int = 1000) -> dict:
    env0 = ExplanationEnv(seed=0)
    algo = DQN(env0.obs_dim, env0.n_actions)
    path = CFG.out_dir / "dqn_explanation_policy.pt"
    trained = path.exists()
    if trained:
        algo.load(path)

    def act_dqn(env):
        return algo.act(env._obs(), eps=0.0)

    def act_always_all(env):
        return _ALL

    def act_top2_by_value(env):
        values = env._element_values()
        top2 = np.argsort(values)[-2:]
        return int(sum(1 << i for i in top2))

    def act_random_subset(env):
        return int(np.random.randint(0, env.n_actions))

    def act_fixed_shap_cf(env):
        return _SHAP_PLUS_CF

    policies = {"dqn_explanation": act_dqn, "always_all": act_always_all,
                "always_top2_by_attribution": act_top2_by_value,
                "random_subset": act_random_subset,
                "fixed_shap_plus_counterfactual": act_fixed_shap_cf}
    results = {}
    for name, fn in policies.items():
        rs = []
        for k in range(episodes):
            env = ExplanationEnv(seed=seed0 + k)
            _obs, rew, _done, _info = env.step(fn(env))
            rs.append(rew)
        rs = np.array(rs)
        results[name] = {"mean": round(float(rs.mean()), 4),
                         "se": round(float(rs.std() / np.sqrt(len(rs))), 4)}
    best_base = max((k for k in results if k != "dqn_explanation"),
                    key=lambda k: results[k]["mean"])
    m, b = results["dqn_explanation"]["mean"], results[best_base]["mean"]
    edge = (m - b) / (abs(b) + 1e-9)
    sig = abs(m - b) > 2 * (results["dqn_explanation"]["se"] + results[best_base]["se"])

    return {"episodes": episodes, "paired_seeds": True, "trained_policy": trained,
            "returns": results, "best_baseline": best_base,
            "dqn_explanation_edge_vs_best_baseline_pct": round(100 * edge, 1),
            "statistically_clear": bool(sig),
            "verdict": (f"DQN explanation policy beats {best_base} by {100*edge:.0f}% "
                        f"({'clear at ~2SE' if sig else 'within noise'})"
                        if m > b else
                        f"DQN explanation policy does NOT beat {best_base} — retrain or "
                        "revisit reward")}
