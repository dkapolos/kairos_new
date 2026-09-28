"""Evaluation harness for the SAC supply-chain mitigation policy (Agent 4.5)."""
from __future__ import annotations
import numpy as np
from ..core.config import CFG
from .supply_chain_env import SupplyChainPolicyEnv
from .sac import SAC


def _rollout(policy_fn, env: SupplyChainPolicyEnv) -> float:
    obs = env.reset()
    total = 0.0
    done = False
    while not done:
        act = policy_fn(obs)
        obs, rew, done, _info = env.step(act)
        total += rew
    return float(total)


def evaluate_supply_chain(episodes: int = 100, seed0: int = 1000) -> dict:
    env0 = SupplyChainPolicyEnv(voc="MME", seed=0)
    algo = SAC(env0.obs_dim, env0.act_dim)
    path = CFG.out_dir / "sac_supply_chain_policy.pt"
    trained = path.exists()
    if trained:
        algo.load(path)

    def pol_sac(obs):
        return algo.act(obs, deterministic=True)

    def pol_always_diversify(obs):
        return np.array([1.0, 0.0, -1.0], dtype=np.float32)   # diversify=1, buffer=0.5, accept=0

    def pol_always_accept_risk(obs):
        return np.array([-1.0, -1.0, 1.0], dtype=np.float32)  # cheapest: do nothing

    def pol_static_moderate(obs):
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)   # diversify=0.5, buffer=0.5, accept=0

    def pol_random(obs):
        return np.random.uniform(-1, 1, size=3).astype(np.float32)

    policies = {"sac_supply_chain": pol_sac, "always_diversify": pol_always_diversify,
                "always_accept_risk": pol_always_accept_risk,
                "static_moderate_buffer": pol_static_moderate, "random": pol_random}
    vocs = ["CME", "MME", "DME"]
    results = {}
    for name, fn in policies.items():
        rs = []
        for k in range(episodes):
            env = SupplyChainPolicyEnv(voc=vocs[k % len(vocs)], seed=seed0 + k)
            rs.append(_rollout(fn, env))
        rs = np.array(rs)
        results[name] = {"mean": round(float(rs.mean()), 4),
                         "se": round(float(rs.std() / np.sqrt(len(rs))), 4)}
    best_base = max((k for k in results if k != "sac_supply_chain"),
                    key=lambda k: results[k]["mean"])
    m, b = results["sac_supply_chain"]["mean"], results[best_base]["mean"]
    edge = (m - b) / (abs(b) + 1e-9)
    sig = abs(m - b) > 2 * (results["sac_supply_chain"]["se"] + results[best_base]["se"])

    return {"episodes": episodes, "paired_seeds": True, "trained_policy": trained,
            "returns": results, "best_baseline": best_base,
            "sac_supply_chain_edge_vs_best_baseline_pct": round(100 * edge, 1),
            "statistically_clear": bool(sig),
            "verdict": (f"SAC supply-chain policy beats {best_base} by {100*edge:.0f}% "
                        f"({'clear at ~2SE' if sig else 'within noise'})"
                        if m > b else
                        f"SAC supply-chain policy does NOT beat {best_base} — retrain or "
                        "revisit reward")}
