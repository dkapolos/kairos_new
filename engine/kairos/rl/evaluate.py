"""RL evaluation harness — is the trained MADDPG actually better than baselines?

Paired evaluation: every policy (trained MADDPG, random, static-aggressive,
static-neutral) plays the SAME sequence of environment seeds, so differences are
policy, not luck. Reports mean return ± SE per policy, the improvement of MADDPG
over the best baseline, and the learning-curve gain (first vs last 20 episodes).
This is what makes the RL component defensible: a number, not a claim.
"""
from __future__ import annotations
import json
import numpy as np
from ..core.config import CFG
from .market_env import MarketEnv
from .maddpg import MADDPG


def _rollout(policy_fn, n_agents: int, seed: int) -> float:
    env = MarketEnv(n_agents=n_agents, seed=seed)
    obs = env.reset()
    total = np.zeros(n_agents)
    done = False
    while not done:
        act = policy_fn(obs)
        obs, rew, done, _ = env.step(act)
        total += rew
    return float(total.mean())          # average agent return for the episode


def rl_evaluation(episodes: int = 200, n_agents: int = 3, seed0: int = 1000) -> dict:
    env0 = MarketEnv(n_agents=n_agents, seed=0)
    algo = MADDPG(n_agents, env0.obs_dim, env0.act_dim)
    path = CFG.out_dir / "maddpg_policy.pt"
    trained = path.exists()
    if trained:
        algo.load(path)

    def pol_maddpg(obs):
        return algo.act(obs, noise=0.0)

    def pol_random(obs):
        return np.random.uniform(-1, 1, size=(n_agents, env0.act_dim))

    def pol_aggressive(obs):                 # undercut price, flood output
        a = np.zeros((n_agents, env0.act_dim)); a[:, 0] = -0.5; a[:, 1] = 0.8
        return a

    def pol_neutral(obs):                    # mid price, mid output
        return np.zeros((n_agents, env0.act_dim))

    policies = {"maddpg": pol_maddpg, "random": pol_random,
                "static_aggressive": pol_aggressive, "static_neutral": pol_neutral}
    seeds = [seed0 + k for k in range(episodes)]
    results = {}
    for name, fn in policies.items():
        rs = np.array([_rollout(fn, n_agents, sd) for sd in seeds])
        results[name] = {"mean": round(float(rs.mean()), 3),
                         "se": round(float(rs.std() / np.sqrt(len(rs))), 3)}
    best_base = max((k for k in results if k != "maddpg"),
                    key=lambda k: results[k]["mean"])
    m, b = results["maddpg"]["mean"], results[best_base]["mean"]
    edge = (m - b) / (abs(b) + 1e-9)
    sig = abs(m - b) > 2 * (results["maddpg"]["se"] + results[best_base]["se"])

    # learning curve, if training history exists
    curve = {}
    cpath = CFG.out_dir / "maddpg_returns.json"
    if cpath.exists():
        ep = np.array(json.loads(cpath.read_text())).mean(axis=1)
        if len(ep) >= 40:
            curve = {"first20_mean": round(float(ep[:20].mean()), 3),
                     "last20_mean": round(float(ep[-20:].mean()), 3),
                     "training_gain": round(float(ep[-20:].mean() - ep[:20].mean()), 3)}

    return {"episodes": episodes, "paired_seeds": True, "trained_policy": trained,
            "returns": results, "best_baseline": best_base,
            "maddpg_edge_vs_best_baseline_pct": round(100 * edge, 1),
            "statistically_clear": bool(sig),
            "learning_curve": curve,
            "verdict": (f"MADDPG beats the best baseline ({best_base}) by "
                        f"{100*edge:.0f}% ({'clear at ~2SE' if sig else 'within noise'})"
                        if m > b else
                        f"MADDPG does NOT beat {best_base} — retrain or revisit rewards")}
