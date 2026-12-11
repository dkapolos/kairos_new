"""Evaluation harness for the PPO portfolio optimizer (Agent 3.5)."""
from __future__ import annotations
import numpy as np
from ..core.config import CFG
from .portfolio_env import PortfolioEnv
from .ppo import PPO
from .train_portfolio import _synthetic_universe


def _rollout(policy_fn, env: PortfolioEnv) -> float:
    obs = env.reset()
    total = 0.0
    done = False
    while not done:
        act = policy_fn(obs, env)
        obs, rew, done, _info = env.step(act)
        total += rew
    return float(total)


def evaluate_portfolio(episodes: int = 100, seed0: int = 1000) -> dict:
    rng0 = np.random.default_rng(0)
    g0, c0, s0 = _synthetic_universe(rng0)
    env0 = PortfolioEnv(g0, c0, s0, seed=0)
    algo = PPO(env0.obs_dim, env0.act_dim)
    path = CFG.out_dir / "ppo_portfolio_policy.pt"
    trained = path.exists()
    if trained:
        algo.load(path)

    def pol_ppo(obs, env):
        act, _logp, _v = algo.act(obs, deterministic=True)
        return act

    def pol_equal_active(obs, env):
        return env.active.copy()

    def pol_lowest_crisis_concentrated(obs, env):
        w = np.zeros_like(env.active)
        idx = np.where(env.active > 0)[0]
        best = idx[np.argmin(env.crisis_prob[idx])]
        w[best] = 1.0
        return w

    def pol_growth_weighted_naive(obs, env):
        w = np.clip(env.growth, 0, None) * env.active
        return w if w.sum() > 1e-9 else env.active.copy()

    def pol_random(obs, env):
        r = np.random.dirichlet(np.ones(int(env.active.sum())) * 2.0)
        w = np.zeros_like(env.active)
        w[env.active > 0] = r
        return w

    policies = {"ppo_portfolio": pol_ppo, "equal_weight_active": pol_equal_active,
                "lowest_crisis_prob_concentrated": pol_lowest_crisis_concentrated,
                "growth_weighted_naive": pol_growth_weighted_naive, "random": pol_random}
    results = {}
    for name, fn in policies.items():
        rs = []
        for k in range(episodes):
            rng = np.random.default_rng(seed0 + k)
            g, c, s = _synthetic_universe(rng)
            env = PortfolioEnv(g, c, s, seed=seed0 + k)
            rs.append(_rollout(fn, env))
        rs = np.array(rs)
        results[name] = {"mean": round(float(rs.mean()), 4),
                         "se": round(float(rs.std() / np.sqrt(len(rs))), 4)}
    best_base = max((k for k in results if k != "ppo_portfolio"),
                    key=lambda k: results[k]["mean"])
    m, b = results["ppo_portfolio"]["mean"], results[best_base]["mean"]
    edge = (m - b) / (abs(b) + 1e-9)
    sig = abs(m - b) > 2 * (results["ppo_portfolio"]["se"] + results[best_base]["se"])

    return {"episodes": episodes, "paired_seeds": True, "trained_policy": trained,
            "returns": results, "best_baseline": best_base,
            "ppo_portfolio_edge_vs_best_baseline_pct": round(100 * edge, 1),
            "statistically_clear": bool(sig),
            "verdict": (f"PPO portfolio beats {best_base} by {100*edge:.0f}% "
                        f"({'clear at ~2SE' if sig else 'within noise'})"
                        if m > b else
                        f"PPO portfolio does NOT beat {best_base} — retrain or revisit reward")}
