"""Evaluation harness for the DQN option-exercise policy (Agent 8.5).

Unusually strong check for this one agent: in addition to naive baselines,
the RL policy's realized average payoff is compared against the EXACT
dynamic-programming value from kairos/agents/strategy.py's own
_binomial_option() — the same closed-form backward-induction solution to
this exact optimal-stopping problem. `%_of_optimal_captured` close to 100%
is a genuine correctness signal the other RL agents don't get for free.
"""
from __future__ import annotations
import numpy as np
from ..core.config import CFG
from ..agents.strategy import _binomial_option
from .option_exercise_env import OptionExerciseEnv
from .dqn import DQN


def _rollout(policy_fn, env: OptionExerciseEnv) -> float:
    obs = env.reset()
    total = 0.0
    done = False
    while not done:
        act = policy_fn(obs, env)
        obs, rew, done, _info = env.step(act)
        total += rew
    return float(total)


def evaluate_option_exercise(episodes: int = 200, seed0: int = 1000) -> dict:
    env0 = OptionExerciseEnv(seed=0)
    algo = DQN(env0.obs_dim, env0.n_actions)
    path = CFG.out_dir / "dqn_option_exercise_policy.pt"
    trained = path.exists()
    if trained:
        algo.load(path)

    def pol_dqn(obs, env):
        return algo.act(obs, eps=0.0)

    def pol_exercise_immediately(obs, env):
        return 0

    def pol_wait_to_maturity(obs, env):
        return 2

    def pol_random(obs, env):
        return int(np.random.randint(0, 3))

    policies = {"dqn_option_exercise": pol_dqn, "exercise_immediately": pol_exercise_immediately,
                "wait_to_maturity": pol_wait_to_maturity, "random": pol_random}
    rng = np.random.default_rng(seed0)
    scenarios = [(float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.15, 0.6)))
                 for _ in range(episodes)]

    results = {}
    for name, fn in policies.items():
        rs = []
        for k, (S0, sigma) in enumerate(scenarios):
            env = OptionExerciseEnv(S0=S0, K=1.0, sigma=sigma, seed=seed0 + k)
            rs.append(_rollout(fn, env))
        rs = np.array(rs)
        results[name] = {"mean": round(float(rs.mean()), 4),
                         "se": round(float(rs.std() / np.sqrt(len(rs))), 4)}
    best_base = max((k for k in results if k != "dqn_option_exercise"),
                    key=lambda k: results[k]["mean"])
    m, b = results["dqn_option_exercise"]["mean"], results[best_base]["mean"]
    edge = (m - b) / (abs(b) + 1e-9)
    sig = abs(m - b) > 2 * (results["dqn_option_exercise"]["se"] + results[best_base]["se"])

    # exact DP optimum for the same scenarios, via strategy.py's own function
    dp_values = np.array([_binomial_option(S0, 1.0, sigma, kind="expand")
                          for S0, sigma in scenarios])
    dp_mean = float(dp_values.mean())
    pct_of_optimal = 100 * m / dp_mean if dp_mean > 1e-9 else None

    return {"episodes": episodes, "paired_seeds": True, "trained_policy": trained,
            "returns": results, "best_baseline": best_base,
            "dqn_option_exercise_edge_vs_best_baseline_pct": round(100 * edge, 1),
            "statistically_clear": bool(sig),
            "dp_optimal_mean": round(dp_mean, 4),
            "pct_of_optimal_captured": round(pct_of_optimal, 1) if pct_of_optimal is not None else None,
            "verdict": (f"DQN option-exercise beats {best_base} by {100*edge:.0f}% "
                        f"({'clear at ~2SE' if sig else 'within noise'}); captures "
                        f"{pct_of_optimal:.0f}% of the exact DP optimum"
                        if m > b and pct_of_optimal is not None else
                        f"DQN option-exercise does NOT beat {best_base} — retrain or "
                        "revisit reward")}
