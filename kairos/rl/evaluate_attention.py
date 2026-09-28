"""Evaluation harness for the SAC data-attention module (Agent 1.6) — is the
learned per-month attention actually better than nowcasting.py's own
hand-built _lead_weight() heuristic (the thing it's meant to improve on),
equal weighting, or an activity-only baseline?
"""
from __future__ import annotations
import numpy as np
from ..core.config import CFG
from .attention_env import AttentionEnv, SOURCES, N_SOURCES
from .sac import SAC


def _rollout(policy_fn, env: AttentionEnv) -> float:
    obs = env.reset()
    total = 0.0
    done = False
    while not done:
        act = policy_fn(obs)
        obs, rew, done, _info = env.step(act)
        total += rew
    return float(total)


def evaluate_data_attention(episodes: int = 100, sector: str = "M", seed0: int = 1000,
                            live: bool = False) -> dict:
    env0 = AttentionEnv(sector=sector, seed=0, live=live)
    algo = SAC(env0.obs_dim, env0.act_dim)
    path = CFG.out_dir / ("sac_data_attention_policy_live.pt" if live
                          else "sac_data_attention_policy.pt")
    trained = path.exists()
    if trained:
        algo.load(path)

    def pol_sac(obs):
        return algo.act(obs, deterministic=True)

    def pol_equal(obs):
        return np.zeros(N_SOURCES, dtype=np.float32)   # softmax(0) = uniform

    def pol_activity_only(obs):
        a = -np.ones(N_SOURCES, dtype=np.float32)
        a[SOURCES.index("activity")] = 1.0
        return a

    def pol_random(obs):
        return np.random.uniform(-1, 1, size=N_SOURCES).astype(np.float32)

    # lead_weight_heuristic: nowcasting.py's own _lead_weight() score per
    # source, computed once over this sector's full oriented history — the
    # existing hand-built weighting this RL agent is meant to improve on.
    from ..core.nowcasting import _assemble, _orient_to_crisis, _lead_weight
    df, _s = _assemble(live=live, sector=sector)
    z = (df - df.mean()) / (df.std() + 1e-9)
    oriented = _orient_to_crisis(z) if len(z.columns) else z
    lw = np.zeros(N_SOURCES, dtype=np.float32)
    for j, src in enumerate(SOURCES):
        if src in oriented.columns:
            lw[j] = _lead_weight(oriented[src])
    lw_logits = np.clip((lw - lw.mean()) / (lw.std() + 1e-9), -1, 1).astype(np.float32)

    def pol_lead_weight_heuristic(obs):
        return lw_logits

    policies = {"sac_attention": pol_sac, "equal_weight": pol_equal,
                "lead_weight_heuristic": pol_lead_weight_heuristic,
                "activity_only": pol_activity_only, "random": pol_random}
    results = {}
    for name, fn in policies.items():
        rs = []
        for k in range(episodes):
            env = AttentionEnv(sector=sector, seed=seed0 + k, live=live)
            rs.append(_rollout(fn, env))
        rs = np.array(rs)
        results[name] = {"mean": round(float(rs.mean()), 4),
                         "se": round(float(rs.std() / np.sqrt(len(rs))), 4)}
    best_base = max((k for k in results if k != "sac_attention"),
                    key=lambda k: results[k]["mean"])
    m, b = results["sac_attention"]["mean"], results[best_base]["mean"]
    edge = (m - b) / (abs(b) + 1e-9)
    sig = abs(m - b) > 2 * (results["sac_attention"]["se"] + results[best_base]["se"])

    return {"episodes": episodes, "sector": sector, "paired_seeds": True,
            "trained_policy": trained, "returns": results, "best_baseline": best_base,
            "sac_attention_edge_vs_best_baseline_pct": round(100 * edge, 1),
            "statistically_clear": bool(sig),
            "verdict": (f"SAC attention beats {best_base} by {100*edge:.0f}% "
                        f"({'clear at ~2SE' if sig else 'within noise'})"
                        if m > b else
                        f"SAC attention does NOT beat {best_base} — retrain or revisit reward")}
