"""Real Options (Agent 8) and static Game Theory (Agent 9)."""
from __future__ import annotations
import os
import zlib
import numpy as np
from itertools import product

from ..core.state import KairosState


def _log(s, m): s.setdefault("log", []).append(m)


# --- Agent 8: Real Options via a small binomial lattice ---
def _binomial_option(S0, K, sigma, r=0.03, T=1.0, steps=12, kind="expand"):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    p = min(max(p, 0.01), 0.99)
    # terminal underlying values
    ST = np.array([S0 * (u ** j) * (d ** (steps - j)) for j in range(steps + 1)])
    if kind == "expand":
        payoff = np.maximum(ST - K, 0)
    else:  # abandon (put-like)
        payoff = np.maximum(K - ST, 0)
    # backward induction
    disc = np.exp(-r * dt)
    v = payoff
    for _ in range(steps):
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
    return float(v[0])


def agent_real_options(s: KairosState) -> KairosState:
    p = s["panel"]
    fc = s["forecast"]["annual_growth"]
    res = {}
    for _, row in p.iterrows():
        c = row["country"]
        S0 = max(0.5, 1 + fc.get(c, 0.0) * 5)   # value scaled by forecast
        sigma = 0.25 + 0.4 * s["nowcast"]["crisis_prob"][c]  # vol rises in crisis
        expand = _binomial_option(S0, 1.0, sigma, kind="expand")
        abandon = _binomial_option(S0, 1.0, sigma, kind="abandon")
        res[c] = {"expand_value": round(expand, 3),
                  "abandon_value": round(abandon, 3),
                  "sigma": round(sigma, 3)}
    s["real_options"] = res
    top = max(res, key=lambda c: res[c]["expand_value"])
    _log(s, f"[Agent 8] Real options priced; highest expand value: {top}")
    return s


# --- Agent 8.5: RL optimal-stopping exercise policy (DQN) ---
def agent_option_exercise_rl(s: KairosState) -> KairosState:
    """Loop the trained DQN policy over every country's binomial lattice
    (same S0/sigma agent_real_options already computed) to get a learned
    EXERCISE/WAIT/ABANDON decision, instead of only the static expand/abandon
    values. See rl/option_exercise_env.py — trained against the exact same
    lattice parameters _binomial_option() uses, so evaluate_option_exercise()
    can check the learned policy's realized value against that closed-form
    DP optimum."""
    from ..core.config import CFG
    from ..rl.option_exercise_env import OptionExerciseEnv
    from ..rl.dqn import DQN

    probe = OptionExerciseEnv()
    algo = DQN(probe.obs_dim, probe.n_actions)
    path = CFG.out_dir / "dqn_option_exercise_policy.pt"
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        try:
            from ..rl.train_option_exercise import train_dqn_option_exercise
            _log(s, "[Agent 8.5] No policy found — auto-training DQN option-exercise "
                    "policy (one-off)…")
            train_dqn_option_exercise(
                episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES_OPTION_EXERCISE", "500")))
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    fc = s["forecast"]["annual_growth"]
    by_country = {}
    for c, opt in s["real_options"].items():
        S0 = max(0.5, 1 + fc.get(c, 0.0) * 5)
        seed = zlib.crc32(f"{s['sector']}{s['quarter']}{c}".encode()) % (2 ** 31)
        env = OptionExerciseEnv(S0=S0, K=1.0, sigma=opt["sigma"], seed=seed)
        obs = env.reset()
        realized_value, action_label, done = 0.0, "WAIT", False
        while not done:
            act = algo.act(obs, eps=0.0)
            obs, rew, done, info = env.step(act)
            realized_value += rew
            action_label = info["action"]
        by_country[c] = {"action": action_label, "realized_value": round(realized_value, 4)}
    s["option_exercise_rl"] = {"trained": trained, "by_country": by_country}
    _log(s, f"[Agent 8.5] Option-exercise RL policy {'(trained)' if trained else '(UNTRAINED)'} "
            f"computed for {len(by_country)} countries")
    return s


# --- Agent 9: static Nash equilibrium for a small entry/capacity game ---
def agent_game_theory(s: KairosState) -> KairosState:
    # 2-player, 3-action game (EXPAND, HOLD, EXIT) with payoffs shaped by crisis
    crisis = float(np.mean(list(s["nowcast"]["crisis_prob"].values())))
    actions = ["EXPAND", "HOLD", "EXIT"]
    # base payoff matrix for player 1 (symmetric game)
    base = {
        ("EXPAND", "EXPAND"): (1, 1), ("EXPAND", "HOLD"): (3, 0), ("EXPAND", "EXIT"): (4, -1),
        ("HOLD", "EXPAND"): (0, 3), ("HOLD", "HOLD"): (2, 2), ("HOLD", "EXIT"): (3, 0),
        ("EXIT", "EXPAND"): (-1, 4), ("EXIT", "HOLD"): (0, 3), ("EXIT", "EXIT"): (1, 1),
    }
    # Crisis penalizes EXPAND heavily (aggressive growth is riskiest) and HOLD
    # moderately (staying put isn't free during a crisis either — ongoing
    # fixed costs, share erosion), while EXIT is crisis-insensitive (a fixed,
    # crisis-insulated payoff — you're out, so further deterioration doesn't
    # touch you). Without the HOLD penalty, EXIT was strictly dominated by
    # HOLD at every crisis level in [0,1] — mathematically incapable of ever
    # being recommended, however severe the crisis. With it, the game now has
    # the full realistic arc of pure equilibria: (EXPAND, EXPAND) up to a crisis
    # level of 0.5; two asymmetric ones, (EXPAND, EXIT) and (EXIT, EXPAND), between
    # 0.5 and 2/3; (HOLD, HOLD) up to 0.8; (EXIT, EXIT) above it. EXPAND is strictly
    # dominant only at low crisis and EXIT only at extreme crisis; HOLD is an
    # equilibrium strategy, never a dominant one. Checked against an independent
    # solver over the full [0,1] range (tests/test_game_validation.py).
    def adj(a1, a2):
        u1, u2 = base[(a1, a2)]
        if a1 == "EXPAND": u1 -= 4 * crisis
        if a2 == "EXPAND": u2 -= 4 * crisis
        if a1 == "HOLD": u1 -= 2.5 * crisis
        if a2 == "HOLD": u2 -= 2.5 * crisis
        return u1, u2

    # find pure-strategy Nash equilibria
    nash = []
    for a1, a2 in product(actions, repeat=2):
        u1, u2 = adj(a1, a2)
        best1 = all(adj(a1, a2)[0] >= adj(x, a2)[0] for x in actions)
        best2 = all(adj(a1, a2)[1] >= adj(a1, y)[1] for y in actions)
        if best1 and best2:
            nash.append({"profile": (a1, a2), "payoff": (round(u1, 2), round(u2, 2))})
    s["game_theory"] = {"crisis_level": round(crisis, 3), "nash_equilibria": nash}
    _log(s, f"[Agent 9] Static Nash equilibria: {[n['profile'] for n in nash]}")
    return s
