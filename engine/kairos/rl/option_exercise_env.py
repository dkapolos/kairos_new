"""Real-option optimal-stopping environment (Agent 8.5, DQN).

An optimal-stopping / American-option formulation over the SAME binomial
lattice parameters kairos/agents/strategy.py's _binomial_option() already
uses (u, d, p reconstructed identically from S0/K/sigma/r/T/steps, so a
correctly-trained policy should converge close to that function's own
closed-form backward-induction value) — the DP solution _binomial_option
computes is therefore a genuine correctness check for the RL policy, not
just another baseline.

Action (discrete, 3): 0=EXERCISE (expand payoff, episode ends),
1=ABANDON (abandon payoff, episode ends), 2=WAIT (episode continues, S moves
up/down with the lattice's own risk-neutral probability p). At maturity
(t==steps) WAIT is treated as forced EXERCISE (can't wait past expiry).
"""
from __future__ import annotations
import numpy as np


class OptionExerciseEnv:
    def __init__(self, S0: float = 1.0, K: float = 1.0, sigma: float = 0.3,
                 r: float = 0.03, T: float = 1.0, steps: int = 12, seed: int = 0,
                 kind: str = "expand"):
        self.S0, self.K, self.sigma, self.r, self.T, self.steps = S0, K, sigma, r, T, steps
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        dt = T / steps
        self.u = float(np.exp(sigma * np.sqrt(dt)))
        self.d = 1.0 / self.u
        p = (np.exp(r * dt) - self.d) / (self.u - self.d)
        self.p = float(min(max(p, 0.01), 0.99))
        self.disc = float(np.exp(-r * dt))
        self.obs_dim = 5
        self.n_actions = 3   # EXERCISE, ABANDON, WAIT
        self.reset()

    def reset(self):
        self.t = 0
        self.S = self.S0
        return self._obs()

    def _obs(self):
        return np.array([
            self.t / self.steps, self.S / self.S0, self.sigma, self.K,
            self.disc ** self.t,
        ], dtype=np.float32)

    def _expand_payoff(self) -> float:
        return max(self.S - self.K, 0.0)

    def _abandon_payoff(self) -> float:
        return max(self.K - self.S, 0.0)

    def step(self, action: int):
        at_maturity = self.t >= self.steps
        if action == 2 and not at_maturity:                    # WAIT
            up = self.rng.random() < self.p
            self.S = self.S * self.u if up else self.S * self.d
            self.t += 1
            return self._obs(), 0.0, False, {"action": "WAIT"}

        # EXERCISE, ABANDON, or forced-exercise at maturity
        act = action if not at_maturity else 0
        payoff = self._expand_payoff() if act == 0 else self._abandon_payoff()
        reward = (self.disc ** self.t) * payoff
        done = True
        label = "EXERCISE" if act == 0 else "ABANDON"
        return self._obs(), float(reward), done, {"action": label, "payoff": payoff}
