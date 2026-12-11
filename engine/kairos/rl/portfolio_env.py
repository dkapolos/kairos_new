"""Portfolio / country-allocation environment (Agent 3.5, PPO).

Learns an allocation vector over a sector's countries, reacting to
nowcast/forecast/supply-chain signals. At inference, `growth`/`crisis_prob`/
`sc_risk` come directly from a real s["forecast"]["annual_growth"],
s["nowcast"]["crisis_prob"], s["supply_chain"]["risk_score"] — the env never
fabricates a country that isn't in the current sector's panel. `countries`
is sorted so the same country always lands in the same observation slot for
a given active set (not load-bearing for correctness, just keeps
observations deterministic run-to-run for identical inputs).

Action: Dirichlet sample over N_MAX_ASSETS slots, renormalized over the
active mask only, so allocation is always 0 on inactive/non-existent
countries and sums to 1 over the real ones.

Reward: log-return, risk-adjusted by crisis exposure and supply-chain risk,
turnover-penalized so the policy doesn't churn allocation every step.
"""
from __future__ import annotations
import numpy as np

N_MAX_ASSETS = 27   # EU27 cap — every sector's panel loads <=27 countries


class PortfolioEnv:
    def __init__(self, growth: dict[str, float], crisis_prob: dict[str, float],
                 sc_risk: dict[str, float], seed: int = 0, max_steps: int = 8,
                 crisis_bias: float = 0.0):
        self.countries = sorted(growth.keys())[:N_MAX_ASSETS]
        self.k = len(self.countries)
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 4 * N_MAX_ASSETS + N_MAX_ASSETS + 1
        self.act_dim = N_MAX_ASSETS
        self.max_steps = max_steps
        self.crisis_bias = float(np.clip(crisis_bias, -1.0, 1.0))

        self.growth = np.zeros(N_MAX_ASSETS, dtype=np.float32)
        self.crisis_prob = np.zeros(N_MAX_ASSETS, dtype=np.float32)
        self.sc_risk = np.zeros(N_MAX_ASSETS, dtype=np.float32)
        self.active = np.zeros(N_MAX_ASSETS, dtype=np.float32)
        for i, c in enumerate(self.countries):
            self.growth[i] = float(growth.get(c, 0.0))
            self.crisis_prob[i] = float(crisis_prob.get(c, 0.0))
            self.sc_risk[i] = float(sc_risk.get(c, 0.0))
            self.active[i] = 1.0
        self.sigma = 0.03 * (1 + self.crisis_prob)
        self._crisis_cache: dict[int, float] = {}
        self.reset()

    def _crisis_at(self, t: int) -> float:
        if t not in self._crisis_cache:
            center = self.max_steps * 0.4
            width = self.max_steps * 0.35
            base = np.exp(-((t - center) ** 2) / (2 * width ** 2))
            self._crisis_cache[t] = float(np.clip(
                base + self.crisis_bias + self.rng.normal(0, 0.05), 0, 1))
        return self._crisis_cache[t]

    def reset(self):
        self.t = 0
        self.prev_weights = self.active / max(1.0, self.active.sum())
        self._crisis_cache = {}
        return self._obs()

    def _obs(self):
        return np.concatenate([
            self.growth, self.crisis_prob, self.sc_risk / 100.0, self.active,
            self.prev_weights, [self.t / self.max_steps],
        ]).astype(np.float32)

    def step(self, raw_weights: np.ndarray):
        """raw_weights: (N_MAX_ASSETS,) non-negative Dirichlet sample (already
        sums to 1 over the FULL vector) — masked/renormalized here to the
        active set."""
        w = np.asarray(raw_weights, dtype=np.float32) * self.active
        total = w.sum()
        w = w / total if total > 1e-9 else self.active / max(1.0, self.active.sum())

        crisis = self._crisis_at(self.t)
        noise = self.rng.normal(0, self.sigma)
        ret = self.growth / 4 - self.crisis_prob * crisis * 0.5 + noise
        port_ret = float(np.dot(w, ret))
        turnover = float(np.abs(w - self.prev_weights).sum())
        reward = (np.log1p(max(port_ret, -0.99))
                 - 0.3 * float(np.dot(w, self.crisis_prob))
                 - 0.02 * float(np.dot(w, self.sc_risk / 100.0))
                 - 0.05 * turnover)

        self.prev_weights = w.copy()
        self.t += 1
        done = self.t >= self.max_steps
        info = {"crisis": crisis, "port_return": port_ret, "weights": w, "turnover": turnover}
        return self._obs(), float(reward), done, info
