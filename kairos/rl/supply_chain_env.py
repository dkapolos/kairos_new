"""Supply-chain mitigation-policy environment (Agent 4.5, SAC).

One country/cell at a time (agent_supply_chain_rl loops the trained policy
over every country in the sector's panel, same "per-cell loop around a
trained single-entity policy" pattern agent_real_options/agent_npv already
use for their own per-cell math). The crisis-intensity curve is the same
scripted Gaussian-bump-shifted-by-crisis_bias curve MarketEnv._crisis_at
uses — copied here (not imported) so this env stays independent of the
competitive-RL module, matching the repo's existing "small, self-contained
env files" convention.

Action ([-1,1]^3, mapped to [0,1] via (a+1)/2):
    a[0] diversify_intensity   — invest to reduce supplier concentration
    a[1] buffer_inventory_level — hold stock to dampen a realized shock
    a[2] accept_risk_level     — do nothing extra, save the mitigation cost

Reward trades mitigation cost against realized cascade loss (using the SAME
HHI/bullwhip formulas core/supply_chain.py already computes), with a small
bonus for cheaply riding out genuinely calm periods so the optimal policy
isn't just "always max-mitigate".
"""
from __future__ import annotations
import numpy as np

from ..core.supply_chain import _bullwhip_cascade

_VOC_INIT_HHI = {"CME": 0.20, "MME": 0.28, "DME": 0.40}  # matches supply_chain._supplier_shares
                                                          # concentration ordering (CME diversified
                                                          # ... DME concentrated)


class SupplyChainPolicyEnv:
    def __init__(self, voc: str = "MME", seed: int = 0, max_steps: int = 16,
                 crisis_bias: float = 0.0, cpi: float = 75.0):
        self.voc = voc
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 12
        self.act_dim = 3
        self.crisis_bias = float(np.clip(crisis_bias, -1.0, 1.0))
        self.cpi_buffer = float(cpi) / 100
        self._crisis_cache: dict[int, float] = {}
        self.reset()

    def _crisis_at(self, t: int) -> float:
        # identical curve shape to MarketEnv._crisis_at — see module docstring.
        if t not in self._crisis_cache:
            center = self.max_steps * 0.4
            width = self.max_steps * 0.18
            base = np.exp(-((t - center) ** 2) / (2 * width ** 2))
            self._crisis_cache[t] = float(np.clip(
                base + self.crisis_bias + self.rng.normal(0, 0.05), 0, 1))
        return self._crisis_cache[t]

    def reset(self):
        self.t = 0
        self.hhi = _VOC_INIT_HHI.get(self.voc, 0.28)
        self.prev_action = np.zeros(3, dtype=np.float32)
        self._crisis_cache = {}
        return self._obs()

    def _cascade_and_risk(self, crisis: float):
        cascade = _bullwhip_cascade(tier1_demand_var=0.1 + 0.2 * crisis, crisis=crisis)
        risk = 100 * np.clip(
            0.45 * self.hhi + 0.40 * min(1.0, cascade["tier3_var"])
            - 0.20 * self.cpi_buffer + 0.2 * crisis, 0, 1)
        binding = (2 if cascade["tier3_var"] > 0.5 else 1 if cascade["tier2_var"] > 0.35 else 0)
        return cascade, risk, binding

    def _obs(self):
        crisis = self._crisis_at(self.t)
        cascade, risk, binding = self._cascade_and_risk(crisis)
        onehot = np.zeros(3, dtype=np.float32); onehot[binding] = 1.0
        return np.concatenate([
            [self.hhi, cascade["tier1_var"], cascade["tier2_var"], cascade["tier3_var"]],
            onehot, [crisis, self.cpi_buffer], self.prev_action,
        ]).astype(np.float32)

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        diversify, buffer, accept_risk = (action + 1) / 2

        crisis = self._crisis_at(self.t)
        cascade, risk, _binding = self._cascade_and_risk(crisis)
        risk01 = risk / 100.0
        realized_loss = risk01 * crisis * (1 - 0.6 * buffer) * (1 + 0.5 * accept_risk)
        calm_bonus = 0.05 * (1 - accept_risk) * (1 - crisis)
        reward = -(0.15 * diversify + 0.10 * buffer) - realized_loss + calm_bonus

        self.hhi = float(np.clip(0.95 * self.hhi + 0.10 * (1 - diversify), 0.05, 0.9))
        self.prev_action = action.copy()
        self.t += 1
        done = self.t >= self.max_steps
        info = {"crisis": crisis, "risk_score": risk, "realized_loss": realized_loss,
                "diversify": diversify, "buffer": buffer, "accept_risk": accept_risk}
        return self._obs(), float(reward), done, info
