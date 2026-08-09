"""Competitive market environment for the multi-agent RL module (Agent 9.5).

N players (the KAIROS client + competitors) repeatedly choose actions that affect
a shared market. Each agent observes a local view; rewards depend on the joint
action — exactly the setting MADDPG is built for, and one a static Nash solver
cannot adapt to once payoffs shift under a crisis regime.

Action (continuous, per agent, in [-1, 1] then squashed to meaningful ranges):
    a[0] price level        (lower price -> more share, less margin)
    a[1] capacity / output  (more output -> more share but oversupply risk)
    a[2] R&D investment     (raises own quality over time)

State (per agent, local observation):
    own last action (3) + own quality (1) + market price index (1)
    + crisis regime scalar (1) + competitors' average output (1)  = 7 dims
"""
from __future__ import annotations
import numpy as np


class MarketEnv:
    def __init__(self, n_agents: int = 3, max_steps: int = 16, seed: int = 0,
                 crisis_bias: float = 0.0):
        self.n = n_agents
        self.max_steps = max_steps          # 16-week horizon, matching the thesis
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 7
        self.act_dim = 3
        # crisis_bias shifts the whole scripted crisis curve up/down, in
        # [-1,1] — lets the same environment reflect an actual external
        # crisis-probability signal (e.g. KAIROS's live nowcast for a given
        # sector/quarter) instead of always replaying the identical fixed
        # severity regardless of what's being asked about.
        self.crisis_bias = float(np.clip(crisis_bias, -1.0, 1.0))
        self._crisis_cache: dict[int, float] = {}
        self.reset()

    # ---- helpers ----
    def _crisis_at(self, t: int) -> float:
        """A scripted but stochastic crisis that ramps mid-horizon (energy-shock
        like), shifted by crisis_bias. Returns intensity in [0,1].

        Memoized per t: _obs() and step() both call this for the same t (the
        observation for step t and the dynamics/reward computed when
        transitioning out of step t), and each call used to draw fresh noise —
        so the crisis level the agent observed didn't match the one that
        actually drove its reward. Caching makes both calls agree."""
        if t not in self._crisis_cache:
            center = self.max_steps * 0.4
            width = self.max_steps * 0.18
            base = np.exp(-((t - center) ** 2) / (2 * width ** 2))
            self._crisis_cache[t] = float(np.clip(
                base + self.crisis_bias + self.rng.normal(0, 0.05), 0, 1))
        return self._crisis_cache[t]

    def reset(self):
        self.t = 0
        self.quality = np.ones(self.n) * 0.5
        self.last_act = np.zeros((self.n, self.act_dim))
        self.market_price = 1.0
        self._crisis_cache = {}
        return self._obs()

    def _obs(self):
        crisis = self._crisis_at(self.t)
        avg_out = float(np.mean(self.last_act[:, 1]))
        obs = []
        for i in range(self.n):
            obs.append(np.concatenate([
                self.last_act[i],                 # 3
                [self.quality[i]],                # 1
                [self.market_price],              # 1
                [crisis],                         # 1
                [avg_out],                        # 1
            ]).astype(np.float32))
        return obs

    def step(self, actions: np.ndarray):
        """actions: (n, act_dim) in [-1,1]. Returns obs, rewards, done, info."""
        actions = np.clip(actions, -1, 1)
        crisis = self._crisis_at(self.t)

        # map actions to economic quantities
        price = 1.0 + 0.5 * actions[:, 0]          # ~[0.5,1.5]
        output = 0.5 + 0.5 * (actions[:, 1] + 1)   # ~[0.5,1.5]
        rnd = (actions[:, 2] + 1) / 2              # [0,1]

        # demand falls with the market price index and with crisis intensity
        self.market_price = float(np.mean(price))
        total_demand = max(0.1, 2.0 - 0.6 * self.market_price - 0.8 * crisis)

        # share ~ softmax over (quality - price), so cheaper & better win share
        attractiveness = self.quality - 0.7 * (price - 1.0)
        ex = np.exp(attractiveness - attractiveness.max())
        share = ex / ex.sum()

        sold = np.minimum(output, share * total_demand)
        margin = price - 0.6                       # unit cost = 0.6
        revenue = sold * margin

        # costs: R&D spend now, oversupply penalty, crisis hit on the exposed
        rnd_cost = 0.15 * rnd
        oversupply = 0.2 * np.maximum(0, output - share * total_demand)
        crisis_hit = 0.4 * crisis * output         # exposure scales with output
        reward = revenue - rnd_cost - oversupply - crisis_hit

        # quality evolves with R&D (slow), decays slightly
        self.quality = np.clip(0.98 * self.quality + 0.15 * rnd, 0.1, 1.5)
        self.last_act = actions.copy()
        self.t += 1
        done = self.t >= self.max_steps
        info = {"crisis": crisis, "share": share, "price": price}
        return self._obs(), reward.astype(np.float32), done, info
