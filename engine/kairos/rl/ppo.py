"""Proximal Policy Optimization — Agent 3.5 (portfolio/allocation optimizer).

On-policy, clipped-surrogate actor-critic (Schulman et al., 2017), with a
Dirichlet policy head instead of the usual diagonal-Gaussian: the action IS
an allocation vector over assets (non-negative, sums to 1), and Dirichlet is
a genuine, closed-form distribution over exactly that simplex — no post-hoc
softmax-of-a-Gaussian normalization and its extra log-Jacobian correction.

Runs on the same CFG.torch_device() as the rest of kairos/rl/, same small
2-hidden-layer-of-64 MLP scale.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import CFG
from .maddpg import mlp


class PortfolioActorCritic(nn.Module):
    def __init__(self, obs_dim, n_assets, hidden=64):
        super().__init__()
        self.trunk = mlp([obs_dim, hidden, hidden])
        self.alpha_head = nn.Linear(hidden, n_assets)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, o):
        h = self.trunk(o)
        # softplus+1: Dirichlet concentration > 1 everywhere, which avoids the
        # "mass piles up at simplex corners" pathology of concentration < 1.
        alpha = F.softplus(self.alpha_head(h)) + 1.0
        value = self.value_head(h).squeeze(-1)
        return alpha, value


class RolloutBuffer:
    """One on-policy rollout worth of transitions; cleared after each update()."""
    def __init__(self):
        self.obs, self.act, self.logp, self.rew, self.val, self.done = [], [], [], [], [], []

    def add(self, o, a, logp, r, v, d):
        self.obs.append(o); self.act.append(a); self.logp.append(logp)
        self.rew.append(r); self.val.append(v); self.done.append(d)

    def __len__(self):
        return len(self.obs)

    def clear(self):
        self.__init__()


class PPO:
    def __init__(self, obs_dim, n_assets, hidden=64, gamma=0.99, lam=0.95,
                 clip=0.2, lr=3e-4, train_iters=10, minibatch=64):
        self.device = torch.device(CFG.torch_device())
        self.obs_dim, self.n_assets = obs_dim, n_assets
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.train_iters, self.minibatch = train_iters, minibatch

        self.net = PortfolioActorCritic(obs_dim, n_assets, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        alpha, v = self.net(o)
        dist = torch.distributions.Dirichlet(alpha)
        a = dist.mean if deterministic else dist.sample()
        logp = dist.log_prob(a)
        return (a.squeeze(0).cpu().numpy(), float(logp.squeeze(0)), float(v.squeeze(0)))

    def _gae(self, rew, val, done, last_val):
        """Generalized Advantage Estimation. `val`/`rew`/`done` are lists over
        one rollout; `last_val` is the bootstrap value for the final step."""
        T = len(rew)
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        vals = val + [last_val]
        for t in reversed(range(T)):
            nonterminal = 1.0 - done[t]
            delta = rew[t] + self.gamma * vals[t + 1] * nonterminal - vals[t]
            gae = delta + self.gamma * self.lam * nonterminal * gae
            adv[t] = gae
        ret = adv + np.array(val, dtype=np.float32)
        return adv, ret

    def update(self, buf: RolloutBuffer, last_val: float = 0.0):
        if len(buf) == 0:
            return None
        adv, ret = self._gae(buf.rew, buf.val, buf.done, last_val)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = torch.as_tensor(np.array(buf.obs, dtype=np.float32), device=self.device)
        act = torch.as_tensor(np.array(buf.act, dtype=np.float32), device=self.device)
        old_logp = torch.as_tensor(np.array(buf.logp, dtype=np.float32), device=self.device)
        adv_t = torch.as_tensor(adv, device=self.device)
        ret_t = torch.as_tensor(ret, device=self.device)

        n = len(buf)
        losses = []
        for _ in range(self.train_iters):
            idx = np.random.permutation(n)
            for start in range(0, n, self.minibatch):
                mb = idx[start:start + self.minibatch]
                alpha, v = self.net(obs[mb])
                dist = torch.distributions.Dirichlet(alpha)
                logp = dist.log_prob(act[mb])
                ratio = torch.exp(logp - old_logp[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(v, ret_t[mb])
                loss = policy_loss + 0.5 * value_loss
                self.opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                losses.append(float(loss.detach()))
        return float(np.mean(losses)) if losses else None

    def save(self, path):
        torch.save({"net": self.net.state_dict()}, path)

    def load(self, path):
        sd = torch.load(path, map_location=self.device)
        self.net.load_state_dict(sd["net"])
