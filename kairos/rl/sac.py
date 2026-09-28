"""Soft Actor-Critic — shared by Agent 1.6 (data-source attention) and
Agent 4.5 (supply-chain mitigation policy).

Off-policy, entropy-regularized continuous control (Haarnoja et al., 2018):
- A squashed-Gaussian stochastic policy pi(a|o), trained to maximize expected
  return PLUS policy entropy (so it keeps exploring instead of collapsing to
  a single action early) — the entropy weight (alpha) is itself learned, not
  hand-tuned, via the standard automatic-temperature-tuning trick.
- Twin Q critics (the smaller of the two is used for the actor/target update)
  to curb the overestimation bias plain single-critic actor-critic suffers.

Runs on the same CFG.torch_device() (MPS/CUDA/CPU) as maddpg.py. Networks are
the same small 2-hidden-layer-of-64 MLPs, in the same "trains in a couple
minutes on an M-series Mac" spirit — no larger just because SAC has more
moving parts than MADDPG's plain deterministic actor.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import CFG
from .maddpg import mlp

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.trunk = mlp([obs_dim, hidden, hidden])
        self.mean = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, o):
        h = self.trunk(o)
        mean = self.mean(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, o):
        """Reparameterized sample, tanh-squashed to [-1,1], with the tanh
        Jacobian correction on the log-prob (SAC appendix C)."""
        mean, log_std = self.forward(o)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        pre_tanh = mean + eps * std
        action = torch.tanh(pre_tanh)
        normal_logp = (-0.5 * ((pre_tanh - mean) / (std + 1e-8)) ** 2
                       - log_std - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        logp = normal_logp - torch.log(1 - action.pow(2) + 1e-6).sum(-1, keepdim=True)
        return action, logp, torch.tanh(mean)  # also return the deterministic mean action


class QNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, hidden, hidden, 1])

    def forward(self, o, a):
        return self.net(torch.cat([o, a], dim=-1))


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size=50_000):
        self.obs_dim, self.act_dim, self.size = obs_dim, act_dim, size
        self.ptr, self.full = 0, False
        self.o = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros((size, 1), np.float32)
        self.o2 = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros((size, 1), np.float32)

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i], self.r[i, 0], self.o2[i], self.d[i, 0] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def sample(self, batch, device):
        hi = self.size if self.full else self.ptr
        idx = np.random.randint(0, hi, size=batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.o), t(self.a), t(self.r), t(self.o2), t(self.d)

    def __len__(self):
        return self.size if self.full else self.ptr


class SAC:
    def __init__(self, obs_dim, act_dim, hidden=64, gamma=0.99, tau=0.005,
                 lr=3e-4, alpha_lr=3e-4, target_entropy=None):
        self.device = torch.device(CFG.torch_device())
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.gamma, self.tau = gamma, tau

        self.policy = GaussianPolicy(obs_dim, act_dim, hidden).to(self.device)
        self.q1 = QNet(obs_dim, act_dim, hidden).to(self.device)
        self.q2 = QNet(obs_dim, act_dim, hidden).to(self.device)
        self.t_q1 = QNet(obs_dim, act_dim, hidden).to(self.device)
        self.t_q2 = QNet(obs_dim, act_dim, hidden).to(self.device)
        self.t_q1.load_state_dict(self.q1.state_dict())
        self.t_q2.load_state_dict(self.q2.state_dict())

        self.p_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.target_entropy = float(target_entropy if target_entropy is not None
                                    else -act_dim)

        self.buf = ReplayBuffer(obs_dim, act_dim)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        action, _, mean_action = self.policy.sample(o)
        a = mean_action if deterministic else action
        return a.squeeze(0).cpu().numpy()

    def _soft_update(self, net, target):
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def update(self, batch=256):
        if len(self.buf) < batch:
            return None
        o, a, r, o2, d = self.buf.sample(batch, self.device)

        with torch.no_grad():
            a2, logp2, _ = self.policy.sample(o2)
            q_next = torch.min(self.t_q1(o2, a2), self.t_q2(o2, a2)) - self.alpha * logp2
            y = r + self.gamma * (1 - d) * q_next
        q1_loss = F.mse_loss(self.q1(o, a), y)
        q2_loss = F.mse_loss(self.q2(o, a), y)
        q_loss = q1_loss + q2_loss
        self.q_opt.zero_grad(); q_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()), 1.0)
        self.q_opt.step()

        a_new, logp_new, _ = self.policy.sample(o)
        q_new = torch.min(self.q1(o, a_new), self.q2(o, a_new))
        p_loss = (self.alpha.detach() * logp_new - q_new).mean()
        self.p_opt.zero_grad(); p_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.p_opt.step()

        alpha_loss = -(self.log_alpha * (logp_new.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()

        self._soft_update(self.q1, self.t_q1)
        self._soft_update(self.q2, self.t_q2)
        return float(q_loss.detach()), float(p_loss.detach()), float(self.alpha.detach())

    def save(self, path):
        torch.save({"policy": self.policy.state_dict()}, path)

    def load(self, path):
        sd = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(sd["policy"])
