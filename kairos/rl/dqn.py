"""Double DQN — shared by Agent 7.6 (explanation-element selection) and
Agent 8.5 (real-option exercise policy).

Discrete-action Q-learning with a target network (Mnih et al., 2015) plus the
double-DQN correction (van Hasselt et al., 2016): the next action is chosen
by the ONLINE network but valued by the TARGET network, which removes DQN's
systematic overestimation bias for free — the target net already exists for
Polyak averaging, so this costs nothing extra architecturally.

Runs on the same CFG.torch_device() as the rest of kairos/rl/. Same small
MLP scale as maddpg.py's Critic/Actor.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import CFG
from .maddpg import mlp


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, n_actions])

    def forward(self, o):
        return self.net(o)


class ReplayBuffer:
    def __init__(self, obs_dim, size=20_000):
        self.obs_dim, self.size = obs_dim, size
        self.ptr, self.full = 0, False
        self.o = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, 1), np.int64)
        self.r = np.zeros((size, 1), np.float32)
        self.o2 = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros((size, 1), np.float32)

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i, 0], self.r[i, 0], self.o2[i], self.d[i, 0] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def sample(self, batch, device):
        hi = self.size if self.full else self.ptr
        idx = np.random.randint(0, hi, size=batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.o), t(self.a), t(self.r), t(self.o2), t(self.d)

    def __len__(self):
        return self.size if self.full else self.ptr


class DQN:
    def __init__(self, obs_dim, n_actions, hidden=64, gamma=0.95, tau=0.01,
                 lr=1e-3, eps_start=1.0, eps_end=0.05):
        self.device = torch.device(CFG.torch_device())
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.gamma, self.tau = gamma, tau
        self.eps_start, self.eps_end = eps_start, eps_end

        self.q = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.t_q = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.t_q.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = ReplayBuffer(obs_dim)

    @torch.no_grad()
    def act(self, obs, eps=0.0):
        if eps > 0 and np.random.rand() < eps:
            return int(np.random.randint(self.n_actions))
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        return int(self.q(o).argmax(dim=-1).item())

    def _soft_update(self):
        for p, tp in zip(self.q.parameters(), self.t_q.parameters()):
            tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def update(self, batch=128):
        if len(self.buf) < batch:
            return None
        o, a, r, o2, d = self.buf.sample(batch, self.device)
        with torch.no_grad():
            next_action = self.q(o2).argmax(dim=-1, keepdim=True)          # online net picks
            next_q = self.t_q(o2).gather(1, next_action)                    # target net values
            y = r + self.gamma * (1 - d) * next_q
        q = self.q(o).gather(1, a)
        loss = F.mse_loss(q, y)
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.opt.step()
        self._soft_update()
        return float(loss.detach())

    def save(self, path):
        torch.save({"q": self.q.state_dict()}, path)

    def load(self, path):
        sd = torch.load(path, map_location=self.device)
        self.q.load_state_dict(sd["q"])
