"""MADDPG — Multi-Agent Deep Deterministic Policy Gradient (Agent 9.5).

Centralized training, decentralized execution (Lowe et al., 2017):
- Each agent has its own actor pi_i(o_i) -> a_i  (uses only local obs at run time).
- Each agent has a centralized critic Q_i(x, a_1..a_n) that sees the global state
  and the joint action during training, which resolves the non-stationarity that
  makes independent learners fail in multi-agent settings.

Runs on Apple-Silicon MPS (or CPU). Networks are intentionally small so 300
episodes train in a couple of minutes on an M-series Mac.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import CFG


def mlp(sizes, act=nn.ReLU, out_act=nn.Identity):
    layers = []
    for i in range(len(sizes) - 1):
        layers += [nn.Linear(sizes[i], sizes[i + 1]),
                   (act() if i < len(sizes) - 2 else out_act())]
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, act_dim], out_act=nn.Tanh)

    def forward(self, o):
        return self.net(o)


class Critic(nn.Module):
    """Centralized: input is concatenated obs of all agents + all actions."""
    def __init__(self, n, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = mlp([n * (obs_dim + act_dim), hidden, hidden, 1])

    def forward(self, all_obs, all_act):
        x = torch.cat([all_obs, all_act], dim=-1)
        return self.net(x)


class ReplayBuffer:
    def __init__(self, n, obs_dim, act_dim, size=100_000):
        self.n, self.obs_dim, self.act_dim = n, obs_dim, act_dim
        self.size = size
        self.ptr = 0
        self.full = False
        self.o = np.zeros((size, n, obs_dim), np.float32)
        self.a = np.zeros((size, n, act_dim), np.float32)
        self.r = np.zeros((size, n), np.float32)
        self.o2 = np.zeros((size, n, obs_dim), np.float32)
        self.d = np.zeros((size, 1), np.float32)

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def sample(self, batch, device):
        hi = self.size if self.full else self.ptr
        idx = np.random.randint(0, hi, size=batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.o), t(self.a), t(self.r), t(self.o2), t(self.d)

    def __len__(self):
        return self.size if self.full else self.ptr


class MADDPG:
    def __init__(self, n, obs_dim, act_dim, gamma=0.95, tau=0.01, lr=1e-3):
        self.device = torch.device(CFG.torch_device())
        self.n, self.obs_dim, self.act_dim = n, obs_dim, act_dim
        self.gamma, self.tau = gamma, tau

        self.actors = [Actor(obs_dim, act_dim).to(self.device) for _ in range(n)]
        self.critics = [Critic(n, obs_dim, act_dim).to(self.device) for _ in range(n)]
        self.t_actors = [Actor(obs_dim, act_dim).to(self.device) for _ in range(n)]
        self.t_critics = [Critic(n, obs_dim, act_dim).to(self.device) for _ in range(n)]
        for i in range(n):
            self.t_actors[i].load_state_dict(self.actors[i].state_dict())
            self.t_critics[i].load_state_dict(self.critics[i].state_dict())
        self.a_opt = [torch.optim.Adam(self.actors[i].parameters(), lr=lr) for i in range(n)]
        self.c_opt = [torch.optim.Adam(self.critics[i].parameters(), lr=lr) for i in range(n)]
        self.buf = ReplayBuffer(n, obs_dim, act_dim)

    @torch.no_grad()
    def act(self, obs_list, noise=0.1):
        acts = []
        for i in range(self.n):
            o = torch.as_tensor(obs_list[i], device=self.device).unsqueeze(0)
            a = self.actors[i](o).squeeze(0).cpu().numpy()
            a = np.clip(a + noise * np.random.randn(self.act_dim), -1, 1)
            acts.append(a)
        return np.array(acts, dtype=np.float32)

    def _soft_update(self, net, target):
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def update(self, batch=256):
        if len(self.buf) < batch:
            return None
        o, a, r, o2, d = self.buf.sample(batch, self.device)
        B = o.shape[0]
        o_flat = o.reshape(B, -1)
        a_flat = a.reshape(B, -1)
        o2_flat = o2.reshape(B, -1)

        # target next actions from target actors
        with torch.no_grad():
            a2 = torch.stack([self.t_actors[i](o2[:, i]) for i in range(self.n)], dim=1)
            a2_flat = a2.reshape(B, -1)

        losses = []
        for i in range(self.n):
            # critic update
            with torch.no_grad():
                q_next = self.t_critics[i](o2_flat, a2_flat)
                y = r[:, i:i+1] + self.gamma * (1 - d) * q_next
            q = self.critics[i](o_flat, a_flat)
            c_loss = F.mse_loss(q, y)
            self.c_opt[i].zero_grad(); c_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[i].parameters(), 1.0)
            self.c_opt[i].step()

            # actor update: maximize Q wrt agent i's action, others fixed
            a_cur = a.clone()
            a_cur[:, i] = self.actors[i](o[:, i])
            a_cur_flat = a_cur.reshape(B, -1)
            a_loss = -self.critics[i](o_flat, a_cur_flat).mean()
            self.a_opt[i].zero_grad(); a_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 1.0)
            self.a_opt[i].step()
            losses.append((float(c_loss.detach()), float(a_loss.detach())))

        for i in range(self.n):
            self._soft_update(self.actors[i], self.t_actors[i])
            self._soft_update(self.critics[i], self.t_critics[i])
        return losses

    def save(self, path):
        torch.save({f"actor_{i}": self.actors[i].state_dict() for i in range(self.n)}, path)

    def load(self, path):
        sd = torch.load(path, map_location=self.device)
        for i in range(self.n):
            self.actors[i].load_state_dict(sd[f"actor_{i}"])
