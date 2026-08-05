"""Training loop for the MADDPG competitive module."""
from __future__ import annotations
import json
import numpy as np
from rich.console import Console
from rich.progress import track

from ..core.config import CFG
from .market_env import MarketEnv
from .maddpg import MADDPG

console = Console()


def train_maddpg(episodes: int = 300, n_agents: int = 3, seed: int = 0):
    env = MarketEnv(n_agents=n_agents, seed=seed)
    algo = MADDPG(n_agents, env.obs_dim, env.act_dim)
    console.print(f"[bold]Training MADDPG[/] on device = [cyan]{algo.device}[/], "
                  f"{n_agents} agents, {episodes} episodes")

    # Domain-randomize crisis_bias per episode so the trained policy actually
    # generalizes across crisis regimes, since inference now conditions the
    # environment on the real per-sector/quarter nowcast (kairos/agents/
    # decision.py's agent_competitive_rl) instead of always using bias=0.
    bias_rng = np.random.default_rng(seed + 1)
    ep_returns = []
    for ep in track(range(episodes), description="MADDPG"):
        env.crisis_bias = float(bias_rng.uniform(-0.3, 0.3))
        obs = env.reset()
        noise = max(0.02, 0.3 * (1 - ep / episodes))   # decay exploration
        ep_r = np.zeros(n_agents)
        done = False
        while not done:
            act = algo.act(obs, noise=noise)
            obs2, rew, done, _ = env.step(act)
            algo.buf.add(np.array(obs), act, rew, np.array(obs2), float(done))
            obs = obs2
            ep_r += rew
            algo.update()
        ep_returns.append(ep_r.tolist())

    out = CFG.out_dir / "maddpg_policy.pt"
    algo.save(out)
    curve = CFG.out_dir / "maddpg_returns.json"
    curve.write_text(json.dumps(ep_returns))
    console.print(f"[green]Saved policy → {out}[/]")

    _plot(ep_returns)
    final = np.mean(ep_returns[-20:], axis=0)
    console.print(f"[bold]Final avg return per agent (last 20 eps):[/] "
                  + ", ".join(f"A{i}={v:.2f}" for i, v in enumerate(final)))
    return algo


def _plot(ep_returns):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arr = np.array(ep_returns)
        plt.figure(figsize=(8, 4.5))
        for i in range(arr.shape[1]):
            sm = np.convolve(arr[:, i], np.ones(15) / 15, mode="valid")
            plt.plot(sm, label=f"Agent {i}" + (" (KAIROS)" if i == 0 else ""))
        plt.xlabel("Episode"); plt.ylabel("Return (15-ep moving avg)")
        plt.title("MADDPG competitive learning"); plt.legend(); plt.tight_layout()
        p = CFG.out_dir / "maddpg_returns.png"
        plt.savefig(p, dpi=120)
        console.print(f"[green]Saved training curve → {p}[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Plot skipped: {e}[/]")
