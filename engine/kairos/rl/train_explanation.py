"""Training loop for the DQN explanation-element policy (Agent 7.6).

Each "episode" is one random case (contextual bandit, 1-step) — cheap, so a
higher default episode count than the multi-step agents is reasonable."""
from __future__ import annotations
import json
import numpy as np
from rich.console import Console
from rich.progress import track

from ..core.config import CFG
from .explanation_env import ExplanationEnv
from .dqn import DQN

console = Console()


def train_dqn_explanation(episodes: int = 400, seed: int = 0):
    env = ExplanationEnv(seed=seed)
    algo = DQN(env.obs_dim, env.n_actions)
    console.print(f"[bold]Training DQN (explanation policy)[/] on device = "
                  f"[cyan]{algo.device}[/], {episodes} episodes")

    ep_returns = []
    for ep in track(range(episodes), description="DQN-explanation"):
        eps = max(algo.eps_end, algo.eps_start * (1 - ep / episodes))
        obs = env.reset()
        act = algo.act(obs, eps=eps)
        obs2, rew, done, _info = env.step(act)
        algo.buf.add(obs, act, rew, obs2, float(done))
        algo.update()
        ep_returns.append(rew)

    out = CFG.out_dir / "dqn_explanation_policy.pt"
    algo.save(out)
    curve = CFG.out_dir / "dqn_explanation_returns.json"
    curve.write_text(json.dumps(ep_returns))
    console.print(f"[green]Saved policy → {out}[/]")

    _plot(ep_returns)
    console.print(f"[bold]Final avg return (last 20 eps):[/] {np.mean(ep_returns[-20:]):.3f}")
    return algo


def _plot(ep_returns):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arr = np.array(ep_returns)
        plt.figure(figsize=(8, 4.5))
        if len(arr) >= 15:
            plt.plot(np.convolve(arr, np.ones(15) / 15, mode="valid"))
        else:
            plt.plot(arr)
        plt.xlabel("Episode"); plt.ylabel("Reward (15-ep moving avg)")
        plt.title("DQN explanation-policy learning"); plt.tight_layout()
        p = CFG.out_dir / "dqn_explanation_returns.png"
        plt.savefig(p, dpi=120)
        console.print(f"[green]Saved training curve → {p}[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Plot skipped: {e}[/]")
