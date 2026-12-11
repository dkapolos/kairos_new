"""Training loop for the DQN option-exercise policy (Agent 8.5)."""
from __future__ import annotations
import json
import numpy as np
from rich.console import Console
from rich.progress import track

from ..core.config import CFG
from .option_exercise_env import OptionExerciseEnv
from .dqn import DQN

console = Console()


def train_dqn_option_exercise(episodes: int = 500, seed: int = 0):
    env = OptionExerciseEnv(seed=seed)
    algo = DQN(env.obs_dim, env.n_actions)
    console.print(f"[bold]Training DQN (option exercise)[/] on device = "
                  f"[cyan]{algo.device}[/], {episodes} episodes")

    rng = np.random.default_rng(seed + 1)
    ep_returns = []
    for ep in track(range(episodes), description="DQN-option-exercise"):
        eps = max(algo.eps_end, algo.eps_start * (1 - ep / episodes))
        # domain-randomize S0/sigma/K per episode so the policy generalizes
        # across cells with different volatility/moneyness, same reasoning
        # train_maddpg gives for randomizing crisis_bias per episode.
        S0 = float(rng.uniform(0.5, 1.5))
        sigma = float(rng.uniform(0.15, 0.6))
        env = OptionExerciseEnv(S0=S0, K=1.0, sigma=sigma,
                                seed=int(rng.integers(0, 2**31)))
        obs = env.reset()
        ep_r = 0.0
        done = False
        while not done:
            act = algo.act(obs, eps=eps)
            obs2, rew, done, _info = env.step(act)
            algo.buf.add(obs, act, rew, obs2, float(done))
            obs = obs2
            ep_r += rew
            algo.update()
        ep_returns.append(ep_r)

    out = CFG.out_dir / "dqn_option_exercise_policy.pt"
    algo.save(out)
    curve = CFG.out_dir / "dqn_option_exercise_returns.json"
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
        plt.xlabel("Episode"); plt.ylabel("Return (15-ep moving avg)")
        plt.title("DQN option-exercise learning"); plt.tight_layout()
        p = CFG.out_dir / "dqn_option_exercise_returns.png"
        plt.savefig(p, dpi=120)
        console.print(f"[green]Saved training curve → {p}[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Plot skipped: {e}[/]")
