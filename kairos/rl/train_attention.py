"""Training loop for the SAC data-attention module (Agent 1.6)."""
from __future__ import annotations
import json
import numpy as np
from rich.console import Console
from rich.progress import track

from ..core.config import CFG
from .attention_env import AttentionEnv
from .sac import SAC

console = Console()


def train_sac_attention(episodes: int = 300, sector: str = "M", seed: int = 0,
                        live: bool = False):
    """live=False (default) trains on the fast, offline synthetic panel —
    good for tests/quick iteration. live=True trains on the real historical
    panel (network calls made once, at construction) — the mode that
    actually lets this agent's reward evaluate real crisis-detection
    behavior; see AttentionEnv's docstring."""
    env = AttentionEnv(sector=sector, seed=seed, live=live)
    algo = SAC(env.obs_dim, env.act_dim)
    console.print(f"[bold]Training SAC (data attention)[/] on device = [cyan]{algo.device}[/], "
                  f"sector={sector}, live={live}, {episodes} episodes")

    ep_returns = []
    for _ep in track(range(episodes), description="SAC-attention"):
        obs = env.reset()
        ep_r = 0.0
        done = False
        while not done:
            act = algo.act(obs)
            obs2, rew, done, _info = env.step(act)
            algo.buf.add(obs, act, rew, obs2, float(done))
            obs = obs2
            ep_r += rew
            algo.update()
        ep_returns.append(ep_r)

    suffix = "_live" if live else ""
    out = CFG.out_dir / f"sac_data_attention_policy{suffix}.pt"
    algo.save(out)
    curve = CFG.out_dir / f"sac_data_attention_returns{suffix}.json"
    curve.write_text(json.dumps(ep_returns))
    console.print(f"[green]Saved policy → {out}[/]")

    _plot(ep_returns, suffix)
    console.print(f"[bold]Final avg return (last 20 eps):[/] "
                  f"{np.mean(ep_returns[-20:]):.3f}")
    return algo


def _plot(ep_returns, suffix=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arr = np.array(ep_returns)
        plt.figure(figsize=(8, 4.5))
        if len(arr) >= 15:
            sm = np.convolve(arr, np.ones(15) / 15, mode="valid")
            plt.plot(sm)
        else:
            plt.plot(arr)
        plt.xlabel("Episode"); plt.ylabel("Return (15-ep moving avg)")
        plt.title("SAC data-attention learning"); plt.tight_layout()
        p = CFG.out_dir / f"sac_data_attention_returns{suffix}.png"
        plt.savefig(p, dpi=120)
        console.print(f"[green]Saved training curve → {p}[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Plot skipped: {e}[/]")
