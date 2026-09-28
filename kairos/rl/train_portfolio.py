"""Training loop for the PPO portfolio/allocation optimizer (Agent 3.5)."""
from __future__ import annotations
import json
import numpy as np
from rich.console import Console
from rich.progress import track

from ..core.config import CFG
from .portfolio_env import PortfolioEnv, N_MAX_ASSETS
from .ppo import PPO, RolloutBuffer

console = Console()
_POOL = [f"C{i}" for i in range(N_MAX_ASSETS)]


def _synthetic_universe(rng: np.random.Generator):
    """A random subset of the country pool with synthetic growth/crisis/
    supply-chain-risk figures — PPO never sees real country codes during
    training (that's supplied at inference from real state); domain
    randomization over the SHAPE of the problem (how many active assets,
    how spread their risk/growth are) is what lets the trained policy
    generalize to whatever real panel it's asked to allocate over."""
    k = int(rng.integers(5, N_MAX_ASSETS + 1))
    countries = list(rng.choice(_POOL, size=k, replace=False))
    growth = {c: float(rng.normal(0.02, 0.03)) for c in countries}
    crisis_prob = {c: float(np.clip(rng.beta(2, 5), 0, 1)) for c in countries}
    sc_risk = {c: float(np.clip(rng.normal(35, 20), 0, 100)) for c in countries}
    return growth, crisis_prob, sc_risk


def train_ppo_portfolio(episodes: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    growth, cp, sc = _synthetic_universe(rng)
    env = PortfolioEnv(growth, cp, sc, seed=seed)
    algo = PPO(env.obs_dim, env.act_dim)
    console.print(f"[bold]Training PPO (portfolio)[/] on device = [cyan]{algo.device}[/], "
                  f"{episodes} episodes")

    ep_returns = []
    for _ep in track(range(episodes), description="PPO-portfolio"):
        growth, cp, sc = _synthetic_universe(rng)
        bias = float(rng.uniform(-0.3, 0.3))
        env = PortfolioEnv(growth, cp, sc, seed=int(rng.integers(0, 2**31)), crisis_bias=bias)
        obs = env.reset()
        buf = RolloutBuffer()
        ep_r = 0.0
        done = False
        last_val = 0.0
        while not done:
            act, logp, val = algo.act(obs)
            obs2, rew, done, _info = env.step(act)
            buf.add(obs, act, logp, rew, val, float(done))
            obs = obs2
            ep_r += rew
            if done:
                last_val = 0.0
        algo.update(buf, last_val=last_val)
        ep_returns.append(ep_r)

    out = CFG.out_dir / "ppo_portfolio_policy.pt"
    algo.save(out)
    curve = CFG.out_dir / "ppo_portfolio_returns.json"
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
        plt.title("PPO portfolio learning"); plt.tight_layout()
        p = CFG.out_dir / "ppo_portfolio_returns.png"
        plt.savefig(p, dpi=120)
        console.print(f"[green]Saved training curve → {p}[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Plot skipped: {e}[/]")
