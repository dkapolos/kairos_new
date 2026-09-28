"""Training loop for the SAC supply-chain mitigation policy (Agent 4.5)."""
from __future__ import annotations
import json
import numpy as np
from rich.console import Console
from rich.progress import track

from ..core.config import CFG
from .supply_chain_env import SupplyChainPolicyEnv
from .sac import SAC

console = Console()
_VOCS = ["CME", "MME", "DME"]


def train_sac_supply_chain(episodes: int = 300, seed: int = 0):
    env = SupplyChainPolicyEnv(voc="MME", seed=seed)
    algo = SAC(env.obs_dim, env.act_dim)
    console.print(f"[bold]Training SAC (supply-chain policy)[/] on device = "
                  f"[cyan]{algo.device}[/], {episodes} episodes")

    # Domain-randomize voc + crisis_bias per episode (same reasoning as
    # train_maddpg's crisis_bias randomization) so the policy generalizes
    # across the varieties-of-capitalism regimes and crisis intensities it
    # will actually be conditioned on at inference time.
    rng = np.random.default_rng(seed + 1)
    ep_returns = []
    for _ep in track(range(episodes), description="SAC-supply-chain"):
        voc = _VOCS[int(rng.integers(0, len(_VOCS)))]
        bias = float(rng.uniform(-0.3, 0.3))
        env = SupplyChainPolicyEnv(voc=voc, seed=int(rng.integers(0, 2**31)), crisis_bias=bias)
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

    out = CFG.out_dir / "sac_supply_chain_policy.pt"
    algo.save(out)
    curve = CFG.out_dir / "sac_supply_chain_returns.json"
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
        plt.title("SAC supply-chain policy learning"); plt.tight_layout()
        p = CFG.out_dir / "sac_supply_chain_returns.png"
        plt.savefig(p, dpi=120)
        console.print(f"[green]Saved training curve → {p}[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Plot skipped: {e}[/]")
