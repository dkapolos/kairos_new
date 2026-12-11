"""Data-source attention environment (Agent 1.6, SAC).

nowcasting.py's _assemble() already hand-weights its leading-indicator
sources via _lead_weight() (a fixed, empirically-derived weight per source).
This environment lets an RL policy learn a PER-MONTH attention distribution
over the same sources instead of one static weight — the policy walks a
historical panel for a sector and is rewarded for producing a composite
signal that rises before the 3 known crises (2008 GFC, 2020 COVID, 2022
Energy) and stays flat in calm months, using the exact same crisis-window /
orientation machinery nowcasting.py itself uses (_orient_to_crisis,
_CRISIS_ONSETS) so the reward is literally "does the learned composite do
the one job the whole factor model exists to do".

`live` (default False) selects which panel: live=False is the OFFLINE
synthetic fallback (_assemble's live=False path never makes network calls
and always returns _synthetic_hf() — a single embedded, COVID-shaped dip
over 60 months starting 2019-01, NOT "cached real history") — fast and
deterministic, good for tests and quick iteration, but it only ever
contains 2-3 of the 12 canonical sources and only genuinely represents ONE
of the three named crises (2008 isn't even in its date range; 2022 gets a
positive training LABEL with no real embedded signal to back it, which is
closer to label noise than a lesson). live=True walks the REAL historical
panel (same live fetchers nowcasting.nowcast()/backtest_lead_time() use,
spanning back to the 1990s where available) — the only mode in which this
agent's reward is actually evaluating real crisis-detection behavior rather
than a synthetic stand-in. Training on live=True makes real network calls
once at construction (not per-episode), typically tens of seconds.

Action (continuous, [-1,1]^12): raw attention logits over the 12 canonical
sources; step() applies softmax internally, so the agent never has to learn
to produce an already-normalized distribution itself.

Observation (26): per source [z-value or 0 if absent this month, presence
flag] (24) + [progress t/max_steps, previous composite_z] (2).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# Canonical, order-fixed source slots (a subset of these is present for any
# given sector/vintage; absent ones are zero-filled with presence flag 0, so
# obs/action dims stay stable across sectors). oecd_cli deliberately excluded
# — nowcasting.py already dropped it from the live assemble (see its
# docstring: two diagnostics showed it adds no usable signal).
SOURCES: list[str] = [
    "activity", "trends", "tone", "yield_curve", "unemployment_inv", "retail",
    "credit_spread_inv", "epu_inv", "ciss_inv", "imf_gdp_growth",
    "equity_vol_inv", "news_sentiment",
]
N_SOURCES = len(SOURCES)


def _label_series(index: pd.DatetimeIndex) -> np.ndarray:
    """+1 in the 6 months before a known crisis onset, 0 in the 3 months
    at/after onset (excluded from "calm" so a genuinely bad-economy month
    right after onset doesn't get scored as calm — same convention
    nowcasting._lead_weight uses), -1 otherwise."""
    from .. import core  # noqa: F401  (ensures package import order is stable)
    from ..core.nowcasting import _CRISIS_ONSETS
    labels = np.full(len(index), -1, dtype=np.float32)
    for onset_str in _CRISIS_ONSETS.values():
        onset = pd.Timestamp(onset_str)
        pre = np.asarray((index >= onset - pd.DateOffset(months=6)) & (index < onset))
        post = np.asarray((index >= onset) & (index < onset + pd.DateOffset(months=3)))
        labels[post] = 0.0
        labels[pre] = 1.0    # pre takes priority if windows overlap
    return labels


class AttentionEnv:
    def __init__(self, sector: str = "M", seed: int = 0, max_steps: int = 24,
                 live: bool = False):
        from ..core.nowcasting import _assemble, _orient_to_crisis
        self.sector = sector
        self.live = live
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 2 * N_SOURCES + 2
        self.act_dim = N_SOURCES
        self.max_steps = max_steps

        df, _sources = _assemble(live=live, sector=sector)
        z = (df - df.mean()) / (df.std() + 1e-9)
        oriented = _orient_to_crisis(z) if len(z.columns) else z
        self.index = oriented.index   # exposed so callers can date-align a
                                       # rollout's composite_z series against
                                       # real calendar months (e.g. a head-to-
                                       # head backtest vs nowcasting.py's DFM)
        # reindex to the fixed canonical column order; missing columns become
        # all-NaN (presence flag will be 0, value 0 after fillna below).
        present = pd.DataFrame(index=oriented.index)
        self.presence = np.zeros((len(oriented), N_SOURCES), dtype=np.float32)
        for j, src in enumerate(SOURCES):
            if src in oriented.columns:
                present[src] = oriented[src]
                self.presence[:, j] = 1.0
            else:
                present[src] = 0.0
        self.values = present.fillna(0.0).to_numpy(dtype=np.float32)
        self.labels = _label_series(oriented.index)
        self.n_months = len(oriented.index)
        self.max_steps = min(self.max_steps, max(2, self.n_months - 1))
        self.reset()

    def reset(self, start: int | None = None):
        """start=None picks a random training window; pass an explicit start
        (e.g. n_months - max_steps, the most recent window) for inference
        rollouts that should reflect the latest data rather than a random
        historical slice."""
        if start is not None:
            self.start = int(np.clip(start, 0, max(0, self.n_months - 1)))
        else:
            hi = max(1, self.n_months - self.max_steps)
            self.start = int(self.rng.integers(0, hi)) if hi > 1 else 0
        self.t = 0
        self.prev_composite = 0.0
        return self._obs()

    def _row(self, t: int) -> int:
        return min(self.start + t, self.n_months - 1)

    def _obs(self):
        i = self._row(self.t)
        return np.concatenate([
            self.values[i], self.presence[i],
            [self.t / self.max_steps, self.prev_composite],
        ]).astype(np.float32)

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        weights = np.exp(action - action.max())
        weights = weights / weights.sum()

        i = self._row(self.t)
        composite = float(np.dot(weights, self.values[i]))
        label = float(self.labels[i])
        reward = label * composite - 0.01 * abs(composite)

        self.prev_composite = composite
        self.t += 1
        done = self.t >= self.max_steps
        info = {"composite_z": composite, "label": label, "weights": weights}
        return self._obs(), float(reward), done, info
