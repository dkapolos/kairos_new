"""Head-to-head: does Agent 1.6's RL-learned attention composite detect the
3 known crises better than the Dynamic Factor Model nowcast() already uses
in production?

Motivation (see kairos/rl/attention_env.py's docstring): Agent 1.6's learned
per-month source weights currently have NO effect on the crisis_probability
the rest of the system (twin, NPV, portfolio decisions) actually uses —
nowcast() builds that number from a DFM/PCA factor with no RL involvement at
all. Before wiring the RL composite into anything real, it has to actually
beat (or at least match) what's already in production, on the SAME test.

Detection logic here is a deliberately simpler, single-fixed-series version
of nowcasting.backtest_lead_time()'s method (calibrated persistent-alarm
threshold-crossing in a 12-month pre-crisis window) — reimplemented rather
than imported so this stays a read-only comparison tool that can never
perturb backtest_lead_time()'s own tested behavior.

Honesty caveat, reported in every result: nowcasting.backtest_lead_time()
recomputes LEAVE-ONE-CRISIS-OUT source weights per crisis (so no crisis's
own window informs the weights used to score it). The RL policy compared
here is ONE already-trained policy over ALL 3 crises with no such exclusion
— an easier setting for the RL side. This is a first, honest look, not a
methodologically matched comparison; a rigorous version would retrain 3
policies, each excluding one crisis's window from AttentionEnv's reward.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from ..core.config import CFG
from ..core.nowcasting import _CRISIS_ONSETS
from ..rl.attention_env import AttentionEnv
from ..rl.sac import SAC


def _detect(prob: pd.Series, crises: dict[str, str],
           calibrate_pct: float = 0.85, persistence: int = 2) -> dict:
    """Single-series version of backtest_lead_time()'s detection logic: one
    calibrated threshold, one persistent-alarm mask, checked against every
    crisis's own 12-month pre-onset window."""
    threshold = float(np.quantile(prob.values, calibrate_pct))
    above = (prob > threshold).astype(int)
    run = above * (above.groupby((above != above.shift()).cumsum()).cumcount() + 1)
    persistent_alarm = (run >= persistence)

    results = []
    covered = set()
    for name, onset_str in crises.items():
        onset = pd.Timestamp(onset_str)
        window_start = onset - pd.DateOffset(months=12)
        win_mask = (prob.index >= window_start) & (prob.index <= onset)
        in_window = persistent_alarm[win_mask]
        if in_window.empty:
            results.append({"crisis": name, "in_sample": False,
                            "detected": None, "lead_months": None})
            continue
        post = (prob.index >= onset) & (prob.index < onset + pd.DateOffset(months=3))
        covered.update(prob.index[win_mask]); covered.update(prob.index[post])
        fired = in_window[in_window]
        if len(fired):
            first = fired.index[0]
            lead = (onset.to_period("M") - first.to_period("M")).n
            results.append({"crisis": name, "in_sample": True, "detected": True,
                            "first_alert": str(first.date()), "lead_months": int(lead)})
        else:
            results.append({"crisis": name, "in_sample": True, "detected": False,
                            "lead_months": 0})

    calm_mask = ~prob.index.isin(covered)
    calm_alarms = persistent_alarm[calm_mask]
    fp = int(calm_alarms.sum())
    fp_rate = round(fp / int(calm_mask.sum()), 3) if calm_mask.sum() else None
    in_sample = [r for r in results if r.get("in_sample")]
    hits = [r for r in in_sample if r.get("detected")]
    leads = [r["lead_months"] for r in hits if r.get("lead_months")]
    return {
        "threshold": round(threshold, 3), "per_crisis": results,
        "crises_in_sample": len(in_sample), "crises_detected": len(hits),
        "detection_rate": round(len(hits) / len(in_sample), 3) if in_sample else None,
        "avg_lead_months": round(float(np.mean(leads)), 1) if leads else None,
        "false_positive_months": fp, "false_positive_rate": fp_rate,
    }


def _rl_composite_series(sector: str, live: bool) -> tuple[pd.Series, bool]:
    """Roll the trained SAC attention policy deterministically across the
    WHOLE available history (not a training-style random window) and return
    its composite_z as a dated pd.Series. Returns (series, trained) —
    trained=False means no checkpoint existed and this is an untrained
    (random-init) policy, which the caller must surface honestly rather
    than silently reporting as a real result."""
    env = AttentionEnv(sector=sector, live=live, max_steps=10**9)
    algo = SAC(env.obs_dim, env.act_dim)
    path = CFG.out_dir / ("sac_data_attention_policy_live.pt" if live
                          else "sac_data_attention_policy.pt")
    trained = path.exists()
    if trained:
        algo.load(path)

    obs = env.reset(start=0)
    composite = []
    done = False
    while not done:
        act = algo.act(obs, deterministic=True)
        obs, _rew, done, info = env.step(act)
        composite.append(info["composite_z"])
    # reset() scores row 0 only as the FIRST observation, never through
    # step() — each step() call scores rows 1..n_months-1, so `composite`
    # has n_months-1 entries aligned to env.index[1:].
    idx = env.index[1:1 + len(composite)]
    return pd.Series(composite, index=idx), trained


def compare_attention_vs_dfm(sector: str = "M", live: bool = True,
                             calibrate_pct: float = 0.85, persistence: int = 2) -> dict:
    """The actual comparison: production DFM nowcast vs the RL-learned
    attention composite, on the identical detection test, same sector, same
    live/offline data source."""
    from ..core.nowcasting import backtest_lead_time

    dfm = backtest_lead_time(live=live, sector=sector,
                             calibrate_pct=calibrate_pct, persistence=persistence)

    rl_series, trained = _rl_composite_series(sector, live)
    rl = _detect(rl_series, dict(_CRISIS_ONSETS),
                calibrate_pct=calibrate_pct, persistence=persistence)

    return {
        "sector": sector, "live": live, "rl_policy_trained": trained,
        "caveat": ("RL side is ONE policy trained on ALL 3 crises with no "
                  "exclusion; DFM side (backtest_lead_time) recomputes "
                  "leave-one-crisis-out weights per crisis — not a "
                  "methodologically matched comparison, see module docstring."),
        "dfm": {"detection_rate": dfm["detection_rate"],
               "crises_detected": dfm["crises_detected"],
               "crises_in_sample": dfm["crises_in_sample"],
               "avg_lead_months": dfm["avg_lead_months"],
               "false_positive_rate": dfm["false_positive_rate"],
               "per_crisis": dfm["per_crisis"]},
        "rl_attention": {"detection_rate": rl["detection_rate"],
                        "crises_detected": rl["crises_detected"],
                        "crises_in_sample": rl["crises_in_sample"],
                        "avg_lead_months": rl["avg_lead_months"],
                        "false_positive_rate": rl["false_positive_rate"],
                        "per_crisis": rl["per_crisis"]},
    }
