"""MC-3 — Bootstrap inference + Model Confidence Set (MCS).

Two tools that put error bars on the headline numbers:

  1. block_bootstrap_ci: moving-block bootstrap (preserves time-series
     dependence) for 95% confidence intervals on quantities like resilience
     scores, spillover elasticities, or any statistic computed from a panel.

  2. model_confidence_set: Hansen-Lunde-Nason (2011) MCS, range statistic T_R over
     all pairwise loss differentials (not an average-vs-mean shortcut). Given a set
     of models with per-period losses, returns the subset that is statistically
     indistinguishable from the best at a chosen confidence level — so you report
     "these N models are in the 90% MCS" rather than over-claiming a single winner.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# 1. Moving-block bootstrap for confidence intervals
# ----------------------------------------------------------------------
def moving_block_bootstrap(x: np.ndarray, stat_fn, n_boot: int = 1000,
                           block: int | None = None, seed: int = 0) -> dict:
    """Bootstrap a statistic of a (possibly autocorrelated) series with the
    moving-block bootstrap. Returns point estimate + 95% CI."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 8:
        return {"error": "series too short for bootstrap"}
    if block is None:
        block = max(2, int(round(n ** (1 / 3))))   # rule-of-thumb block length
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block + 1
    point = float(stat_fn(x))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max, size=n_blocks)
        sample = np.concatenate([x[s:s + block] for s in starts])[:n]
        boot[b] = stat_fn(sample)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"point": round(point, 4), "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4), "n_boot": n_boot,
            "block_length": block, "se_boot": round(float(boot.std()), 4)}


def bootstrap_resilience_ci(sector: str = "C", n_boot: int = 1000) -> dict:
    """95% CIs for mean resilience by VoC type, via block bootstrap over the
    per-cell drawdown series of each crisis."""
    from ..core.resilience import cell_resilience
    df = cell_resilience(sector).dropna(subset=["resilience_score"])
    out = {}
    for voc, g in df.groupby("voc"):
        scores = g["resilience_score"].to_numpy()
        if len(scores) >= 3:
            # i.i.d. bootstrap over cells (cross-section, no time order here)
            rng = np.random.default_rng(0)
            boot = [np.mean(rng.choice(scores, len(scores), replace=True))
                    for _ in range(n_boot)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out[voc] = {"mean": round(float(scores.mean()), 2),
                        "ci_low": round(float(lo), 2),
                        "ci_high": round(float(hi), 2), "n_cells": int(len(scores))}
    # do CME and MME confidence intervals overlap? (key institutional claim)
    overlap = None
    if "CME" in out and "MME" in out:
        overlap = not (out["CME"]["ci_low"] > out["MME"]["ci_high"] or
                       out["MME"]["ci_low"] > out["CME"]["ci_high"])
    return {"sector": sector, "by_voc": out,
            "cme_mme_ci_overlap": overlap,
            "interpretation": (
                "CME and MME resilience CIs do NOT overlap → the institutional "
                "difference is statistically distinguishable."
                if overlap is False else
                "CME and MME resilience CIs overlap → the institutional difference "
                "is not statistically clear at 95% (small sample).")}


# ----------------------------------------------------------------------
# 2. Model Confidence Set (Hansen-Lunde-Nash 2011), bootstrap version
# ----------------------------------------------------------------------
def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10,
                         n_boot: int = 1000, block: int | None = None,
                         seed: int = 0) -> dict:
    """Given a DataFrame of per-observation losses (rows = observations,
    columns = models), return the Model Confidence Set: the subset of models that
    are statistically indistinguishable from the best at confidence 1-alpha.

    Hansen, Lunde & Nason (2011) range statistic T_R over ALL PAIRWISE loss
    differentials d_ij = L_i - L_j (not each model vs the cross-sectional
    average — that's a common shortcut but not the published test), with a
    moving-block bootstrap null distribution and the paper's elimination
    rule (drop the model with the highest average standardized loss vs the
    rest of the surviving set).
    """
    L = losses.dropna(axis=0, how="any").to_numpy(float)
    models = list(losses.columns)
    n, m = L.shape
    if n < 8 or m < 2:
        return {"error": "need >=8 obs and >=2 models"}
    if block is None:
        block = max(2, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)

    def boot_indices():
        n_blocks = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        return np.concatenate([np.arange(s, s + block) for s in starts])[:n]

    # pre-draw bootstrap index sets (shared across elimination rounds)
    boot_idx = [boot_indices() for _ in range(n_boot)]
    surviving = list(range(m))
    eliminated = []

    while len(surviving) > 1:
        sub = L[:, surviving]                    # (n, k)
        k = len(surviving)
        means = sub.mean(axis=0)                 # (k,)
        # pairwise mean loss differentials d_ij = mean(L_i) - mean(L_j)
        dbar = means[:, None] - means[None, :]    # (k, k)

        # bootstrap distribution of dbar*_ij, recentered on the OBSERVED
        # dbar_ij (standard MCS bootstrap: approximates the sampling
        # distribution of the differential around its true value, using the
        # SAME block-bootstrap index sets across elimination rounds)
        boot_dbar = np.empty((n_boot, k, k))
        for b, idx in enumerate(boot_idx):
            bm = sub[idx].mean(axis=0)
            boot_dbar[b] = (bm[:, None] - bm[None, :]) - dbar
        var_ij = boot_dbar.var(axis=0, ddof=1) + 1e-12
        t_ij = dbar / np.sqrt(var_ij)
        np.fill_diagonal(t_ij, 0.0)
        T_R = float(np.max(np.abs(t_ij)))

        boot_t = boot_dbar / np.sqrt(var_ij)[None, :, :]
        for b in range(n_boot):
            np.fill_diagonal(boot_t[b], 0.0)
        boot_max = np.max(np.abs(boot_t), axis=(1, 2))
        p_val = float(np.mean(boot_max >= T_R))

        if p_val < alpha:
            # published elimination rule: drop the model with the highest
            # average standardized loss vs the rest of the surviving set
            avg_t = t_ij.sum(axis=1) / max(k - 1, 1)
            worst_local = int(np.argmax(avg_t))
            eliminated.append({"model": models[surviving[worst_local]],
                               "p_value": round(p_val, 3),
                               "mean_loss": round(float(means[worst_local]), 4)})
            surviving.pop(worst_local)
        else:
            break

    mcs = [models[i] for i in surviving]
    return {"confidence": round(1 - alpha, 2),
            "mcs_models": mcs,
            "n_in_mcs": len(mcs),
            "eliminated": eliminated,
            "all_models": models,
            "interpretation": (
                f"{len(mcs)} of {m} models are in the {int((1-alpha)*100)}% Model "
                f"Confidence Set (statistically indistinguishable from the best). "
                f"Eliminated: {', '.join(e['model'] for e in eliminated) or 'none'}.")}


def mcs_forecast_methods(sector: str = "C", n_boot: int = 500) -> dict:
    """Build per-cell forecast losses for several methods on one sector and run
    the MCS. Methods: naive (last value), mean, AR(1), linear trend. Loss =
    squared one-step error over the panel's later years (pseudo out-of-sample)."""
    from ..data.loader import load_panel
    p = load_panel(sector=sector)
    losses = {"naive": [], "mean": [], "ar1": [], "trend": []}
    for _, g in p.groupby("country"):
        va = g.sort_values("year")["VA_Q"].to_numpy(float)
        if len(va) < 10:
            continue
        # one-step-ahead over the last 6 points
        for t in range(len(va) - 6, len(va)):
            hist = va[:t]
            if len(hist) < 4:
                continue
            actual = va[t]
            naive = hist[-1]
            mean = hist.mean()
            # AR(1)
            try:
                b = np.polyfit(hist[:-1], hist[1:], 1)
                ar1 = b[0] * hist[-1] + b[1]
            except Exception:  # noqa: BLE001
                ar1 = naive
            # linear trend
            try:
                tr = np.polyfit(np.arange(len(hist)), hist, 1)
                trend = tr[0] * len(hist) + tr[1]
            except Exception:  # noqa: BLE001
                trend = naive
            sc = actual if actual != 0 else 1.0
            losses["naive"].append(((actual - naive) / sc) ** 2)
            losses["mean"].append(((actual - mean) / sc) ** 2)
            losses["ar1"].append(((actual - ar1) / sc) ** 2)
            losses["trend"].append(((actual - trend) / sc) ** 2)
    n = min(len(v) for v in losses.values())
    if n < 8:
        return {"error": "not enough forecast points for MCS"}
    df = pd.DataFrame({k: v[:n] for k, v in losses.items()})
    res = model_confidence_set(df, alpha=0.10, n_boot=n_boot)
    res["sector"] = sector
    res["mean_losses"] = {k: round(float(np.mean(v[:n])), 4) for k, v in losses.items()}
    return res
