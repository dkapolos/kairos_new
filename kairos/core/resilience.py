"""Institutional resilience scoring — the core KAIROS product.

Question this answers (different from crisis prediction): GIVEN a crisis, which
sector-country cells withstand it best, and does Varieties-of-Capitalism (VoC)
institutional structure explain the difference?

For each cell we measure the drawdown in real value added (VA_Q) around each
historical crisis, convert it to a 0-100 resilience score (smaller drawdown =
more resilient), then test whether VoC type / governance (CPI) / complexity (ECI)
explain the cross-cell variation. This is the thesis's institutional edge, made
measurable — and it does NOT require predicting crises, only explaining who
survives them.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from ..data.loader import load_panel

# crisis years that fall inside the EU KLEMS annual panel (1995-2021)
CRISIS_YEARS = {"2008 GFC": 2009, "2012 EuroDebt": 2012, "2020 COVID": 2020}


def _drawdown(series: pd.Series, crisis_year: int, pre: int = 1, post: int = 2) -> float | None:
    """Peak-to-trough fractional drop in VA_Q around the crisis year.
    Peak = level the year BEFORE the crisis; trough = min over the crisis window.
    Returns the drawdown as a positive fraction (0.21 = 21% drop), or None."""
    pre_level = series[series.index <= crisis_year - 1]
    if pre_level.empty:
        return None
    peak = float(pre_level.iloc[-1])          # level the year before the crisis
    window = series[(series.index >= crisis_year) &
                    (series.index <= crisis_year + post)]
    if window.empty or peak <= 0:
        return None
    trough = float(window.min())
    return max(0.0, (peak - trough) / peak)


def cell_resilience(sector: str = "C") -> pd.DataFrame:
    """Per-country resilience for one sector: drawdown in each crisis + a combined
    0-100 resilience score (100 = no drop, 0 = worst drop in the panel)."""
    from ..data.loader import load_cells
    p = load_panel(sector=sector)
    # CPI (governance proxy) lives in the cross-sectional loader, not the panel
    try:
        cells = load_cells(sector=sector, year=2021)
        cpi_map = dict(zip(cells["country"], cells["CPI"])) if "CPI" in cells else {}
    except Exception:  # noqa: BLE001
        cpi_map = {}
    rows = []
    for country, g in p.groupby("country"):
        g = g.sort_values("year").set_index("year")
        va = g["VA_Q"]
        rec = {"country": country, "voc": g["voc"].iloc[0],
               "CPI": float(cpi_map.get(country, np.nan)),
               "ECI": float(g["ECI"].iloc[-1]) if "ECI" in g else np.nan}
        dds = []
        for cname, cyear in CRISIS_YEARS.items():
            dd = _drawdown(va, cyear)
            rec[f"drawdown_{cyear}"] = round(dd, 4) if dd is not None else np.nan
            if dd is not None:
                dds.append(dd)
        rec["mean_drawdown"] = round(float(np.mean(dds)), 4) if dds else np.nan
        rows.append(rec)
    df = pd.DataFrame(rows)
    # convert mean drawdown -> 0-100 resilience via min-max normalization (NOT
    # rank-based: a single extreme-drawdown country will compress every other
    # country's score toward 100, changing the spread though not the order)
    valid = df["mean_drawdown"].notna()
    if valid.sum() > 1:
        dd = df.loc[valid, "mean_drawdown"]
        # smaller drawdown -> higher score
        score = 100 * (1 - (dd - dd.min()) / (dd.max() - dd.min() + 1e-9))
        df.loc[valid, "resilience_score"] = score.round(1)
    df = df.sort_values("resilience_score", ascending=False, na_position="last")
    return df.reset_index(drop=True)


def voc_explains_resilience(sector: str = "C") -> dict:
    """Test whether VoC type and institutional quality explain resilience across
    cells. Returns group means by VoC, plus a simple regression of resilience on
    CPI (governance) and ECI (complexity)."""
    import statsmodels.api as sm
    df = cell_resilience(sector)
    d = df.dropna(subset=["resilience_score"])
    if len(d) < 6:
        return {"sector": sector, "error": "too few cells with data"}

    # group means by VoC type
    voc_means = (d.groupby("voc")["resilience_score"]
                 .agg(["mean", "count"]).round(2).to_dict("index"))

    # regression: resilience ~ CPI + ECI + VoC dummies
    reg = d.dropna(subset=["CPI", "ECI"]).copy()
    out_reg = {}
    if len(reg) >= 8:
        X = reg[["CPI", "ECI"]].copy()
        # add VoC dummies (MME, DME; CME = baseline)
        for t in ("MME", "DME"):
            X[f"voc_{t}"] = (reg["voc"] == t).astype(float)
        X = sm.add_constant(X)
        y = reg["resilience_score"]
        try:
            res = sm.OLS(y, X).fit()
            out_reg = {
                "r2": round(float(res.rsquared), 3),
                "coefficients": {k: round(float(v), 3) for k, v in res.params.items()},
                "pvalues": {k: round(float(v), 3) for k, v in res.pvalues.items()},
                "n": int(res.nobs),
            }
        except Exception as e:  # noqa: BLE001
            out_reg = {"error": str(e)}

    # rank VoC types by mean resilience
    ranked = sorted(voc_means.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    most, least = ranked[0][0], ranked[-1][0]
    return {
        "sector": sector,
        "voc_means": voc_means,
        "most_resilient_voc": most,
        "least_resilient_voc": least,
        "regression": out_reg,
        "interpretation": (
            f"In sector {sector}, {most} economies were most resilient and {least} "
            f"least resilient to historical crises (mean drawdown-based score). "
            + (f"Institutional factors explain R²={out_reg.get('r2')} of the "
               f"cross-cell variation." if out_reg.get("r2") is not None else "")),
    }


def resilience_ranking(sector: str = "C", top: int = 10) -> dict:
    """Top/bottom resilient cells for a sector — the headline product output."""
    df = cell_resilience(sector)
    d = df.dropna(subset=["resilience_score"])
    cols = ["country", "voc", "resilience_score", "mean_drawdown"]
    return {
        "sector": sector,
        "most_resilient": d.head(top)[cols].to_dict("records"),
        "least_resilient": d.tail(5)[cols].to_dict("records"),
        "n_cells": int(len(d)),
    }


def walk_forward_resilience(sector: str = "C") -> dict:
    """Out-of-sample test of the institutional-resilience claim.

    The in-sample regression (voc_explains_resilience) can overfit: it scores
    cells on the same crises it then 'explains'. Walk-forward fixes this:

      For each crisis k (chronological), we LEARN the VoC->resilience relationship
      using ONLY the crises before k, then PREDICT which cells will be resilient in
      crisis k, and compare to what actually happened. We report the rank
      correlation (Spearman) between predicted and realized resilience per held-out
      crisis. Positive correlation = the institutional signal genuinely generalizes
      to an unseen crisis, not just fits the past.
    """
    from scipy.stats import spearmanr
    from ..data.loader import load_panel, load_cells
    p = load_panel(sector=sector)
    try:
        cells = load_cells(sector=sector, year=2021)
        cpi_map = dict(zip(cells["country"], cells["CPI"])) if "CPI" in cells else {}
    except Exception:  # noqa: BLE001
        cpi_map = {}

    crises = sorted(CRISIS_YEARS.items(), key=lambda kv: kv[1])  # chronological
    # per-cell drawdown for every crisis
    dd_by_cell = {}
    voc_by_cell = {}
    for country, g in p.groupby("country"):
        g = g.sort_values("year").set_index("year")
        va = g["VA_Q"]
        voc_by_cell[country] = g["voc"].iloc[0]
        dd_by_cell[country] = {cyear: _drawdown(va, cyear) for _, cyear in crises}

    folds = []
    for i in range(1, len(crises)):
        test_name, test_year = crises[i]
        train_years = [cy for _, cy in crises[:i]]
        # train: mean drawdown over prior crises, per VoC group
        voc_train_dd = {}
        for c, voc in voc_by_cell.items():
            past = [dd_by_cell[c][y] for y in train_years if dd_by_cell[c].get(y) is not None]
            if past:
                voc_train_dd.setdefault(voc, []).append(np.mean(past))
        voc_pred = {v: np.mean(vals) for v, vals in voc_train_dd.items()}  # lower dd = more resilient
        # predict resilience rank for test crisis from each cell's VoC (lower predicted dd -> higher rank)
        preds, actuals = [], []
        for c, voc in voc_by_cell.items():
            actual_dd = dd_by_cell[c].get(test_year)
            if actual_dd is None or voc not in voc_pred:
                continue
            preds.append(-voc_pred[voc])      # higher = predicted more resilient
            actuals.append(-actual_dd)        # higher = actually more resilient
        if len(preds) >= 5:
            rho, pval = spearmanr(preds, actuals)
            folds.append({"held_out_crisis": test_name, "test_year": test_year,
                          "n_cells": len(preds),
                          "spearman_rho": round(float(rho), 3),
                          "p_value": round(float(pval), 3),
                          "trained_on": [c for c, _ in crises[:i]]})
    rhos = [f["spearman_rho"] for f in folds if f["spearman_rho"] == f["spearman_rho"]]
    mean_rho = round(float(np.mean(rhos)), 3) if rhos else None
    verdict = ("generalizes (institutional signal predicts unseen crises)"
               if mean_rho and mean_rho > 0.3 else
               "weak generalization" if mean_rho and mean_rho > 0.1 else
               "does not generalize out-of-sample")
    return {"sector": sector, "folds": folds, "mean_spearman_rho": mean_rho,
            "verdict": verdict,
            "caveat": "Only %d held-out crises — small-sample; treat as indicative."
                      % len(folds)}
