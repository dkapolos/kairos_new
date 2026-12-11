"""Backtest the twin's own predictions against realized outcomes.

Every stored vintage (`kairos/core/twin.py`) carries a `nowcast_growth` and a
`crisis_prob` per cell for a specific (country, quarter). Once enough real
time passes, Eurostat eventually publishes the actual annual VA_Q figure for
that same country/year — at which point the vintage's prediction can be
checked against reality instead of only against itself (diff()) or against a
hypothetical (simulate()). This module is that check.

Two views, both keyed on the same underlying rows:
  growth_calibration()      MAE / bias / sign accuracy of nowcast_growth
                             against realized YoY VA_Q growth
  crisis_prob_calibration()  a reliability curve: within each predicted
                             crisis_prob bucket, what fraction of
                             (country, quarter) observations actually
                             realized negative growth

Kept as its own module rather than growing twin.py further — same "state
module" vs "backtest module" split as twin.py vs twin_mc.py. Deliberately
read-only over what's already stored: this never syncs or fetches anything,
it only compares twin_<sector>_<quarter>.json vintages already on disk
against the panel loader's own (also already-downloaded) data.
"""
from __future__ import annotations
from typing import Any
import pandas as pd

from .twin import twin_dir, load


def _calibration_rows(sector: str) -> pd.DataFrame:
    """One row per (stored vintage, country) where the panel already has a
    realized annual VA_Q figure for both that year and the year before it —
    i.e. exactly the observations a backtest can actually score. Columns:
    country, quarter, year, predicted_growth, crisis_prob, realized_growth.

    Uses whatever vintage is CURRENTLY stored per quarter (twin_path() is
    overwritten on re-sync to hold "the current best estimate of that
    quarter" — see twin.py's save() docstring), not the full history log: a
    backtest should score the vintage an answer would actually be shown
    today, not every superseded draft of it.
    """
    from ..data.loader import load_panel

    quarters = sorted({p.stem.split(f"twin_{sector}_", 1)[-1]
                       for p in twin_dir().glob(f"twin_{sector}_*.json")})
    if not quarters:
        return pd.DataFrame(columns=["country", "quarter", "year", "predicted_growth",
                                     "crisis_prob", "realized_growth"])

    panel = load_panel(sector=sector)[["country", "year", "VA_Q"]].dropna()
    va = panel.set_index(["country", "year"])["VA_Q"]

    rows = []
    for q in quarters:
        t = load(sector, q)
        if t is None:
            continue
        try:
            year = pd.Period(q, freq="Q").year
        except Exception:  # noqa: BLE001
            continue
        for c, cell in t.cells.items():
            pred = cell.get("nowcast_growth")
            if pred is None:
                continue
            try:
                prev_va, cur_va = va.loc[(c, year - 1)], va.loc[(c, year)]
            except KeyError:
                continue          # realized figure not published yet (or ever) for this year
            if not prev_va or pd.isna(prev_va) or pd.isna(cur_va):
                continue
            rows.append({
                "country": c, "quarter": q, "year": year,
                "predicted_growth": float(pred),
                "crisis_prob": cell.get("crisis_prob"),
                "realized_growth": round(float(cur_va / prev_va - 1), 4),
            })
    return pd.DataFrame(rows)


def growth_calibration(sector: str = "M") -> dict[str, Any]:
    """MAE / bias / directional accuracy of nowcast_growth against realized
    YoY VA_Q growth, over every stored vintage with a matching realized
    figure. Honestly reports `usable: False` (never a fabricated 0-row
    metric) when no stored vintage yet has one — expected for any quarter
    still ahead of Eurostat's publication lag."""
    df = _calibration_rows(sector)
    if df.empty:
        return {"sector": sector, "usable": False, "n_observations": 0,
                "note": ("no stored twin vintage yet has a matching realized annual "
                        "VA_Q figure — sync a few past quarters (POST /twin/sync with "
                        "an old `quarter`) and check back once Eurostat has published "
                        "the relevant year.")}

    err = df["predicted_growth"] - df["realized_growth"]
    mae = float(err.abs().mean())
    bias = float(err.mean())
    sign_acc = float(((df["predicted_growth"] > 0) == (df["realized_growth"] > 0)).mean())
    by_country = (
        df.assign(abs_err=err.abs(), err=err)
          .groupby("country")
          .agg(mae=("abs_err", "mean"), bias=("err", "mean"), n=("err", "size"))
          .round(4).reset_index()
          .sort_values("mae", ascending=False)
          .to_dict("records"))

    return {
        "sector": sector, "usable": True, "n_observations": int(len(df)),
        "mae": round(mae, 4), "bias": round(bias, 4),
        "sign_accuracy": round(sign_acc, 3),
        "by_country": by_country,
        "rows": df.round(4).to_dict("records"),
        "interpretation": (
            f"Backtest of {len(df)} (country, quarter) growth predictions in sector "
            f"{sector} against realized annual VA_Q growth: MAE {mae:.3f}, bias "
            f"{bias:+.3f} ({'over' if bias > 0 else 'under' if bias < 0 else 'un'}-"
            f"predicting on average), correct growth/contraction sign {sign_acc:.0%} "
            f"of the time."),
    }


def crisis_prob_calibration(sector: str = "M", crisis_growth_threshold: float = 0.0,
                            n_bins: int = 5) -> dict[str, Any]:
    """Reliability curve for crisis_prob: within each predicted-probability
    bucket, what fraction of observations realized negative growth (the
    stand-in for "crisis" this module uses — the same realized annual VA_Q
    growth `growth_calibration` already validates, thresholded at
    `crisis_growth_threshold`, rather than a separate crisis-dating exercise).
    A well-calibrated model has realized_rate roughly tracking predicted_mean
    bucket by bucket; the Brier score summarizes the whole curve in one
    number (0 = perfect, 0.25 = a coin flip's worth of miscalibration)."""
    df = _calibration_rows(sector)
    df = df.dropna(subset=["crisis_prob"]) if not df.empty else df
    if df.empty:
        return {"sector": sector, "usable": False, "n_observations": 0,
                "note": ("no stored twin vintage yet has both a crisis_prob and a "
                        "matching realized annual VA_Q figure — see "
                        "growth_calibration()'s note.")}

    df = df.copy()
    df["realized_crisis"] = (df["realized_growth"] < crisis_growth_threshold).astype(float)
    n_bins_eff = min(n_bins, df["crisis_prob"].nunique())
    try:
        df["bucket"] = pd.qcut(df["crisis_prob"], q=n_bins_eff, duplicates="drop")
    except ValueError:
        df["bucket"] = pd.cut(df["crisis_prob"], bins=n_bins_eff)
    curve = (df.groupby("bucket", observed=True)
               .agg(predicted_mean=("crisis_prob", "mean"),
                    realized_rate=("realized_crisis", "mean"),
                    n=("realized_crisis", "size"))
               .round(4).reset_index())
    curve["bucket"] = curve["bucket"].astype(str)
    brier = float(((df["crisis_prob"] - df["realized_crisis"]) ** 2).mean())

    return {
        "sector": sector, "usable": True, "n_observations": int(len(df)),
        "crisis_definition": f"realized annual VA_Q growth < {crisis_growth_threshold:.1%}",
        "brier_score": round(brier, 4),
        "reliability_curve": curve.to_dict("records"),
        "interpretation": (
            f"Reliability of crisis_prob in sector {sector} over {len(df)} observations "
            f"(crisis := realized growth < {crisis_growth_threshold:.1%}): Brier score "
            f"{brier:.3f} (0 = perfect, 0.25 = coin-flip-level miscalibration)."),
    }
