"""Real econometrics on the time-series panel (replaces proxy agents 1, 3, 5).

- Stationarity: ADF test per series (Agent 1 diagnostics).
- Production-function panel regression with VoC interaction (Agent 3 forecast):
  ln(VA_Q) ~ ln(EMP) + ln(I_GFCF) + ln(ECI) + CRISIS, estimated overall and per VoC.
- Crisis transmission elasticity by VoC (Agent 5): how a CRISIS dummy moves
  ln(VA_Q) within each VoC group — the data analogue of GIRF amplification.

All use statsmodels with HAC (Newey-West) standard errors.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _safe_log(x):
    return np.log(np.clip(x, 1e-6, None))


def stationarity(panel: pd.DataFrame) -> dict:
    """ADF test on the pooled first-differenced log VA_Q (panel-friendly proxy)."""
    from statsmodels.tsa.stattools import adfuller
    out = {}
    for col in ["VA_Q", "EMP", "I_GFCF"]:
        series = panel.sort_values(["country", "year"]).groupby("country")[col] \
                      .apply(lambda s: _safe_log(s).diff().dropna())
        vals = series.dropna().to_numpy()
        try:
            stat, p, *_ = adfuller(vals, autolag="AIC")
            out[col] = {"adf_stat": round(float(stat), 3), "p_value": round(float(p), 4),
                        "stationary_diff": bool(p < 0.05)}
        except Exception:  # noqa: BLE001
            out[col] = {"adf_stat": None, "p_value": None, "stationary_diff": None}
    return out


def production_regression(panel: pd.DataFrame) -> dict:
    """Estimate the (log) production function overall and per VoC, with
    Newey-West HAC errors. Returns elasticities and the CRISIS coefficient."""
    import statsmodels.formula.api as smf

    df = panel.copy()
    df["lnVA"] = _safe_log(df["VA_Q"])
    df["lnEMP"] = _safe_log(df["EMP"])
    df["lnK"] = _safe_log(df["I_GFCF"])
    df["lnECI"] = _safe_log((df["ECI"] + 1).clip(lower=1e-6))  # ECI can be negative; shift then clip
    formula = "lnVA ~ lnEMP + lnK + lnECI + CRISIS"

    def fit(sub):
        m = smf.ols(formula, data=sub).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        return {"n": int(m.nobs), "r2": round(float(m.rsquared), 3),
                "beta_EMP": round(float(m.params.get("lnEMP", np.nan)), 3),
                "beta_K": round(float(m.params.get("lnK", np.nan)), 3),
                "beta_ECI": round(float(m.params.get("lnECI", np.nan)), 3),
                "beta_CRISIS": round(float(m.params.get("CRISIS", np.nan)), 3),
                "p_CRISIS": round(float(m.pvalues.get("CRISIS", np.nan)), 4)}

    res = {"overall": fit(df)}
    for voc in ["CME", "MME", "DME"]:
        sub = df[df.voc == voc]
        if len(sub) > 20:
            res[voc] = fit(sub)
    return res


def transmission_by_voc(panel: pd.DataFrame) -> dict:
    """Crisis amplification by VoC: the CRISIS elasticity from the per-VoC
    regression, normalized so MME = 1.0 (the GIRF-amplification analogue)."""
    reg = production_regression(panel)
    betas = {v: abs(reg[v]["beta_CRISIS"]) for v in ["CME", "MME", "DME"] if v in reg}
    if "MME" in betas and betas["MME"] > 1e-6:
        norm = {v: round(betas[v] / betas["MME"], 2) for v in betas}
    else:
        norm = {v: 1.0 for v in betas}
    return {"crisis_elasticity": {v: round(betas[v], 3) for v in betas},
            "amplification_vs_MME": norm}
