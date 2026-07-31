"""Advanced econometrics (thesis robustness suite).

Four methods, each runnable on the real EU KLEMS panel:

  1. FMOLS  — Fully Modified OLS for a cointegrating vector (Phillips-Hansen 1990).
  2. VECM   — Vector Error Correction Model (long-run + error-correction terms).
  3. GMM    — Arellano-Bond difference GMM for a dynamic panel.
  4. Hansen — single-threshold regression (Hansen 1999/2000) with a grid search.

These mirror the thesis's robustness checks. They are transparent reference
implementations (FMOLS and the Hansen threshold are coded directly, since
statsmodels has no first-class FMOLS/threshold); GMM uses linearmodels and VECM
uses statsmodels. All guard against small samples and return structured dicts.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _safe_log(x):
    return np.log(np.clip(x, 1e-6, None))


# ----------------------------------------------------------------------
# 1. FMOLS — Fully Modified OLS (Phillips & Hansen, 1990)
# ----------------------------------------------------------------------
def fmols(y: np.ndarray, x: np.ndarray, bandwidth: int | None = None) -> dict:
    """Estimate y_t = a + b' x_t + u_t with the FMOLS correction for serial
    correlation and endogeneity in a cointegrated system.

    Single regressor or multiple regressors supported. Returns long-run betas.
    """
    y = np.asarray(y, float).ravel()
    X = np.asarray(x, float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, k = X.shape
    if n < 12:
        return {"error": "sample too small for FMOLS"}

    # OLS first pass
    Z = np.column_stack([np.ones(n), X])
    beta_ols, *_ = np.linalg.lstsq(Z, y, rcond=None)
    u = y - Z @ beta_ols

    # first differences of regressors -> v_t (for long-run covariance)
    dX = np.diff(X, axis=0)
    resid = u[1:]
    # long-run covariance via Bartlett kernel (Newey-West style)
    bw = bandwidth or max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    w = np.column_stack([resid, dX])  # (n-1, 1+k)
    T = w.shape[0]
    Omega = (w.T @ w) / T
    for lag in range(1, bw + 1):
        wk = 1 - lag / (bw + 1)
        G = (w[lag:].T @ w[:-lag]) / T
        Omega += wk * (G + G.T)
    # partition: residual vs regressor-diffs
    omega_uu = Omega[0, 0]
    omega_uv = Omega[0, 1:]
    Omega_vv = Omega[1:, 1:]
    # one-sided long-run covariance for the bias term
    Delta = np.zeros((1 + k, 1 + k))
    for lag in range(0, bw + 1):
        wk = 1 - lag / (bw + 1)
        if lag == 0:
            Delta += (w.T @ w) / T
        else:
            Delta += wk * (w[lag:].T @ w[:-lag]) / T
    delta_uv = Delta[0, 1:]

    # endogeneity correction of y
    try:
        corr = dX @ np.linalg.solve(Omega_vv, omega_uv)
        y_plus = y[1:] - corr
    except np.linalg.LinAlgError:
        y_plus = y[1:]
    # serial-correlation bias term
    bias = T * (delta_uv - omega_uv @ np.linalg.pinv(Omega_vv) @ Delta[1:, 1:])

    Zc = np.column_stack([np.ones(T), X[1:]])
    ZtZ = Zc.T @ Zc
    rhs = Zc.T @ y_plus
    rhs[1:] -= bias
    try:
        beta_fm = np.linalg.solve(ZtZ, rhs)
    except np.linalg.LinAlgError:
        beta_fm = beta_ols
    yhat = Zc @ beta_fm
    ss_res = float(np.sum((y_plus - yhat) ** 2))
    ss_tot = float(np.sum((y_plus - y_plus.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"method": "FMOLS", "n": int(T), "bandwidth": int(bw),
            "intercept": round(float(beta_fm[0]), 4),
            "betas": [round(float(b), 4) for b in beta_fm[1:]],
            "betas_ols": [round(float(b), 4) for b in beta_ols[1:]],
            "r2": round(float(r2), 4)}


# ----------------------------------------------------------------------
# 2. VECM — Vector Error Correction Model
# ----------------------------------------------------------------------
def vecm(df: pd.DataFrame, cols: list[str], k_ar_diff: int = 1,
         coint_rank: int = 1) -> dict:
    """Fit a VECM on the given columns (levels). Returns the cointegration
    (long-run) vector and the speed-of-adjustment (alpha) coefficients."""
    from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank
    data = df[cols].apply(_safe_log).dropna()
    if len(data) < 4 * len(cols) + 6:
        return {"error": "sample too small for VECM"}
    try:
        rank = select_coint_rank(data, det_order=0, k_ar_diff=k_ar_diff,
                                 method="trace", signif=0.05)
        r = max(1, min(coint_rank, rank.rank if rank.rank > 0 else 1))
    except Exception:  # noqa: BLE001
        r = coint_rank
    model = VECM(data, k_ar_diff=k_ar_diff, coint_rank=r, deterministic="ci")
    res = model.fit()
    beta = res.beta[:, 0]
    beta_norm = beta / beta[0] if abs(beta[0]) > 1e-9 else beta
    return {"method": "VECM", "n": int(len(data)), "coint_rank": int(r),
            "variables": cols,
            "cointegration_vector": [round(float(b), 4) for b in beta_norm],
            "alpha_adjustment": [round(float(a), 4) for a in res.alpha[:, 0]],
            "interpretation": "normalized so first variable = 1; alpha = "
                              "speed of error correction per variable"}


# ----------------------------------------------------------------------
# 3. GMM — Arellano-Bond difference GMM (dynamic panel)
# ----------------------------------------------------------------------
def gmm_arellano_bond(panel: pd.DataFrame, dep: str, regressors: list[str],
                      entity: str = "country", time: str = "year") -> dict:
    """Dynamic-panel GMM: dep_it = rho*dep_i(t-1) + b'X_it + a_i + e_it.

    Uses linearmodels' IVGMM on the first-differenced equation with lagged
    levels as instruments (a transparent Arellano-Bond-style estimator)."""
    from linearmodels.iv import IVGMM
    df = panel.copy()
    for c in [dep] + regressors:
        df[c] = _safe_log(df[c])
    df = df.sort_values([entity, time])
    df["lag_dep"] = df.groupby(entity)[dep].shift(1)
    # first differences
    for c in [dep, "lag_dep"] + regressors:
        df[f"d_{c}"] = df.groupby(entity)[c].diff()
    # instrument: 2nd lag of dep in levels
    df["lag2_dep"] = df.groupby(entity)[dep].shift(2)
    df = df.dropna(subset=[f"d_{dep}", "d_lag_dep", "lag2_dep"] +
                          [f"d_{c}" for c in regressors])
    if len(df) < 20:
        return {"error": "sample too small for GMM"}
    y = df[f"d_{dep}"]
    Xexog = df[[f"d_{c}" for c in regressors]]
    Xendog = df[["d_lag_dep"]]
    instr = df[["lag2_dep"]]
    try:
        import statsmodels.api as sm
        exog = sm.add_constant(Xexog)
        res = IVGMM(y, exog, Xendog, instr).fit()
        params = {k: round(float(v), 4) for k, v in res.params.items()}
        pvals = {k: round(float(v), 4) for k, v in res.pvalues.items()}
        return {"method": "Arellano-Bond GMM", "n": int(res.nobs),
                "params": params, "pvalues": pvals,
                "persistence_rho": params.get("d_lag_dep"),
                "note": "rho = dynamic persistence; regressors in first differences"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"GMM failed: {e}"}


# ----------------------------------------------------------------------
# 4. Hansen single-threshold regression (Hansen 1999/2000)
# ----------------------------------------------------------------------
def hansen_threshold(df: pd.DataFrame, dep: str, regressor: str,
                     threshold_var: str, trim: float = 0.15) -> dict:
    """Find a single threshold gamma in threshold_var that splits the regression
    dep ~ regressor into two regimes minimizing the residual sum of squares.

    Returns gamma*, the two regime slopes, and a bootstrap-free F-style stat."""
    d = df[[dep, regressor, threshold_var]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 20:
        return {"error": "sample too small for threshold"}
    d = d.copy()
    d[dep] = _safe_log(d[dep]) if (d[dep] > 0).all() else d[dep]
    y = d[dep].to_numpy()
    x = d[regressor].to_numpy()
    q = d[threshold_var].to_numpy()

    def sse_for(gamma):
        below = q <= gamma
        above = ~below
        if below.sum() < 5 or above.sum() < 5:
            return np.inf, None
        sse = 0.0
        slopes = {}
        for mask, name in [(below, "low"), (above, "high")]:
            Z = np.column_stack([np.ones(mask.sum()), x[mask]])
            b, *_ = np.linalg.lstsq(Z, y[mask], rcond=None)
            sse += float(np.sum((y[mask] - Z @ b) ** 2))
            slopes[name] = round(float(b[1]), 4)
        return sse, slopes

    lo, hi = np.quantile(q, [trim, 1 - trim])
    grid = np.unique(q[(q >= lo) & (q <= hi)])
    best = {"sse": np.inf}
    for g in grid:
        sse, slopes = sse_for(g)
        if sse < best["sse"]:
            best = {"sse": sse, "gamma": float(g), "slopes": slopes}
    # linear (no-threshold) SSE for an F-style comparison
    Z = np.column_stack([np.ones(len(y)), x])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    sse_linear = float(np.sum((y - Z @ b) ** 2))
    n = len(y)
    # nested F-test: threshold model adds 2 params (separate intercept+slope per
    # regime) over the pooled linear model, so the numerator is divided by q=2.
    f_stat = ((sse_linear - best["sse"]) / 2) / (best["sse"] / (n - 4)) if best["sse"] > 0 else np.nan
    return {"method": "Hansen single threshold", "n": int(n),
            "threshold_var": threshold_var,
            "gamma_star": round(best["gamma"], 4),
            "regime_low_slope": best["slopes"]["low"],
            "regime_high_slope": best["slopes"]["high"],
            "sse_threshold": round(best["sse"], 2),
            "sse_linear": round(sse_linear, 2),
            "f_stat": round(float(f_stat), 3),
            "n_below": int((q <= best["gamma"]).sum()),
            "n_above": int((q > best["gamma"]).sum())}


def robustness_suite(sector: str = "C", country: str | None = None) -> dict:
    """Run all four methods for a sector. FMOLS/VECM on one country (default the
    largest by VA_Q); GMM and Hansen on the full country panel."""
    from ..data.loader import load_panel
    p = load_panel(sector=sector)
    if country is None:
        latest = p[p.year == p.year.max()]
        country = latest.loc[latest["VA_Q"].idxmax(), "country"]
    c = p[p.country == country].sort_values("year")

    y = _safe_log(c["VA_Q"].to_numpy())
    X = np.column_stack([_safe_log(c["EMP"].to_numpy()),
                         _safe_log(c["I_GFCF"].to_numpy())])
    return {
        "sector": sector,
        "country_for_timeseries": country,
        "fmols": fmols(y, X),
        "vecm": vecm(c, ["VA_Q", "EMP", "I_GFCF"]),
        "gmm": gmm_arellano_bond(p, "VA_Q", ["EMP", "I_GFCF"]),
        "hansen": hansen_threshold(p, "VA_Q", "EMP", "I_GFCF"),
    }
