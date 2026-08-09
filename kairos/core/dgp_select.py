"""MC-1 — DGP selector + LLM selection-accuracy benchmark.

Given a sample from an unknown DGP, run econometric diagnostics and classify which
of the 7 families it came from. Two selectors:

  - rule_select():  transparent decision tree over real diagnostics
                    (Breusch-Pagan, Durbin-Watson/Ljung-Box, ADF/cointegration,
                     lagged-dependent significance, Chow/CUSUM break test).
  - llm_select():   feeds the diagnostics to the LLM and asks it to choose the
                    family (falls back to rule_select if the LLM is off).

benchmark() runs all 7 DGPs × N samples through a selector and reports overall
accuracy + a confusion matrix — exactly the MC-1 "LLM selection accuracy" metric.
"""
from __future__ import annotations
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from .dgp import DGP_LABELS, generate_all
from .llm import get_llm

warnings.filterwarnings("ignore")


# ----------------------------- diagnostics -----------------------------
def diagnostics(sample: dict) -> dict:
    """Compute the diagnostic signals used to discriminate DGP families."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.stattools import durbin_watson

    y = np.asarray(sample["y"], float).ravel()
    X = np.asarray(sample["X"], float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = len(y)
    Z = sm.add_constant(X)
    ols = sm.OLS(y, Z).fit()
    resid = ols.resid

    # heteroskedasticity (Breusch-Pagan)
    try:
        bp_p = float(het_breuschpagan(resid, Z)[1])
    except Exception:  # noqa: BLE001
        bp_p = np.nan
    # autocorrelation (Durbin-Watson + Ljung-Box)
    dw = float(durbin_watson(resid))
    try:
        lb_p = float(acorr_ljungbox(resid, lags=[2], return_df=True)["lb_pvalue"].iloc[0])
    except Exception:  # noqa: BLE001
        lb_p = np.nan
    # unit root / cointegration: ADF on y, and on OLS residual
    try:
        adf_y_p = float(adfuller(y, maxlag=2, autolag=None)[1])
    except Exception:  # noqa: BLE001
        adf_y_p = np.nan
    try:
        adf_res_p = float(adfuller(resid, maxlag=2, autolag=None)[1])
    except Exception:  # noqa: BLE001
        adf_res_p = np.nan
    # dynamic: significance of lagged y, and residual autocorr AFTER adding the lag
    lag_p = np.nan
    dyn_resid_dw = np.nan
    try:
        yl, yc = y[:-1], y[1:]
        Zd = sm.add_constant(np.column_stack([yl, X[1:, 0]]))
        dyn = sm.OLS(yc, Zd).fit()
        lag_p = float(dyn.pvalues[1])
        dyn_resid_dw = float(durbin_watson(dyn.resid))
    except Exception:  # noqa: BLE001
        pass
    # structural break: Chow-style F on a mid-sample split
    break_f = np.nan
    try:
        h = n // 2
        rss = lambda a, b: sm.OLS(a, b).fit().ssr
        full = rss(y, Z)
        s1 = rss(y[:h], Z[:h]); s2 = rss(y[h:], Z[h:])
        k = Z.shape[1]
        break_f = ((full - (s1 + s2)) / k) / ((s1 + s2) / (n - 2 * k))
    except Exception:  # noqa: BLE001
        pass
    # nonlinearity: does tanh(x) add explanatory power?
    nonlin_p = np.nan
    try:
        Znl = sm.add_constant(np.column_stack([X[:, 0], np.tanh(X[:, 0])]))
        nl = sm.OLS(y, Znl).fit()
        nonlin_p = float(nl.pvalues[2])
    except Exception:  # noqa: BLE001
        pass
    extra_col = X.shape[1] > 1

    return {"bp_p": bp_p, "dw": dw, "lb_p": lb_p, "adf_y_p": adf_y_p,
            "adf_res_p": adf_res_p, "lag_p": lag_p, "dyn_resid_dw": dyn_resid_dw,
            "break_f": break_f, "nonlin_p": nonlin_p,
            "n_regressors": X.shape[1], "extra_col": extra_col}


# ----------------------------- rule-based selector -----------------------------
def rule_select(sample: dict) -> str:
    d = diagnostics(sample)
    # 7 (hybrid): has a 2nd regressor (crisis dummy) + nonlinearity + I(1)
    if d["extra_col"] and (d.get("nonlin_p", 1) < 0.1 or
                           (d.get("adf_y_p", 1) > 0.1)):
        return "true_hybrid"
    # 4 (cointegrated I(1)): y is I(1) but residual is stationary
    if (d.get("adf_y_p", 0) > 0.10) and (d.get("adf_res_p", 1) < 0.10):
        return "coint_i1"
    has_autocorr = (d.get("lb_p", 1) < 0.05) or (d["dw"] < 1.4 or d["dw"] > 2.6)
    lag_sig = d.get("lag_p", 1) < 0.01
    if lag_sig:
        # dynamic panel: residual autocorrelation clears after adding the lag
        # (dyn_resid_dw near 2). AR(1)-error DGP keeps residual autocorrelated.
        if d.get("dyn_resid_dw", 2.0) >= 1.85:
            return "dynamic_gmm"
        return "glsar"
    # 6 (structural break): large Chow F, only when not a dynamic/AR process
    if d.get("break_f", 0) and d["break_f"] > 8:
        return "structural_break"
    # 3 (AR(1) errors): autocorrelation without a clean lagged-y signal
    if has_autocorr:
        return "glsar"
    # 2 (heteroskedastic): Breusch-Pagan significant
    if d.get("bp_p", 1) < 0.05:
        return "egls"
    # 1 default: linear OLS
    return "linear_ols"


# ----------------------------- LLM selector -----------------------------
_DESCR = {
    "linear_ols": "iid homoskedastic errors, no dynamics",
    "egls": "heteroskedastic errors (variance depends on X)",
    "glsar": "autocorrelated AR(1) errors",
    "coint_i1": "nonstationary I(1) variables, stationary residual (cointegration)",
    "dynamic_gmm": "lagged dependent variable + endogenous regressor",
    "structural_break": "regression coefficients change mid-sample",
    "true_hybrid": "cointegration + nonlinearity + crisis dummy shocks",
}


def llm_select(sample: dict) -> str:
    llm = get_llm()
    if not llm.available:
        return rule_select(sample)
    d = diagnostics(sample)
    catalog = "\n".join(f"- {k}: {v}" for k, v in _DESCR.items())
    out = llm.json(
        system=("You are an econometric model selector. Given diagnostic test "
                "results, choose which data-generating process produced the data.\n"
                "Families:\n" + catalog),
        user=(f"Diagnostics: Breusch-Pagan p={d['bp_p']:.3f}, Durbin-Watson={d['dw']:.2f}, "
              f"Ljung-Box p={d['lb_p']:.3f}, ADF(y) p={d['adf_y_p']:.3f}, "
              f"ADF(resid) p={d['adf_res_p']:.3f}, lagged-y p={d['lag_p']:.3f}, "
              f"Chow F={d['break_f']:.2f}, nonlinearity p={d['nonlin_p']:.3f}, "
              f"extra_regressor={d['extra_col']}.\n"
              'Return {"family": "<one id from the list>"}'),
        agent="dgp_selector",
        # A short 9-number diagnostic classification doesn't need extended
        # chain-of-thought; leaving it on was the actual cause of
        # multi-hour benchmark() runs (see llm.py's json() docstring).
        think=False,
        max_tokens=512,
    )
    if out and out.get("family") in DGP_LABELS:
        return out["family"]
    return rule_select(sample)


# ----------------------------- benchmark -----------------------------
def benchmark(samples_per_dgp: int = 100, selector: str = "rule",
              n: int = 120, base_seed: int = 0) -> dict:
    """Run the selection-accuracy benchmark over all 7 DGPs × samples_per_dgp."""
    select = {"rule": rule_select, "llm": llm_select}[selector]
    samples = generate_all(samples_per_dgp=samples_per_dgp, n=n, base_seed=base_seed)
    idx = {lab: i for i, lab in enumerate(DGP_LABELS)}
    conf = np.zeros((7, 7), dtype=int)
    correct = 0
    # llm_select() is a network round-trip to Ollama per sample — at
    # samples_per_dgp=30 that's 210 sequential calls (minutes each with a
    # large model), which made this skill take hours end-to-end. The calls
    # are independent (each samples its own diagnostics), so a thread pool
    # overlaps their I/O wait instead of paying for it serially. rule_select
    # is pure local CPU and already fast, so it stays sequential.
    if selector == "llm":
        with ThreadPoolExecutor(max_workers=8) as pool:
            preds = list(pool.map(select, samples))
    else:
        preds = [select(s) for s in samples]
    for s, pred in zip(samples, preds):
        true = s["label"]
        conf[idx[true], idx.get(pred, idx[true])] += 1
        correct += int(pred == true)
    total = len(samples)
    per_class = {lab: round(conf[i, i] / conf[i].sum(), 3) if conf[i].sum() else 0.0
                 for lab, i in idx.items()}
    return {
        "selector": selector,
        "samples_per_dgp": samples_per_dgp,
        "total_samples": total,
        "overall_accuracy": round(correct / total, 3),
        "per_class_accuracy": per_class,
        "confusion_matrix": conf.tolist(),
        "labels": DGP_LABELS,
    }
