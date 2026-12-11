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
from contextlib import contextmanager
import numpy as np

from .dgp import DGP_LABELS, generate_all
from .llm import get_llm

# NB: this module used to call warnings.filterwarnings("ignore") at import time,
# which silenced every warning in the whole process — other modules' included —
# for the lifetime of the interpreter. router.py imports this lazily on each
# dgp_benchmark request, so a single chat query permanently muted the running
# API. Suppression is now scoped to _quiet(), below.


@contextmanager
def _quiet():
    """Silence the numerical warnings statsmodels raises on borderline samples
    (near-singular splits, ADF p-values interpolated off the end of the table).

    Scoped, not global — but note that warnings.catch_warnings() mutates
    process-wide state and is not thread-safe, which is why benchmark() keeps
    diagnostics() on the calling thread.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ----------------------------- diagnostics -----------------------------
def _sup_wald(y, Z, trim: float = 0.15) -> tuple[float, float]:
    """Quandt-Andrews sup-Wald test for parameter constancy.

    Fits y ~ [Z, Z*1(t>=h)] at every candidate break h in the trimmed interior
    and returns (max Wald/k, break fraction at the max). The previous version
    tested a single split at n//2 — which happened to be exactly where
    dgp.structural_break() puts its break, so the test was scoring itself on
    the answer (recall collapsed from 0.90 to 0.10 once the break moved to 25%
    of the sample). Scanning candidates removes that dependence.

    Deliberately uses the classical (non-robust) covariance: HC3 was tried and
    rejected, since it inflates the statistic on the serially-correlated
    families (glsar, dynamic_gmm) far more than it deflates it on egls, which
    is the confound it was meant to fix.
    """
    import statsmodels.api as sm

    n, k = len(y), Z.shape[1]
    lo, hi = max(int(n * trim), k + 2), min(int(n * (1 - trim)), n - k - 2)
    R = np.hstack([np.zeros((k, k)), np.eye(k)])
    best, best_frac = np.nan, np.nan
    t = np.arange(n)
    for h in range(lo, hi + 1):
        Zi = np.hstack([Z, Z * (t >= h).astype(float)[:, None]])
        try:
            w = float(sm.OLS(y, Zi).fit().wald_test(R, scalar=True).statistic) / k
        except Exception:  # noqa: BLE001
            continue
        if not np.isfinite(w):
            continue
        if not np.isfinite(best) or w > best:
            best, best_frac = w, h / n
    return best, best_frac


def diagnostics(sample: dict) -> dict:
    """Compute the diagnostic signals used to discriminate DGP families.

    Residual-based signals are all computed from one *baseline* specification —
    y regressed on the primary regressor X[:, 0] — so that every family is
    scored under the same model regardless of how many columns its X happens to
    carry. Conditioning on the column count instead (the old `extra_col` flag)
    leaked the label: only true_hybrid ships a second column, so that flag alone
    identified it, and no other family could ever be predicted hybrid.

    The nonlinearity test is the one exception: it uses the *full* X alongside
    tanh(X[:, 0]), since leaving true_hybrid's crisis dummy out of that
    regression dumped its -2.0 shocks into the residual variance the tanh
    t-stat is measured against (detection rate 24/60 -> 34/60 once included).

    Not thread-safe: _quiet() swaps the process-wide warning filter.
    """
    with _quiet():
        return _diagnostics(sample)


def _diagnostics(sample: dict) -> dict:
    import statsmodels.api as sm
    from scipy import stats as _st
    from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.stattools import durbin_watson

    y = np.asarray(sample["y"], float).ravel()
    X = np.asarray(sample["X"], float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    Z = sm.add_constant(X[:, :1])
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
    # structural break: sup-Wald scanned over the trimmed interior
    break_wald, break_frac = np.nan, np.nan
    try:
        break_wald, break_frac = _sup_wald(y, Z)
    except Exception:  # noqa: BLE001
        pass
    # nonlinearity: does tanh(x) add explanatory power over the full regressor set?
    nonlin_p = np.nan
    try:
        Znl = sm.add_constant(np.column_stack([X, np.tanh(X[:, 0])]))
        nl = sm.OLS(y, Znl).fit()
        nonlin_p = float(nl.pvalues[-1])
    except Exception:  # noqa: BLE001
        pass
    # crisis/regime shocks: a parsimonious fit leaves them as a heavy negative
    # tail in the residual. This is what separates true_hybrid from coint_i1 now
    # that the regressor count no longer does it for free.
    try:
        resid_skew = float(_st.skew(resid / (resid.std() + 1e-12)))
    except Exception:  # noqa: BLE001
        resid_skew = np.nan

    return {"bp_p": bp_p, "dw": dw, "lb_p": lb_p, "adf_y_p": adf_y_p,
            "adf_res_p": adf_res_p, "lag_p": lag_p, "dyn_resid_dw": dyn_resid_dw,
            "break_wald": break_wald, "break_frac": break_frac,
            "nonlin_p": nonlin_p, "resid_skew": resid_skew,
            "n_regressors": X.shape[1]}


# ----------------------------- rule-based selector -----------------------------
def _lt(v, thr) -> bool:
    """v < thr, with a NaN (failed diagnostic) reading as 'not significant'.

    The old code wrote d.get("nonlin_p", 1) < 0.1 as if a failed test came back
    missing. It never does — every key is always present, and a failure stores
    NaN, which makes every comparison False anyway. Spelling that out here so
    the fallback is explicit rather than accidental.
    """
    return bool(np.isfinite(v) and v < thr)


def _gt(v, thr) -> bool:
    return bool(np.isfinite(v) and v > thr)


def rule_select(sample: dict) -> str:
    return _rule_family(diagnostics(sample))


def _rule_family(d: dict) -> str:
    # 4/7 (I(1) with stationary residual): cointegrated. Split coint_i1 from
    # true_hybrid on the hybrid's own signatures — a heavy negative residual
    # tail from the crisis shocks, or significant tanh curvature.
    if _gt(d["adf_y_p"], 0.10) and _lt(d["adf_res_p"], 0.10):
        if _lt(d["resid_skew"], -0.40) or _lt(d["nonlin_p"], 0.01):
            return "true_hybrid"
        return "coint_i1"
    lag_sig = _lt(d["lag_p"], 0.01)
    if lag_sig:
        # dynamic panel: residual autocorrelation clears after adding the lag
        # (dyn_resid_dw near 2). AR(1)-error DGP keeps residual autocorrelated.
        dw_dyn = d["dyn_resid_dw"]
        if not np.isfinite(dw_dyn) or dw_dyn >= 1.85:
            return "dynamic_gmm"
        return "glsar"
    # 6 (structural break): large sup-Wald, only when not a dynamic/AR process.
    # Threshold tuned on a held-out seed grid (base_seed=500_000), not on the
    # base_seed=0 grid the benchmark reports.
    if _gt(d["break_wald"], 5.5):
        return "structural_break"
    # 3 (AR(1) errors): autocorrelation without a clean lagged-y signal
    if _lt(d["lb_p"], 0.05) or d["dw"] < 1.4 or d["dw"] > 2.6:
        return "glsar"
    # 2 (heteroskedastic): Breusch-Pagan significant
    if _lt(d["bp_p"], 0.05):
        return "egls"
    # 7 fallback: a hybrid whose I(1) test failed to reject still shows the
    # crisis tail plus curvature; both together, since either alone is noisy.
    if _lt(d["resid_skew"], -0.50) and _lt(d["nonlin_p"], 0.10):
        return "true_hybrid"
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


def _fmt(v, dp: int = 3) -> str:
    """Format a diagnostic for the prompt, naming a failed test rather than
    passing the model a bare 'nan' to interpret."""
    return f"{v:.{dp}f}" if np.isfinite(v) else "unavailable"


def llm_select(sample: dict) -> str:
    return _llm_family(diagnostics(sample))


def _llm_family(d: dict) -> str:
    """Classify from already-computed diagnostics.

    Split out from llm_select() so benchmark() can compute the diagnostics on
    the calling thread and send only the network call to the pool — see the
    note there.
    """
    llm = get_llm()
    if not llm.available:
        return _rule_family(d)
    catalog = "\n".join(f"- {k}: {v}" for k, v in _DESCR.items())
    out = llm.json(
        system=("You are an econometric model selector. Given diagnostic test "
                "results, choose which data-generating process produced the data.\n"
                "Families:\n" + catalog),
        # NB: the regressor count is deliberately NOT passed. Only true_hybrid
        # carries a second column in this benchmark, so handing that over let
        # the model identify it without reading a single diagnostic.
        user=(f"Diagnostics: Breusch-Pagan p={_fmt(d['bp_p'])}, Durbin-Watson={_fmt(d['dw'], 2)}, "
              f"Ljung-Box p={_fmt(d['lb_p'])}, ADF(y) p={_fmt(d['adf_y_p'])}, "
              f"ADF(resid) p={_fmt(d['adf_res_p'])}, lagged-y p={_fmt(d['lag_p'])}, "
              f"Durbin-Watson after adding lagged y={_fmt(d['dyn_resid_dw'], 2)}, "
              f"sup-Wald break stat={_fmt(d['break_wald'], 2)} at "
              f"{_fmt(d['break_frac'], 2)} of the sample, "
              f"nonlinearity p={_fmt(d['nonlin_p'])}, "
              f"residual skewness={_fmt(d['resid_skew'], 2)}.\n"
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
    return _rule_family(d)


# ----------------------------- benchmark -----------------------------
def benchmark(samples_per_dgp: int = 100, selector: str = "rule",
              n: int = 120, base_seed: int = 0) -> dict:
    """Run the selection-accuracy benchmark over all 7 DGPs × samples_per_dgp."""
    if selector not in ("rule", "llm"):
        raise ValueError(f"selector must be 'rule' or 'llm', got {selector!r}")
    samples = generate_all(samples_per_dgp=samples_per_dgp, n=n, base_seed=base_seed)
    idx = {lab: i for i, lab in enumerate(DGP_LABELS)}
    conf = np.zeros((7, 7), dtype=int)
    correct = 0
    # The LLM classification is a network round-trip to Ollama per sample — at
    # samples_per_dgp=30 that's 210 sequential calls (minutes each with a
    # large model), which made this skill take hours end-to-end. The calls are
    # independent, so a thread pool overlaps their I/O wait instead of paying
    # for it serially.
    #
    # Only the network call is pooled. diagnostics() is CPU-bound and holds the
    # GIL, so threading it bought nothing anyway, and it scopes its own warning
    # filter — warnings.catch_warnings() mutates global state and is not
    # thread-safe, so running it across 8 workers would race.
    diags = [diagnostics(s) for s in samples]
    if selector == "llm":
        with ThreadPoolExecutor(max_workers=8) as pool:
            preds = list(pool.map(_llm_family, diags))
    else:
        preds = [_rule_family(d) for d in diags]
    for s, pred in zip(samples, preds):
        true = s["label"]
        if pred not in idx:
            # Charging an unrecognised label to idx[true] used to book it as a
            # diagonal hit while `correct` counted it wrong, so the confusion
            # matrix and overall_accuracy could contradict each other outright
            # (0.0 accuracy alongside a perfectly diagonal matrix).
            raise ValueError(
                f"{selector}_select returned {pred!r}, which is not one of {DGP_LABELS}")
        conf[idx[true], idx[pred]] += 1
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


# ----------------------------- novelty benchmark -----------------------------
def benchmark_novelty(n_samples: int = 30, selector: str = "rule", seed: int = 0) -> dict:
    """Run a selector on diffusion-generated ("out-of-family") samples and
    report how it distributes its 7-way guesses across DGP_LABELS.

    There is no true label to score accuracy against here — diffusion_generate()
    samples deliberately don't come from any of the 7 known analytical DGPs
    (see kairos/core/diffusion_dgp.py). rule_select/llm_select were built to
    always return one of the 7 families, so this measures a failure mode
    benchmark() can't see: does the selector notice these samples don't fit
    any known family (which it structurally cannot express — there's no
    "none of the above" option), or does it pick a consistent favorite? A
    label_distribution concentrated on one or two families indicates the
    selector is keying off some real structural signature the diffusion
    model reproduces; a distribution close to uniform (1/7 each) means the
    selector can't be distinguished from random guessing on genuinely novel
    data — a caution against trusting it to flag regimes outside the 7 it
    was designed against.
    """
    if selector not in ("rule", "llm"):
        raise ValueError(f"selector must be 'rule' or 'llm', got {selector!r}")
    from .diffusion_dgp import diffusion_generate
    samples = diffusion_generate(n_samples=n_samples, seed=seed)
    diags = [diagnostics(s) for s in samples]
    if selector == "llm":
        with ThreadPoolExecutor(max_workers=8) as pool:
            preds = list(pool.map(_llm_family, diags))
    else:
        preds = [_rule_family(d) for d in diags]
    counts = {lab: preds.count(lab) for lab in DGP_LABELS}
    top = max(counts, key=counts.get) if n_samples else None
    return {
        "selector": selector,
        "n_samples": n_samples,
        "label_distribution": counts,
        "most_common_label": top,
        "max_share": round(counts[top] / n_samples, 3) if n_samples else 0.0,
    }
