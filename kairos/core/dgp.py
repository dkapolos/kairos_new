"""MC-1 — Data-Generating-Process (DGP) generators.

Seven categories, each producing a series with a KNOWN true model so a selector
can be scored on whether it identifies the right family:

  1. linear_ols    — Linear OLS / fixed effects (well-behaved, homoskedastic)
  2. egls          — Heteroskedastic errors (calls for EGLS/WLS)
  3. glsar         — Autocorrelated AR(1) errors (calls for GLSAR)
  4. coint_i1      — Cointegrated I(1) system (calls for VECM/FMOLS)
  5. dynamic_gmm   — Dynamic panel with endogeneity (calls for Arellano-Bond GMM)
  6. structural_break — Time-varying parameters / break (calls for TVP-VAR/Kalman)
  7. true_hybrid   — Mixed regimes (VECM long-run + nonlinear + logit crisis)

Each returns a dict with 'y', 'X', 'meta', and the true 'label'.
"""
from __future__ import annotations
import numpy as np

DGP_LABELS = [
    "linear_ols", "egls", "glsar", "coint_i1",
    "dynamic_gmm", "structural_break", "true_hybrid",
]


def _rng(seed):
    """Accepts a plain int (direct callers) or a SeedSequence (generate_all)."""
    return np.random.default_rng(seed)


def linear_ols(n=120, seed=0):
    r = _rng(seed)
    x = r.normal(0, 1, n)
    y = 1.0 + 0.8 * x + r.normal(0, 1, n)
    return {"label": "linear_ols", "y": y, "X": x.reshape(-1, 1),
            "meta": {"true_beta": 0.8, "errors": "iid normal"}}


def egls(n=120, seed=0):
    r = _rng(seed)
    x = r.normal(0, 1, n)
    sigma = np.exp(0.6 * x)                 # variance grows with x → heteroskedastic
    y = 1.0 + 0.8 * x + r.normal(0, 1, n) * sigma
    return {"label": "egls", "y": y, "X": x.reshape(-1, 1),
            "meta": {"true_beta": 0.8, "errors": "heteroskedastic"}}


def glsar(n=120, seed=0):
    r = _rng(seed)
    x = r.normal(0, 1, n)
    e = np.zeros(n)
    rho = 0.7
    for t in range(1, n):
        e[t] = rho * e[t - 1] + r.normal(0, 1)   # AR(1) errors
    y = 1.0 + 0.8 * x + e
    return {"label": "glsar", "y": y, "X": x.reshape(-1, 1),
            "meta": {"true_beta": 0.8, "errors": f"AR(1) rho={rho}"}}


def coint_i1(n=120, seed=0):
    r = _rng(seed)
    # two I(1) random walks sharing a stochastic trend → cointegrated
    common = np.cumsum(r.normal(0, 1, n))
    x = common + r.normal(0, 0.5, n)
    y = 2.0 + 1.0 * x + r.normal(0, 0.5, n)     # stationary residual → cointegration
    return {"label": "coint_i1", "y": y, "X": x.reshape(-1, 1),
            "meta": {"true_beta": 1.0, "errors": "I(1) cointegrated"}}


def dynamic_gmm(n=120, seed=0):
    r = _rng(seed)
    x = r.normal(0, 1, n)
    y = np.zeros(n)
    rho = 0.6
    # The endogeneity shock is applied to x[t] BEFORE y[t] is formed. The other
    # order (y first, then x += 0.5*err) leaves y depending on the *pre-shock*
    # x, which algebraically cancels most of the correlation: y = 0.4*x_obs +
    # 0.1*err instead of 0.4*x_obs + 0.3*err, cutting the OLS bias to a third
    # of its nominal size (measured: beta_x 0.44 vs 0.52 against a true 0.4).
    err0 = r.normal(0, 1)
    x[0] += 0.5 * err0            # t=0 gets the shock too, so no clean first obs
    for t in range(1, n):
        # lagged dependent + endogeneity (x correlated with error)
        err = r.normal(0, 1)
        x[t] += 0.5 * err                         # endogeneity
        y[t] = 0.5 + rho * y[t - 1] + 0.4 * x[t] + 0.3 * err
    return {"label": "dynamic_gmm", "y": y, "X": x.reshape(-1, 1),
            "meta": {"true_rho": rho, "errors": "dynamic + endogenous"}}


def structural_break(n=120, seed=0):
    r = _rng(seed)
    x = r.normal(0, 1, n)
    half = n // 2
    beta = np.where(np.arange(n) < half, 0.3, 1.4)   # parameter shifts mid-sample
    y = 1.0 + beta * x + r.normal(0, 1, n)
    return {"label": "structural_break", "y": y, "X": x.reshape(-1, 1),
            "meta": {"beta_before": 0.3, "beta_after": 1.4, "break_at": half}}


def true_hybrid(n=120, seed=0):
    r = _rng(seed)
    common = np.cumsum(r.normal(0, 1, n))
    x = common + r.normal(0, 0.5, n)
    # VECM-like long-run + nonlinear regime + logit-driven crisis shocks
    crisis_p = 1 / (1 + np.exp(-(0.4 * np.sin(np.arange(n) / 8))))
    crisis = (r.random(n) < 0.15 * crisis_p).astype(float)
    y = (1.5 + 0.9 * x + 0.3 * np.tanh(x)        # nonlinear
         - 2.0 * crisis + r.normal(0, 0.6, n))    # crisis dummy shock
    X = np.column_stack([x, crisis])
    return {"label": "true_hybrid", "y": y, "X": X,
            "meta": {"components": "VECM long-run + nonlinear + logit crisis"}}


GENERATORS = {
    "linear_ols": linear_ols, "egls": egls, "glsar": glsar,
    "coint_i1": coint_i1, "dynamic_gmm": dynamic_gmm,
    "structural_break": structural_break, "true_hybrid": true_hybrid,
}


def generate(label: str, n=120, seed=0):
    return GENERATORS[label](n=n, seed=seed)


def generate_all(samples_per_dgp=100, n=120, base_seed=0):
    """Return a list of sample dicts across all 7 DGPs × samples_per_dgp.

    Each sample is seeded from the (base_seed, family, replicate) triple via a
    SeedSequence, which guarantees independent streams. The old arithmetic —
    base_seed + li*1000 + s — reused the same seed across families once
    samples_per_dgp exceeded the 1000-wide stride (at 1200, six label pairs
    drew identical data), and a run at base_seed=1000 silently replayed the
    base_seed=0 samples.
    """
    out = []
    for li, label in enumerate(DGP_LABELS):
        for s in range(samples_per_dgp):
            out.append(generate(label, n=n,
                                seed=np.random.SeedSequence([base_seed, li, s])))
    return out
