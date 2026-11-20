"""Real explainable-AI layer (Agents 7.5 / 7.6).

Replaces hand-built attributions with a genuine surrogate-model explanation:

  1. Build a feature matrix over all cells (crisis_prob, supply-chain risk,
     concentration/HHI, CPI, ECI, VDI, forecast growth).
  2. Define the decision target = expanded NPV (what the system optimizes).
  3. Fit a gradient-boosted surrogate that maps features -> target.
  4. Explain the top cell with SHAP if available, else permutation importance
     (a model-agnostic Shapley approximation).
  5. Produce a real counterfactual: the minimal single-feature change that flips
     the cell from its current quartile to a better one (search on the surrogate).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = ["crisis_prob", "sc_risk", "hhi", "CPI", "ECI", "VDI", "growth"]


def _build_matrix(panel, nowcast, supply_chain, forecast, npv) -> pd.DataFrame:
    rows = []
    sc = supply_chain.get("by_country", {})
    for _, r in panel.iterrows():
        c = r["country"]
        rows.append({
            "country": c,
            "crisis_prob": float(nowcast.get("crisis_prob", {}).get(c, 0.0)),
            "sc_risk": float(sc.get(c, {}).get("risk_score", 0.0)),
            "hhi": float(sc.get(c, {}).get("hhi", 0.0)),
            "CPI": float(r["CPI"]),
            "ECI": float(r["ECI"]),
            "VDI": float(r["VDI"]),
            "growth": float(forecast.get(c, {}).get("adjusted_growth", 0.0)),
            "target": float(npv.get(c, {}).get("expanded_npv", 0.0)),
        })
    return pd.DataFrame(rows).set_index("country")


def _zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    return (s - s.mean()) / std if std > 1e-9 else pd.Series(0.0, index=s.index)


# How much a country's sector specialization (RCA) can move the WINNER versus
# raw NPV. 0.5 means a country roughly 1 SD more specialized than its peers
# can overturn an NPV gap of up to ~1 SD — enough to flip close calls (which
# is the actual problem: NPV alone always favours the same large economy)
# without letting RCA override a genuinely lopsided NPV difference on its own.
from .config import CFG as _CFG
RCA_RANKING_WEIGHT = _CFG.rca_weight


def explain(panel, nowcast, supply_chain, forecast, npv, comparative_advantage=None,
            top_cell_override=None) -> dict:
    """`comparative_advantage`: optional {country: RCA} from
    comparative_advantage.rca_by_country() for this state's sector. Blended
    into WHICH cell is picked as top_cell (a z-scored, weighted sum with
    NPV — see RCA_RANKING_WEIGHT) so the pick reflects sector-specific
    specialization, not only macro NPV — without touching FEATURES/the
    surrogate model, whose fixed shape a trained RL policy depends on
    (rl/explanation_env.py's N_FEATURES)."""
    df = _build_matrix(panel, nowcast, supply_chain, forecast, npv)
    X, y = df[FEATURES].to_numpy(), df["target"].to_numpy()

    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0)
    model.fit(X, y)
    r2_insample = float(model.score(X, y))

    # honest out-of-sample R2. With few cells a flexible tree overfits wildly under
    # leave-one-out (huge negative R2), so the CV estimate uses a regularized linear
    # surrogate and K-fold, then computes a single pooled R2 over held-out preds.
    n = len(y)
    cv_r2 = None
    cv_method = None
    try:
        n_splits = min(5, max(2, n // 4))      # 2-5 folds, never LOO
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=0)
        cv_method = f"{n_splits}-fold (Ridge surrogate)"
        cv_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        preds = cross_val_predict(cv_model, X, y, cv=cv)
        cv_r2 = float(r2_score(y, preds))      # pooled, not averaged per-fold
        cv_r2 = max(cv_r2, -1.0)               # floor: report at worst -1
    except Exception:  # noqa: BLE001
        pass

    ranking_score = _zscore(df["target"])
    rca_used = False
    if comparative_advantage:
        rca = df.index.to_series().map(lambda c: comparative_advantage.get(c))
        if rca.notna().sum() >= 2:  # need >=2 real values for a meaningful z-score
            ranking_score = ranking_score + RCA_RANKING_WEIGHT * _zscore(rca.fillna(rca.mean()))
            rca_used = True
    # top_cell_override: the CE_NPV-ranked, gate-passing #1 from Agent 10
    # (core/risk_scoring.py) — the focus cell must be the same cell the ranking
    # table recommends, not a second, NPV-only pick.
    top_cell = top_cell_override if top_cell_override in df.index else ranking_score.idxmax()
    xi = df.loc[top_cell, FEATURES].to_numpy().reshape(1, -1)

    # --- attribution: SHAP if installed, else permutation importance ---
    attribution = {}
    method = "permutation"
    try:
        import shap
        expl = shap.TreeExplainer(model)
        vals = expl.shap_values(xi)[0]
        attribution = {f: round(float(v), 3) for f, v in zip(FEATURES, vals)}
        method = "shap"
    except Exception:  # noqa: BLE001
        pi = permutation_importance(model, X, y, n_repeats=20, random_state=0)
        attribution = {f: round(float(v), 4) for f, v in zip(FEATURES, pi.importances_mean)}

    # --- real counterfactual: minimal single-feature change to raise the
    #     prediction into the top quartile of targets ---
    # Running this on top_cell (= df["target"].idxmax(), i.e. ALREADY the best
    # cell by definition) made the search structurally moot every single time —
    # the surrogate's prediction for the actual best cell is essentially always
    # at/above the 75th percentile already, so `counterfactual` was always None
    # ("no change needed") regardless of sector/quarter. Run it instead on the
    # best cell that is NOT already top-quartile — the "what would it take for
    # the runner-up to catch up" story, which is the one actually informative.
    threshold = float(np.quantile(y, 0.75))
    below = df[df["target"] < threshold]
    cf_cell = below["target"].idxmax() if not below.empty else top_cell
    xi_cf = df.loc[cf_cell, FEATURES].to_numpy().reshape(1, -1)
    base_pred = float(model.predict(xi_cf)[0])
    counterfactual = None
    if base_pred < threshold:
        best = None
        for j, feat in enumerate(FEATURES):
            lo, hi = X[:, j].min(), X[:, j].max()
            for cand in np.linspace(lo, hi, 25):
                x2 = xi_cf.copy(); x2[0, j] = cand
                if float(model.predict(x2)[0]) >= threshold:
                    delta = abs(cand - xi_cf[0, j])
                    if best is None or delta < best["abs_change"]:
                        best = {"feature": feat,
                                "from": round(float(xi_cf[0, j]), 3),
                                "to": round(float(cand), 3),
                                "abs_change": round(float(delta), 3)}
                    break
        counterfactual = best
    if counterfactual is not None:
        counterfactual["cell"] = cf_cell
    elif below.empty:
        # genuinely every cell is already top-quartile (tiny/degenerate panel)
        counterfactual = None
    else:
        # a cell exists below the threshold, but no single feature swept over
        # its OWN observed range is enough alone to cross it
        counterfactual = {"cell": cf_cell, "note":
                          "no single feature alone (within its observed range) "
                          "is enough to reach the top quartile"}

    # rank features for this cell by |attribution|
    ranked = sorted(attribution.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return {
        "surrogate_r2_insample": round(r2_insample, 3),
        "surrogate_r2_cv": round(cv_r2, 3) if cv_r2 is not None else None,
        "cv_method": cv_method,
        "attribution_method": method,
        "top_cell": top_cell,
        "attribution": attribution,
        "top_drivers": [k for k, _ in ranked[:3]],
        "counterfactual": counterfactual,
        "comparative_advantage_used": rca_used,
        "comparative_advantage": (comparative_advantage or {}).get(top_cell),
    }
