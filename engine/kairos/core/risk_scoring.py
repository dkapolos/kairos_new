"""Risk-adjusted country scoring: CE_NPV ranking, hard gate, unit check, sensitivity.

Replaces "rank by growth inside a traffic-light bucket, NPV as a footnote".

  CE_NPV = NPV * (1 - crisis_prob)
           - min(lambda * |downside VaR5|, var_cap) * |NPV|        (CVaR-style downside)
           - sc_cap    * 2w * (sc_risk / 100) * |NPV|              (supply chain, bounded)
           - nash_cap  * 2w * clip(-nash_payoff, 0, 1) * |NPV|     (competition, bounded)

  lambda = CFG.risk_lambda_max * risk_appetite      (0 -> pure value, 1 -> lambda_max)
  w      = stakeholder weight (0.5 default -> caps as configured; 1.0 doubles them)
  explicit DCF horizon (years) = round(1 + 6.667 * time_horizon)   (0.6 -> 5, the legacy default)

Every penalty is a bounded fraction of |NPV| and together they are capped at
MAX_HAIRCUT of the crisis-discounted value, so none can zero out value or flip
its sign: for NPV > 0, CE_NPV >= 5% of NPV*(1 - crisis_prob) > 0 at any posture.

The traffic light is a GATE: countries breaching a hard threshold are
excluded (RED/BLACK), everyone else is ranked by CE_NPV alone.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .config import CFG

DEFAULT_POSTURE = {"risk_appetite": 0.4, "time_horizon": 0.6, "stakeholder": 0.5}
Z95 = 1.645
MAX_HAIRCUT = 0.95   # penalties may remove at most 95% of NPV*(1-crisis_prob)


# --------------------------------------------------------------------------
# posture -> model parameters
# --------------------------------------------------------------------------
def posture_lambda(risk_appetite: float) -> float:
    return CFG.risk_lambda_max * float(np.clip(risk_appetite, 0.0, 1.0))


def horizon_years(time_horizon: float) -> int:
    return max(2, int(round(1 + 6.667 * float(np.clip(time_horizon, 0.0, 1.0)))))


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
def nash_payoff(game_theory: dict | None) -> float:
    eq = (game_theory or {}).get("nash_equilibria") or []
    if not eq:
        return 0.0
    p = eq[0].get("payoff")
    return float(p[0]) if isinstance(p, (list, tuple)) and p else 0.0


def static_inputs(s: dict) -> dict:
    """Horizon-independent inputs (vol, resilience) — computed once and shared
    by the ranking and every sweep point."""
    # Historical std of annual dlog(VA_Q), NOT real-options sigma (a lattice
    # pricing vol for an S0~1 underlying — a different quantity entirely).
    vol: dict[str, float] = {}
    panel_ts = s.get("panel_ts")
    if panel_ts is not None:
        for c, sub in panel_ts.sort_values("year").groupby("country"):
            va = sub["VA_Q"].to_numpy()
            if len(va) > 2:
                vol[c] = float(np.std(np.diff(np.log(np.clip(va, 1e-6, None)))))
    try:
        from .resilience import cell_resilience
        res = dict(cell_resilience(s.get("sector", "M"))[["country", "resilience_score"]].values)
    except Exception:  # noqa: BLE001
        res = {}
    return {"vol": vol, "res": res}


def build_inputs(s: dict, npv: dict | None = None, static: dict | None = None) -> pd.DataFrame:
    """One row per country with everything the score and gate need.
    `npv` lets the sweep substitute NPVs recomputed at another horizon."""
    npv = npv if npv is not None else s.get("npv", {})
    growth = (s.get("forecast") or {}).get("annual_growth", {})
    cprob = (s.get("nowcast") or {}).get("crisis_prob", {})
    sc = (s.get("supply_chain") or {}).get("risk_score", {})
    ca = s.get("comparative_advantage") or {}
    st = static or static_inputs(s)
    vol, res = st["vol"], st["res"]

    rows = []
    for c in s["panel"]["country"]:
        n = npv.get(c)
        if not isinstance(n, dict):
            continue
        g = float(growth.get(c, 0.0))
        sg = float(vol.get(c, abs(g) * 0.5 + 0.02))
        r = res.get(c)
        rows.append({
            "country": c, "npv": float(n["expanded_npv"]), "payback_years": n.get("payback_years"),
            "capital": float(n["invested_capital"]) if n.get("invested_capital") else np.nan,
            "exp_growth": g, "crisis_prob": float(cprob.get(c, 0.0)),
            "VaR5": g - Z95 * sg, "sc_risk": float(sc.get(c, 0.0)),
            "resilience": float(r) if r is not None and r == r else np.nan,
            "rca": ca.get(c)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# score, gate, rank
# --------------------------------------------------------------------------
def score(df: pd.DataFrame, posture: dict, nash: float = 0.0) -> pd.DataFrame:
    """Adds the CE_NPV column and its penalty components (all in NPV units)."""
    d = df.copy()
    lam = posture_lambda(posture["risk_appetite"])
    w2 = 2.0 * float(np.clip(posture["stakeholder"], 0.0, 1.0))
    scale = d["npv"].abs()
    downside = (-d["VaR5"]).clip(lower=0.0)
    d["pen_var"] = np.minimum(lam * downside, CFG.var_penalty_cap) * scale
    d["pen_sc"] = CFG.sc_penalty_cap * w2 * (d["sc_risk"] / 100.0).clip(0, 1) * scale
    d["pen_nash"] = CFG.nash_penalty_cap * w2 * float(np.clip(-nash, 0.0, 1.0)) * scale
    # Joint bound: all penalties together may remove at most MAX_HAIRCUT of the
    # crisis-discounted value (scaled down proportionally if they would),
    # so for NPV > 0, CE_NPV stays > 0 whatever the posture.
    total = d["pen_var"] + d["pen_sc"] + d["pen_nash"]
    limit = MAX_HAIRCUT * (1.0 - d["crisis_prob"]).clip(lower=0.0) * scale
    k = np.where(total > limit, limit / total.where(total > 0, 1.0), 1.0)
    for col in ("pen_var", "pen_sc", "pen_nash"):
        d[col] = d[col] * k
    d["ce_npv"] = d["npv"] * (1.0 - d["crisis_prob"]) - d["pen_var"] - d["pen_sc"] - d["pen_nash"]
    # Efficiency view: CE-NPV per unit of invested capital (euro of buy-in). Absolute
    # CE-NPV scales with sector size by construction; this does not.
    if "capital" in d:
        cap = d["capital"].where(d["capital"] > 0)
        d["ce_npv_per_eur"] = d["ce_npv"] / cap
    return d


def gate(df: pd.DataFrame) -> pd.DataFrame:
    """Hard exclusion filter. `light`: GREEN/YELLOW = passed (YELLOW is only a
    caution flag, never a rank key), RED = one breach, BLACK = severe or 2+."""
    d = df.copy()
    reasons, light = [], []
    for r in d.itertuples():
        why = []
        if r.crisis_prob > CFG.gate_crisis_prob_max:
            why.append(f"crisis prob {r.crisis_prob:.1%} > {CFG.gate_crisis_prob_max:.0%}")
        if r.resilience == r.resilience and r.resilience < CFG.gate_resilience_min:
            why.append(f"resilience {r.resilience:.0f} < {CFG.gate_resilience_min:.0f}")
        if r.VaR5 < CFG.gate_var5_min:
            why.append(f"VaR5 {r.VaR5:+.1%} < {CFG.gate_var5_min:+.0%}")
        if why:
            light.append("BLACK" if (len(why) >= 2 or r.crisis_prob > CFG.gate_black_crisis_prob)
                         else "RED")
        elif r.crisis_prob >= 0.25 or (r.resilience == r.resilience and r.resilience < 40):
            light.append("YELLOW")
        else:
            light.append("GREEN")
        reasons.append("; ".join(why))
    d["light"], d["gate_reasons"] = light, reasons
    d["passed"] = d["light"].isin(["GREEN", "YELLOW"])
    return d


def rank(df: pd.DataFrame, posture: dict, nash: float = 0.0) -> pd.DataFrame:
    """Gate, then rank the survivors purely by CE_NPV (excluded rows follow,
    unranked). If nothing passes the gate, everyone is ranked and `all_failed`
    is set so callers can say so instead of silently recommending a RED cell."""
    d = gate(score(df, posture, nash))
    all_failed = not d["passed"].any()
    d["_k"] = (~d["passed"]).astype(int) if not all_failed else 0
    d = d.sort_values(["_k", "ce_npv"], ascending=[True, False]).drop(columns="_k")
    d["rank"] = np.where(d["passed"] | all_failed, np.arange(1, len(d) + 1), np.nan)
    if "ce_npv_per_eur" in d:
        # same population as `rank` (gate survivors, or everyone if none passed)
        eligible = d["passed"] | all_failed
        d["rank_per_eur"] = (d["ce_npv_per_eur"].where(eligible)
                             .rank(ascending=False, method="first", na_option="bottom")
                             .where(eligible & d["ce_npv_per_eur"].notna()))
    d.attrs["all_failed"] = all_failed
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------
# unit / scale consistency
# --------------------------------------------------------------------------
def check_npv_units(npv: dict, panel: pd.DataFrame, factor: float | None = None) -> dict:
    """Flag NPVs that are not comparable across countries.

    NPV scales with each country's revenue base (VA_Q/1000), so raw NPV spread
    is partly genuine market size. The unit-sensitive quantity is value added
    PER WORKER: it must sit within `factor` of the cross-country median once
    in a common currency. We test it as the pipeline used it (`expanded_npv`'s
    currency) and in native currency, so a currency mismatch shows up as
    flagged-before / clean-after normalization.
    """
    factor = factor or CFG.npv_deviation_factor
    npvs = {c: v["expanded_npv"] for c, v in npv.items() if isinstance(v, dict)}
    med = float(np.median([abs(x) for x in npvs.values()])) if npvs else 0.0
    npv_outliers = [{"country": c, "npv": round(x, 1), "x_median": round(abs(x) / med, 1)}
                    for c, x in sorted(npvs.items(), key=lambda kv: -abs(kv[1]))
                    if med > 0 and (abs(x) > factor * med or abs(x) < med / factor)]

    emp = panel.set_index("country")["EMP"].astype(float)
    va = panel.set_index("country")["VA_Q"].astype(float)

    def per_worker(unit_of: dict[str, float]) -> dict[str, float]:
        return {c: va[c] / unit_of[c] / emp[c] for c in npvs if c in emp and emp[c] > 0}

    used_fx = {c: (npv[c]["fx_per_eur"] if npv[c].get("currency") == "EUR" else 1.0) for c in npvs}
    raw_fx = {c: 1.0 for c in npvs}

    def outliers(pw: dict[str, float]) -> tuple[float, list[dict]]:
        m = float(np.median(list(pw.values()))) if pw else 0.0
        out = [{"country": c, "va_per_worker": round(v, 1), "x_median": round(v / m, 1)}
               for c, v in sorted(pw.items(), key=lambda kv: -kv[1])
               if m > 0 and (v > factor * m or v < m / factor)]
        return m, out

    m_raw, raw_out = outliers(per_worker(raw_fx))
    m_used, used_out = outliers(per_worker(used_fx))
    normalized = any(v.get("currency") == "EUR" and v.get("native_currency", "EUR") != "EUR"
                     for v in npv.values() if isinstance(v, dict))

    warnings = []
    if raw_out and normalized and not used_out:
        fixed = ", ".join(f"{o['country']} ({npv[o['country']]['native_currency']}, "
                          f"VA/worker {o['x_median']:.0f}x median in native units; "
                          f"NPV {npv[o['country']]['expanded_npv_native']:,.1f} "
                          f"{npv[o['country']]['native_currency']} million -> "
                          f"{npv[o['country']]['expanded_npv']:,.1f} EUR million)" for o in raw_out)
        warnings.append(f"Currency mismatch caught and normalized to EUR: {fixed}.")
    elif used_out:
        bad = ", ".join(f"{o['country']} ({o['x_median']:.0f}x)" for o in used_out)
        warnings.append(f"NPVs MAY NOT BE COMPARABLE: value added per worker deviates more than "
                        f"{factor:g}x from the median for {bad} "
                        f"({'after' if normalized else 'without'} currency normalization) — "
                        f"check the units of VA_Q for these countries before trusting the ranking.")
    return {"factor": factor, "npv_median": round(med, 2), "npv_outliers": npv_outliers,
            "va_per_worker_median_eur": round(m_used, 1),
            "va_per_worker_outliers_raw": raw_out, "va_per_worker_outliers_used": used_out,
            "currency_normalized": normalized, "comparable": not used_out, "warnings": warnings}


# --------------------------------------------------------------------------
# sensitivity
# --------------------------------------------------------------------------
RA_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
TH_GRID = (0.2, 0.4, 0.6, 0.8, 1.0)
SW_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def sensitivity(s: dict, posture: dict | None = None, npv_fn=None, static: dict | None = None) -> dict:
    """Sweep posture around its defaults.

    `npv_fn(horizon)` -> npv dict recomputed at that DCF horizon (defaults to
    re-running npv_panel on the state). Returns:
      per_risk_appetite: full ranking per risk_appetite (others at default)
      one_at_a_time:     #1 and top-3 when each parameter alone is varied
      grid_top1_share:   share of the full 3-way grid where each country is #1
      switchover:        the risk_appetite at which the #1 flips (None if it never does)
      verdict:           which ranking is robust vs parameter-dependent
    """
    base = {**DEFAULT_POSTURE, **(posture or {})}
    nash = nash_payoff(s.get("game_theory"))
    if npv_fn is None:
        from .npv import npv_panel
        fc = (s.get("forecast") or {}).get("detail", {})

        def npv_fn(h: int) -> dict:
            return npv_panel(s["panel"], fc, s["nowcast"], s["supply_chain"],
                             s["real_options"], horizon=h)
    static = static or static_inputs(s)
    cache: dict[int, pd.DataFrame] = {}

    def inputs_for(th: float) -> pd.DataFrame:
        h = horizon_years(th)
        if h not in cache:
            cache[h] = build_inputs(s, npv_fn(h), static)
        return cache[h]

    def ranked(ra: float, th: float, sw: float) -> pd.DataFrame:
        return rank(inputs_for(th), {"risk_appetite": ra, "time_horizon": th, "stakeholder": sw}, nash)

    def order(d: pd.DataFrame) -> list[str]:
        return d.loc[d["rank"].notna(), "country"].tolist()

    per_ra = {f"{ra:g}": order(ranked(ra, base["time_horizon"], base["stakeholder"]))
              for ra in RA_GRID}
    one_at_a_time = {
        "risk_appetite": {f"{v:g}": order(ranked(v, base["time_horizon"], base["stakeholder"]))[:3] for v in RA_GRID},
        "time_horizon": {f"{v:g}": order(ranked(base["risk_appetite"], v, base["stakeholder"]))[:3] for v in TH_GRID},
        "stakeholder": {f"{v:g}": order(ranked(base["risk_appetite"], base["time_horizon"], v))[:3] for v in SW_GRID},
    }
    grid: dict[str, int] = {}
    total = 0
    for ra in RA_GRID:
        for th in TH_GRID:
            for sw in SW_GRID:
                top = order(ranked(ra, th, sw))[0]
                grid[top] = grid.get(top, 0) + 1
                total += 1
    share = {c: round(n / total, 3) for c, n in sorted(grid.items(), key=lambda kv: -kv[1])}

    # switchover: scan risk_appetite finely (others at default) for the #1 flip
    prev, switch = None, None
    for ra in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        top = order(ranked(float(ra), base["time_horizon"], base["stakeholder"]))[0]
        if prev is not None and top != prev and switch is None:
            switch = {"risk_appetite": float(ra), "from": prev, "to": top}
        prev = top
    default_top = order(ranked(base["risk_appetite"], base["time_horizon"], base["stakeholder"]))[0]
    leader, leader_share = next(iter(share.items()))
    if switch is None and leader_share >= 0.9:
        verdict = (f"ROBUST: {leader} is #1 in {leader_share:.0%} of the {total}-point posture grid "
                   f"and the #1 never flips as risk_appetite moves 0 -> 1.")
    else:
        sw_txt = (f"the #1 flips {switch['from']} -> {switch['to']} at risk_appetite "
                  f"{switch['risk_appetite']:.2f}" if switch else "the #1 does not flip on risk_appetite alone")
        verdict = (f"PARAMETER-DEPENDENT: {default_top} is #1 at the default posture, but {sw_txt}; "
                   f"#1 share over the grid: " + ", ".join(f"{c} {v:.0%}" for c, v in list(share.items())[:4]) + ".")
    return {"default_posture": base, "default_top": default_top, "per_risk_appetite": per_ra,
            "one_at_a_time": one_at_a_time, "grid_top1_share": share, "grid_size": total,
            "switchover": switch, "verdict": verdict}


# --------------------------------------------------------------------------
# entry point used by Agent 10
# --------------------------------------------------------------------------
def analyze(s: dict) -> dict:
    """Everything Agent 10 adds to state: ranking, unit check, sensitivity."""
    posture = {**DEFAULT_POSTURE, **(s.get("ceo_posture") or {})}
    nash = nash_payoff(s.get("game_theory"))
    # horizon the posture asks for; npv already in state was built at the legacy 5y
    from .npv import npv_panel
    h = horizon_years(posture["time_horizon"])
    npv = s["npv"]
    if h != 5:
        npv = npv_panel(s["panel"], s["forecast"].get("detail", {}), s["nowcast"],
                        s["supply_chain"], s["real_options"], horizon=h)
    static = static_inputs(s)
    ranking = rank(build_inputs(s, npv, static), posture, nash)
    return {"posture": posture, "static": static, "lambda": round(posture_lambda(posture["risk_appetite"]), 3),
            "horizon_years": h, "nash_payoff": nash, "ranking": ranking,
            "all_failed_gate": bool(ranking.attrs.get("all_failed")),
            "unit_check": check_npv_units(npv, s["panel"])}


# --------------------------------------------------------------------------
# report (CLI):  python -m kairos.core.risk_scoring [SECTOR]
# --------------------------------------------------------------------------
def _top(order: list[str], n: int = 5) -> str:
    return " > ".join(order[:n])


def report_markdown(s: dict, label: str, npv_fn, normalize: bool) -> str:
    """Gate + CE_NPV ranking + unit check + sensitivity for ONE NPV basis."""
    posture = {**DEFAULT_POSTURE, **(s.get("ceo_posture") or {})}
    nash = nash_payoff(s.get("game_theory"))
    static = static_inputs(s)
    npv = npv_fn(horizon_years(posture["time_horizon"]))
    rk = rank(build_inputs(s, npv, static), posture, nash)
    chk = check_npv_units(npv, s["panel"])
    sen = sensitivity(s, posture, npv_fn=npv_fn, static=static)
    L = [f"## {label}", "",
         f"posture {posture} -> lambda={posture_lambda(posture['risk_appetite']):.2f}, "
         f"DCF horizon {horizon_years(posture['time_horizon'])}y, Nash payoff {nash:+.2f}", "",
         "### Gate + CE_NPV ranking", "",
         "| rank | country | gate | NPV | CE_NPV | crisis p | VaR5 | resilience | gate reason |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rk.itertuples():
        L.append(f"| {'' if r.rank != r.rank else int(r.rank)} | {r.country} | {r.light} | {r.npv:,.1f} | "
                 f"{r.ce_npv:,.1f} | {r.crisis_prob:.0%} | {r.VaR5:+.1%} | "
                 f"{'' if r.resilience != r.resilience else format(r.resilience, '.0f')} | {r.gate_reasons} |")
    L += ["", "### Unit check", "",
          f"comparable: **{chk['comparable']}** (currency normalized: {chk['currency_normalized']}; "
          f"factor {chk['factor']:g}x; median VA/worker {chk['va_per_worker_median_eur']} k EUR)"]
    L += [f"- {w}" for w in chk["warnings"]] or ["- no unit warnings"]
    L += ["", "### Sensitivity (posture sweep)", "",
          "| risk_appetite | top 5 (time_horizon, stakeholder at default) |", "|---|---|"]
    L += [f"| {k} | {_top(v)} |" for k, v in sen["per_risk_appetite"].items()]
    L += ["", "One parameter at a time, top 3:", ""]
    for p, d in sen["one_at_a_time"].items():
        L.append(f"- {p}: " + "; ".join(f"{k} -> {_top(v, 3)}" for k, v in d.items()))
    sw = sen["switchover"]
    L += ["", f"Switchover on risk_appetite: **{('%s -> %s at %.2f' % (sw['from'], sw['to'], sw['risk_appetite'])) if sw else 'none (the #1 never flips between 0 and 1)'}**",
          f"#1 share over the {sen['grid_size']}-point grid: {sen['grid_top1_share']}", "",
          f"**{sen['verdict']}**", ""]
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    from .router import run_skill
    from .state import new_state, current_quarter
    from .npv import npv_panel
    sector = sys.argv[1] if len(sys.argv) > 1 else "C10-C12"
    st = run_skill("full_recommendation", sector, current_quarter(),
                   state=new_state(sector, current_quarter()))
    fc = st["forecast"]["detail"]

    def make(normalize: bool):
        return lambda h: npv_panel(st["panel"], fc, st["nowcast"], st["supply_chain"],
                                   st["real_options"], horizon=h, normalize_currency=normalize)
    print(f"# KAIROS risk-adjusted ranking, sector {sector}\n")
    print(report_markdown(st, "A. Currency-normalized NPV (what the pipeline now uses)", make(True), True))
    print(report_markdown(st, "B. As reported before the fix: raw national-currency NPV (INVALID, shown to "
                              "reproduce the bug)", make(False), False))
