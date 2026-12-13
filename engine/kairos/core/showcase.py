"""KAIROS showcase — run (almost) every capability on one sector, end to end.

This is the single command that demonstrates the whole framework: forecasting,
nowcasting with live source diagnostics, cross-sector spillovers, supply chain,
valuation, game theory + RL, robustness, the institutional-resilience programme
(annual, quarterly, governance, recovery, convergence), MC-2/MC-3 and an
econometric variable analysis. Each block degrades gracefully if a live fetch
fails, so the demo never hard-crashes.
"""
from __future__ import annotations
import json
from typing import Callable
from .config import CFG
from .state import current_quarter

from .cancel import JobCancelled

TOTAL_BLOCKS = 18  # number of _safe(...) calls below — keep in sync if you add/remove one


def run_showcase(sector: str = "M", quarter: str = current_quarter(), live: bool = True,
                  on_progress: Callable[[int, int, str], None] | None = None) -> dict:
    if live:
        from .live_context import force_live
        force_live()
    out: dict = {"sector": sector, "blocks": {}}
    _step = {"i": 0}

    def _safe(name, fn):
        _step["i"] += 1
        if on_progress is not None:
            try:
                on_progress(_step["i"], TOTAL_BLOCKS, name)
            except JobCancelled:
                raise          # the worker lost its lease: stop, do not run further blocks
            except Exception:  # noqa: BLE001  (a progress-reporting failure is not fatal)
                pass
        try:
            out["blocks"][name] = {"ok": True, "result": fn()}
        except JobCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            out["blocks"][name] = {"ok": False, "error": str(e)[:160]}

    from .router import run_skill
    # --- core decision pipeline ---
    _safe("forecast", lambda: _trim(run_skill("forecast_growth", sector, quarter)))
    _safe("nowcast", lambda: _trim(run_skill("crisis_nowcast", sector, quarter)))
    _safe("supply_chain", lambda: _trim(run_skill("supply_chain_risk", sector, quarter)))
    # cross_sector and robustness are "setup"-only skills in router.py — their real
    # computation lives in cross_sector_analysis()/robustness_suite(), called
    # directly here (same as router.answer()'s special-case branches do), not via
    # run_skill() which would only ever run agent_setup.
    from .cross_sector import cross_sector_analysis
    _cs_secs = sorted({sector, "M", "J", "K", "C"})
    _safe("cross_sector", lambda: {"cross_sector": cross_sector_analysis(_cs_secs, target=sector)})
    _vs: dict = {}      # raw valuation state, kept to compose the verdict (core/verdict.py)

    def _valuation():
        st = run_skill("valuation_npv", sector, quarter)
        _vs["state"] = st
        return _trim(st)
    _safe("valuation", _valuation)
    _safe("competition", lambda: _trim(run_skill("competition", sector, quarter)))
    from .advanced_econ import robustness_suite
    _safe("robustness", lambda: {"robustness": robustness_suite(sector)})

    # --- analytics that compute directly ---
    from .source_diagnostic import source_contribution
    _safe("source_diagnostic", lambda: source_contribution(sector))
    from .resilience import voc_explains_resilience, walk_forward_resilience
    _safe("resilience_annual", lambda: voc_explains_resilience(sector))
    _safe("resilience_walkforward", lambda: walk_forward_resilience(sector))
    from .quarterly_resilience import quarterly_voc_test, recovery_voc_test
    _safe("resilience_quarterly", lambda: quarterly_voc_test(sector))
    _safe("recovery", lambda: recovery_voc_test(sector))
    from .governance_resilience import governance_resilience
    _safe("governance", lambda: governance_resilience(sector))
    from .cross_country import cross_country_spillovers
    _safe("cross_country", lambda: cross_country_spillovers(sector))
    from .convergence import convergence_test
    _safe("convergence", lambda: convergence_test(sector))
    from .mc2_backtest import mc2_crisis_backtest
    _safe("mc2_backtest", lambda: mc2_crisis_backtest(sector, tol=0.004, max_sims=4000))
    from .bootstrap_mcs import bootstrap_resilience_ci
    _safe("mc3_bootstrap", lambda: bootstrap_resilience_ci(sector, n_boot=300))
    from .var_analysis import analyze_variables
    _safe("variable_analysis", lambda: analyze_variables(["VA_Q", "I_RD"], sector))

    # ONE stance for the whole showcase, same rule as the executive answer (ranking + policy layer),
    # so the headline can never read "highest NPV: DEU" next to a policy that says abandon.
    try:
        from .verdict import compose_verdict
        st = _vs.get("state") or {}
        rr = st.get("risk_ranking")
        if rr is not None and len(rr):
            if not st.get("option_exercise_rl"):
                from ..agents.strategy import agent_option_exercise_rl
                st = agent_option_exercise_rl(st)
            comp = ((out["blocks"].get("competition", {}).get("result") or {}).get("competitive_rl") or {})
            out["verdict"] = compose_verdict(rr, (st.get("option_exercise_rl") or {}).get("by_country"),
                                             comp.get("recommended_competitive_stance"))
    except Exception:  # noqa: BLE001
        pass
    out["key_findings"] = _key_findings(out["blocks"], out.get("verdict"))
    ok = sum(1 for b in out["blocks"].values() if b["ok"])
    out["summary"] = {"blocks_run": len(out["blocks"]), "blocks_ok": ok,
                      "blocks_failed": len(out["blocks"]) - ok}
    path = CFG.out_dir / f"showcase_{sector}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    out["saved"] = str(path)
    return out


def _trim(state: dict) -> dict:
    """Keep just the human-relevant fields from a pipeline state."""
    keep = {}
    for k in ("forecast", "nowcast", "supply_chain", "cross_sector", "npv",
              "game_theory", "competitive_rl", "robustness", "recommendation"):
        if k in state:
            v = state[k]
            if isinstance(v, dict):
                keep[k] = {kk: vv for kk, vv in v.items()
                           if kk not in ("detail", "trajectory")}
            else:
                keep[k] = v
    return keep or {"note": "ran"}


def _key_findings(blocks: dict, verdict: dict | None = None) -> list[str]:
    """One headline line per capability, pulled from its result — so the chat
    answer SHOWS numbers, not just 'it ran'. The verdict line (when computable) comes first;
    every money figure carries its unit (EUR million)."""
    from .verdict import money
    f = []
    if verdict:
        f.append(verdict["headline"])
    def g(name):
        b = blocks.get(name, {})
        return b.get("result") if b.get("ok") else None

    r = g("forecast")
    if isinstance(r, dict) and r.get("forecast"):
        gr = r["forecast"].get("annual_growth", {})
        if gr:
            top = max(gr, key=gr.get); lo = min(gr, key=gr.get)
            f.append(f"Forecast: highest expected growth {top} ({gr[top]:+.1%}), "
                     f"lowest {lo} ({gr[lo]:+.1%}).")
    r = g("nowcast")
    if isinstance(r, dict) and r.get("nowcast"):
        nc = r["nowcast"]
        cp = nc.get("crisis_prob")
        if isinstance(cp, dict) and cp:
            vals = [float(v) for v in cp.values()]
            mean_cp = sum(vals) / len(vals)
            on_alert = sum(1 for v in vals if v >= 0.4)
            f.append(f"Crisis nowcast: mean crisis probability {mean_cp:.0%} across "
                     f"{len(vals)} countries, {on_alert} on elevated alert; "
                     f"sources {', '.join(nc.get('sources', [])[:4])}.")
        else:
            sig = nc.get("crisis_probability", "—")
            sig = f"{float(sig):.0%}" if isinstance(sig, (int, float)) else sig
            f.append(f"Crisis nowcast: macro crisis signal {sig}; "
                     f"sources {', '.join(nc.get('sources', [])[:4])}.")
    r = g("supply_chain")
    if isinstance(r, dict) and r.get("supply_chain"):
        sc = r["supply_chain"]
        rs = sc.get("risk_score", {})
        if rs:
            worst = max(rs, key=rs.get)
            bn = sc.get("bottlenecks", [])
            f.append(f"Supply chain: highest-risk node {worst} (risk {rs[worst]}), "
                     f"bottlenecks {', '.join(bn) if bn else 'none'}.")
    r = g("cross_sector")
    if isinstance(r, dict) and r.get("cross_sector"):
        cs = r["cross_sector"]
        sig_links = [gl for gl in cs.get("granger", []) if gl.get("significant")]
        f.append(f"Spillovers: R²={cs.get('spillover', {}).get('overall', {}).get('r2','—')}, "
                 f"{len(sig_links)} significant Granger links.")
    r = g("valuation")
    if isinstance(r, dict) and r.get("npv"):
        npv = r["npv"]
        best = max(npv, key=lambda c: npv[c].get("expanded_npv", 0) if isinstance(npv[c], dict) else 0)
        ev = npv[best].get("expanded_npv")
        f.append(f"Valuation: highest expanded NPV {best} ({money(ev) if isinstance(ev, (int, float)) else '—'}); "
                 f"absolute NPV scales with sector size, so this is the largest opportunity, not necessarily "
                 f"the best-risk-adjusted one.")
    r = g("competition")
    if isinstance(r, dict) and r.get("competitive_rl"):
        f.append(f"Competition (RL, sector-level pricing/output posture): "
                 f"'{r['competitive_rl'].get('recommended_competitive_stance','—')}'.")
    r = g("resilience_annual")
    if isinstance(r, dict):
        reg = r.get("regression", {}) if isinstance(r, dict) else {}
        f.append(f"Institutional resilience (annual): VoC R²={reg.get('r2','—')}, "
                 f"most resilient {r.get('most_resilient_voc','—')}.")
    r = g("resilience_quarterly")
    if isinstance(r, dict) and "r2" in r:
        f.append(f"Resilience (quarterly, 5 crises, n={r.get('n_observations','—')}): "
                 f"R²={r.get('r2')} CI[{r.get('r2_ci_low')},{r.get('r2_ci_high')}].")
    r = g("recovery")
    if isinstance(r, dict) and "r2" in r:
        f.append(f"Recovery speed: VoC R²={r.get('r2')}.")
    r = g("governance")
    if isinstance(r, dict) and "r2_governance_index" in r:
        f.append(f"Governance (WGI): index R²={r.get('r2_governance_index')} "
                 f"— {r.get('direction','')}.")
    r = g("convergence")
    if isinstance(r, dict) and "verdict" in r:
        f.append(f"Convergence test: {r.get('verdict')}.")
    r = g("mc2_backtest")
    if isinstance(r, dict) and r.get("metrics"):
        m = r["metrics"]
        f.append(f"MC-2 backtest ({r.get('n_sims','—')} sims): detection "
                 f"{m['detection_rate']['mean']:.0%}, FP {m['fp_rate']['mean']:.0%}.")
    r = g("variable_analysis")
    if isinstance(r, dict) and r.get("pair"):
        f.append(f"Econometrics {r['pair']}: elasticity "
                 f"{r.get('fe_loglog_elasticity','—')}, "
                 f"corr {r.get('level_correlation','—')}.")
    return f
