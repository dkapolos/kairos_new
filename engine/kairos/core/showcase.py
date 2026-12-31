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
    """One headline line per output, pulled from its result — so the chat
    answer SHOWS numbers, not just 'it ran'. The verdict line (when computable) comes first;
    every money figure carries its unit (EUR million)."""
    return [text for _, text in findings(blocks, verdict)]


def findings(blocks: dict, verdict: dict | None = None, skip: tuple[str, ...] = ()) -> list[tuple[str | None, str]]:
    """(output id, line) for every output of every step that gave a result, the verdict first with no id. The numbers are those
    of request_plan.step_values, so a line and the request plan can never show two different figures. ``skip``: steps whose own
    workflow answers elsewhere in the same answer."""
    from .request_plan import step_values
    out: list[tuple[str | None, str]] = [(None, verdict["headline"])] if verdict else []
    for step, block in blocks.items():
        if not block.get("ok") or step in skip:
            continue
        r = block.get("result")
        for output, v in step_values(step, r).items():
            if v is None:
                continue
            try:
                out.append((output, _failed(output, v["error"]) if "error" in v else _LINES[output](v, r)))
            except (KeyError, IndexError, TypeError, AttributeError):      # an unusual result: no line, and the request plan reports the omission
                continue
    return out


def _failed(output: str, error: str) -> str:
    from .coverage import public_message
    from .request_plan import OUTPUT_LABELS
    name = OUTPUT_LABELS[output][1]
    return f"{name[:1].upper()}{name[1:]}: no result (\"{public_message(error).rstrip('. ')}\")."


def _nowcast_line(v: dict, r: dict) -> str:
    return (f"Crisis nowcast: mean crisis probability {v['mean']:.0%} across {v['countries']} countries, {v['elevated']} on elevated alert; "
            f"sources {', '.join(r['nowcast'].get('sources', [])[:4])}.")


def _supply_line(v: dict, r: dict) -> str:
    top, bn = v["highest"], r["supply_chain"].get("bottlenecks", [])
    return f"Supply chain: highest-risk node {top['country']} (risk {top['value']} out of 100), bottlenecks {', '.join(bn) if bn else 'none'}. Supplier shares are simulated."


def _valuation_line(v: dict, r: dict) -> str:
    from .verdict import money
    return (f"Valuation: highest expanded NPV {v['highest']['country']} ({money(v['highest']['value'])}); absolute NPV scales with sector size, "
            "so this is the largest opportunity, not necessarily the best-risk-adjusted one.")


def _fixed_game_line(v: dict, r: dict) -> str:
    from .game_context import fixed_game_equilibria
    return (f"Nash equilibrium: KAIROS's own fixed game (EXPAND, HOLD, EXIT) {fixed_game_equilibria({'nash_equilibria': v['equilibria']}, False)}, "
            f"at crisis level {v['crisis_level']}. The payoffs are set by the system, they are not estimates, and equilibria in mixed strategies were not searched.")


def _network_line(v: dict, r: dict) -> str:
    lead, top = v.get("leader"), v.get("strongest_pair")
    return (f"Cross-country spillovers ({v['countries']} countries, common European trend removed): {v['n_significant_links']} statistically significant Granger links"
            + (f", most of them from {lead['country']} ({lead['leads_n']})" if lead else "") + "."
            + (f" Strongest correlation: {top['a']} and {top['b']} ({top['corr']})." if top else "") + " No causal effect is shown.")


def _gmm_line(v: dict, r: dict) -> str:
    p = (v.get("pvalues") or {}).get("d_lag_dep")
    return f"Robustness check, Arellano–Bond GMM (all countries, n={v['n']}): persistence coefficient {v['persistence_rho']}" + (f", p={p}" if p is not None else "") + "."


# output of a step -> its line, from the numbers of request_plan.step_values and, for context only, the step's own result
_LINES: dict[str, Callable[[dict, dict], str]] = {
    "growth_forecast": lambda v, r: (f"Forecast: highest expected growth {v['highest']['country']} ({v['highest']['value']:+.1%}), "
                                     f"lowest {v['lowest']['country']} ({v['lowest']['value']:+.1%})."),
    "crisis_probability": _nowcast_line, "supply_risk_index": _supply_line,
    "sector_spillovers": lambda v, r: f"Cross-sector spillovers: R²={v['r2']}, {v['significant_granger_links']} statistically significant Granger links.",
    "expanded_npv": _valuation_line, "fixed_game_nash": _fixed_game_line,
    "rl_stance": lambda v, r: f"Competition, stance of the RL policy (not of the game's equilibrium): '{v['recommended_competitive_stance']}'.",
    "robustness_fmols": lambda v, r: (f"Robustness check, FMOLS ({v['country']}, n={v['n']}): long-run coefficients {v['betas'][0]} for employment and {v['betas'][1]} for "
                                      f"investment, R²={v['r2']}."),
    "robustness_vecm": lambda v, r: (f"Robustness check, VECM ({v['country']}, n={v['n']}): cointegration vector "
                                     + ", ".join(f"{n} {b}" for n, b in zip(v.get("variables") or [], v["cointegration_vector"]))
                                     + f"; adjustment speed of the first variable {v['alpha_adjustment'][0]}. The single cointegrating relation is fixed in advance."),
    "robustness_gmm": _gmm_line,
    "robustness_hansen": lambda v, r: (f"Robustness check, Hansen threshold (all countries, n={v['n']}): investment threshold {v['gamma_star']} in national currency, employment slope "
                                       f"{v['regime_low_slope']} below and {v['regime_high_slope']} above it, F={v['f_stat']}."),
    "source_contribution": lambda v, r: (f"Contribution of the nowcast sources ({v['n_sources']} sources): "
                                         + (f"distinct information comes from {', '.join(v['keep'])}." if v["keep"] else "none gives clearly distinct information.")
                                         + " Share of variance that the other sources do not explain: " + ", ".join(f"{n} {x}" for n, x in v["unique_variance"].items()) + "."),
    "annual_resilience": lambda v, r: f"Institutional resilience (annual): VoC R²={v['r2']}, most resilient {v.get('most_resilient_voc', '—')}.",
    "walk_forward": lambda v, r: (f"Out-of-sample resilience ({v['held_out_crises']} held-out crises): mean rank correlation {v['mean_spearman_rho']}, "
                                  f"{v.get('verdict') or 'no verdict'}. The sample is small."),
    "quarterly_r2": lambda v, r: f"Resilience (quarterly, n={v.get('n_observations', '—')}): R²={v['r2']}, 95% CI [{v.get('r2_ci_low')}, {v.get('r2_ci_high')}].",
    "recovery_speed": lambda v, r: f"Recovery speed: VoC R²={v['r2']}.",
    "governance_r2": lambda v, r: f"Governance (WGI): index R²={v['r2_governance_index']} — {v.get('direction', '')}.",
    "country_network": _network_line,
    "convergence_verdict": lambda v, r: (f"Convergence test: {v['verdict']}"
                                         + (f" (R² added by the VoC types: {v['delta_r2_voc_beyond_gdp']})" if v.get("delta_r2_voc_beyond_gdp") is not None else "") + "."),
    "mc2_metrics": lambda v, r: f"MC-2 backtest ({v['n_sims']} sims): detection {v['detection_rate']:.0%}, FP {v['fp_rate']:.0%}.",
    "mc3_intervals": lambda v, r: ("Bootstrap 95% intervals (MC-3) of the mean resilience score: "
                                   + ", ".join(f"{k} {d['mean']} [{d['ci_low']}, {d['ci_high']}]" for k, d in v["by_voc"].items()) + "."),
    "variable_pair": lambda v, r: f"Econometrics {v['pair']}: elasticity {v.get('fe_loglog_elasticity', '—')}, corr {v.get('level_correlation', '—')}.",
}
