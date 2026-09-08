"""Turn a router result (state + skill) into a concise chat answer + structured data."""
from __future__ import annotations
import numpy as np
import pandas as pd


def summarize(result: dict) -> dict:
    """Wraps _summarize so a "the live toggle had no effect here" note (set by
    router.py for skills with no offline fallback at all) always gets
    surfaced, regardless of which of _summarize's many early `return out`
    branches actually produced the answer."""
    out = _summarize(result)
    note = result.get("live_note")
    if note and out.get("text"):
        out["text"] = f"{out['text']}\n\n_Note: {note}_"
    return out


def _summarize(result: dict) -> dict:
    s = result["state"]
    sid = result["skill_id"]
    panel = s.get("panel")
    out = {"text": "", "table": None, "chart": None}

    def cell_df(cols: dict[str, dict]):
        rows = []
        for c in panel["country"]:
            row = {"country": c}
            for label, mapping in cols.items():
                row[label] = mapping.get(c)
            rows.append(row)
        return pd.DataFrame(rows)

    if sid == "source_diagnostic":
        r = result.get("source_diag", {})
        if "error" in r:
            out["text"] = "Source diagnostic: " + str(r["error"]); return out
        out["text"] = r.get("interpretation", "")
        tab = pd.DataFrame(r.get("table", []))
        out["table"] = tab
        if not tab.empty and {"source", "unique_variance"} <= set(tab.columns):
            out["chart"] = ("unique_variance", tab[["source", "unique_variance"]])
        return out

    if sid == "showcase":
        sh = result.get("showcase", {})
        sm = sh.get("summary", {})
        findings = sh.get("key_findings", [])
        head = (f"Full framework run on sector {sh.get('sector')} — "
                f"{sm.get('blocks_ok')}/{sm.get('blocks_run')} capabilities executed. "
                f"Key findings:")
        out["text"] = head + "\n\n" + "\n".join(f"• {x}" for x in findings)
        rows = [{"capability": k, "status": "ok" if v.get("ok") else "skipped"}
                for k, v in sh.get("blocks", {}).items()]
        out["table"] = pd.DataFrame(rows)
        return out

    if sid == "rl_evaluation":
        ev = result.get("rl_eval", {})
        if "error" in ev:
            out["text"] = "RL evaluation: " + str(ev["error"]); return out
        rets = ev.get("returns", {})
        out["text"] = (f"RL evaluation ({ev.get('episodes')} paired episodes): "
                       + "; ".join(f"{k} {v['mean']}±{v['se']}" for k, v in rets.items())
                       + f". {ev.get('verdict','')}")
        tab = pd.DataFrame([{"policy": k, **v} for k, v in rets.items()])
        out["table"] = tab
        if not tab.empty:
            out["chart"] = ("mean", tab[["policy", "mean"]])
        return out

    if sid == "digital_twin":
        tw = result.get("digital_twin", {})
        st = tw.get("state", {})
        cells = st.get("cells", {})
        prov = st.get("provenance", {})
        text = (tw.get("summary", "")
                + f"\n\nProvenance: {'live' if prov.get('live') else 'offline'} sources "
                  f"({', '.join(st.get('macro', {}).get('sources', []) or ['-'])}), "
                  f"code {prov.get('code_version')}, snapshot {st.get('snapshot_id')} "
                  f"— re-syncing an unchanged world reproduces this same id.")
        d = tw.get("diff")
        if d and "error" not in d:
            text += "\n\n" + d.get("interpretation", "")
        elif d:
            text += "\n\n" + str(d["error"])
        out["text"] = text
        rows = [{"country": c,
                 "crisis_prob": v.get("crisis_prob"),
                 "nowcast_growth": v.get("nowcast_growth"),
                 "supply_risk": v.get("supply_risk"),
                 "voc": v.get("voc")}
                for c, v in cells.items()]
        tab = pd.DataFrame(rows).sort_values("crisis_prob", ascending=False) \
            if rows else pd.DataFrame()
        out["table"] = tab
        if not tab.empty:
            out["chart"] = ("crisis_prob", tab[["country", "crisis_prob"]])
        return out

    if sid == "data_sources":
        srcs = result.get("data_sources", [])
        out["text"] = ("KAIROS draws on " + str(len(srcs)) + " sources: "
                       + " · ".join(f"{x['name']} ({x['frequency']}) → {x['feeds']}"
                                    for x in srcs)
                       + ". Every live answer reports which of these actually "
                         "fed it (see 'sources' in nowcast outputs).")
        out["table"] = pd.DataFrame(srcs)
        return out

    if sid == "cross_country":
        cc = result.get("cross_country", {})
        if "error" in cc:
            out["text"] = "Cross-country spillovers: " + str(cc["error"]); return out
        out["text"] = cc.get("interpretation", "")
        lvl = cc.get("_level_df")
        if lvl is not None:
            out["table"] = lvl.reset_index().rename(columns={"index": "country"})
        bilat = cc.get("top_bilateral", [])
        if bilat:
            bdf = pd.DataFrame(bilat)
            bdf["pair"] = bdf["a"] + "–" + bdf["b"]
            out["chart"] = ("corr", bdf[["pair", "corr"]])
        return out

    if sid == "variable_analysis":
        va = result.get("var_analysis", {})
        if "error" in va and "available" in va:
            avail = va["available"]
            out["text"] = ("Specify a variable. Available — national: "
                           + ", ".join(avail.get("national", [])[:17])
                           + "; capital (sample): "
                           + ", ".join(avail.get("capital", [])[:15]) + " …")
            return out
        if "error" in va:
            out["text"] = "Variable analysis: " + str(va["error"]); return out
        # NaN correlations/elasticities (e.g. a zero-variance variable pair)
        # are already None'd out in var_analysis.py — this just keeps them
        # from printing as the bare word "None" in a sentence.
        na = lambda v: "n/a" if v is None else v
        if "pair" in va:
            g = va.get("granger_pvalues", {})
            gtxt = "; ".join(f"{k}: p={v}" for k, v in g.items()) or "n/a"
            out["text"] = (f"{va['pair']} (sector {va.get('sector')}, n={va['n_obs']}, "
                           f"{va['n_countries']} countries): level corr "
                           f"{na(va['level_correlation'])}, growth corr "
                           f"{na(va['growth_correlation'])}; fixed-effects log-log "
                           f"elasticity {na(va['fe_loglog_elasticity'])} (within-R2 "
                           f"{na(va['fe_within_r2'])}). Granger: {gtxt}. {va.get('note','')}")
        else:
            cagr_txt = (f"{va['eu_trend_cagr']:+.2%}"
                       if va.get("eu_trend_cagr") is not None else "n/a")
            out["text"] = (f"{va['variable']} ({va['description']}), sector "
                           f"{va.get('sector')}, {va['years']}, "
                           f"{va['n_countries']} countries: EU trend CAGR "
                           f"{cagr_txt}. Fastest growth: "
                           + ", ".join(f"{k} {v:+.1%}" for k, v in va["cagr_top5"].items())
                           + ". Slowest: "
                           + ", ".join(f"{k} {v:+.1%}" for k, v in va["cagr_bottom5"].items())
                           + (f". ADF p={va['adf_pvalue_eu']} ("
                              f"{'stationary' if va['stationary'] else 'non-stationary'})"
                              if va.get("adf_pvalue_eu") is not None else ""))
            combined = {**va.get("cagr_bottom5", {}), **va.get("cagr_top5", {})}
            if combined:
                cdf = pd.DataFrame([{"country": k, "cagr": v} for k, v in combined.items()]
                                   ).sort_values("cagr", ascending=False)
                out["table"] = cdf
                out["chart"] = ("cagr", cdf[["country", "cagr"]])
        return out

    if sid == "convergence":
        c = result.get("convergence", {})
        if "error" in c:
            out["text"] = "Convergence test unavailable: " + str(c.get("error"))
            return out
        out["text"] = (f"Convergence vs institutions, sector {c.get('sector')} "
                       f"({c.get('n_cells')} cells, GDP/capita {c.get('base_year')}): "
                       f"R2 GDP alone={c.get('r2_gdp')} (95% CI "
                       f"[{c.get('r2_gdp_ci_low')}, {c.get('r2_gdp_ci_high')}]); "
                       f"R2 VoC alone={c.get('r2_voc')}; VoC adds beyond GDP only "
                       f"{c.get('delta_r2_voc_beyond_gdp')}. {c.get('direction')}. "
                       f"Verdict: {c.get('verdict')}.")
        tab = pd.DataFrame(c.get("table", []))
        if not tab.empty:
            out["table"] = tab
            out["chart"] = ("recovery_score", tab[["country", "recovery_score"]])
        return out

    if sid == "stress_test":
        st = result.get("stress", {})
        growth = (s.get("forecast") or {}).get("annual_growth", {})
        cprob = (s.get("nowcast") or {}).get("crisis_prob", {})
        import numpy as _np
        shock = float(st.get("growth_shock", -0.10))
        mult = float(st.get("prob_multiplier", 2.0))
        rows = []
        yrs = _np.arange(1, 6); r = 0.08
        for c in growth:
            g0, p0 = float(growth[c]), float(_np.clip(cprob.get(c, 0.3), 0, 1))
            g1, p1 = g0 + shock, float(_np.clip(p0 * mult, 0, 1))
            def _npv(g, p):
                cf = 100 * (1 + g) ** yrs * (1 - 0.5 * p)
                return float((cf / (1 + r) ** yrs).sum())
            b, sdv = _npv(g0, p0), _npv(g1, p1)
            rows.append({"country": c, "base_NPV": round(b, 1),
                         "stressed_NPV": round(sdv, 1),
                         "delta_pct": round(100 * (sdv / b - 1), 1)})
        df = pd.DataFrame(rows).sort_values("delta_pct")
        worst = df.head(3); best = df.tail(3)
        out["text"] = (f"Stress scenario '{st.get('preset')}' (growth {shock:+.0%}, "
                       f"crisis prob x{mult}): average NPV impact "
                       f"{df['delta_pct'].mean():.1f}%. Most exposed: "
                       + ", ".join(f"{r.country} ({r.delta_pct:+.1f}%)"
                                   for r in worst.itertuples())
                       + ". Most robust: "
                       + ", ".join(f"{r.country} ({r.delta_pct:+.1f}%)"
                                   for r in best.itertuples())
                       + ". For interactive sliders open the Strategy Lab page. "
                       "— Decision-support analysis, not investment advice.")
        out["table"] = df
        out["chart"] = ("delta_pct", df[["country", "delta_pct"]])
        return out

    if sid == "mc2_backtest":
        m = result.get("mc2", {})
        if "error" in m:
            out["text"] = "MC-2 unavailable: " + str(m.get("error")); return out
        out["text"] = (f"MC-2 backtest, sector {m.get('sector')}: {m.get('n_sims')} "
                       f"simulations ({'converged' if m.get('converged') else 'cap reached'}, "
                       f"max SE {max(m.get('achieved_se', {}).values() or [0]):.4f}). "
                       + m.get("interpretation", ""))
        met = m.get("metrics", {})
        if met:
            mdf = pd.DataFrame([{"metric": k, "mean": v["mean"]} for k, v in met.items()])
            out["table"] = mdf
            out["chart"] = ("mean", mdf[["metric", "mean"]])
        return out

    if sid == "bootstrap_mcs":
        b = result.get("bootstrap_mcs", {})
        ci = b.get("ci", {}); mcs = b.get("mcs", {})
        parts = []
        if ci.get("by_voc"):
            parts.append("Bootstrap 95% CI on resilience by VoC: " +
                         "  ".join(f"{v}={d['mean']} [{d['ci_low']},{d['ci_high']}]"
                                   for v, d in ci["by_voc"].items()) +
                         f". {ci.get('verdict','')}")
        if mcs.get("mcs_models"):
            elim = [e["model"] if isinstance(e, dict) else str(e)
                    for e in mcs.get("eliminated", [])]
            parts.append(f"Model Confidence Set (methods statistically tied with "
                         f"the best): {', '.join(mcs['mcs_models'])}; eliminated: "
                         f"{', '.join(elim) or 'none'}.")
        out["text"] = " ".join(parts) or "MC-3 produced no output."
        by_voc = ci.get("by_voc", {})
        if by_voc:
            cdf = pd.DataFrame([{"voc": k, "resilience_mean": v["mean"]}
                               for k, v in by_voc.items()])
            out["table"] = cdf
            out["chart"] = ("resilience_mean", cdf[["voc", "resilience_mean"]])
        return out

    if sid == "quarterly_resilience":
        r = result.get("quarterly_resilience", {})
        if "error" in r:
            out["text"] = "Quarterly data unavailable: " + str(r.get("error"))
            return out
        voc = "  ".join(f"{k}={v}" for k, v in r.get("resilience_by_voc", {}).items())
        out["text"] = (f"Quarterly resilience, sector {r.get('sector')}: "
                       f"{r.get('n_cells')} cells x {r.get('n_crises')} crises = "
                       f"{r.get('n_observations')} obs. Resilience by VoC: {voc}. "
                       f"Institutions explain R2={r.get('r2')} "
                       f"(95% CI [{r.get('r2_ci_low')}, {r.get('r2_ci_high')}]).")
        tab = pd.DataFrame(r.get("table", []))
        if not tab.empty:
            out["table"] = tab[["country", "mean_drawdown", "resilience_score"]]
            out["chart"] = ("resilience_score", tab[["country", "resilience_score"]])
        return out

    if sid == "governance":
        g = result.get("governance", {})
        if "error" in g:
            out["text"] = "Governance test unavailable: " + str(g.get("error"))
            return out
        out["text"] = (f"WGI governance vs resilience, sector {g.get('sector')} "
                       f"({g.get('n_cells')} cells): governance-index R2="
                       f"{g.get('r2_governance_index')} (95% CI "
                       f"[{g.get('r2_pc_ci_low')}, {g.get('r2_pc_ci_high')}]); "
                       f"all-6-indicators R2={g.get('r2_all_six')} (overfits with "
                       f"6 predictors on ~23 cells). Direction: {g.get('direction')}.")
        if g.get("r2_governance_index") is not None and g.get("r2_all_six") is not None:
            gdf = pd.DataFrame([{"model": "governance index (1 factor)",
                                 "r2": g["r2_governance_index"]},
                                {"model": "all 6 WGI indicators",
                                 "r2": g["r2_all_six"]}])
            out["chart"] = ("r2", gdf[["model", "r2"]])
        return out

    if sid == "recovery":
        r = result.get("recovery", {})
        if "error" in r:
            out["text"] = "Recovery test unavailable: " + str(r.get("error"))
            return out
        q = "  ".join(f"{k}={v}q" for k, v in
                      r.get("mean_recovery_quarters_by_voc", {}).items())
        out["text"] = (f"Recovery speed, sector {r.get('sector')} "
                       f"({r.get('n_observations')} obs, "
                       f"{int(r.get('censored_share',0)*100)}% censored): mean quarters "
                       f"to regain pre-crisis peak by VoC: {q}. VoC explains "
                       f"R2={r.get('r2')} (95% CI [{r.get('r2_ci_low')}, "
                       f"{r.get('r2_ci_high')}]). Theory predicts CME fastest.")
        g = result.get("recovery_governance")
        if isinstance(g, dict) and "error" not in g:
            out["text"] += (f" Governance-index R2={g.get('r2_governance_index')} "
                            f"— {g.get('direction')}.")
        tab = pd.DataFrame(r.get("table", []))
        if not tab.empty:
            out["table"] = tab[["country", "mean_recovery_q", "recovery_score"]]
            out["chart"] = ("recovery_score", tab[["country", "recovery_score"]])
        return out

    if sid == "resilience":
        rb = result.get("resilience", {})
        rank = rb.get("ranking", {}); voc = rb.get("voc", {})
        top = rank.get("most_resilient", [])[:3]
        bot = rank.get("least_resilient", [])[:2]
        reg = voc.get("regression", {})
        top_str = ", ".join("{}({})".format(c["country"], c["voc"]) for c in top)
        bot_str = ", ".join("{}({})".format(c["country"], c["voc"]) for c in bot)
        r2_str = ("VoC/institutions explain R²={} of the variation. ".format(reg.get("r2"))
                  if reg.get("r2") is not None else "")
        out["text"] = (
            f"Institutional resilience for sector {rank.get('sector')}: "
            f"most resilient {top_str}; least {bot_str}. "
            + r2_str + voc.get("interpretation", ""))
        if rank.get("most_resilient"):
            tab = pd.DataFrame(rank["most_resilient"])
            out["table"] = tab
            if "resilience_score" in tab.columns:
                out["chart"] = ("resilience_score", tab[["country", "resilience_score"]])
        return out

    if sid == "dgp_benchmark":
        b = result.get("dgp_benchmark", {})
        pc = b.get("per_class_accuracy", {})
        worst = min(pc, key=pc.get) if pc else "?"
        out["text"] = (
            f"MC-1 model-selection accuracy ({b.get('selector')} selector, "
            f"{b.get('total_samples')} samples across 7 DGPs): "
            f"overall **{b.get('overall_accuracy')}**. "
            f"Weakest family: {worst} ({pc.get(worst)}).")
        if pc:
            tab = pd.DataFrame([{"DGP": k, "accuracy": v} for k, v in pc.items()])
            out["table"] = tab
            out["chart"] = ("accuracy", tab[["DGP", "accuracy"]])
        return out

    if sid == "dgp_novelty":
        n = result.get("dgp_novelty", {})
        dist = n.get("label_distribution", {})
        share = n.get("max_share", 0.0) or 0.0
        bias_txt = ("a strong, consistent bias" if share > 0.3 else
                    "roughly spread across all 7 — indistinguishable from guessing")
        out["text"] = (
            f"Novelty robustness ({n.get('selector')} selector, {n.get('n_samples')} "
            f"diffusion-generated samples that belong to NONE of the 7 known DGPs): "
            f"the selector has no 'unknown' option, so it always picks one of the 7 "
            f"anyway. It put **{share:.0%}** of its guesses on "
            f"**{n.get('most_common_label')}** — {bias_txt}. A selector that "
            f"can't be told apart from random guessing here shouldn't be trusted to "
            f"flag genuinely novel regimes in production; a consistent bias instead "
            f"means it's keying off a real structural signature.")
        if dist:
            tab = pd.DataFrame([{"DGP guessed": k, "count": v} for k, v in dist.items()])
            out["table"] = tab
            out["chart"] = ("count", tab[["DGP guessed", "count"]])
        return out

    if sid == "robustness":
        rb = result.get("robustness", {})
        sec = rb.get("sector", "?")
        fm, ve = rb.get("fmols", {}), rb.get("vecm", {})
        gm, ha = rb.get("gmm", {}), rb.get("hansen", {})
        out["text"] = (
            f"Robustness suite for sector {sec} "
            f"(time-series country {rb.get('country_for_timeseries')}). "
            f"FMOLS long-run betas={fm.get('betas')} (R²={fm.get('r2')}); "
            f"VECM rank={ve.get('coint_rank')}, α={ve.get('alpha_adjustment')}; "
            f"GMM persistence ρ={gm.get('persistence_rho')}; "
            f"Hansen threshold γ*={ha.get('gamma_star')} "
            f"(low slope {ha.get('regime_low_slope')}, high {ha.get('regime_high_slope')}).")
        return out

    if sid == "cross_sector":
        cs = result.get("cross_sector", {})
        secs = result.get("sectors_used", cs.get("sectors", []))
        corr = cs.get("correlation", {}).get("matrix", {})
        gr = [g for g in cs.get("granger", []) if g.get("significant")]
        sp = cs.get("spillover", {}).get("overall", {})
        lines = [f"Cross-sector analysis for {', '.join(secs)} "
                 f"(n={cs.get('correlation',{}).get('n_obs','?')} obs)."]
        if sp:
            betas = ", ".join(f"{k}->{cs['spillover']['target']} β={v}"
                              for k, v in sp.get("betas", {}).items())
            lines.append(f"Spillover elasticities (R²={sp.get('r2')}): {betas}.")
        if gr:
            lines.append("Significant Granger links: " +
                         ", ".join(f"{g['cause']}→{g['effect']} (p={g['p_value']})" for g in gr) + ".")
        out["text"] = " ".join(lines)
        if corr:
            out["table"] = pd.DataFrame(corr).T
        return out

    if sid == "supply_chain_risk":
        sc = s["supply_chain"]
        df = cell_df({"risk": sc["risk_score"],
                      "hhi": {c: v["hhi"] for c, v in sc["by_country"].items()}})
        df = df.sort_values("risk", ascending=False)
        top = df.iloc[0]
        out["text"] = (f"Highest supply-chain risk: **{top['country']}** "
                       f"(risk {top['risk']}/100, HHI {top['hhi']}). "
                       f"Bottleneck cells: {', '.join(sc['bottlenecks']) or 'none'}.")
        out["table"] = df; out["chart"] = ("risk", df)

    elif sid == "crisis_nowcast":
        nc = s["nowcast"]
        df = cell_df({"crisis_prob": nc["crisis_prob"]}).sort_values("crisis_prob", ascending=False)
        out["text"] = (f"Macro crisis signal: {nc.get('macro_crisis_prob')}. "
                       f"On alert: {', '.join(nc['alert_countries']) or 'none'}.")
        # Make a backtest (as_of an earlier quarter) visibly different from a
        # live "latest" nowcast, instead of both looking identical. Compare
        # the requested quarter to the actual current one directly — checking
        # only "was as_of set" isn't enough, since the current quarter also
        # resolves to a (future, non-truncating) as_of timestamp and would
        # otherwise misleadingly claim "not live-latest" when it in fact is.
        from .state import current_quarter
        if nc.get("as_of_requested") and s.get("quarter") != current_quarter():
            out["text"] += (f" (as of {s.get('quarter')} — data through "
                            f"{nc.get('data_through')}, not live-latest.)")
        out["table"] = df; out["chart"] = ("crisis_prob", df)

    elif sid == "forecast_growth":
        fc = s["forecast"]["annual_growth"]
        df = cell_df({"growth": fc}).sort_values("growth", ascending=False)
        out["text"] = (f"Highest crisis-adjusted growth: **{df.iloc[0]['country']}** "
                       f"({df.iloc[0]['growth']}). Lowest: {df.iloc[-1]['country']} "
                       f"({df.iloc[-1]['growth']}).")
        out["table"] = df; out["chart"] = ("growth", df)

    elif sid == "valuation_npv":
        npv = s["npv"]
        cprob = (s.get("nowcast") or {}).get("crisis_prob", {})
        df = cell_df({"static_npv": {c: v["static_npv"] for c, v in npv.items()},
                      "expanded_npv": {c: v["expanded_npv"] for c, v in npv.items()},
                      "option_premium_%": {c: v["option_premium_pct"] for c, v in npv.items()},
                      "crisis_prob": {c: round(float(cprob.get(c, 0)), 3)
                                      for c in npv}})
        df = df.sort_values("expanded_npv", ascending=False)
        top3 = " | ".join(f"{r.country}: NPV {r.expanded_npv} "
                          f"(crisis prob {r.crisis_prob:.0%})"
                          for r in df.head(3).itertuples())
        out["text"] = f"Top expanded NPV: {top3}."
        t = df.iloc[0]
        med = float(df["expanded_npv"].median())
        if t["expanded_npv"] > 4 * max(med, 1e-9):
            out["text"] += (f" Note: {t['country']}'s NPV is "
                            f"{t['expanded_npv']/med:.0f}x the median — driven by a "
                            f"very high projected growth rate, NOT risk-adjusted.")
        if t["crisis_prob"] >= 0.4:
            out["text"] += (f" Caution: the top-NPV cell also has crisis probability "
                            f"{t['crisis_prob']:.0%}; high NPV here reflects growth "
                            f"compounding, not safety.")
        out["text"] += (" For the risk-adjusted view (traffic lights, VaR), ask for "
                        "the full investment recommendation.")
        out["table"] = df; out["chart"] = ("expanded_npv", df)

    elif sid == "competition":
        gt = s["game_theory"]; rl = s["competitive_rl"]
        profs = [n["profile"] for n in gt["nash_equilibria"]]
        nash_txt = ("; ".join(" vs ".join(map(str, p)) if isinstance(p, (list, tuple))
                              else str(p) for p in profs) or "none found")
        pa = rl.get("peak_actions")
        pa_txt = (f" At the simulated peak-crisis point (regime bias "
                  f"{rl.get('crisis_bias_applied', 0):+.2f} from this sector/quarter's "
                  f"nowcast), the policy set price index {pa['price_index']}, output "
                  f"index {pa['output_index']}, R&D investment {pa['rnd_investment']}."
                  if pa else "")
        out["text"] = (f"Game-theory view (crisis level {gt['crisis_level']}): the Nash "
                       f"equilibrium — the strategy combination where no competitor "
                       f"gains by changing course alone — is: {nash_txt}. "
                       f"The trained MADDPG agent, which learned by playing thousands "
                       f"of simulated market rounds, recommends: "
                       f"**{rl['recommended_competitive_stance']}** "
                       f"(policy trained: {rl['trained']}).{pa_txt}")
        try:
            import json as _j
            from .config import CFG as _C
            ev = _j.loads((_C.out_dir / "rl_evaluation.json").read_text())
            out["text"] += (f" Validation: {ev['verdict']} "
                            f"({ev['episodes']} paired episodes).")
        except Exception:  # noqa: BLE001
            pass

    elif sid == "institutions":
        tr = s["transmission"]
        amp = tr["amplification_vs_MME"]
        out["text"] = (f"Crisis amplification by VoC (vs MME=1.0): "
                       f"{amp}. CME dampens, DME amplifies.")
        if amp:
            adf = pd.DataFrame([{"voc": k, "amplification": v} for k, v in amp.items()])
            out["table"] = adf
            out["chart"] = ("amplification", adf[["voc", "amplification"]])

    else:  # full_recommendation → executive investment view
        rec = s.get("recommendation", {})
        npv = s.get("npv", {})
        growth = (s.get("forecast") or {}).get("annual_growth", {})
        cprob = (s.get("nowcast") or {}).get("crisis_prob", {})
        # Historical per-country growth volatility (std of annual Δlog(VA_Q)),
        # NOT real_options' "sigma" — that's a binomial-lattice OPTION-PRICING
        # volatility calibrated for an underlying near S0≈1.0 (typically
        # 0.25-0.65), a completely different quantity from an annual-growth
        # standard deviation (typically a few percentage points for a real
        # economy). Reusing real_options sigma here previously made
        # `var5 = g - 1.645*sg` swing to roughly -50% to -80% for EVERY
        # country regardless of actual conditions, so the traffic light below
        # always came out BLACK — a real bug (degenerate/useless output), not
        # a calibration nuance.
        panel_ts = s.get("panel_ts")
        vol: dict[str, float] = {}
        if panel_ts is not None:
            for c, sub in panel_ts.sort_values("year").groupby("country"):
                va = sub["VA_Q"].to_numpy()
                if len(va) > 2:
                    g_hist = np.diff(np.log(np.clip(va, 1e-6, None)))
                    vol[c] = float(np.std(g_hist))
        # resilience (annual, fast) to enrich the decision
        try:
            from .resilience import cell_resilience
            res_map = dict(cell_resilience(s.get("sector", "M"))
                           [["country", "resilience_score"]].values)
        except Exception:  # noqa: BLE001
            res_map = {}
        cells = []
        for c in panel["country"]:
            g = float(growth.get(c, 0.0))
            p = float(cprob.get(c, 0.0))
            sg = float(vol.get(c, abs(g) * 0.5 + 0.02))
            var5 = g - 1.645 * sg                      # 5% annual growth VaR
            cells.append((c, g, p, sg, var5))
        # VaR5 cutoffs are calibrated to THIS panel's own var5 distribution
        # (15th/40th percentile), not fixed absolute percentage points. Real
        # historical growth volatility for EU economies runs ~5-8% annually, so
        # 1.645*that alone (~0.08-0.13) already exceeds a fixed -0.10/-0.05 cut
        # regardless of the growth forecast — a fixed absolute bar made the
        # light degenerate to almost-all RED/BLACK across every sector tested,
        # not just a genuinely-bad one. Same quantile-calibration philosophy
        # already used for the threshold in nowcasting.backtest_lead_time.
        var5_vals = np.array([c[4] for c in cells])
        var5_black_cut = float(np.quantile(var5_vals, 0.15))
        var5_red_cut = float(np.quantile(var5_vals, 0.40))
        rows = []
        for c, g, p, sg, var5 in cells:
            r = res_map.get(c)
            v = npv.get(c, {}).get("expanded_npv") if isinstance(npv.get(c), dict) else None
            # traffic light: prob + downside (relative to this panel) + resilience
            if p >= 0.6 or var5 < var5_black_cut:
                light = "BLACK"
            elif p >= 0.4 or var5 < var5_red_cut:
                light = "RED"
            elif p >= 0.25 or (r is not None and r < 40):
                light = "YELLOW"
            else:
                light = "GREEN"
            rows.append({"country": c, "light": light, "exp_growth": round(g, 4),
                         "crisis_prob": round(p, 3), "VaR5": round(var5, 4),
                         "resilience": r, "expanded_npv": v})
        df = pd.DataFrame(rows)
        order = {"GREEN": 0, "YELLOW": 1, "RED": 2, "BLACK": 3}
        df = df.sort_values(["light", "exp_growth"],
                            key=lambda col: col.map(order) if col.name == "light" else -col)
        out["table"] = df
        out["chart"] = ("exp_growth", df[["country", "exp_growth"]])
        # narrative: top picks + avoid list
        top = df[df["light"] == "GREEN"].head(3)
        avoid = df[df["light"].isin(["RED", "BLACK"])].head(3)
        def cellline(r):
            npvtxt = f", NPV {r.expanded_npv:.0f}" if r.expanded_npv is not None else ""
            res = f", resilience {r.resilience:.0f}/100" if r.resilience == r.resilience and r.resilience is not None else ""
            return (f"{r.country}: growth {r.exp_growth:+.1%}, crisis prob "
                    f"{r.crisis_prob:.0%}, 5% VaR {r.VaR5:+.1%}{res}{npvtxt}")
        lines = []
        if not top.empty:
            lines.append("Top picks (GREEN): " +
                         " | ".join(cellline(r) for r in top.itertuples()))
        if not avoid.empty:
            lines.append("Caution (RED/BLACK): " +
                         " | ".join(cellline(r) for r in avoid.itertuples()))
        if rec.get("narrative"):
            lines.append("Focus-cell deep-dive: " + rec["narrative"].strip())
        lines.append("Traffic light = crisis probability + 5% growth-VaR + resilience; "
                     "VaR5 is the downside growth bound exceeded with 5% probability.")
        lines.append("— Decision-support analysis, not investment advice; model "
                     "outputs with quantified uncertainty.")
        out["text"] = "  ".join(lines) or "Full cycle complete."
    return out


# ---------------------------------------------------------------------------
# LLM explanation — turn the computed numbers into a clear textual answer in
# the language of the user's question. The LLM may ONLY use the supplied
# numbers (anti-hallucination guard), and must state honest caveats.
# ---------------------------------------------------------------------------
_EXPLAIN_SYSTEM = (
    "You are KAIROS, an economic decision-support assistant for EU sector-country "
    "analysis. You write short, clear explanations of computed results for a "
    "business or policy user.\n"
    "Rules:\n"
    "1. Respond in the SAME LANGUAGE as the user's question (Greek question → Greek answer).\n"
    "2. Use ONLY the numbers given in the context. NEVER invent figures.\n"
    "3. 2-3 short paragraphs: (a) direct answer to the question, (b) what the key "
    "numbers mean practically, (c) one honest caveat (sample size, statistical limits, "
    "or what the metric does NOT capture).\n"
    "4. Plain prose, no bullet lists, no headers.\n"
    "5. If the context contains both a per-country summary and a single focus-cell "
    "narrative, the per-country summary is PRIMARY — do not contradict it or turn "
    "auxiliary figures into new recommendations."
)


def explain(question: str, result: dict, summary: dict) -> str:
    """LLM-written explanation of a chat answer. Empty string if no LLM."""
    from .llm import get_llm
    llm = get_llm()
    if not llm.available:
        return ""
    facts = summary.get("text", "")
    # add a little more numeric context from the state where cheap & safe
    s = result.get("state", {})
    def _scalar(x):
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, dict):                      # e.g. npv -> {'expanded_npv': ...}
            for kk in ("expanded_npv", "value", "score"):
                if isinstance(x.get(kk), (int, float)):
                    return float(x[kk])
        return None
    extras = []
    for key in ("crisis_prob", "growth", "npv"):
        if key == "growth":
            v = (s.get("forecast") or {}).get("annual_growth")
        elif key == "crisis_prob":
            v = (s.get("nowcast") or {}).get("crisis_prob")
        else:
            v = s.get(key)
        if isinstance(v, dict) and v:
            clean = {k: _scalar(x) for k, x in v.items()}
            clean = {k: x for k, x in clean.items() if x is not None}
            if clean:
                top = sorted(clean.items(), key=lambda kv: kv[1], reverse=True)[:5]
                extras.append(f"{key} (top5): " +
                              ", ".join(f"{k}={round(x, 3)}" for k, x in top))
    ctx = facts + ("\n" + "\n".join(extras) if extras else "")
    user = (f"User question: {question}\n\n"
            f"Computed results (the ONLY facts you may use):\n{ctx}\n\n"
            f"Skill used: {result.get('skill_title', result.get('skill_id', ''))}")
    try:
        text = llm.chat(_EXPLAIN_SYSTEM, user, temperature=0.3, agent="chat_explain")
        return (text or "").strip()
    except Exception:  # noqa: BLE001
        return ""
