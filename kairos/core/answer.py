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

    if sid == "leading_diagnostic":
        r = result.get("leading_diag", {})
        rows = r.get("results", [])
        best = r.get("best_indicator")
        out["text"] = r.get("summary", "") + (
            f" Best: **{best}** (separation {r.get('best_separation')} SD)." if best else "")
        tab = pd.DataFrame([{
            "indicator": x["indicator"], "usable": x.get("usable", False),
            "verdict": x.get("verdict") or x.get("note", ""),
            "separation_sd": x.get("separation_sd"),
        } for x in rows])
        out["table"] = tab
        usable = tab[tab["usable"] == True] if not tab.empty else tab  # noqa: E712
        if not usable.empty:
            out["chart"] = ("separation_sd", usable[["indicator", "separation_sd"]])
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
            nc = d.get("news_context") or []
            if nc:
                text += ("\n\nRecent headlines (unverified news, not a computed fact): "
                         + "; ".join(f"\"{a['title']}\"" for a in nc[:3]))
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

    if sid == "twin_montecarlo":
        mc = result.get("twin_mc", {})
        if "error" in mc:
            out["text"] = "Monte Carlo on twin: " + str(mc["error"]); return out
        out["text"] = mc.get("interpretation", "")
        ranked = mc.get("newly_on_alert_probability_ranked", [])
        if ranked:
            top = [(c, p) for c, p in ranked if p > 0][:3]
            if top:
                out["text"] += (" Highest probability of newly entering alert: "
                                + ", ".join(f"{c} ({p:.0%})" for c, p in top) + ".")
        cells = mc.get("cells", {})
        has_idio = any("p_idio_shock_realized" in v for v in cells.values())
        rows = [{"country": c,
                 "crisis_prob_point": v["crisis_prob_shocked"]["point"],
                 "ci_low": v["crisis_prob_shocked"]["ci_low"],
                 "ci_high": v["crisis_prob_shocked"]["ci_high"],
                 "p_newly_on_alert": v.get("p_newly_on_alert"),
                 **({"p_idio_shock_realized": v.get("p_idio_shock_realized")}
                   if has_idio else {})}
                for c, v in cells.items()]
        tab = (pd.DataFrame(rows).sort_values("p_newly_on_alert", ascending=False)
               if rows else pd.DataFrame())
        out["table"] = tab
        if not tab.empty:
            out["chart"] = ("p_newly_on_alert", tab[["country", "p_newly_on_alert"]])
        return out

    if sid == "news":
        n = result.get("news", {})
        arts = n.get("articles", [])
        rf = n.get("refresh")
        lf = n.get("live_fetch")
        scope_bits = [b for b in
                     (f"sector {n['sector']}" if n.get("sector") else None,
                      n.get("country")) if b]
        scope = " / ".join(scope_bits) if scope_bits else "the EU economy"
        if not arts:
            if lf is not None:
                when = (f" A live fetch just ran (\"{lf['query']}\") and found "
                        f"{lf['n_new']} new article(s), but none matched this "
                        f"filter (recency/relevance).")
            elif rf and rf.get("last_refresh"):
                when = " The aggregator last ran " + rf["last_refresh"]
            else:
                when = (" The news aggregator hasn't been refreshed yet — run "
                        "`python -m kairos.core.news_aggregator` (see refresh_news.command) "
                        "to populate it.")
            out["text"] = f"No recent stored news for {scope}." + when
            return out
        lines = []
        for a in arts:
            sscore = a.get("sentiment")
            stxt = f", sentiment {sscore:+.2f}" if isinstance(sscore, (int, float)) else ""
            lines.append(f"• {a['title']} — {a.get('source', '?')}{stxt}")
        lf_note = (f" (includes a live fetch just now: {lf['n_new']} new via "
                   f"\"{lf['query']}\")" if lf is not None else "")
        out["text"] = (f"Recent news for {scope} ({len(arts)} articles){lf_note}:\n"
                       + "\n".join(lines))
        out["table"] = pd.DataFrame(arts)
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
        ns = cc.get("news_sentiment", {})
        if ns.get("pairs"):
            top = ns["pairs"][0]
            out["text"] += (f" (Exploratory, sparse-data news-sentiment co-movement: "
                            f"{top['a']}–{top['b']} r={top['corr']:+.2f} over "
                            f"{top['n_months']} months — correlational only, not Granger.)")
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
        events = sc.get("recent_events") or []
        if events:
            out["text"] += (f" Recent supply-chain-tagged headline (unverified news, "
                            f"not a computed input): \"{events[0]['title']}\" "
                            f"({events[0].get('source') or 'unknown source'}).")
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
                      "payback_years": {c: v.get("payback_years") for c, v in npv.items()},
                      "crisis_prob": {c: round(float(cprob.get(c, 0)), 3)
                                      for c in npv}})
        df = df.sort_values("expanded_npv", ascending=False)
        def _pbtxt(r):
            return f"{r.payback_years}y to break even" if r.payback_years is not None else "break-even beyond 20y"
        top3 = " | ".join(f"{r.country}: NPV {r.expanded_npv} "
                          f"(crisis prob {r.crisis_prob:.0%}, {_pbtxt(r)})"
                          for r in df.head(3).itertuples())
        out["text"] = f"Top expanded NPV: {top3}."
        t = df.iloc[0]
        if t["payback_years"] is not None:
            out["text"] += (f" For the top pick ({t['country']}), discounted free cash "
                            f"flow recovers an initial outlay sized to one year of current "
                            f"revenue in ~{t['payback_years']:.1f} years.")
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

    elif sid == "startup_scaleup":
        fc = s["forecast"]["annual_growth"]
        cprob = (s.get("nowcast") or {}).get("crisis_prob", {})
        sc = (s.get("supply_chain") or {}).get("risk_score", {})
        ro = s.get("real_options", {})
        npv = s.get("npv", {})
        port = s.get("portfolio_rl", {})
        gt = s.get("game_theory", {})
        rl = s.get("competitive_rl", {})
        alloc = port.get("allocation", {})
        ca = s.get("comparative_advantage") or {}
        rows = []
        for c in panel["country"]:
            rows.append({
                "country": c,
                "growth": round(float(fc.get(c, 0.0)), 4),
                "crisis_prob": round(float(cprob.get(c, 0.0)), 3),
                "supply_chain_risk": round(float(sc.get(c, 0.0)), 1),
                "expand_value": ro.get(c, {}).get("expand_value"),
                "payback_years": npv.get(c, {}).get("payback_years"),
                "rl_allocation": float(alloc.get(c, 0.0)),
                "rca": ca.get(c),
            })
        df = pd.DataFrame(rows)
        # Blend sector-specific comparative advantage (RCA) into the RL
        # allocation ranking — same convention/weight as xai.RCA_RANKING_WEIGHT
        # and the full_recommendation traffic-light ranking above, so a
        # founder asking about a specific product (e.g. yoghurt vs furniture)
        # gets a genuinely different top market, not just the same RL
        # allocation (which reacts to macro growth/crisis/supply-chain only).
        from .xai import _zscore, RCA_RANKING_WEIGHT
        rca_used = df["rca"].notna().sum() >= 2
        if rca_used:
            df["_rank_score"] = _zscore(df["rl_allocation"]) + RCA_RANKING_WEIGHT * _zscore(
                df["rca"].fillna(df["rca"].mean()))
        else:
            df["_rank_score"] = df["rl_allocation"]
        df = df.sort_values("_rank_score", ascending=False).drop(columns=["_rank_score"])
        top = df.iloc[0]
        top3 = " | ".join(f"{r.country}: alloc {r.rl_allocation:.0%}, growth {r.growth:+.1%}, "
                          f"crisis prob {r.crisis_prob:.0%}"
                          + (f", RCA {r.rca:.2f}" if pd.notna(r.rca) else "")
                          for r in df.head(3).itertuples())
        avg_expand = float(np.mean([v.get("expand_value", 0.0) for v in ro.values()])) if ro else 0.0
        macro_cp = float((s.get("nowcast") or {}).get("macro_crisis_prob", 0.3))
        timing = ("**EXPAND now**" if macro_cp < 0.35 and avg_expand > 0.15 else
                  "**WAIT** — strengthen the position before committing capital")
        stance = rl.get("recommended_competitive_stance", "n/a")
        lines = [
            f"Scale-up ranking (RL portfolio-allocation policy, reacting to this "
            f"sector's crisis-adjusted growth + supply-chain risk): {top3}.",
            f"Timing: macro crisis probability {macro_cp:.0%}, real-options expand "
            f"value {avg_expand:.2f} → {timing}.",
            f"Competitive stance to take while scaling (game theory + trained MADDPG): "
            f"**{stance}** (policy trained: {rl.get('trained', False)}).",
        ]
        if top["payback_years"] is not None:
            lines.append(f"In {top['country']}, your top-ranked market, capital sized to "
                         f"one year of the sector's current revenue pays back in "
                         f"~{top['payback_years']:.1f} years.")
        else:
            lines.append(f"In {top['country']}, your top-ranked market, payback on that "
                         f"scale of investment runs beyond 20 years — this is a long-game "
                         f"bet, not a quick-return one.")
        if top["supply_chain_risk"] >= 50:
            lines.append(f"Caution: {top['country']} supply-chain concentration risk is "
                         f"{top['supply_chain_risk']:.0f}/100 — diversify suppliers before "
                         f"scaling fulfilment there.")
        if rca_used:
            lines.append(f"Ranking blends RL allocation with sector-specific comparative "
                         f"advantage (RCA, weight {RCA_RANKING_WEIGHT}) — a real Eurostat "
                         f"specialization signal, so a different product/sector within the "
                         f"same panel can surface a different top market.")
        lines.append("Grounded in this sector's EU panel data and crisis signals, not your "
                     "own startup's financials — treat as directional market/timing context, "
                     "not a business plan.")
        out["text"] = "  ".join(lines)
        out["table"] = df
        out["chart"] = ("rl_allocation", df[["country", "rl_allocation"]])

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
        # Comparative advantage (RCA, {country: value}) — already computed by
        # agent_xai when the full agent cycle ran (it picks xai's own
        # single-cell "top_cell" with this same blend; folding it into the
        # ranking TABLE here too means the GREEN/RED picks a user actually
        # sees differentiate by sector-specific specialization, not only by
        # macro growth/crisis — the same number for every sector was the
        # actual complaint this fixes). Same weight/z-score convention as
        # xai.RCA_RANKING_WEIGHT, reused here rather than re-derived.
        from .xai import _zscore, RCA_RANKING_WEIGHT
        ca = s.get("comparative_advantage") or {}
        rows = []
        for c, g, p, sg, var5 in cells:
            r = res_map.get(c)
            v = npv.get(c, {}).get("expanded_npv") if isinstance(npv.get(c), dict) else None
            pb = npv.get(c, {}).get("payback_years") if isinstance(npv.get(c), dict) else None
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
                         "resilience": r, "expanded_npv": v, "payback_years": pb,
                         "rca": ca.get(c)})
        df = pd.DataFrame(rows)
        order = {"GREEN": 0, "YELLOW": 1, "RED": 2, "BLACK": 3}
        rca_used = df["rca"].notna().sum() >= 2
        if rca_used:
            rank_score = _zscore(df["exp_growth"]) + RCA_RANKING_WEIGHT * _zscore(
                df["rca"].fillna(df["rca"].mean()))
        else:
            rank_score = df["exp_growth"]
        df["_rank_score"] = rank_score
        df = df.sort_values(["light", "_rank_score"],
                            key=lambda col: col.map(order) if col.name == "light" else -col)
        df = df.drop(columns=["_rank_score"])
        out["table"] = df
        out["chart"] = ("exp_growth", df[["country", "exp_growth"]])
        # narrative: top picks + avoid list
        top = df[df["light"] == "GREEN"].head(3)
        avoid = df[df["light"].isin(["RED", "BLACK"])].head(3)
        def cellline(r):
            npvtxt = f", NPV {r.expanded_npv:.0f}" if r.expanded_npv is not None else ""
            pbtxt = (f", payback ~{r.payback_years:.1f}y" if r.payback_years is not None
                     else ", payback beyond 20y")
            res = f", resilience {r.resilience:.0f}/100" if r.resilience == r.resilience and r.resilience is not None else ""
            rcatxt = f", RCA {r.rca:.2f}" if pd.notna(r.rca) else ""
            return (f"{r.country}: growth {r.exp_growth:+.1%}, crisis prob "
                    f"{r.crisis_prob:.0%}, 5% VaR {r.VaR5:+.1%}{res}{npvtxt}{pbtxt}{rcatxt}")
        lines = []
        if not top.empty:
            lines.append("Top picks (GREEN): " +
                         " | ".join(cellline(r) for r in top.itertuples()))
        if not avoid.empty:
            lines.append("Caution (RED/BLACK): " +
                         " | ".join(cellline(r) for r in avoid.itertuples()))
        if rca_used:
            lines.append(f"Ranking within each light bucket blends growth with sector-specific "
                         f"comparative advantage (RCA, weight {RCA_RANKING_WEIGHT}) — a real "
                         f"Eurostat specialization signal for sector {s.get('sector')}, not "
                         f"just macro size, so different sectors/products genuinely surface "
                         f"different top picks.")
            # Target markets for the #1 GREEN pick only (cheap: one live fetch,
            # not one per country) — where that country's industry actually
            # sells, as value-chain context alongside the specialization story.
            if not top.empty:
                try:
                    from .target_markets import top_target_markets
                    best_c = top.iloc[0]["country"]
                    tm = top_target_markets(s.get("sector", "M"), best_c, top_n=2)
                    if tm.get("top_markets"):
                        dests = ", ".join(
                            m["partner"] for m in tm["top_markets"][:2])
                        lines.append(f"{best_c}'s sector group mainly exports to: {dests} "
                                     f"({tm.get('year')}, coarse 3-group Eurostat breakdown, "
                                     f"not this exact sector).")
                except Exception:  # noqa: BLE001
                    pass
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
    "analysis. You write FULLY JUSTIFIED explanations of computed results for a "
    "business or policy user — a reasoned ARGUMENT for the answer, not a "
    "restatement of numbers in prose form.\n"
    "Rules:\n"
    "1. Respond in the SAME LANGUAGE as the user's question (Greek question → Greek answer).\n"
    "2. Use ONLY the numbers given in the context. NEVER invent figures. If "
    "recent news headlines are provided, you may mention them briefly as "
    "real-world color, clearly as reported news — never as a source of a "
    "number or as equivalent in certainty to the computed results.\n"
    "3. Length is driven by content, not a paragraph cap — cover every point "
    "below in enough depth to actually justify it, then stop (never pad with "
    "repetition). Required structure:\n"
    "   (a) Direct answer to the question.\n"
    "   (b) The REASONING CHAIN: for each key number, don't just name it — say "
    "what it implies and how it combines with the others to produce the "
    "answer. Where the context lists multiple candidates (e.g. a top pick and "
    "runner-ups, or a GREEN/RED split), explicitly contrast the top pick "
    "against at least one alternative: name the specific number(s) that make "
    "the top pick better, and name the number(s) where a runner-up actually "
    "looks stronger but was outweighed — if nothing outweighs it, say so. If "
    "a sector-specific comparative-advantage/RCA signal is present and shifted "
    "the ranking, say explicitly what it changed relative to ranking on "
    "growth/macro figures alone.\n"
    "   (c) One honest caveat — sample size, statistical limits, or what the "
    "metric does NOT capture (e.g. a coarse sector grouping, a data lag, a "
    "signal that is directional context rather than a computed ranking input).\n"
    "4. Plain prose paragraphs, no bullet lists, no headers.\n"
    "5. If the context contains both a per-country summary and a single focus-cell "
    "narrative, the per-country summary is PRIMARY — do not contradict it or turn "
    "auxiliary figures into new recommendations.\n"
    "6. If you reference a news headline, tag the claim with its bracket id "
    "(e.g. [n2] or [l2]) immediately after it, exactly as given in the "
    "headlines list. If the news context does not support a specific claim "
    "you are tempted to make, state that there is insufficient information "
    "in the available news instead of inventing a connection."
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
    # Recent news headlines (from news_aggregator.py's persisted store — this
    # is a disk read, not a live fetch, so it's cheap on the chat path) as
    # extra grounding color. Kept in a clearly separate block from `ctx`
    # above, since those numbers are the ONLY facts the LLM may state as
    # facts (see the system prompt); headlines are real-world context, not
    # verified figures, and must never be blended into that guarantee.
    news = ""
    try:
        from .news_aggregator import news_context_text
        news = news_context_text(sector=s.get("sector"))
    except Exception:  # noqa: BLE001
        pass
    # A live, question-specific search (router.py's full_recommendation
    # branch, or the "news" skill's on-demand fetch) takes priority over the
    # generic sector-scoped persisted-store read above — it's what THIS
    # question asked to ground on (e.g. "energy drinks" has no sector to
    # scope news_context_text() by at all), not just "recent sector news".
    # Prepended, not blended in-place, so it reads first if both are present.
    live = (result.get("news") or {}).get("live_fetch") or {}
    live_arts = live.get("articles") or []
    if live_arts:
        lines = [f"- [l{i}] {a['title']} ({a.get('source') or 'unknown source'})"
                for i, a in enumerate(live_arts[:8], start=1)]
        live_text = ("Live web search results for this question (unverified, "
                    "for context/color only — never treat these as a "
                    "computed fact or a source of numbers). If you reference "
                    "one, cite its bracket id (e.g. [l2]):\n" + "\n".join(lines))
        news = live_text + ("\n\n" + news if news else "")
    user = (f"User question: {question}\n\n"
            f"Computed results (the ONLY facts you may use):\n{ctx}\n\n"
            + (f"{news}\n\n" if news else "")
            + f"Skill used: {result.get('skill_title', result.get('skill_id', ''))}")
    try:
        text = llm.chat(_EXPLAIN_SYSTEM, user, temperature=0.3, agent="chat_explain")
        return (text or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def translate_deterministic_text(question: str, text: str) -> str:
    """For the handful of skills whose answer text is a deterministic,
    English-only Python f-string that never passes through explain() (see
    api.py's _run_ask exclusion list — they're skipped there because the
    text is already self-describing, not because it shouldn't be
    translated) — translate it to match the question's language, same rule
    explain() itself follows (_EXPLAIN_SYSTEM rule 1: same language as the
    question). Without this, a Greek question that happens to route to one
    of those skills got an English-only answer for no principled reason —
    purely an accident of which skill the router picked, invisible to the
    user and inconsistent with every other skill's behavior.

    Translation only: numbers, structure and line breaks must not change —
    this is not another explain()-style narrative pass."""
    if not text:
        return text
    from .llm import get_llm
    llm = get_llm()
    if not llm.available:
        return text
    try:
        translated = llm.chat(
            system="You are a precise translator. If the given text is already in "
                   "the SAME language as the user's question, return it completely "
                   "unchanged, verbatim. Otherwise translate it into that language. "
                   "NEVER change any number, symbol, bullet character, or the "
                   "overall structure/line breaks. Do not add commentary or "
                   "explanation of any kind — output ONLY the (possibly translated) "
                   "text, nothing else.",
            user=f"User's question (for language only): {question}\n\n"
                 f"Text to translate:\n{text}",
            temperature=0.0,
            agent="skill_translate",
            think=False,
        )
        return translated.strip() or text
    except Exception:  # noqa: BLE001
        return text
