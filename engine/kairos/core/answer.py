"""Turn a router result (state + skill) into a concise chat answer + structured data."""
from __future__ import annotations
import numpy as np
import pandas as pd


from .config import CFG


def summarize(result: dict) -> dict:
    """Wraps _summarize so a "the live toggle had no effect here" note (set by
    router.py for skills with no offline fallback at all) always gets
    surfaced, regardless of which of _summarize's many early `return out`
    branches actually produced the answer.

    For a Greek question the text is WRITTEN in Greek from the same structured result wherever a template
    exists (core/greek_text.py); `language` then says so and the API never sends it to a translator."""
    out = _summarize(result)
    el = _greek_text(result, out)
    if el:
        out["text"], out["language"] = el, "el"
    note = result.get("live_note")
    if note and out.get("text"):
        out["text"] = out["text"] + ("\n\nΑυτή η ανάλυση χρειάζεται ζωντανά δεδομένα και τα αντλεί πάντα· ο διακόπτης «Live data» δεν την επηρεάζει."
                                     if out.get("language") == "el" else f"\n\n_Note: {note}_")
    return out


def _greek_text(result: dict, summary: dict) -> str | None:
    """The Greek deterministic text of an answer, or None (not a Greek question, or no template for this result)."""
    from . import greek_text as G
    from .router import extract_countries
    from .text_qa import question_language
    q, sid = result.get("question") or "", result.get("skill_id")
    if question_language(q) != "el":
        return None
    s, countries = result.get("state") or {}, extract_countries(q)
    try:
        if sid == "resilience_all" and result.get(sid, {}).get("sectors"):
            return G.resilience_all(result[sid])
        if sid == "capital_labour" and result.get(sid, {}).get("sectors"):
            return G.capital_labour(result[sid], bool((result[sid].get("request") or {}).get("asks_unsupported_proxy")))
        if sid == "showcase":
            from .request_plan import skip_steps
            return G.showcase(result["showcase"], skip_steps(result.get("coverage") or {}))
        if sid == "supply_chain_risk":
            return G.supply_chain(s, result, countries)
        if sid == "forecast_growth":
            return G.forecast_growth(s, result, countries)
        if sid == "crisis_nowcast":
            return G.crisis_nowcast(s, result, countries)
        if sid == "competition":
            return G.competition(s, result)
        if sid == "variable_analysis":
            return G.variable_analysis(result["var_analysis"])
        if sid == "resilience":
            return G.resilience(result["resilience"])
        if sid == "institutions":
            return G.institutions(s, result)
        if sid == "rl_evaluation":
            return G.rl_evaluation(result["rl_eval"])
        if sid == "leading_diagnostic":
            return G.leading_diagnostic(result["leading_diag"])
        if sid == "robustness":
            return G.robustness(result["robustness"])
        if sid == "bootstrap_mcs":
            return G.bootstrap_mcs(result["bootstrap_mcs"], G._sec(s, result))
        if sid == "stress_test":
            return G.stress_test(result["stress"], summary["table"].to_dict("records"), s, result, countries)
        if sid == "full_recommendation" and result.get("brief"):      # by itself it keeps its full text and narrative
            return G.full_recommendation(summary["verdict"], (summary.get("qa_context") or {})["table"], s, result)
    except (KeyError, IndexError, TypeError):    # an unusual result shape: the English text stands
        return None
    return None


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

    if sid == "user_game":
        from . import user_game as UG
        from .text_qa import question_language
        sol = result.get("user_game") or {}
        out["language"] = question_language(result.get("question") or "")
        el = out["language"] == "el"
        out["text"] = UG.text(sol, el)
        if sol.get("status") == "solved":
            out["table"] = pd.DataFrame(UG.table(sol, el))
            if sol.get("payoff_unit"):
                out["units"] = {out["table"].columns[0]: sol["payoff_unit"]}
        out["user_game"] = UG.to_json(sol)
        return out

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
        from .leading_diagnostic import indicator_scope, scope_text
        ok = [x for x in rows if x.get("usable")]
        out["text"] = r.get("summary", "") + (
            f" Best: **{best}** (separation {r.get('best_separation')} SD)." if best else "") + (
            f" {scope_text(r)} By indicator: " + "; ".join(f"{x['indicator']} {x['separation_sd']} SD ({indicator_scope(x)})" for x in ok) + "." if ok else "")
        tab = pd.DataFrame([{
            "indicator": x["indicator"], "usable": x.get("usable", False),
            "verdict": x.get("verdict") or x.get("note", ""),
            "separation_sd": x.get("separation_sd"),
            "covers": indicator_scope(x) if x.get("usable") else None,
        } for x in rows])
        out["table"] = tab
        usable = tab[tab["usable"] == True] if not tab.empty else tab  # noqa: E712
        if not usable.empty:
            out["chart"] = ("separation_sd", usable[["indicator", "separation_sd"]])
        return out

    if sid == "showcase":
        sh = result.get("showcase", {})
        sm = sh.get("summary", {})
        from .coverage import step_problem
        from .request_plan import skip_steps
        from .showcase import findings as findings_of
        findings = [t for _, t in findings_of(sh.get("blocks", {}), sh.get("verdict"), skip_steps(result.get("coverage") or {}))]
        problems = {k: step_problem(k, v) for k, v in sh.get("blocks", {}).items()}
        head = (f"Framework showcase on sector {sh.get('sector')} — "
                f"{sum(p is None for p in problems.values())}/{sm.get('blocks_run')} steps returned a result. "
                f"Finishing without an error is not a scientific validation, and some inputs are simulated or synthetic. "
                f"Key findings:")
        out["text"] = head + "\n\n" + "\n".join(f"• {x}" for x in findings)
        if sh.get("verdict"):
            out["verdict"] = sh["verdict"]
        rows = [{"capability": k, "status": "completed" if p is None else "no result"} for k, p in problems.items()]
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
        if va.get("mode") == "investment" and "error" not in va:      # written from the results, in the language of the question
            from . import investment as INV
            from .text_qa import question_language
            out["language"] = question_language(result.get("question") or "")
            el = out["language"] == "el"
            out["text"] = INV.text(va, el)
            out["table"] = INV.table(va, el)
            if "country" in out["table"]:
                out["chart"] = ("investment_trend", out["table"])
            return out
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

    if sid == "resilience_discussion":
        out["text"] = (result.get("resilience_discussion") or {}).get("text", "")
        return out

    if sid == "capital_labour":
        from . import capital_labour as CL
        cl = result.get("capital_labour", {})
        rq = cl.get("request") or {}
        out["text"] = CL.synthesize(cl, rq.get("intents"), bool(rq.get("asks_unsupported_proxy")))
        rows = [{"sector": r["sector"], "name": r["name"], "co_movement": r["co_movement"]["label"],
                 "capital_growth": r["growth_per_year"]["capital"], "employment_growth": r["growth_per_year"]["employment"],
                 "hours_growth": r["growth_per_year"]["hours"], "value_added_growth": r["growth_per_year"]["value_added"],
                 "n_countries": r["sample"]["n_countries"]}
                for r in cl.get("sectors", []) if r["status"] == "completed" and r["evidence_class"] == "observed"]
        if rows:
            out["table"] = pd.DataFrame(rows)
        out["capital_labour"] = cl
        return out

    if sid == "resilience_all":
        ra = result.get("resilience_all", {})
        out["text"] = (ra.get("synthesis") or {}).get("text", "")
        rows = (ra.get("comparison") or {}).get("table") or []
        if rows:
            tab = pd.DataFrame(rows)[["sector", "name", "mean_drawdown", "r2", "n_regression",
                                      "n_countries", "n_crises_covered"]]
            out["table"] = tab
            out["chart"] = ("mean_drawdown", tab[["sector", "mean_drawdown"]])
        out["cross_sector"] = ra          # the full structured result (every sector, complete tables)
        out["cross_sector_qa"] = ra       # what a narrative about it is validated against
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
        # one line per check, each with its own numbers; a check that failed is named with its own reason
        from .showcase import findings as findings_of
        lines = findings_of({"robustness": {"ok": True, "result": {"robustness": rb}}})
        out["text"] = (f"Robustness suite for sector {sec}.\n" + "\n".join(f"• {t}" for _, t in lines)
                       + "\nIt does not include HC3 standard errors, leave-one-out checks or a bootstrap of the institutional model.")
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
                       f"Bottleneck cells: {', '.join(sc['bottlenecks']) or 'none'}. "
                       f"Supplier shares (and so the HHI) are simulated per VoC type, not import or supplier records; "
                       f"the score does not measure cost, output or value added.")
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
        if any(str(x).lower().startswith("synthetic") for x in nc.get("sources") or []):
            out["text"] += " The signal comes from a synthetic series, without enough live data. It does not describe current conditions."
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
        # Home-base awareness + RCA transparency + RCA-weight sensitivity all live in
        # core/home_base.py. With a home country the options are STAY & STRENGTHEN
        # (no entry cost, + home credit) vs EXPAND/RELOCATE (each foreign market net
        # of entry cost); without one every market is greenfield, as before.
        from . import home_base as HB
        home = s.get("home_country")
        mode = s.get("question_mode") or "stay_vs_foreign"
        # Product-origin premium (core/origin.py): a question naming yogurt/feta/ouzo/... adjusts the
        # scoring (origin country +premium, elsewhere -discount, RCA weight up) and is explained below.
        from . import origin as OG
        origin_rule = OG.detect(result.get("question") or "")
        ev = HB.evaluate(df, home, mode, origin=origin_rule)
        s["option_evaluation"] = ev
        ranked, sens, h2h = ev["ranked"], ev["sensitivity"], ev["head_to_head"]
        shown = ranked[ranked["rank"].notna()]
        top = shown.iloc[0]
        foreign = ranked[ranked["country"] != home]
        best_foreign = foreign.iloc[0]
        def optline(r):
            return (f"{r.country}" + (f" [{r.option}]" if home else "") + f": net {r.net_score:+.2f}, "
                    f"alloc {r.rl_allocation:.0%}, growth {r.growth:+.1%}, crisis prob {r.crisis_prob:.0%}, "
                    f"RCA {r.rca_status}")
        avg_expand = float(np.mean([v.get("expand_value", 0.0) for v in ro.values()])) if ro else 0.0
        macro_cp = float((s.get("nowcast") or {}).get("macro_crisis_prob", 0.3))
        timing = ("**EXPAND now**" if macro_cp < 0.35 and avg_expand > 0.15 else
                  "**WAIT** — strengthen the position before committing capital")
        stance = rl.get("recommended_competitive_stance", "n/a")
        from . import verdict as VD
        top_row = shown.iloc[0]
        oer = ((s.get("option_exercise_rl") or {}).get("by_country") or {}).get(top_row["country"]) or {}
        sverdict = VD.compose_scaleup_verdict(
            {"country": top_row["country"], "option": top_row["option"], "net_score": top_row["net_score"]},
            home, timing.startswith("**WAIT"), stance if stance != "n/a" else None, oer.get("action"),
            f"macro crisis probability {VD.pct(macro_cp)}, real-options expand value {avg_expand:.2f}")
        out["verdict"] = sverdict
        out["qa_context"] = {"table": None, "verdict": sverdict, "rca_in_ranking": bool(ev["rca_used"]),
                             "rca_by_country": {r.country: (None if pd.isna(r.rca) else float(r.rca))
                                                for r in df.itertuples()}}
        lines = [sverdict["headline"], ev["bottom_line"]]
        rs = s.get("rca_status")
        if rs:
            out["rca_status"] = rs
            if rs["state"] != "ok":
                lines.append(rs["message"])          # failed / degraded / undefined-by-design: never silent
        if origin_rule is not None:
            from .news_aggregator import COUNTRY_NAMES
            lines.append(OG.explain(origin_rule, ranked, ev["ranked_without_origin"], home, COUNTRY_NAMES))
        if home and mode == "expand_abroad":
            lines.append(f"Your question reads as EXPANDING ABROAD while keeping your {home} base, so only "
                         f"foreign markets are ranked (each net of entry cost; {home} is shown for reference, "
                         f"unranked). Ask 'should I move or stay?' for the head-to-head against {home}.")
        elif home:
            lines.append(f"Your business already operates in {home}, so two option classes are compared: "
                         f"STAY & STRENGTHEN in {home} (no entry cost, +{CFG.home_credit:.2f} home credit) "
                         f"and EXPAND/RELOCATE to a foreign market (entry cost deducted). If you meant to "
                         f"keep {home} and add a foreign market, say 'expand abroad' and only foreign "
                         f"markets are ranked.")
        if h2h:
            lines.append(HB.explain_head_to_head(h2h))
        lines.append("Top options (attractiveness = RL allocation + RCA blend, net of entry costs): "
                     + " | ".join(optline(r) for r in shown.head(3).itertuples()))
        # RCA for EVERY country in the comparison, including the #1 pick — never omitted.
        lines.append("RCA for each compared country: " + "; ".join(
            f"{r.country} {r.rca_status}" for r in shown.head(5).itertuples())
            + (f". Panel-wide, {int(df['rca'].notna().sum())} of {len(df)} countries have RCA data."))
        for c, res in ev["missing_rca_scenarios"].items():
            lines.append(f"{c} has no RCA data; if its RCA were " + ", ".join(
                f"{k} the #1 would be {v}" for k, v in res.items()) + ".")
        if not ev["rca_used"]:
            lines.append("RCA is available for fewer than 2 countries, so it could not enter the ranking "
                         "(allocation only).")
        lines.append(f"RCA-weight sensitivity (default {ev['rca_weight']:g}): " + "; ".join(
            f"w={k}: #1 {v['winner']}" + (f" ({v['option']})" if home else "")
            for k, v in sens["per_weight"].items()) + ". " + sens["verdict"])
        lines.append(f"Timing: macro crisis probability {macro_cp:.0%}, real-options expand "
                     f"value {avg_expand:.2f} → {timing}.")
        lines.append(f"Competitive stance to take while scaling (game theory + trained MADDPG): "
                     f"**{stance}** (policy trained: {rl.get('trained', False)}; sector-level, not "
                     f"specific to one country).")
        pb = best_foreign["payback_years"]
        if pb is not None and pb == pb:
            lines.append(f"In {best_foreign['country']}, the best foreign market, capital sized to one year of "
                         f"the sector's current revenue pays back in ~{pb:.1f} years (before the entry "
                         f"costs above).")
        else:
            lines.append(f"In {best_foreign['country']}, the best foreign market, payback on that scale of "
                         f"investment runs beyond 20 years — a long-game bet, not a quick-return one.")
        if top["supply_chain_risk"] >= 50:
            lines.append(f"Caution: {top['country']} supply-chain concentration risk is "
                         f"{top['supply_chain_risk']:.0f}/100 — diversify suppliers before "
                         f"scaling fulfilment there.")
        lines.append(f"Entry-cost model (score units = SD of the allocation+RCA blend): setup "
                     f"{CFG.entry_cost_setup:.2f} + regulatory {CFG.entry_cost_regulatory:.2f} + "
                     f"distribution {CFG.entry_cost_distribution:.2f} + brand {CFG.entry_cost_brand:.2f} "
                     f"= {HB.entry_cost(best_foreign['country'])['total']:.2f} per foreign market; home "
                     f"entry cost 0, home credit {CFG.home_credit:.2f}. These are configurable judgment "
                     f"defaults (KAIROS_ENTRY_COST_*, KAIROS_HOME_CREDIT), not estimates.")
        lines.append("Grounded in this sector's EU panel data and crisis signals, not your "
                     "own startup's financials — treat as directional market/timing context, "
                     "not a business plan.")
        out["text"] = "  ".join(lines)
        df = ranked.drop(columns=["supply_chain_risk", "expand_value", "home_credit"]).round(
            {"base_score": 3, "net_score": 3, "entry_cost": 3, "origin_adj": 3, "rl_allocation": 4,
             "growth": 4, "crisis_prob": 3})
        out["table"] = df
        out["chart"] = ("net_score", df[["country", "net_score"]])

    elif sid == "competition":
        gt = s["game_theory"]; rl = s["competitive_rl"]
        from .game_context import fixed_game_equilibria
        stable = " No competitor gains by leaving such a combination alone." if gt["nash_equilibria"] else ""
        pa = rl.get("peak_actions")
        pa_txt = (f" At the simulated peak-crisis point (regime bias "
                  f"{rl.get('crisis_bias_applied', 0):+.2f} from this sector/quarter's "
                  f"nowcast), the policy set price index {pa['price_index']}, output "
                  f"index {pa['output_index']}, R&D investment {pa['rnd_investment']}."
                  if pa else "")
        out["text"] = (f"Game-theory view: KAIROS's own fixed game (EXPAND, HOLD, EXIT, with payoffs set by the "
                       f"system and a crisis level of {gt['crisis_level']}) {fixed_game_equilibria(gt, False)}.{stable} "
                       f"Equilibria in mixed strategies were not searched. "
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
                       f"{amp}. Above 1 the crisis coefficient is larger than in MME, below 1 smaller; "
                       "an association in the sample, not a causal effect of institutions.")
        if amp:
            adf = pd.DataFrame([{"voc": k, "amplification": v} for k, v in amp.items()])
            out["table"] = adf
            out["chart"] = ("amplification", adf[["voc", "amplification"]])

    else:  # full_recommendation → executive investment view
        rec = s.get("recommendation", {})
        # Ranking = gate (hard exclusion) + CE_NPV (core/risk_scoring.py), computed
        # by Agent 10; recomputed here only if a partial run skipped it.
        from . import risk_scoring as R
        from . import verdict as VD
        from . import text_qa as QA
        rr = s.get("risk_ranking")
        if rr is None:
            rr = R.analyze(s)["ranking"]
        chk = s.get("npv_check") or R.check_npv_units(s["npv"], s["panel"])
        sens = s.get("sensitivity")
        # ONE stance, consistent with the ranking AND the policy layer (core/verdict.py).
        verdict = VD.compose_verdict(
            rr, (s.get("option_exercise_rl") or {}).get("by_country"),
            (s.get("competitive_rl") or {}).get("recommended_competitive_stance"))
        base = rr.drop(columns=["npv", "pen_var", "pen_sc", "pen_nash", "sc_risk"],
                       errors="ignore").assign(expanded_npv=rr["npv"])
        # Agent 10 builds this ranking BEFORE Agent 7.5 computes RCA, so its `rca` column is
        # empty by pipeline order; read it from the xai-time dict so the table shows the same
        # RCA the narrative cites (n/a only when it is truly unavailable).
        _ca = s.get("comparative_advantage") or {}
        base["rca"] = base["country"].map(lambda c: _ca.get(c))
        for col in ("capital", "ce_npv_per_eur", "rank_per_eur"):
            if col not in base:
                base[col] = np.nan
        base = base.rename(columns={"capital": "invested_capital"})
        df = base[["rank", "country", "light", "ce_npv", "rank_per_eur", "ce_npv_per_eur",
                   "expanded_npv", "invested_capital", "exp_growth", "crisis_prob", "VaR5",
                   "resilience", "payback_years", "rca", "gate_reasons"]].round(
            {"ce_npv": 2, "ce_npv_per_eur": 4, "expanded_npv": 2, "invested_capital": 2,
             "exp_growth": 3, "crisis_prob": 3, "VaR5": 3})       # 3 decimals == x.y% exactly
        passed = df[df["light"].isin(["GREEN", "YELLOW"])]
        excluded = df[~df["light"].isin(["GREEN", "YELLOW"])]
        rca_by_country = {r.country: (None if pd.isna(r.rca) else float(r.rca)) for r in df.itertuples()}
        # every missing cell carries its reason inline (fill_missing / "excluded (gate)")
        tbl = df.copy()
        excl_mask = tbl["rank"].isna()
        for _c in ("rank", "rank_per_eur"):
            tbl[_c] = pd.Series([int(v) if v == v and v is not None else v for v in tbl[_c]],
                                index=tbl.index, dtype=object)
            tbl[_c] = tbl[_c].where(~excl_mask, "excluded (gate)")
        tbl = VD.fill_missing(tbl)
        out["table"] = tbl
        out["chart"] = ("ce_npv", df[["country", "ce_npv"]])
        out["verdict"] = verdict
        out["qa_context"] = {"table": df, "verdict": verdict, "rca_by_country": rca_by_country,
                             "rca_in_ranking": False}
        out["units"] = {"ce_npv": VD.NPV_UNIT, "expanded_npv": VD.NPV_UNIT,
                        "invested_capital": VD.NPV_UNIT, "ce_npv_per_eur": "EUR per EUR invested",
                        "exp_growth": "fraction/yr", "crisis_prob": "fraction", "VaR5": "fraction/yr",
                        "payback_years": "years"}

        def cellline(r):
            pbtxt = (f", payback ~{r.payback_years:.1f} years" if r.payback_years is not None
                     and r.payback_years == r.payback_years
                     else f", payback {VD.missing_reason('payback_years')}")
            res = f", resilience {r.resilience:.0f}/100" if r.resilience == r.resilience else ""
            rcatxt = f", RCA {r.rca:.2f}" if pd.notna(r.rca) else ", RCA n/a (unavailable)"
            return (f"{r.country}: CE-NPV {VD.money(r.ce_npv)} (NPV {VD.money(r.expanded_npv)}), "
                    f"crisis prob {VD.pct(r.crisis_prob)}, expected growth {VD.pct(r.exp_growth, signed=True)}, "
                    f"5% VaR {VD.pct(r.VaR5, signed=True)}{res}{pbtxt}{rcatxt}")
        lines = [verdict["headline"]]
        lines.append(VD.views_summary(rr, defensive=verdict["defensive"]))
        if s.get("home_country"):
            lines.append(f"Home base {s['home_country']} noted, but this CE-NPV ranking scores every country "
                         f"as a greenfield site (no entry cost or home credit); the STAY & STRENGTHEN vs "
                         f"EXPAND comparison is run for scale-up/relocation questions.")
        if rr.attrs.get("all_failed"):
            lines.append("WARNING: no country passed the risk gate; ranking below is of failing cells.")
        label = ("Conditional ranking (relevant only if capital must be deployed anyway)"
                 if verdict["defensive"] else "Ranking")
        lines.append(f"{label} by risk-adjusted value (certainty-equivalent NPV, "
                     f"posture risk_appetite={(sens or {}).get('default_posture', R.DEFAULT_POSTURE)['risk_appetite']}) "
                     "among countries passing the gate: " +
                     " | ".join(cellline(r) for r in passed.head(3).itertuples()))
        if not excluded.empty:
            lines.append("Excluded by the risk gate (not ranked): " + " | ".join(
                f"{r.country} [{r.light}] {r.gate_reasons} (NPV {VD.money(r.expanded_npv)})"
                for r in excluded.head(5).itertuples()))
        lines.append(f"All NPV, CE-NPV and invested-capital figures are in {VD.NPV_UNIT} "
                     f"(value added converted to EUR); percentages are shown to one decimal everywhere.")
        for w in chk.get("warnings", []):
            lines.append(("UNIT CHECK: " if not chk.get("comparable") else "Unit check: ") + w)
        if chk.get("npv_outliers") and chk.get("comparable"):
            lines.append("NPV scales with each country's sector size (project scale = 1/1000 of "
                         "sector value added), so large economies lead on absolute NPV by "
                         "construction; unit check on value added per worker is clean.")
        if sens:
            sw = sens.get("switchover")
            lines.append("Sensitivity (risk appetite 0-1 x time horizon x stakeholder weight): "
                         + sens["verdict"] + (" Switchover: " + f"#1 flips {sw['from']} -> {sw['to']} at "
                         f"risk_appetite {sw['risk_appetite']:.2f}." if sw else ""))
        if df["rca"].notna().sum() >= 2:
            lines.append("RCA is shown for context but does not enter the CE-NPV ranking.")
            try:
                from .target_markets import top_target_markets
                best_c = (passed if not passed.empty else df).iloc[0]["country"]
                tm = top_target_markets(s.get("sector", "M"), best_c, top_n=2)
                if tm.get("top_markets"):
                    dests = ", ".join(m["partner"] for m in tm["top_markets"][:2])
                    lines.append(f"{best_c}'s sector group mainly exports to: {dests} "
                                 f"({tm.get('year')}, coarse 3-group Eurostat breakdown, "
                                 f"not this exact sector).")
            except Exception:  # noqa: BLE001
                pass
        else:
            rs = s.get("rca_status")
            if rs:
                out["rca_status"] = rs
            lines.append((rs["message"] + " " if rs and rs["state"] != "ok" else "")
                         + "RCA is n/a (unavailable) for this run, so it is not shown and does not enter the ranking.")
        qa_notes: list[str] = []
        if rec.get("narrative"):
            # The focus-cell deep-dive is LLM-written upstream (Agent 11): hold it to the same
            # verdict / RCA / text checks as the final narrative, withhold it if it fails.
            dd = rec["narrative"].strip()
            bad = (VD.check_verdict_consistency(dd, verdict)
                   + VD.check_rca_consistency(dd, rca_by_country, rca_in_ranking=False)
                   + QA.check_scripts(dd, "en") + QA.check_numbers(dd, df) + QA.check_prompt_leak(dd))
            if bad:
                qa_notes.append("focus-cell deep-dive withheld: " + "; ".join(bad[:3]))
                lines.append("Focus-cell deep-dive withheld: it failed the automatic consistency "
                             "checks against the verdict and the table.")
            else:
                lines.append("Focus-cell deep-dive: " + dd)
        out["qa_notes"] = qa_notes
        lines.append(f"CE-NPV = NPV x (1 - crisis prob) - bounded penalties for 5% growth-VaR "
                     f"(weighted by risk appetite), supply-chain risk and Nash payoff, in {VD.NPV_UNIT}; "
                     "the traffic light is only a gate (crisis prob, resilience, VaR floor).")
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
    "in the available news instead of inventing a connection.\n"
    "7. If the context starts with a VERDICT line, your FIRST sentence must state that same "
    "stance — EXERCISE, HOLD or ABANDON — in one unambiguous sentence. Under ABANDON say that no entry "
    "is recommended and refer to the leading cell ONLY as 'the least-bad option if capital must "
    "be deployed' / 'the leading candidate', presenting the ranking as conditional (no stronger "
    "wording about any country). Under HOLD say no immediate entry. Never "
    "contradict the policy action given in the context.\n"
    "8. Write every money figure with its unit, e.g. '€467.9 million' (the context's NPV / "
    "CE-NPV figures are EUR million) — never a bare number, never 'EUR' glued to a word. "
    "Write percentages with exactly one decimal as in the context (21.9%, never also 22%).\n"
    "9. RCA: cite it only with the value shown in the context and say it is context that does "
    "NOT enter the ranking — never that it tipped, shifted or influenced the choice. If RCA is "
    "n/a, do not use it as evidence.\n"
    "10. If the context gives two views (largest opportunity vs most efficient deployment per "
    "euro), name both leaders and say which one the headline verdict relies on.\n"
    "11. A YoY figure marked 'possible data artifact' must not be used as trend evidence.\n"
    "13. NACE sections are FIXED, not interpretable: "
    + "; ".join(f"{c} = {n}" for c, n in __import__("kairos.core.nace", fromlist=["SECTIONS"]).SECTIONS.items())
    + ". State them exactly; never write 'can also mean', 'usually means' or 'depending on the codification'.\n"
    "12. Write complete, grammatical sentences using only the alphabet of the answer's language "
    "(Latin abbreviations such as NPV are fine); finish every sentence and paragraph."
)


LAST_NARRATIVE_MODEL: str | None = None   # model that wrote the most recent narrative (reported in the API's qa block)


def explain(question: str, result: dict, summary: dict, feedback: list[str] | None = None) -> str:
    """LLM-written explanation of a chat answer. Empty string if no LLM.
    `feedback`: violations from a previous attempt (see explain_validated)."""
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
    from .text_qa import question_language
    lang_name = "Greek" if question_language(question) == "el" else "English"
    user = (f"User question: {question}\n\n"
            f"MANDATORY answer language: {lang_name} — even if the context or news headlines below "
            f"are in another language.\n\n"
            f"Computed results (the ONLY facts you may use):\n{ctx}\n\n"
            + (f"{news}\n\n" if news else "")
            + f"Skill used: {result.get('skill_title', result.get('skill_id', ''))}")
    if feedback:
        user += ("\n\nYour previous answer was REJECTED by automatic checks. Rewrite it fixing ALL "
                 "of these, keeping everything else correct:\n- " + "\n- ".join(feedback))
    from .greek_glossary import STYLE_PROMPT, apply_glossary
    system = _EXPLAIN_SYSTEM + ("\n\nGREEK STYLE GUIDE: " + STYLE_PROMPT if lang_name == "Greek" else "")
    from .model_context import get_model_override, set_model_override
    prev = get_model_override()
    strong = narrative_model(lang_name == "Greek")
    global LAST_NARRATIVE_MODEL
    LAST_NARRATIVE_MODEL = strong or prev or llm.model
    try:
        if strong:
            set_model_override(strong)          # the strongest available model writes the non-English narrative
        text = llm.chat(system, user, temperature=0.3, agent="chat_explain")
        text = (text or "").strip()
        return apply_glossary(text) if lang_name == "Greek" else text
    except Exception:  # noqa: BLE001
        return ""
    finally:
        set_model_override(prev)


def narrative_model(non_english: bool) -> str | None:
    """Model for a non-English narrative: KAIROS_NARRATIVE_MODEL if available, else — when the model in effect is a
    'lite' one — the strongest hosted non-lite model (a flash/pro). None = keep the model in effect."""
    if not non_english:
        return None
    from .config import CFG
    from .llm import get_llm
    from .model_context import get_model_override
    llm = get_llm()
    try:
        avail = llm.list_models()
    except Exception:  # noqa: BLE001
        return None
    if CFG.narrative_model and CFG.narrative_model in avail:
        return CFG.narrative_model
    current = get_model_override() or llm.model
    if "lite" not in (current or "").lower():
        return None
    stronger = [m for m in avail if "lite" not in m.lower() and ("flash" in m.lower() or "pro" in m.lower())]
    return stronger[0] if stronger else None


def validate_narrative(question: str, text: str, summary: dict) -> list[str]:
    """Violations in an LLM narrative: script/encoding, truncation/fragments, and — when the
    skill produced a verdict (full_recommendation) — verdict, RCA and number consistency."""
    from . import text_qa as QA
    from . import verdict as VD
    from .nace import check_nace_facts
    from .greek_glossary import check_glossary
    lang = QA.question_language(question)
    out = (QA.check_scripts(text, lang) + QA.check_sentences(text)
           + QA.check_prompt_leak(text) + check_nace_facts(text)
           + (check_glossary(text) if lang == "el" else []))
    from .narrative_guards import check_claims, check_sector_labels
    out += check_claims(text, summary.get("text", "")) + check_sector_labels(text, summary.get("analyzed_sectors"))
    cs = summary.get("cross_sector_qa")
    if cs:
        from .resilience_all import check_consistency
        out += check_consistency(text, cs)
    ctx = summary.get("qa_context")
    if ctx:
        out += VD.check_verdict_consistency(text, ctx["verdict"])
        out += VD.check_rca_consistency(text, ctx["rca_by_country"], ctx.get("rca_in_ranking", False))
        out += QA.check_numbers(text, ctx["table"])
    return out


def explain_validated(question: str, result: dict, summary: dict,
                      max_attempts: int = 3) -> tuple[str, dict]:
    """explain() + post-generation QA: on any violation, regenerate with the violations as
    feedback; after `max_attempts` failures withhold the narrative rather than ship it.
    Returns (text, {"passed", "attempts", "violations", "withheld"})."""
    feedback: list[str] | None = None
    violations: list[str] = []
    for attempt in range(1, max_attempts + 1):
        text = explain(question, result, summary, feedback=feedback)
        if text:
            from .text_qa import repair_scripts, question_language
            text, _ = repair_scripts(text, question_language(question))   # stray Latin letters in a Greek word
        if not text:
            return "", {"passed": True, "attempts": attempt, "violations": [], "withheld": False}
        violations = validate_narrative(question, text, summary)
        if not violations:
            return text, {"passed": True, "attempts": attempt, "violations": [], "withheld": False,
                          "narrative_model": LAST_NARRATIVE_MODEL}
        feedback = violations
    return "", {"passed": False, "attempts": max_attempts, "violations": violations, "withheld": True}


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
    from .text_qa import check_scripts, protect, question_language, repair_scripts, restore, strip_fences, text_language
    llm = get_llm()
    lang = question_language(question)
    if not llm.available or text_language(text) == lang:         # nothing to translate (written in the right language)
        return text
    masked, kept = protect(text)                 # numbers, codes and symbols never reach the model

    def once(extra: str = "") -> str:
        out = llm.chat(
            system="You are a precise translator. If the given text is already in "
                   "the SAME language as the user's question, return it completely "
                   "unchanged, verbatim. Otherwise translate it into that language. "
                   "NEVER change any number, symbol, bullet character, or the "
                   "overall structure/line breaks. Do not add commentary or "
                   "explanation of any kind — output ONLY the (possibly translated) "
                   "text, nothing else. Use only the alphabet of the target language. "
                   "Markers such as ⟦3⟧ stand for numbers and codes: copy each one exactly once, "
                   "unchanged. Do not add code fences. In Greek, 'cross-sector' is 'διακλαδικός'.",
            user=f"User's question (for language only): {question}\n\n"
                 f"Text to translate:\n{masked}{extra}",
            temperature=0.0, agent="skill_translate", think=False)
        from .greek_glossary import apply_glossary
        cleaned = repair_scripts(strip_fences((out or "").strip()), lang)[0]
        return apply_glossary(cleaned) if lang == "el" else cleaned

    def problems(out: str) -> list[str]:
        from .greek_glossary import check_glossary
        from .narrative_guards import check_claims
        bad = check_scripts(out, lang) + (check_glossary(out) if lang == "el" else [])
        if restore(out, kept) is None:
            bad.append("a ⟦number⟧ marker is missing, repeated or changed")
        # a translation may not claim more than its source
        return bad + ([] if check_claims(text) else check_claims(out))
    try:
        out = once()
        bad = problems(out) if out else []
        if bad:                                   # one retry with the violations, then fall back to the source text
            out = once("\n\nYour previous translation had errors, fix them: " + "; ".join(bad[:4]))
            bad = problems(out) if out else bad
        return restore(out, kept) if out and not bad else text
    except Exception:  # noqa: BLE001
        return text
