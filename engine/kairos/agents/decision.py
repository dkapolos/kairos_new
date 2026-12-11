"""Agent 9.5 (MADDPG inference), 10 (NPV), 7.5/7.6 (XAI), 11 (Executive output)."""
from __future__ import annotations
import os
import zlib
import numpy as np

from ..core.state import KairosState
from ..core.config import CFG
from ..core.llm import get_llm
from ..rl.market_env import MarketEnv
from ..rl.maddpg import MADDPG


def _log(s, m): s.setdefault("log", []).append(m)


# --- Agent 9.5: Multi-Agent Competitive RL inference ---
def agent_competitive_rl(s: KairosState) -> KairosState:
    """Roll out the trained MADDPG policy under the current crisis regime to
    predict the competitive equilibrium. Falls back to 'untrained' note if no
    policy file exists yet.

    crisis_bias conditions the simulated market on the REAL live nowcast for
    this sector/quarter (via macro_crisis_prob), and the env seed is derived
    from sector+quarter — previously both were hardcoded (bias=0, seed=7),
    so this agent returned an IDENTICAL recommendation for every sector,
    country and quarter regardless of the actual question asked."""
    macro_cp = float((s.get("nowcast") or {}).get("macro_crisis_prob", 0.3))
    crisis_bias = float(np.clip(2 * (macro_cp - 0.3), -0.3, 0.3))
    # zlib.crc32, not the builtin hash(): reproducible across process
    # restarts/workers (see agent_nowcasting's identical reasoning).
    seed = zlib.crc32(f"{s['sector']}{s['quarter']}".encode()) % (2 ** 31)
    env = MarketEnv(n_agents=3, seed=seed, crisis_bias=crisis_bias)
    algo = MADDPG(3, env.obs_dim, env.act_dim)
    path = CFG.out_dir / "maddpg_policy.pt"
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        # First-use auto-training: a short run so a non-technical user never hits
        # an UNTRAINED policy. A full run via `train-maddpg` is still better.
        try:
            from ..rl.train import train_maddpg
            _log(s, "[Agent 9.5] No policy found — auto-training MADDPG (one-off, ~2-3 min)…")
            train_maddpg(episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES", "1200")),
                         n_agents=3)
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    obs = env.reset()
    traj = []
    done = False
    while not done:
        act = algo.act(obs, noise=0.0)
        obs, rew, done, info = env.step(act)
        traj.append({"crisis": round(info["crisis"], 3),
                     "kairos_reward": round(float(rew[0]), 3),
                     "shares": [round(float(x), 3) for x in info["share"]],
                     "kairos_action": [round(float(x), 3) for x in act[0]]})
    total = float(np.sum([t["kairos_reward"] for t in traj]))
    # map the learned KAIROS action at peak crisis to a strategic label
    peak = max(traj, key=lambda t: t["crisis"])
    label = ("REDUCE + contingency" if peak["kairos_reward"] >= 0 else "DEFENSIVE EXIT")
    # decode the raw [-1,1] action at peak crisis into the same economic
    # quantities MarketEnv.step() uses internally, so the recommendation
    # carries real numbers instead of only a 2-way label.
    a0, a1, a2 = peak["kairos_action"]
    peak_actions = {"price_index": round(1.0 + 0.5 * a0, 3),
                    "output_index": round(0.5 + 0.5 * (a1 + 1), 3),
                    "rnd_investment": round((a2 + 1) / 2, 3)}
    s["competitive_rl"] = {
        "trained": trained,
        "kairos_total_reward": round(total, 3),
        "peak_crisis": peak["crisis"],
        "crisis_bias_applied": round(crisis_bias, 3),
        "recommended_competitive_stance": label,
        "peak_actions": peak_actions,
        "trajectory_len": len(traj),
    }
    _log(s, f"[Agent 9.5] MADDPG {'(trained)' if trained else '(UNTRAINED — run train-maddpg)'}"
            f" (crisis_bias={crisis_bias:+.2f} from nowcast) → stance: {label}, "
            f"total reward {total:.2f}")
    return s


# --- Agent 3.5: RL portfolio/allocation optimizer (PPO) ---
def agent_portfolio_rl(s: KairosState) -> KairosState:
    """Learn a country-allocation vector for this sector, reacting to the
    REAL forecast/nowcast/supply-chain signals already computed for this
    state — see rl/portfolio_env.py. Same crisis_bias mapping/seed
    convention as agent_competitive_rl, applied to this sector's own
    countries instead of a synthetic 3-agent market."""
    from ..core.config import CFG
    from ..rl.portfolio_env import PortfolioEnv
    from ..rl.ppo import PPO

    growth = s["forecast"]["annual_growth"]
    crisis_prob = s["nowcast"]["crisis_prob"]
    sc_risk = s["supply_chain"]["risk_score"]
    macro_cp = float((s.get("nowcast") or {}).get("macro_crisis_prob", 0.3))
    crisis_bias = float(np.clip(2 * (macro_cp - 0.3), -0.3, 0.3))
    seed = zlib.crc32(f"{s['sector']}{s['quarter']}".encode()) % (2 ** 31)
    env = PortfolioEnv(growth, crisis_prob, sc_risk, seed=seed, crisis_bias=crisis_bias)
    algo = PPO(env.obs_dim, env.act_dim)
    path = CFG.out_dir / "ppo_portfolio_policy.pt"
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        try:
            from ..rl.train_portfolio import train_ppo_portfolio
            _log(s, "[Agent 3.5] No policy found — auto-training PPO portfolio (one-off)…")
            train_ppo_portfolio(
                episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES_PORTFOLIO", "300")))
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    obs = env.reset()
    final_weights = env.prev_weights.copy()
    expected_return, crisis_exposure = 0.0, 0.0
    done = False
    while not done:
        act, _logp, _v = algo.act(obs, deterministic=True)
        obs, _rew, done, info = env.step(act)
        final_weights = info["weights"]
        expected_return += info["port_return"]
        crisis_exposure = float(np.dot(final_weights, env.crisis_prob))
    allocation = {c: round(float(final_weights[i]), 4) for i, c in enumerate(env.countries)}
    s["portfolio_rl"] = {
        "trained": trained,
        "allocation": allocation,
        "expected_return": round(float(expected_return), 4),
        "crisis_exposure": round(crisis_exposure, 4),
    }
    _log(s, f"[Agent 3.5] Portfolio RL {'(trained)' if trained else '(UNTRAINED)'} "
            f"top allocation: {max(allocation, key=allocation.get) if allocation else '-'}")
    return s


# --- Agent 10: NPV quantifier (real DCF with risk-adjusted WACC) ---
def agent_npv(s: KairosState) -> KairosState:
    from ..core.npv import npv_panel
    out = npv_panel(s["panel"], s["forecast"].get("detail", {}),
                    s["nowcast"], s["supply_chain"], s["real_options"])
    s["npv"] = out
    _log(s, "[Agent 10] DCF NPV (risk-adjusted WACC + terminal value) computed")
    # Risk-adjusted country scoring on top of the NPVs: unit check, hard gate,
    # CE_NPV ranking, posture sensitivity (see core/risk_scoring.py). Guarded
    # like other optional enrichments so a failure here leaves the plain NPV
    # output (and every downstream consumer) working as before.
    try:
        from ..core import risk_scoring as R
        res = R.analyze(s)
        s["risk_ranking"] = res["ranking"]
        s["npv_check"] = res["unit_check"]
        s["sensitivity"] = R.sensitivity(s, res["posture"], static=res["static"])
        top = res["ranking"].iloc[0]
        _log(s, f"[Agent 10] CE_NPV ranking (lambda={res['lambda']}, {res['horizon_years']}y): "
                f"#1 {top['country']}; gate excluded "
                f"{int((~res['ranking']['passed']).sum())}/{len(res['ranking'])}; "
                f"units {'OK' if res['unit_check']['comparable'] else 'NOT COMPARABLE'}")
    except Exception as e:  # noqa: BLE001
        _log(s, f"[Agent 10] risk-adjusted scoring skipped ({type(e).__name__}: {e})")
    return s


# --- Agent 7.5/7.6: XAI (real surrogate model + SHAP/permutation) ---
def agent_xai(s: KairosState) -> KairosState:
    from ..core.xai import explain
    # Best-effort: a live Eurostat SBS/business-demography lookup, wrapped so
    # a rate-limit/network hiccup degrades to "no RCA signal" (unweighted
    # NPV ranking, xai.py's prior behaviour) rather than breaking the
    # pipeline — same convention as supply_chain.py's news-context guard.
    try:
        from ..core.comparative_advantage import rca_by_country, business_demography_by_country
        countries = list(s["panel"]["country"])
        # rca_nace_class: an optional FINER product-level SBS code than
        # s["sector"] (e.g. sector="C10-C12", hint="C1051" for dairy
        # specifically) set by router.extract_rca_hint() when the question
        # names a specific product — sharpens the RCA signal beyond the
        # EU KLEMS panel's own band granularity without changing which
        # panel/forecast/NPV numbers are computed.
        product_class = s.get("rca_nace_class")
        from ..core.comparative_advantage import rca_panel
        rca, rca_status = rca_panel(s["sector"], countries, product_class=product_class)
        s["rca_status"] = rca_status
        _log(s, f"[Agent 7.5] {rca_status['state'].upper()}: {rca_status['message']}")
        demography = business_demography_by_country(s["sector"], countries,
                                                     product_class=product_class)
    except Exception as e:  # noqa: BLE001
        # never silent: the failure is logged and surfaced in the answer via state["rca_status"]
        s["rca_status"] = {"state": "failed", "coverage": 0, "total": len(s["panel"]), "attempts": 0,
                           "source": "none", "errors": [f"{type(e).__name__}: {str(e)[:120]}"], "previous_coverage": None,
                           "message": f"WARNING: RCA computation failed ({type(e).__name__}: {str(e)[:120]}); RCA is "
                                      f"missing for this run (allocation only) — a data problem, not a property of the sector."}
        _log(s, f"[Agent 7.5] RCA FAILED: {s['rca_status']['message']}")
        rca, demography = None, None
    rr = s.get("risk_ranking")
    top_override = rr.iloc[0]["country"] if rr is not None and len(rr) else None
    ex = explain(s["panel"], s["nowcast"], s["supply_chain"],
                 s["forecast"].get("detail", {}), s["npv"], comparative_advantage=rca,
                 top_cell_override=top_override)
    s["comparative_advantage"] = rca
    s["business_demography"] = demography
    # With the CE-NPV #1 forced as top_cell (top_override), RCA no longer moves the
    # country choice — it is context only. Keeping the raw flag made the narrative
    # claim RCA "tipped the choice" next to a table where RCA is unused / n/a.
    rca_used = bool(ex["comparative_advantage_used"]) and top_override is None
    cf = ex.get("counterfactual")
    # counterfactual is now about the best NON-top-quartile cell, not top_cell
    # itself (see xai.py) — top_cell is already the max, so a counterfactual
    # about it was structurally always trivial ("no change needed").
    if not cf:
        cf_text = "Every cell is already top-quartile (panel too small to compare)."
    elif "note" in cf:
        cf_text = f"{cf['cell']}: {cf['note']}."
    else:
        cf_text = (f"If {cf['feature']} moved from {cf['from']} to {cf['to']} "
                   f"(Δ={cf['abs_change']}), {cf['cell']} would enter the top quartile.")
    s["xai"] = {"top_cell": ex["top_cell"], "attribution": ex["attribution"],
                "attribution_method": ex["attribution_method"],
                "surrogate_r2_insample": ex["surrogate_r2_insample"],
                "surrogate_r2_cv": ex["surrogate_r2_cv"], "cv_method": ex["cv_method"],
                "top_drivers": ex["top_drivers"],
                "counterfactual": cf_text,
                "comparative_advantage_used": rca_used,
                "comparative_advantage_rca": ex["comparative_advantage"]}
    _log(s, f"[Agent 7.5/7.6] XAI ({ex['attribution_method']}, "
            f"R² in-sample={ex['surrogate_r2_insample']}, CV={ex['surrogate_r2_cv']}) "
            f"for {ex['top_cell']}; drivers={ex['top_drivers']}"
            + (f"; comparative-advantage RCA={ex['comparative_advantage']} "
               f"(sector {s['sector']}) shifted the ranking"
               if rca_used else ""))
    return s


# --- Agent 7.6: RL explanation-element policy (DQN) ---
def agent_explanation_rl(s: KairosState) -> KairosState:
    """One-shot decision: which of xai.py's evidence elements are worth
    including in the executive narrative for THIS state — see
    rl/explanation_env.py. Runs after agent_xai (needs its attribution/
    counterfactual to build the case) and before agent_output (needs to
    decide what to narrate before the narrative is written)."""
    from ..core.config import CFG
    from ..core.xai import FEATURES
    from ..rl.explanation_env import ExplanationEnv
    from ..rl.dqn import DQN

    env = ExplanationEnv()
    algo = DQN(env.obs_dim, env.n_actions)
    path = CFG.out_dir / "dqn_explanation_policy.pt"
    trained = path.exists()
    if not trained and os.getenv("KAIROS_RL_AUTOTRAIN", "1") == "1":
        try:
            from ..rl.train_explanation import train_dqn_explanation
            _log(s, "[Agent 7.6] No policy found — auto-training DQN explanation policy "
                    "(one-off)…")
            train_dqn_explanation(
                episodes=int(os.getenv("KAIROS_RL_AUTOTRAIN_EPISODES_EXPLANATION", "400")))
            trained = path.exists()
        except Exception:  # noqa: BLE001
            trained = False
    if trained:
        algo.load(path)

    xai = s.get("xai") or {}
    attribution = xai.get("attribution") or {}
    attrib_values = [abs(float(attribution.get(f, 0.0))) for f in FEATURES]
    cf_text = str(xai.get("counterfactual", ""))
    counterfactual_exists = bool(cf_text) and not cf_text.startswith(
        "Every cell is already top-quartile")
    risk_scores = list((s.get("supply_chain") or {}).get("risk_score", {}).values())
    max_risk_score = max(risk_scores) if risk_scores else 0.0
    try:
        from ..core.news_aggregator import get_news_context
        news_ctx_count = len(get_news_context(sector=s.get("sector"), top_n=5))
    except Exception:  # noqa: BLE001
        news_ctx_count = 0
    npv_values = [v.get("expanded_npv", 0.0) for v in (s.get("npv") or {}).values()
                 if isinstance(v, dict)]
    if npv_values and abs(np.mean(npv_values)) > 1e-9:
        npv_dispersion = min(1.0, float(np.std(npv_values) / abs(np.mean(npv_values))))
    else:
        npv_dispersion = 0.0

    case = {
        "attribution": attrib_values,
        "surrogate_r2_cv": float(xai.get("surrogate_r2_cv", 0.0) or 0.0),
        "counterfactual_exists": counterfactual_exists,
        "max_risk_score": max_risk_score,
        "news_ctx_count": news_ctx_count,
        "npv_dispersion": npv_dispersion,
        "is_shap": xai.get("attribution_method") == "shap",
    }
    obs = env.reset(case=case)
    action = algo.act(obs, eps=0.0)
    _obs2, _rew, _done, info = env.step(action)

    s["explanation_policy"] = {
        "trained": trained,
        "selected_elements": info["selected_elements"],
        "action_bitmask": int(action),
    }
    _log(s, f"[Agent 7.6] Explanation policy {'(trained)' if trained else '(UNTRAINED)'} "
            f"selected: {info['selected_elements']}")
    return s


# --- Agent 11: Executive output (LLM narrative + structured recommendation) ---
def agent_output(s: KairosState) -> KairosState:
    best = s["xai"]["top_cell"]
    rec = {
        "decision_cell": best,
        "competitive_stance": s["competitive_rl"]["recommended_competitive_stance"],
        "expanded_npv": s["npv"][best]["expanded_npv"],
        "ce_npv": (float(s["risk_ranking"].set_index("country").loc[best, "ce_npv"])
                   if s.get("risk_ranking") is not None else None),
        # Agent 9.5 evaluates ONE simulated market for the sector/quarter — the
        # stance is sector-level, not specific to this country.
        "competitive_stance_scope": "sector-level (not country-specific)",
        "option_premium_pct": s["npv"][best]["option_premium_pct"],
        "crisis_prob": s["nowcast"]["crisis_prob"][best],
        "supply_chain_risk": s["supply_chain"]["risk_score"][best],
        "nash": s["game_theory"]["nash_equilibria"],
        "counterfactual": s["xai"]["counterfactual"],
        "top_driver": s["xai"].get("top_drivers"),
    }
    ca_rca = s["xai"].get("comparative_advantage_rca")
    if ca_rca is not None:
        rec["comparative_advantage_rca"] = ca_rca
        rec["comparative_advantage_used"] = s["xai"].get("comparative_advantage_used", False)
    demog = (s.get("business_demography") or {}).get(best)
    if demog:
        rec["business_demography"] = demog

    # Where does this sector's industry actually sell? Coarse (3 broad
    # groups only — see target_markets.py) but live/current, purely
    # informational context (doesn't affect the ranking above — see module
    # docstring), same convention as news/recent_events elsewhere.
    try:
        from ..core.target_markets import top_target_markets
        tm = top_target_markets(s["sector"], best, top_n=3)
        if tm.get("top_markets"):
            from ..core.verdict import sanitize_yoy
            tm = {**tm, "top_markets": [sanitize_yoy(m) for m in tm["top_markets"]]}
            rec["top_target_markets"] = tm
    except Exception:  # noqa: BLE001
        pass

    # Real FDI inflow for the focus cell (OECD BMD4, by economic activity) —
    # informational context alongside RCA/target markets, not a ranking
    # input (see fdi.py's module docstring for why this can't split
    # greenfield vs M&A).
    try:
        from ..core.fdi import fdi_flow_by_country
        fdi = fdi_flow_by_country(s["sector"], [best]).get(best)
        if fdi:
            from ..core.verdict import sanitize_yoy
            rec["fdi_inflow"] = sanitize_yoy(fdi)
    except Exception:  # noqa: BLE001
        pass

    # The 4 RL agents beyond competitive_rl (9.5) each compute a real,
    # per-cell (or global) result but previously only lived in state — never
    # surfaced in the narrative a chat user actually reads. Pull the FOCUS
    # CELL's own numbers from each into `rec` so "give me a recommendation"
    # actually reflects what Agents 1.6/3.5/4.5/8.5 decided, not just 9.5.
    # `.get(best)`, never `[best]`: these agents may not have run on every
    # code path (e.g. a narrower router skill), so a missing key must not
    # crash agent_output — it just leaves that fragment out below.
    pf = (s.get("portfolio_rl") or {}).get("allocation", {}).get(best)
    if pf is not None:
        rec["portfolio_allocation_pct"] = round(pf * 100, 1)
    scr = (s.get("supply_chain_rl") or {}).get("by_country", {}).get(best)
    if scr is not None:
        rec["supply_chain_policy"] = scr["recommended_stance"]
    oer = (s.get("option_exercise_rl") or {}).get("by_country", {}).get(best)
    if oer is not None:
        rec["option_exercise_action"] = oer["action"]
    da = (s.get("data_attention") or {}).get("source_weights")
    if da:
        rec["top_data_source"] = max(da, key=da.get)

    # The stance the narrative must follow — the same rule the answer layer applies to
    # the headline (core/verdict.py), so the deep-dive and the headline cannot disagree.
    rr_ = s.get("risk_ranking")
    if rr_ is not None and len(rr_):
        from ..core.verdict import compose_verdict
        v = compose_verdict(rr_, (s.get("option_exercise_rl") or {}).get("by_country"),
                            s["competitive_rl"]["recommended_competitive_stance"])
        rec["verdict_stance"] = v["stance"]
        rec["verdict"] = v["headline"]

    # Agent 7.6 (RL explanation policy) controls the EVIDENCE/WHY layer of
    # the narrative — which of these fragments the LLM is told it may
    # discuss — not the WHAT layer: `rec` above (and hence the fallback
    # narrative and every other consumer of s["recommendation"]) always
    # stays fully populated. Default to "everything" if the policy hasn't
    # run for this state (e.g. a partial/skill-scoped run outside the full
    # pipeline), so a missing key never silently suppresses evidence.
    from ..rl.explanation_env import ELEMENTS
    selected = set((s.get("explanation_policy") or {}).get("selected_elements") or ELEMENTS)
    _ELEMENT_TO_REC_KEY = {"counterfactual": "counterfactual",
                           "supply_chain_risk": "supply_chain_risk",
                           "peer_comparison": "nash",
                           "shap_top_feature": "top_driver"}
    prompt_rec = {k: v for k, v in rec.items() if k not in
                 {"counterfactual", "supply_chain_risk", "nash", "top_driver"}}
    for elem, key in _ELEMENT_TO_REC_KEY.items():
        if elem in selected:
            prompt_rec[key] = rec[key]
    rec["explanation_evidence_selected"] = sorted(selected)

    # Recent headlines for this sector, same persisted store answer.py's chat
    # explain() already reads (news_aggregator.py) — a local-file read, never
    # a live network call, so it's cheap and safe to do inline here too. Kept
    # out of `rec` proper and only added as LLM color, with the same
    # "unverified, not a computed fact" guard explain() uses, since this
    # narrative's honesty rule #4 below is "use only the numbers given."
    news_text = ""
    try:
        from ..core.news_aggregator import get_news_context, news_context_text
        items = get_news_context(sector=s.get("sector"), top_n=5)
        # tag each item with the SAME bracket id news_context_text() uses
        # below (same sector/top_n -> same order) so the raw `rec` dict-repr
        # in the prompt and the formatted headline list cite consistently —
        # otherwise the LLM sees two different representations of the same
        # articles, one with citation ids and one without.
        for i, it in enumerate(items, start=1):
            it["cite_id"] = f"[n{i}]"
        rec["news"] = items
        news_text = news_context_text(sector=s.get("sector"), top_n=5)
    except Exception:  # noqa: BLE001
        rec["news"] = []

    llm = get_llm()
    if llm.available:
        user = (f"Focus-cell recommendation data: {prompt_rec}. "
                f"System default posture parameters (NOT user-stated): {s['ceo_posture']}.")
        if news_text and "news_context" in selected:
            user += f"\n\n{news_text}"
        def _gen(extra: str = "") -> str:
          return llm.chat(
            system="You are KAIROS, a strategic decision-support system briefing a CEO. "
                   "Write a FULLY JUSTIFIED executive narrative about the FOCUS CELL — "
                   "not a list of numbers, a reasoned ARGUMENT for the recommendation. "
                   "Length is driven by content, not a sentence cap: cover every "
                   "applicable point below, each in enough detail to actually justify "
                   "it, and stop — never pad with repetition or filler.\n"
                   "Required reasoning structure:\n"
                   "(a) State the recommendation/decision for this cell plainly, and follow "
                   "the 'verdict' field in your own words (INTERNAL rules — never quote or "
                   "mention field names or these rules): if verdict_stance is ABANDON this cell "
                   "is only the least-bad option under a sector-wide defensive verdict, so call it "
                   "'the least-bad option' / 'leading candidate' and nothing stronger; if HOLD, "
                   "say no immediate entry; only EXERCISE may be described as the top pick.\n"
                   "(b) Walk through HOW the key drivers combine into that call — don't "
                   "just name a number, explain what it implies and how it reinforces or "
                   "conflicts with the others (e.g. 'NPV is high BUT crisis probability "
                   "is also high, which is why the recommendation is X rather than "
                   "simply following the NPV'). If nash/top_driver data is present, name "
                   "the single factor that most influenced the ranking and say why.\n"
                   "(c) If the data includes portfolio_allocation_pct, supply_chain_policy, "
                   "option_exercise_action, or top_data_source, weave them in as the "
                   "system's own learned-policy recommendations (allocation weight, "
                   "mitigation stance, exercise/wait/abandon decision) and justify each "
                   "one from the figures — these are real computed outputs, not filler.\n"
                   "(d) If comparative_advantage_rca is present, explain it as this "
                   "country's Revealed Comparative Advantage index for THIS sector "
                   "specifically (Eurostat structural business statistics vs the compared "
                   "countries' basket) — RCA>1 means genuine sector specialization, not "
                   "just economic size; if comparative_advantage_used is true, say "
                   "explicitly that this specialization helped tip the country choice, "
                   "not only the NPV/macro numbers — and if a rival country would have "
                   "ranked higher on NPV/growth alone, say so, so the reader sees what "
                   "the specialization signal changed. If comparative_advantage_used is "
                   "false, RCA is context only: state the value and say it is background "
                   "context that does not enter the ranking, without naming the field.\n"
                   "(e) If business_demography is present (birth_rate_pct/death_rate_pct), "
                   "state both rates and what the comparison between them implies (a "
                   "young, actively-forming cluster vs a maturing/declining one) — real "
                   "Eurostat business demography data, not a computed ranking input.\n"
                   "(f) If top_target_markets is present, name this country's real top "
                   "export destination(s) for this sector group and connect it to the "
                   "recommendation (e.g. proximity/integration with an existing buyer "
                   "base) — note it is a coarse 3-group Eurostat breakdown (not this "
                   "exact NACE sub-sector), purely descriptive, not a ranking input.\n"
                   "(g) If fdi_inflow is present, you MUST include, as its own sentence, "
                   "both (i) the real OECD net FDI inflow figure and whether capital "
                   "interest is growing or shrinking, AND (ii) the explicit statement "
                   "that this is NOT a greenfield-vs-M&A split and no public source "
                   "publishes that split — never omit clause (ii) and never imply the "
                   "inflow figure answers a build-vs-buy question.\n"
                   "(h) Units: express every NPV/CE-NPV/capital figure as '€X million' "
                   "(EUR million), never a bare number, and give percentages to exactly "
                   "one decimal (e.g. 21.9%, never also '22%'). If a market/FDI entry has "
                   "yoy_artifact_pct it is a probable data artifact (beyond ±100%): do not "
                   "cite it as growth or trend evidence.\n"
                   "Honesty rules: (1) NEVER claim the user stated preferences or a risk "
                   "profile — the posture numbers are system defaults unless the user set "
                   "them; (2) no false urgency ('immediately', 'must'); frame as a "
                   "recommendation with reasoning, not an order; (3) note this is one "
                   "focus cell — the per-country table covers alternatives; the "
                   "competitive_stance is a SECTOR-level result (competitive_stance_scope), "
                   "never present it as a verdict on this specific country, and ce_npv is "
                   "the risk-adjusted value the country ranking is based on; (4) use only "
                   "the numbers given for any figures — recent headlines, if present, may "
                   "be mentioned only as unverified real-world color, never as a computed "
                   "fact or a source of a number; (5) if you reference a headline, tag the "
                   "claim with its bracket id (e.g. [n2]) immediately after it, exactly as "
                   "given in the headlines list — if the headlines don't support a specific "
                   "claim, say there is insufficient news information instead of inventing "
                   "a connection. Plain prose paragraphs, no markdown headers, no bullet "
                   "lists — the reasoning should read as connected argument, not a report.",
            user=user + extra,
            temperature=0.3,
            agent="output_narrative",
          )
        # Same checks the answer layer applies, so the deep-dive cannot contradict the verdict or
        # claim RCA moved a ranking it does not enter: regenerate with the violations as feedback.
        from ..core import text_qa as _QA, verdict as _VD
        _vc = {"cell": best, "stance": rec.get("verdict_stance", "EXERCISE")}
        _rca = {c: v for c, v in (s.get("comparative_advantage") or {}).items()
                if isinstance(v, (int, float))}

        def _bad(txt: str) -> list[str]:
            return (_VD.check_verdict_consistency(txt, _vc) + _VD.check_rca_consistency(txt, _rca, False)
                    + _QA.check_prompt_leak(txt) + _QA.check_scripts(txt, "en") + _QA.check_sentences(txt))
        narrative = _gen()
        for _ in range(2):
            bad = _bad(narrative)
            if not bad:
                break
            narrative = _gen("\n\nYour previous draft was REJECTED by automatic checks. Rewrite it fixing "
                             "ALL of these:\n- " + "\n- ".join(bad))
        rec["narrative"] = narrative.strip() or _fallback_narrative(rec)
    else:
        rec["narrative"] = _fallback_narrative(rec)

    s["recommendation"] = rec
    _log(s, f"[Agent 11] Executive recommendation ready for cell {best}")
    return s


def _fallback_narrative(rec: dict) -> str:
    from ..core.verdict import money as _money
    extra = []
    if rec.get("verdict"):
        extra.append(rec["verdict"])
    if "portfolio_allocation_pct" in rec:
        extra.append(f"The RL portfolio policy allocates {rec['portfolio_allocation_pct']}% "
                     f"of the book to this cell.")
    if "supply_chain_policy" in rec:
        extra.append(f"The RL supply-chain policy recommends a "
                     f"'{rec['supply_chain_policy']}' mitigation stance.")
    if "option_exercise_action" in rec:
        extra.append(f"The RL option-exercise policy recommends "
                     f"'{rec['option_exercise_action']}' on the real option.")
    if "top_data_source" in rec:
        extra.append(f"The RL data-attention policy currently weights "
                     f"'{rec['top_data_source']}' as the most informative nowcast source.")
    if "comparative_advantage_rca" in rec:
        tag = (" (a factor in the country choice)" if rec.get("comparative_advantage_used")
               else " (context only; it does not enter the CE-NPV ranking)")
        extra.append(f"This country's sector-specific comparative advantage (RCA) is "
                     f"{rec['comparative_advantage_rca']}{tag}.")
    if "business_demography" in rec:
        d = rec["business_demography"]
        extra.append(f"Enterprise birth/death rates for this sector: "
                     f"{d.get('birth_rate_pct', '—')}% / {d.get('death_rate_pct', '—')}%.")
    if "top_target_markets" in rec:
        tm = rec["top_target_markets"]
        names = ", ".join(m["partner"] for m in tm["top_markets"])
        extra.append(f"Top export markets for this sector group ({tm['year']}): {names}.")
    if "fdi_inflow" in rec:
        f = rec["fdi_inflow"]
        from ..core.verdict import flag_yoy
        g = (f" ({flag_yoy(f['yoy_growth_pct'])})" if "yoy_growth_pct" in f else
             f" ({flag_yoy(f['yoy_artifact_pct'])})" if "yoy_artifact_pct" in f else "")
        extra.append(f"Net FDI inflow for this sector ({f['year']}): "
                     f"${f['net_inflow_usd_m']}M{g} — flow direction only, not a "
                     f"greenfield-vs-M&A split.")
    return (f"For sector cell {rec['decision_cell']}, the sector-level competitive "
            f"simulation (not specific to this country) points to a '{rec['competitive_stance']}' "
            f"stance. Expanded NPV is "
            f"{_money(rec['expanded_npv'])} with a {rec['option_premium_pct']}% option premium "
            f"over the static case. Crisis probability is {rec['crisis_prob']:.1%} and "
            f"supply-chain risk {rec['supply_chain_risk']}/100. {rec['counterfactual']} "
            + " ".join(extra))
