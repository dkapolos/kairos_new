"""KAIROS command-line entrypoint.

Usage:
    python -m kairos.run orchestrate --sector M --quarter 2022Q1
    python -m kairos.run train-maddpg --episodes 300
    python -m kairos.run train-lstm --sector M
    python -m kairos.run full --sector M --quarter 2022Q1
"""
from __future__ import annotations
import argparse
import json

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .core.config import CFG
from .core.graph import run_orchestration
from .core.state import current_quarter
from .rl.train import train_maddpg
from .validation import run_validation

console = Console()


def _print_recommendation(state):
    rec = state.get("recommendation", {})
    console.print(Panel.fit("[bold cyan]KAIROS — Executive Recommendation[/]"))
    t = Table(show_header=False)
    for k in ["decision_cell", "competitive_stance", "expanded_npv",
              "option_premium_pct", "crisis_prob", "supply_chain_risk"]:
        if k in rec:
            t.add_row(k, str(rec[k]))
    console.print(t)
    if rec.get("narrative"):
        console.print(Panel(rec["narrative"], title="Narrative", border_style="cyan"))
    # write json
    out = CFG.out_dir / f"recommendation_{state['sector']}_{state['quarter']}.json"
    out.write_text(json.dumps({k: v for k, v in rec.items()}, indent=2, default=str))
    console.print(f"[green]Saved → {out}[/]")
    # trace
    console.print("\n[dim]--- agent trace ---[/]")
    for line in state.get("log", []):
        console.print(f"[dim]{line}[/]")


def cmd_orchestrate(args):
    state = run_orchestration(args.sector, args.quarter)
    _print_recommendation(state)


def cmd_train(args):
    train_maddpg(episodes=args.episodes, n_agents=args.agents)


def cmd_train_attention(args):
    from .rl.train_attention import train_sac_attention
    train_sac_attention(episodes=args.episodes, sector=args.sector)


def cmd_train_supply_chain_rl(args):
    from .rl.train_supply_chain import train_sac_supply_chain
    train_sac_supply_chain(episodes=args.episodes)


def cmd_train_portfolio(args):
    from .rl.train_portfolio import train_ppo_portfolio
    train_ppo_portfolio(episodes=args.episodes)


def cmd_train_explanation(args):
    from .rl.train_explanation import train_dqn_explanation
    train_dqn_explanation(episodes=args.episodes)


def cmd_train_option_exercise(args):
    from .rl.train_option_exercise import train_dqn_option_exercise
    train_dqn_option_exercise(episodes=args.episodes)


def cmd_train_lstm(args):
    from .core.lstm_forecaster import train_lstm_forecaster
    from .data.loader import NACE_SECTORS
    sectors = list(NACE_SECTORS.keys()) if args.sector == "all" else [args.sector]
    for sec in sectors:
        try:
            out = train_lstm_forecaster(sec)
            m = out["meta"]
            console.print(f"[green]sector {sec}:[/] {m['epochs_trained']} epochs, "
                          f"val RMSE={m['val_rmse']}, val MAE={m['val_mae']} "
                          f"→ {CFG.out_dir / f'lstm_forecaster_{sec}.pt'}")
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]sector {sec}: skipped ({e})[/]")


def cmd_full(args):
    console.print("[bold]Step 1/2 — training all RL modules[/]")
    train_maddpg(episodes=args.episodes, n_agents=args.agents)
    from .rl.train_attention import train_sac_attention
    from .rl.train_supply_chain import train_sac_supply_chain
    from .rl.train_portfolio import train_ppo_portfolio
    from .rl.train_explanation import train_dqn_explanation
    from .rl.train_option_exercise import train_dqn_option_exercise
    train_sac_attention(episodes=args.episodes, sector=args.sector)
    train_sac_supply_chain(episodes=args.episodes)
    train_ppo_portfolio(episodes=args.episodes)
    train_dqn_explanation(episodes=args.episodes)
    train_dqn_option_exercise(episodes=args.episodes)
    console.print("\n[bold]Step 2/2 — running orchestration with trained policies[/]")
    state = run_orchestration(args.sector, args.quarter)
    _print_recommendation(state)


def cmd_validate(args):
    import json
    summary = run_validation(args.sector)
    out = CFG.out_dir / "crisis_validation.json"
    out.write_text(json.dumps(summary, indent=2))
    console.print(f"[green]Saved → {out}[/]")


def cmd_dashboard(args):
    from .dashboard.export_html import export_html
    p = export_html(args.sector, args.quarter)
    console.print(f"[green]Dashboard written → {p}[/]  (open in a browser)")


def cmd_chat(args):
    from .core.router import answer as route_answer
    from .core.answer import summarize
    res = route_answer(args.question, args.sector, args.quarter)
    summ = summarize(res)
    console.print(Panel.fit(f"[bold cyan]{res['skill_title']}[/]  "
                            f"[dim](router: {res['router_source']})[/]"))
    console.print(f"[dim]why:[/] {res['rationale']}")
    console.print(f"[dim]agents:[/] {' -> '.join(res['agents_run'])}\n")
    console.print(summ["text"])
    if summ["table"] is not None:
        console.print(summ["table"].to_string(index=False))


def cmd_nowcast(args):
    import os, json
    from .core.nowcasting import nowcast, SECTOR_DATASETS
    live = os.getenv("KAIROS_NOWCAST_LIVE", "0") == "1"
    sectors = args.sectors.split(",") if args.sectors else list(SECTOR_DATASETS.keys())
    t = Table(title=f"Nowcast by sector (live={live})")
    for col in ["Sector", "Dataset", "Crisis prob", "Activity", "Alert", "Sources"]:
        t.add_column(col)
    results = {}
    for sec in sectors:
        r = nowcast(live=live, sector=sec)
        results[sec] = r
        t.add_row(sec, SECTOR_DATASETS.get(sec, ("?",))[0],
                  str(r["crisis_probability"]), str(r["activity_index"]),
                  "\u26a0\ufe0f" if r["alert"] else "-", ",".join(r["sources"]))
    console.print(t)
    out = CFG.out_dir / "nowcast_by_sector.json"
    out.write_text(json.dumps(results, indent=2))
    console.print(f"[green]Saved \u2192 {out}[/]")


def cmd_cross(args):
    import json
    from .core.cross_sector import cross_sector_analysis
    secs = [x.strip().upper() for x in args.sectors.split(",")]
    r = cross_sector_analysis(secs, target=args.target or secs[0])
    console.print(Panel.fit(f"[bold cyan]Cross-sector: {', '.join(secs)}[/]"))
    import pandas as pd
    console.print("[bold]Correlation (lnVA):[/]")
    console.print(pd.DataFrame(r["correlation"]["matrix"]).T.to_string())
    console.print(f"\n[bold]Spillover -> {r['spillover'].get('target')}[/] "
                  f"(R2={r['spillover'].get('overall',{}).get('r2')}):")
    console.print(r["spillover"].get("overall", {}).get("betas", {}))
    console.print("\n[bold]Granger (significant):[/]")
    for g in r["granger"]:
        if g["significant"]:
            console.print(f"  {g['cause']} -> {g['effect']}  p={g['p_value']}")
    out = CFG.out_dir / f"cross_sector_{'_'.join(secs)}.json"
    out.write_text(json.dumps(r, indent=2))
    console.print(f"[green]Saved -> {out}[/]")


def cmd_robustness(args):
    import json
    from .core.advanced_econ import robustness_suite
    r = robustness_suite(args.sector, args.country)
    console.print(Panel.fit(f"[bold cyan]Robustness suite: sector {args.sector}[/]  "
                            f"[dim](time-series country: {r['country_for_timeseries']})[/]"))
    fm = r["fmols"]; console.print(f"[bold]FMOLS[/] betas={fm.get('betas')} (OLS={fm.get('betas_ols')}) R2={fm.get('r2')}")
    ve = r["vecm"]; console.print(f"[bold]VECM[/] rank={ve.get('coint_rank')} coint_vec={ve.get('cointegration_vector')} alpha={ve.get('alpha_adjustment')}")
    gm = r["gmm"]; console.print(f"[bold]GMM (Arellano-Bond)[/] rho={gm.get('persistence_rho')} params={gm.get('params')}")
    ha = r["hansen"]; console.print(f"[bold]Hansen threshold[/] gamma*={ha.get('gamma_star')} low={ha.get('regime_low_slope')} high={ha.get('regime_high_slope')} F={ha.get('f_stat')}")
    out = CFG.out_dir / f"robustness_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved -> {out}[/]")


def cmd_dgp_benchmark(args):
    import json
    from .core.dgp_select import benchmark
    r = benchmark(samples_per_dgp=args.samples, selector=args.selector)
    console.print(Panel.fit(f"[bold cyan]MC-1 DGP selection accuracy[/]  "
                            f"[dim]({args.selector}, {r['total_samples']} samples)[/]"))
    console.print(f"[bold]Overall accuracy: {r['overall_accuracy']}[/]\n")
    from rich.table import Table as _T
    t = _T(title="Per-class accuracy")
    t.add_column("DGP family"); t.add_column("accuracy")
    for k, v in r["per_class_accuracy"].items():
        t.add_row(k, str(v))
    console.print(t)
    out = CFG.out_dir / f"dgp_benchmark_{args.selector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved -> {out}[/]")


def cmd_backtest_nowcast(args):
    import os, json
    from .core.nowcasting import backtest_lead_time
    live = os.getenv("KAIROS_NOWCAST_LIVE", "0") == "1"
    thr = None if args.threshold < 0 else args.threshold
    r = backtest_lead_time(live=live, sector=args.sector, threshold=thr,
                           calibrate_pct=args.calibrate_pct,
                           persistence=args.persistence)
    console.print(Panel.fit(f"[bold cyan]Nowcast lead-time backtest: sector {args.sector}[/]  "
                            f"[dim]({', '.join(r['sources'])})[/]"))
    console.print(f"[dim]{r['caveat']}[/]")
    console.print(f"data: {r['data_start']} → {r['data_end']}  ({r['n_months']} months)")
    console.print(f"threshold: {r['threshold']} ({r['threshold_mode']}, "
                  f"{int(r['calibrate_pct']*100)}th pct) · persistence: "
                  f"{r['persistence_months']} consecutive months\n")
    from rich.table import Table as _T
    t = _T(title="Per-crisis early warning")
    for col in ["Crisis", "In sample", "Detected", "Lead (mo)", "First alert"]:
        t.add_column(col)
    for c in r["per_crisis"]:
        t.add_row(c["crisis"], "yes" if c.get("in_sample") else "no",
                  ("✓" if c.get("detected") else "✗") if c.get("in_sample") else "—",
                  str(c.get("lead_months") if c.get("lead_months") is not None else "—"),
                  str(c.get("first_alert", "—")))
    console.print(t)
    console.print(f"\n[bold]Detection rate:[/] {r['detection_rate']}  "
                  f"[bold]Avg lead:[/] {r['avg_lead_months']} mo  "
                  f"[bold]False-positive rate:[/] {r['false_positive_rate']}")
    out = CFG.out_dir / f"nowcast_backtest_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_diagnose(args):
    import os, json
    from .core.nowcasting import diagnose_signal
    live = os.getenv("KAIROS_NOWCAST_LIVE", "0") == "1"
    r = diagnose_signal(live=live, sector=args.sector)
    console.print(Panel.fit(f"[bold cyan]Signal diagnostic: sector {args.sector}[/]  "
                            f"[dim]({', '.join(r['sources'])})[/]"))
    console.print(f"data: {r['data_start']} → {r['data_end']} ({r['n_months']} months)")
    console.print(f"calm baseline prob: {r['calm_mean_prob']}  ·  "
                  f"pre-crisis prob: {r['pre_crisis_mean_prob']}  ·  "
                  f"separation: {r['separation_sd']} SD\n")
    from rich.table import Table as _T
    t = _T(title="Crisis probability around each crisis")
    for col in ["Crisis", "In sample", "Mean 6mo before", "Max before", "Mean after", "Peak month"]:
        t.add_column(col)
    for c in r["per_crisis"]:
        if c.get("in_sample"):
            t.add_row(c["crisis"], "yes", str(c["mean_prob_6mo_before"]),
                      str(c["max_prob_6mo_before"]), str(c.get("mean_prob_after")),
                      str(c.get("peak_month_before")))
        else:
            t.add_row(c["crisis"], "no", "—", "—", "—", "—")
    console.print(t)
    color = ("green" if "present" in r["verdict"] else
             "yellow" if "weak" in r["verdict"] else "red")
    console.print(f"\n[bold {color}]Verdict: {r['verdict']}[/]")
    out = CFG.out_dir / f"signal_diagnostic_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_diagnose_leading(args):
    import json
    from .core.leading_diagnostic import diagnose_leading
    r = diagnose_leading(country_oecd=args.country, geo_eurostat=args.geo,
                        news_sector=args.news_sector)
    console.print(Panel.fit("[bold cyan]Leading-indicator diagnostic[/]  "
                            "[dim](which signals actually lead crises?)[/]"))
    from rich.table import Table as _T
    t = _T(title="Leading indicators vs known crises")
    for col in ["Indicator", "Usable", "Calm", "Pre-crisis", "Separation", "Verdict"]:
        t.add_column(col)
    for ind in r["results"]:
        if ind.get("usable"):
            t.add_row(ind["indicator"], "yes", str(ind["calm_mean"]),
                      str(ind["pre_crisis_mean"]), str(ind["separation_sd"]),
                      ind["verdict"])
        else:
            t.add_row(ind["indicator"], "no", "—", "—", "—",
                      ind.get("note", "unavailable"))
    console.print(t)
    console.print(f"\n[bold]{r['summary']}[/]")
    if r["best_indicator"]:
        console.print(f"Best: [green]{r['best_indicator']}[/] "
                      f"(separation {r['best_separation']} SD)")
    out = CFG.out_dir / "leading_diagnostic.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_resilience(args):
    import json
    from .core.resilience import resilience_ranking, voc_explains_resilience, walk_forward_resilience
    rank = resilience_ranking(args.sector, top=args.top)
    voc = voc_explains_resilience(args.sector)
    console.print(Panel.fit(f"[bold cyan]Institutional resilience: sector {args.sector}[/]  "
                            f"[dim]({rank['n_cells']} cells, 3 historical crises)[/]"))
    from rich.table import Table as _T
    t = _T(title="Most resilient sector-country cells")
    for col in ["Country", "VoC", "Resilience", "Mean drawdown"]:
        t.add_column(col)
    for c in rank["most_resilient"]:
        t.add_row(c["country"], c["voc"], str(c["resilience_score"]),
                  f"{c['mean_drawdown']:.1%}")
    console.print(t)
    tl = _T(title="Least resilient")
    for col in ["Country", "VoC", "Resilience", "Mean drawdown"]:
        tl.add_column(col)
    for c in rank["least_resilient"]:
        tl.add_row(c["country"], c["voc"], str(c["resilience_score"]),
                   f"{c['mean_drawdown']:.1%}")
    console.print(tl)
    vm = voc.get("voc_means", {})
    console.print("\n[bold]Resilience by VoC type:[/] " +
                  ", ".join(f"{k}={v['mean']}" for k, v in vm.items()))
    reg = voc.get("regression", {})
    if reg.get("r2") is not None:
        console.print(f"[bold]Institutions explain R²={reg['r2']}[/] of cross-cell variation "
                      f"(n={reg.get('n')}).")
    console.print(f"\n[italic]{voc['interpretation']}[/]")
    # walk-forward (out-of-sample) validation — the honest test
    wf = walk_forward_resilience(args.sector)
    console.print(f"\n[bold]Walk-forward (out-of-sample) validation:[/]")
    for fold in wf["folds"]:
        console.print(f"  held-out {fold['held_out_crisis']}: Spearman ρ="
                      f"{fold['spearman_rho']} (p={fold['p_value']}, "
                      f"trained on {', '.join(fold['trained_on'])})")
    color = ("green" if "generalizes" in wf["verdict"] and "not" not in wf["verdict"]
             else "yellow" if "weak" in wf["verdict"] else "red")
    console.print(f"  Mean ρ={wf['mean_spearman_rho']} → [{color}]{wf['verdict']}[/]")
    console.print(f"  [dim]{wf['caveat']}[/]")

    out = CFG.out_dir / f"resilience_{args.sector}.json"
    out.write_text(json.dumps({"ranking": rank, "voc": voc}, indent=2, default=str))
    console.print(f"[green]Saved → {out}[/]")


def cmd_resilience_dashboard(args):
    from .dashboard.resilience_dashboard import export_resilience_html
    out = export_resilience_html(args.sector)
    console.print(f"[green]Resilience dashboard → {out}[/]  (open in a browser)")


def cmd_bootstrap_mcs(args):
    import json
    from .core.bootstrap_mcs import bootstrap_resilience_ci, mcs_forecast_methods
    ci = bootstrap_resilience_ci(args.sector, n_boot=args.n_boot)
    console.print(Panel.fit(f"[bold cyan]MC-3: Bootstrap CI + Model Confidence Set — sector {args.sector}[/]"))
    from rich.table import Table as _T
    t = _T(title="Resilience by VoC — 95% block-bootstrap CI")
    for col in ["VoC", "Mean", "95% CI", "n"]:
        t.add_column(col)
    for voc, v in ci["by_voc"].items():
        t.add_row(voc, str(v["mean"]), f"[{v['ci_low']}, {v['ci_high']}]", str(v["n_cells"]))
    console.print(t)
    console.print(f"[dim]{ci['interpretation']}[/]\n")
    mcs = mcs_forecast_methods(args.sector, n_boot=args.n_boot)
    if "error" not in mcs:
        t2 = _T(title="Model Confidence Set — forecast methods")
        for col in ["Method", "Mean loss", "In MCS?"]:
            t2.add_column(col)
        for meth, loss in mcs["mean_losses"].items():
            t2.add_row(meth, str(loss), "✓" if meth in mcs["mcs_models"] else "✗")
        console.print(t2)
        console.print(f"[dim]{mcs['interpretation']}[/]")
    out = CFG.out_dir / f"mc3_bootstrap_mcs_{args.sector}.json"
    out.write_text(json.dumps({"bootstrap_ci": ci, "mcs": mcs}, indent=2))
    console.print(f"[green]Saved → {out}[/]")


def cmd_quarterly(args):
    import os, json
    from .core.quarterly_resilience import quarterly_voc_test
    if os.getenv("KAIROS_NOWCAST_LIVE", "0") != "1":
        console.print("[yellow]Set KAIROS_NOWCAST_LIVE=1 — this needs live Eurostat quarterly data.[/]")
    r = quarterly_voc_test(args.sector)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(Panel.fit(f"[bold cyan]Quarterly resilience: sector {args.sector}[/]  "
                            f"[dim]({r['n_cells']} cells × {r['n_crises']} crises = "
                            f"{r['n_observations']} obs)[/]"))
    console.print(f"Crises: {', '.join(r['crises'])}")
    console.print(f"Resilience by VoC: " +
                  "  ".join(f"{k}={v}" for k, v in r["resilience_by_voc"].items()))
    console.print(f"\n[bold]Institutions explain R²={r['r2']}[/] "
                  f"(95% CI [{r['r2_ci_low']}, {r['r2_ci_high']}], "
                  f"{'REAL' if (r['r2_ci_low'] or 0) > 0.02 else 'borderline'})")
    out = CFG.out_dir / f"quarterly_resilience_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_governance(args):
    import os, json
    from .core.governance_resilience import governance_resilience
    if os.getenv("KAIROS_NOWCAST_LIVE", "0") != "1":
        console.print("[yellow]Set KAIROS_NOWCAST_LIVE=1 — needs live Eurostat + World Bank WGI.[/]")
    r = governance_resilience(args.sector, year=args.year)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(Panel.fit(f"[bold cyan]Governance vs resilience: sector {args.sector}[/]  "
                            f"[dim]({r['n_cells']} cells, WGI {r['year']})[/]"))
    console.print(f"R² (all 6 WGI indicators): [bold]{r['r2_all_six']}[/]")
    console.print(f"R² (governance-quality index PC1): [bold]{r['r2_governance_index']}[/] "
                  f"95% CI [{r['r2_pc_ci_low']}, {r['r2_pc_ci_high']}]")
    console.print(f"Direction: [bold]{r['direction']}[/] (corr {r['governance_index_corr']})")
    out = CFG.out_dir / f"governance_resilience_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_recovery(args):
    import os, json
    from .core.quarterly_resilience import recovery_voc_test
    if os.getenv("KAIROS_NOWCAST_LIVE", "0") != "1":
        console.print("[yellow]Set KAIROS_NOWCAST_LIVE=1 — needs live Eurostat quarterly data.[/]")
    r = recovery_voc_test(args.sector)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(Panel.fit(f"[bold cyan]Recovery speed: sector {args.sector}[/]  "
                            f"[dim]({r['n_cells']} cells, {r['n_observations']} obs, "
                            f"{r['censored_share']*100:.0f}% censored)[/]"))
    console.print(f"Theory predicts: [dim]{r['theory_prediction']}[/]")
    console.print("Mean recovery (quarters): " +
                  "  ".join(f"{k}={v}" for k, v in r["mean_recovery_quarters_by_voc"].items()))
    console.print(f"[bold]VoC explains R²={r['r2']}[/] "
                  f"(95% CI [{r['r2_ci_low']}, {r['r2_ci_high']}])")
    if args.governance:
        from .core.governance_resilience import governance_recovery
        g = governance_recovery(args.sector)
        if "error" not in g:
            console.print(f"WGI governance index: R²={g['r2_governance_index']} "
                          f"CI [{g['r2_ci_low']}, {g['r2_ci_high']}] — {g['direction']}")
        else:
            console.print(f"[yellow]governance: {g['error']}[/]")
        r["governance"] = g
    out = CFG.out_dir / f"recovery_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_sectors(args):
    from .data.loader import available_sectors, NACE_SECTORS
    from .core.quarterly_resilience import NACE_A10
    av = available_sectors()
    from rich.table import Table as _T
    t = _T(title="Sectors available in your data")
    for c in ["NACE", "Name", "Annual (KLEMS)", "Quarterly (Eurostat)"]:
        t.add_column(c)
    for code, name in NACE_SECTORS.items():
        t.add_row(code, name,
                  "yes" if code in av["top_level"] else "—",
                  NACE_A10.get(code, "—"))
    console.print(t)
    if av["sub_sectors"]:
        console.print(f"[dim]Sub-sectors also available (annual): "
                      f"{', '.join(av['sub_sectors'][:20])}"
                      f"{' …' if len(av['sub_sectors'])>20 else ''}[/]")


def cmd_mc2(args):
    import json
    from .core.mc2_backtest import mc2_crisis_backtest
    console.print(Panel.fit(f"[bold cyan]MC-2: adaptive Monte Carlo crisis backtest — sector {args.sector}[/]"))
    r = mc2_crisis_backtest(args.sector, tol=args.tol, max_sims=args.max_sims)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(f"Simulations: [bold]{r['n_sims']}[/]  "
                  f"(converged: {r['converged']}, tol {r['tolerance']})")
    from rich.table import Table as _T
    t = _T(title="Backtest metric distributions")
    for c in ["Metric", "Mean", "SD", "5%", "95%"]:
        t.add_column(c)
    for k, v in r["metrics"].items():
        t.add_row(k, str(v["mean"]), str(v["sd"]), str(v["q05"]), str(v["q95"]))
    console.print(t)
    console.print(r["interpretation"])
    out = CFG.out_dir / f"mc2_backtest_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_convergence(args):
    import os, json
    from .core.convergence import convergence_test
    if os.getenv("KAIROS_NOWCAST_LIVE", "0") != "1":
        console.print("[yellow]Set KAIROS_NOWCAST_LIVE=1 — needs Eurostat + World Bank.[/]")
    r = convergence_test(args.sector, base_year=args.base_year)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(Panel.fit(f"[bold cyan]Convergence vs institutions: sector {args.sector}[/]  "
                            f"[dim]({r['n_cells']} cells, GDP/capita {r['base_year']})[/]"))
    console.print(f"R² log GDP/capita alone: [bold]{r['r2_gdp']}[/] "
                  f"(95% CI [{r['r2_gdp_ci_low']}, {r['r2_gdp_ci_high']}])")
    console.print(f"R² VoC alone: {r['r2_voc']}   R² both: {r['r2_both']}   "
                  f"VoC adds beyond GDP: [bold]{r['delta_r2_voc_beyond_gdp']}[/]")
    console.print(f"Direction: {r['direction']}")
    console.print(f"[bold]Verdict: {r['verdict']}[/]")
    out = CFG.out_dir / f"convergence_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_analyze(args):
    import json
    from .core.var_analysis import analyze_variables
    variables = [v.strip() for v in args.vars.split(",") if v.strip()]
    r = analyze_variables(variables, sector=args.sector)
    if "error" in r and "available" in r:
        console.print("[yellow]Specify --vars. Available:[/]")
        for grp, vs in r["available"].items():
            console.print(f"  [bold]{grp}[/]: {', '.join(vs)}")
        return
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(Panel.fit(f"[bold cyan]Variable analysis — sector {args.sector}: "
                            f"{', '.join(variables)}[/]"))
    console.print_json(json.dumps({k: v for k, v in r.items() if k != "profiles"},
                                  ensure_ascii=False))
    out = CFG.out_dir / f"analysis_{'_'.join(variables)}_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    console.print(f"[green]Saved → {out}[/]")


def cmd_rl_eval(args):
    import json
    from .rl.evaluate import rl_evaluation
    console.print(Panel.fit("[bold cyan]RL evaluation: MADDPG vs baselines (paired seeds)[/]"))
    r = rl_evaluation(episodes=args.episodes)
    from rich.table import Table as _T
    t = _T(title=f"Mean episode return ({r['episodes']} paired episodes)")
    for c in ["Policy", "Mean", "SE"]:
        t.add_column(c)
    for k, v in r["returns"].items():
        t.add_row(k, str(v["mean"]), str(v["se"]))
    console.print(t)
    if r["learning_curve"]:
        lc = r["learning_curve"]
        console.print(f"Learning curve: first20={lc['first20_mean']} → "
                      f"last20={lc['last20_mean']} (gain {lc['training_gain']})")
    console.print(f"[bold]{r['verdict']}[/]")
    out = CFG.out_dir / "rl_evaluation.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_data_sources(args):
    from .core.data_registry import SOURCES
    from rich.table import Table as _T
    t = _T(title="KAIROS data sources — what feeds every answer")
    for c in ["Source", "Provider", "Feeds", "Frequency"]:
        t.add_column(c, overflow="fold")
    for x in SOURCES:
        t.add_row(x["name"], x["provider"], x["feeds"], x["frequency"])
    console.print(t)


def cmd_pilot_kit(args):
    import shutil
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "docs" / "pilot"
    dst = CFG.out_dir / "pilot_kit"
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.glob("*"):
        shutil.copy2(p, dst / p.name)
    console.print(f"[green]Pilot kit exported → {dst}[/]")
    console.print("Contents: KAIROS_onepager.html (print to PDF), "
                  "DEMO_SCRIPT.md, FEEDBACK_FORM.md")


def cmd_source_diag(args):
    import os, json
    from .core.source_diagnostic import source_contribution
    if os.getenv("KAIROS_NOWCAST_LIVE", "0") != "1":
        console.print("[yellow]Set KAIROS_NOWCAST_LIVE=1 — needs the live source panel.[/]")
    r = source_contribution(args.sector)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    from rich.table import Table as _T
    t = _T(title=f"Nowcast source contribution — sector {args.sector}")
    for c in ["Source", "Coverage", "Corr w/ factor", "Redundancy", "Unique var", "Verdict"]:
        t.add_column(c, overflow="fold")
    for x in r["table"]:
        t.add_row(x["source"], str(x["coverage"]), str(x["corr_with_factor"]),
                  str(x["redundancy"]), str(x["unique_variance"]), x["verdict"])
    console.print(t)
    console.print(r["interpretation"])
    out = CFG.out_dir / f"source_contribution_{args.sector}.json"
    out.write_text(json.dumps(r, indent=2)); console.print(f"[green]Saved → {out}[/]")


def cmd_showcase(args):
    from .core.showcase import run_showcase
    console.print(Panel.fit(f"[bold cyan]KAIROS showcase — full framework on sector {args.sector}[/]"))
    r = run_showcase(args.sector, live=not args.offline)
    from rich.table import Table as _T
    t = _T(title="Capabilities exercised")
    t.add_column("Block"); t.add_column("Status")
    for name, b in r["blocks"].items():
        t.add_row(name, "[green]ok[/]" if b["ok"] else f"[red]skip[/] ({b.get('error','')[:40]})")
    console.print(t)
    sm = r["summary"]
    console.print(f"[bold]{sm['blocks_ok']}/{sm['blocks_run']} capabilities ran[/] "
                  f"({sm['blocks_failed']} skipped — usually a live fetch).")
    console.print(f"[green]Full results → {r['saved']}[/]")


def cmd_twin(args):
    """Digital twin: sync / show / history / diff / simulate."""
    import json
    from .core import twin as TW
    from .core.live_context import set_live

    sec, act = args.sector, args.action

    if act == "sync":
        set_live(bool(args.live))
        t = TW.sync(sec, args.quarter, live=bool(args.live))
        console.print(Panel.fit(f"[bold cyan]Twin synced[/] {sec} · {t.quarter}"))
        console.print(t.summary_text())
        console.print(f"[dim]{TW.twin_path(sec, t.quarter)}[/]")
        return

    if act == "show":
        t = TW.load(sec, args.quarter)
        if t is None:
            console.print(f"[yellow]No stored twin for {sec}"
                          + (f" {args.quarter}" if args.quarter else "")
                          + " — run 'twin sync' first.[/]")
            return
        console.print(Panel.fit(f"[bold cyan]Digital twin[/] {sec} · {t.quarter} · "
                                f"{t.snapshot_id}"))
        console.print(t.summary_text())
        tb = Table(title="Cell state")
        for col in ["Country", "VoC", "Crisis prob", "Growth", "Supply risk"]:
            tb.add_column(col)
        for c, v in sorted(t.cells.items(),
                           key=lambda kv: -(kv[1].get("crisis_prob") or 0)):
            tb.add_row(c, str(v.get("voc")), str(v.get("crisis_prob")),
                       str(v.get("nowcast_growth")), str(v.get("supply_risk")))
        console.print(tb)
        console.print(f"[dim]provenance: {json.dumps(t.provenance)}[/]")
        return

    if act == "history":
        h = TW.history(sec)
        if not h:
            console.print(f"[yellow]No twin history for {sec} yet.[/]")
            return
        tb = Table(title=f"Twin vintages — {sec}")
        for col in ["Vintage (UTC)", "Quarter", "Snapshot", "Changed",
                    "Macro CP", "Alerts", "Live", "Code"]:
            tb.add_column(col)
        for e in h:
            tb.add_row(e.get("vintage", ""), e.get("quarter", ""),
                       e.get("snapshot_id", ""), "yes" if e.get("changed") else "-",
                       str(e.get("macro_crisis_prob")), str(e.get("n_alerts")),
                       "yes" if e.get("live") else "-", str(e.get("code_version")))
        console.print(tb)
        return

    if act == "diff":
        if not (args.from_q and args.to_q):
            console.print("[red]diff needs --from and --to (quarters).[/]")
            return
        a, b = TW.load(sec, args.from_q), TW.load(sec, args.to_q)
        missing = [q for q, t in ((args.from_q, a), (args.to_q, b)) if t is None]
        if missing:
            console.print(f"[red]No stored twin for {sec} {', '.join(missing)}.[/]")
            return
        d = TW.diff(a, b)
        console.print(Panel.fit(f"[bold cyan]Twin diff[/] {sec}: "
                                f"{args.from_q} → {args.to_q}"))
        console.print(d["interpretation"])
        tb = Table(title="Top movers (crisis probability)")
        for col in ["Country", "Δ crisis prob", "Δ growth", "Δ supply risk"]:
            tb.add_column(col)
        for m in d["top_movers"]:
            tb.add_row(m["country"], f"{m['d_crisis_prob']:+.3f}",
                       f"{m['d_nowcast_growth']:+.4f}"
                       if m.get("d_nowcast_growth") is not None else "-",
                       f"{m['d_supply_risk']:+.2f}"
                       if m.get("d_supply_risk") is not None else "-")
        console.print(tb)
        out = CFG.out_dir / f"twin_diff_{sec}_{args.from_q}_{args.to_q}.json"
        out.write_text(json.dumps(d, indent=2))
        console.print(f"[green]Saved -> {out}[/]")
        return

    if act == "simulate":
        t = TW.load(sec, args.quarter) or TW.sync(sec, args.quarter, live=bool(args.live))
        countries = ([c.strip().upper() for c in args.countries.split(",")]
                     if args.countries else None)
        r = TW.simulate(t, crisis_prob_delta=args.crisis_delta,
                        concentration_delta=args.concentration_delta,
                        cpi_delta=args.cpi_delta, countries=countries)
        if "error" in r:
            console.print(f"[red]{r['error']}[/]")
            return
        console.print(Panel.fit(f"[bold cyan]Counterfactual on twin[/] {sec} · "
                                f"{t.quarter} · {t.snapshot_id}"))
        console.print(r["interpretation"])
        tb = Table(title=f"Shock: {r['shock']['description']}")
        for col in ["Country", "Crisis prob", "→ shocked", "Δ", "Growth Δ",
                    "Supply risk Δ"]:
            tb.add_column(col)
        for row in r["cells"][:args.top]:
            tb.add_row(row["country"], str(row["crisis_prob"]),
                       str(row["crisis_prob_shocked"]), f"{row['d_crisis_prob']:+.3f}",
                       f"{row['d_growth']:+.4f}",
                       f"{row['d_supply_risk']:+.2f}"
                       if row["d_supply_risk"] is not None else "-")
        console.print(tb)
        out = CFG.out_dir / f"twin_sim_{sec}_{t.quarter}.json"
        out.write_text(json.dumps(r, indent=2))
        console.print(f"[green]Saved -> {out}[/]")
        return


def cmd_cross_country(args):
    import json
    from .core.cross_country import cross_country_spillovers
    cs = [c.strip() for c in args.countries.split(",")] if args.countries else None
    r = cross_country_spillovers(args.sector, countries=cs)
    if "error" in r:
        console.print(f"[red]{r['error']}[/]"); return
    console.print(Panel.fit(f"[bold cyan]Cross-country spillovers — sector {args.sector} "
                            f"(EU-trend removed)[/]"))
    from rich.table import Table as _T
    if r["network_leaders"]:
        t = _T(title="Network leaders (Granger-lead the most other countries)")
        t.add_column("Country"); t.add_column("Leads N")
        for x in r["network_leaders"][:8]:
            t.add_row(x["country"], str(x["leads_n"]))
        console.print(t)
    console.print(f"Significant directional links: [bold]{r['n_significant_links']}[/]")
    console.print(r["interpretation"])
    ns = r.get("news_sentiment", {})
    if ns.get("pairs"):
        console.print("[dim]Exploratory news-sentiment co-movement (correlational only, "
                      "not Granger):[/]")
        for p in ns["pairs"][:5]:
            console.print(f"  {p['a']}–{p['b']}: r={p['corr']:+.2f} ({p['n_months']} months)")
    elif ns.get("countries_missing"):
        console.print(f"[dim]News-sentiment co-movement: not enough country-tagged "
                      f"history yet ({ns['note']})[/]")
    out = CFG.out_dir / f"cross_country_{args.sector}.json"
    out.write_text(json.dumps({k: v for k, v in r.items()
                               if not k.startswith("_")}, indent=2))
    console.print(f"[green]Saved → {out}[/]")


def main():
    ap = argparse.ArgumentParser(prog="kairos")
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("orchestrate", help="run the 16-agent decision cycle")
    o.add_argument("--sector", default="M")
    o.add_argument("--quarter", default=current_quarter())
    o.set_defaults(func=cmd_orchestrate)

    t = sub.add_parser("train-maddpg", help="train the competitive RL module")
    t.add_argument("--episodes", type=int, default=300)
    t.add_argument("--agents", type=int, default=3)
    t.set_defaults(func=cmd_train)

    ta = sub.add_parser("train-attention", help="train the SAC data-attention module (Agent 1.6)")
    ta.add_argument("--episodes", type=int, default=300)
    ta.add_argument("--sector", default="M")
    ta.set_defaults(func=cmd_train_attention)

    tsc = sub.add_parser("train-supply-chain-rl",
                         help="train the SAC supply-chain mitigation policy (Agent 4.5)")
    tsc.add_argument("--episodes", type=int, default=300)
    tsc.set_defaults(func=cmd_train_supply_chain_rl)

    tp = sub.add_parser("train-portfolio", help="train the PPO portfolio optimizer (Agent 3.5)")
    tp.add_argument("--episodes", type=int, default=300)
    tp.set_defaults(func=cmd_train_portfolio)

    te = sub.add_parser("train-explanation",
                        help="train the DQN explanation-element policy (Agent 7.6)")
    te.add_argument("--episodes", type=int, default=400)
    te.set_defaults(func=cmd_train_explanation)

    tox = sub.add_parser("train-option-exercise",
                         help="train the DQN option-exercise policy (Agent 8.5)")
    tox.add_argument("--episodes", type=int, default=500)
    tox.set_defaults(func=cmd_train_option_exercise)

    tl = sub.add_parser("train-lstm", help="train (and cache) the LSTM forecaster")
    tl.add_argument("--sector", default="M", help="NACE sector code, or 'all'")
    tl.set_defaults(func=cmd_train_lstm)

    f = sub.add_parser("full", help="train RL then orchestrate end-to-end")
    f.add_argument("--sector", default="M")
    f.add_argument("--quarter", default=current_quarter())
    f.add_argument("--episodes", type=int, default=300)
    f.add_argument("--agents", type=int, default=3)
    f.set_defaults(func=cmd_full)

    v = sub.add_parser("validate", help="run 3-crisis historical validation")
    v.add_argument("--sector", default="M")
    v.set_defaults(func=cmd_validate)

    h = sub.add_parser("dashboard", help="export a standalone HTML dashboard")
    h.add_argument("--sector", default="M")
    h.add_argument("--quarter", default=current_quarter())
    h.set_defaults(func=cmd_dashboard)

    ch = sub.add_parser("chat", help="ask a question; router picks the agents")
    ch.add_argument("question")
    ch.add_argument("--sector", default="M")
    ch.add_argument("--quarter", default=current_quarter())
    ch.set_defaults(func=cmd_chat)

    tw = sub.add_parser("twin", help="digital twin: dated system state, diffs, what-ifs")
    tw.add_argument("action", choices=["sync", "show", "history", "diff", "simulate"])
    tw.add_argument("--sector", default="M")
    tw.add_argument("--quarter", default=None,
                    help="as-of quarter (default: current; 'show' defaults to latest stored)")
    tw.add_argument("--live", action="store_true", help="sync against live sources")
    tw.add_argument("--from", dest="from_q", default=None, help="diff: earlier quarter")
    tw.add_argument("--to", dest="to_q", default=None, help="diff: later quarter")
    tw.add_argument("--crisis-delta", type=float, default=0.0, dest="crisis_delta",
                    help="simulate: shift macro crisis probability")
    tw.add_argument("--concentration-delta", type=float, default=0.0,
                    dest="concentration_delta",
                    help="simulate: shift tier-1 supplier concentration")
    tw.add_argument("--cpi-delta", type=float, default=0.0, dest="cpi_delta",
                    help="simulate: shift institutional quality (CPI points)")
    tw.add_argument("--countries", default=None,
                    help="simulate: restrict structural shocks to these ISO3 codes")
    tw.add_argument("--top", type=int, default=10, help="simulate: rows to print")
    tw.set_defaults(func=cmd_twin)

    nw = sub.add_parser("nowcast", help="run nowcasting across sectors")
    nw.add_argument("--sectors", default="M,J,K,C,G",
                    help="comma-separated NACE sectors (default M,J,K,C,G)")
    nw.set_defaults(func=cmd_nowcast)

    cs = sub.add_parser("cross-sector", help="cross-sector spillovers for chosen sectors")
    cs.add_argument("--sectors", default="M,J,K,C", help="comma-separated NACE sectors")
    cs.add_argument("--target", default=None, help="target sector for spillover (default first)")
    cs.set_defaults(func=cmd_cross)

    rb = sub.add_parser("robustness", help="FMOLS + VECM + GMM + Hansen threshold")
    rb.add_argument("--sector", default="M")
    rb.add_argument("--country", default=None, help="country for FMOLS/VECM time series")
    rb.set_defaults(func=cmd_robustness)

    dg = sub.add_parser("dgp-benchmark", help="MC-1: 7-DGP selection accuracy")
    dg.add_argument("--samples", type=int, default=100, help="samples per DGP")
    dg.add_argument("--selector", default="rule", choices=["rule", "llm"])
    dg.set_defaults(func=cmd_dgp_benchmark)

    bn = sub.add_parser("backtest-nowcast",
                        help="evaluate the crisis signal vs known crises (lead time, FP rate)")
    bn.add_argument("--sector", default="C")
    bn.add_argument("--threshold", type=float, default=-1,
                    help="fixed threshold; -1 = calibrate per sector")
    bn.add_argument("--calibrate-pct", type=float, default=0.85, dest="calibrate_pct",
                    help="quantile for calibrated threshold (default 0.85)")
    bn.add_argument("--persistence", type=int, default=2,
                    help="consecutive months above threshold to count an alarm")
    bn.set_defaults(func=cmd_backtest_nowcast)

    dg2 = sub.add_parser("diagnose-signal",
                         help="is there ANY leading signal before crises (below threshold)?")
    dg2.add_argument("--sector", default="C")
    dg2.set_defaults(func=cmd_diagnose)

    dl = sub.add_parser("diagnose-leading",
                        help="test which leading indicators (CLI, yield curve, ESI) predict crises")
    dl.add_argument("--country", default="EA20", help="OECD country code for CLI")
    dl.add_argument("--geo", default="EU27_2020", help="Eurostat geo for ESI")
    dl.add_argument("--news-sector", default="M",
                    help="NACE sector to test the news_aggregator sentiment signal for")
    dl.set_defaults(func=cmd_diagnose_leading)

    rs = sub.add_parser("resilience",
                        help="institutional resilience scoring per sector-country (the product)")
    rs.add_argument("--sector", default="C")
    rs.add_argument("--top", type=int, default=10)
    rs.set_defaults(func=cmd_resilience)

    rd = sub.add_parser("resilience-dashboard",
                        help="HTML dashboard of the institutional resilience edge")
    rd.add_argument("--sector", default="C")
    rd.set_defaults(func=cmd_resilience_dashboard)

    bm = sub.add_parser("bootstrap-mcs",
                        help="MC-3: block-bootstrap CIs + Model Confidence Set")
    bm.add_argument("--sector", default="C")
    bm.add_argument("--n-boot", type=int, default=1000, dest="n_boot")
    bm.set_defaults(func=cmd_bootstrap_mcs)

    qr = sub.add_parser("quarterly-resilience",
                        help="larger-sample resilience: quarterly Eurostat + 5 crises")
    qr.add_argument("--sector", default="C")
    qr.set_defaults(func=cmd_quarterly)

    gv = sub.add_parser("governance",
                        help="continuous WGI governance vs crisis resilience (vs coarse VoC)")
    gv.add_argument("--sector", default="K")
    gv.add_argument("--year", type=int, default=2019)
    gv.set_defaults(func=cmd_governance)

    rc = sub.add_parser("recovery",
                        help="recovery-speed test: the outcome VoC theory actually predicts")
    rc.add_argument("--sector", default="K")
    rc.add_argument("--governance", action="store_true",
                    help="also test WGI governance vs recovery")
    rc.set_defaults(func=cmd_recovery)

    sc = sub.add_parser("sectors", help="list all NACE sectors available in the data")
    sc.set_defaults(func=cmd_sectors)

    m2 = sub.add_parser("mc2", help="MC-2: adaptive Monte Carlo crisis backtest")
    m2.add_argument("--sector", default="C")
    m2.add_argument("--tol", type=float, default=0.002)
    m2.add_argument("--max-sims", type=int, default=20000, dest="max_sims")
    m2.set_defaults(func=cmd_mc2)

    cv = sub.add_parser("convergence",
                        help="catch-up test: recovery ~ initial GDP/capita vs VoC")
    cv.add_argument("--sector", default="C")
    cv.add_argument("--base-year", type=int, default=2000, dest="base_year")
    cv.set_defaults(func=cmd_convergence)

    an = sub.add_parser("analyze", help="econometric analysis on ANY workbook variable(s)")
    an.add_argument("--vars", default="", help="e.g. VA_Q  or  VA_Q,COMP")
    an.add_argument("--sector", default="C")
    an.set_defaults(func=cmd_analyze)

    re_ = sub.add_parser("rl-eval", help="evaluate MADDPG vs random/static baselines")
    re_.add_argument("--episodes", type=int, default=200)
    re_.set_defaults(func=cmd_rl_eval)

    ds = sub.add_parser("data-sources", help="list every data source and what it feeds")
    ds.set_defaults(func=cmd_data_sources)

    pk = sub.add_parser("pilot-kit", help="export the pilot onboarding kit")
    pk.set_defaults(func=cmd_pilot_kit)

    sd2 = sub.add_parser("source-diagnostic",
                         help="does each nowcast source add independent signal?")
    sd2.add_argument("--sector", default="C")
    sd2.set_defaults(func=cmd_source_diag)

    sh = sub.add_parser("showcase", help="run the ENTIRE framework on one sector (demo)")
    sh.add_argument("--sector", default="M")
    sh.add_argument("--offline", action="store_true", help="skip live fetches")
    sh.set_defaults(func=cmd_showcase)

    cc = sub.add_parser("cross-country",
                        help="cross-country productivity spillovers (EU-trend removed)")
    cc.add_argument("--sector", default="C")
    cc.add_argument("--countries", default="", help="optional CSV filter, e.g. DE,FR,IT")
    cc.set_defaults(func=cmd_cross_country)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
