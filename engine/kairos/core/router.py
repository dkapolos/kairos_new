"""LLM-driven router: pick which agents to run from a natural-language question.

Design:
- A SKILLS registry groups agents into answerable intents (e.g. "supply_chain_risk"
  runs setup -> diagnostics -> nowcasting -> supply_chain).
- The LLM (Qwen via Ollama) is shown the skill catalog and the user's question and
  returns the chosen skill id + a one-line rationale (strict JSON).
- If the LLM is unavailable or returns garbage, a keyword fallback picks a skill.
- Dependencies are always satisfied: each skill lists the ordered agents to run,
  starting from setup so the panel/data exist.

Transparency: the router returns the chosen skill, the rationale, and the exact
ordered list of agents executed, so the UI can show "why this agent".
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from .state import KairosState, new_state, current_quarter
from .llm import get_llm

from ..agents.analytical import (
    agent_setup, agent_diagnostics, agent_nowcasting, agent_data_attention_rl,
    agent_model_selection, agent_forecast, agent_supply_chain, agent_supply_chain_rl,
    agent_transmission,
)
from ..agents.strategy import agent_real_options, agent_option_exercise_rl, agent_game_theory
from ..agents.decision import (
    agent_portfolio_rl, agent_competitive_rl, agent_npv, agent_xai,
    agent_explanation_rl, agent_output,
)
from ..agents.critic import (
    agent_model_selection_critic, agent_output_critic, critique_skill_choice,
)

# Run right after the matching agent in run_skill()'s loop, mirroring the
# critic nodes graph.py inserts into the LangGraph PIPELINE — without this,
# the router/chat/API path (this file) would show no automatic review at all
# for model_selection/output, while the dashboard/CLI path (graph.py) would.
CRITICS_AFTER = {"model_selection": agent_model_selection_critic,
                 "output": agent_output_critic}

AGENTS = {
    "setup": agent_setup,
    "diagnostics": agent_diagnostics,
    "nowcasting": agent_nowcasting,
    "data_attention_rl": agent_data_attention_rl,
    "model_selection": agent_model_selection,
    "forecast": agent_forecast,
    "supply_chain": agent_supply_chain,
    "supply_chain_rl": agent_supply_chain_rl,
    "portfolio_rl": agent_portfolio_rl,
    "transmission": agent_transmission,
    "real_options": agent_real_options,
    "option_exercise_rl": agent_option_exercise_rl,
    "game_theory": agent_game_theory,
    "competitive_rl": agent_competitive_rl,
    "npv": agent_npv,
    "xai": agent_xai,
    "explanation_policy": agent_explanation_rl,
    "output": agent_output,
}


@dataclass
# NOTE: skill keyword lists are intentionally BILINGUAL (English + Greek).
# The system answers queries in both languages, so Greek trigger words
# (e.g. "κρίση", "πρόβλεψη") are kept on purpose — they are not stray text.

class Skill:
    id: str
    title: str
    description: str
    agents: list[str]                 # ordered; always begins with setup
    keywords: list[str] = field(default_factory=list)


# Each skill is a coherent answer path. Agents are ordered with dependencies.
SKILLS: list[Skill] = [
    Skill("supply_chain_risk", "Supply-chain risk & bottlenecks",
          "Where are supply-chain vulnerabilities, concentration (HHI) and bullwhip risk?",
          ["setup", "diagnostics", "nowcasting", "supply_chain"],
          ["supply", "chain", "supplier", "bottleneck", "concentration", "tier",
           "bullwhip", "αλυσίδα", "προμηθευτ", "εφοδιαστ"]),
    Skill("crisis_nowcast", "Crisis early-warning (nowcasting)",
          "What is the current crisis probability and which cells are on alert?",
          ["setup", "diagnostics", "nowcasting"],
          ["crisis", "nowcast", "early warning", "alert", "recession", "κρίση",
           "προειδοποίηση", "ένδειξη"]),
    Skill("forecast_growth", "Growth forecast",
          "What is the expected VA_Q growth per cell, crisis-adjusted?",
          ["setup", "diagnostics", "nowcasting", "forecast"],
          ["forecast", "growth", "projection", "outlook", "πρόβλεψη", "ανάπτυξη"]),
    Skill("valuation_npv", "Valuation (NPV + Real Options)",
          "What is the value (DCF NPV + option premium) of each cell?",
          ["setup", "diagnostics", "nowcasting", "forecast", "supply_chain",
           "real_options", "npv"],
          ["npv", "value", "valuation", "real option", "discount", "wacc",
           "αξία", "αποτίμηση", "επένδυση", "worth", "price", "npv"]),
    Skill("startup_scaleup", "Startup scale-up plan (where/when/how to expand)",
          "For a founder asking how to scale up: ranks countries to expand into "
          "(crisis-adjusted growth + RL portfolio allocation), times the move "
          "(real-options expand-vs-wait signal), recommends a competitive stance "
          "(game theory + MADDPG), and flags supply-chain/payback risk.",
          ["setup", "diagnostics", "nowcasting", "forecast", "supply_chain",
           "real_options", "npv", "xai", "game_theory", "competitive_rl", "portfolio_rl"],
          ["startup", "scale up", "scaleup", "scaling", "scale my", "grow my",
           "growing my company", "growing my business", "expand my business",
           "expand my company", "expand my startup", "how do i grow", "hypergrowth",
           "νεοφυ", "εκκίνηση", "κλιμάκωσ", "επέκταση της επιχείρησ",
           "επεκτείνω την επιχείρησ", "μεγαλώσω την εταιρεία", "ανάπτυξη της startup"]),
    Skill("competition", "Competitive dynamics (Game Theory + RL)",
          "What competitive stance is optimal (static Nash + MADDPG)?",
          ["setup", "diagnostics", "nowcasting", "game_theory", "competitive_rl"],
          ["compet", "rival", "nash", "game", "strategy", "ανταγωνισ", "στρατηγικ"]),
    Skill("institutions", "Institutional / VoC transmission",
          "How do institutions (VoC) moderate crisis transmission across cells?",
          ["setup", "diagnostics", "transmission"],
          ["institution", "voc", "varieties", "transmission", "spillover",
           "θεσμ", "μετάδοση"]),
    Skill("cross_country", "Cross-country productivity spillovers (EU network)",
          "Within one sector, does one country's productivity lead another's across "
          "the EU? Removes the common European trend each year (demeaning) to avoid "
          "spurious links, then runs demeaned correlations, Granger causality and a "
          "network-leader ranking.",
          ["setup"],
          ["cross-country", "cross country", "between countries", "country spillover",
           "which country leads", "network", "διασυνοριακ spillover", "διασυνοριακά spillovers", "διασυνοριακ", "μεταξύ χωρών",
           "ποια χώρα οδηγεί", "δίκτυο χωρών", "από χώρα σε χώρα"]),
    Skill("cross_sector", "Cross-sector spillovers (correlation + Granger)",
          "How do sectors influence each other? Correlation, Granger causality, "
          "and spillover elasticities between the sectors named in the question.",
          ["setup"],  # data handled inside the cross-sector module
          ["spillover", "cross-sector", "cross sector", "between sectors", "influence",
           "granger", "correlation", "knued", "transmit", "feed into", "affect",
           "διασ", "διάχυση", "συσχέτιση", "επηρεάζ", "μεταξύ", "spillovers"]),
    Skill("robustness", "Robustness suite (FMOLS, VECM, GMM, Hansen threshold)",
          "Advanced econometric robustness checks: FMOLS cointegrating vector, "
          "VECM error-correction, Arellano-Bond dynamic-panel GMM, and a Hansen "
          "single-threshold regression for the chosen sector.",
          ["setup"],
          ["fmols", "vecm", "gmm", "arellano", "bond", "threshold", "hansen",
           "cointegrat", "error correction", "robustness", "dynamic panel",
           "συνολοκλήρωση", "ευρωστία", "κατώφλι"]),
    Skill("dgp_benchmark", "Model-selection accuracy (MC-1, 7 DGPs)",
          "Benchmark how accurately the system identifies the correct econometric "
          "model family across 7 data-generating processes.",
          ["setup"],
          ["dgp", "model selection", "selection accuracy", "benchmark", "which model",
           "data generating", "monte carlo selection", "mc-1", "επιλογή μοντέλου",
           "ακρίβεια επιλογής"]),
    Skill("dgp_novelty", "Novelty robustness (diffusion / out-of-family data)",
          "Does the model-selector correctly flag data that belongs to NONE of the "
          "7 known families? Trains a small diffusion model (DDPM) on the same "
          "synthetic corpus used for MC-1, samples out-of-family sequences from "
          "it, and reports how the selector's 7-way guesses distribute across "
          "them — since it structurally cannot say 'unknown'.",
          ["setup"],
          ["diffusion", "novelty", "novel", "unknown data", "unseen", "out of family",
           "out-of-family", "out of distribution", "out-of-distribution", "ddpm",
           "generative model", "synthetic scenario", "άγνωστο", "νέο σενάριο",
           "εκτός οικογένειας", "μη αναγνωρισμ", "diffusion model"]),
    Skill("resilience", "Institutional resilience scoring (VoC)",
          "Which sector-country cells best withstand crises, and whether VoC "
          "institutional structure explains it. Drawdown-based resilience scores "
          "plus a VoC explanation regression.",
          ["setup"],
          ["resilien", "withstand", "survive", "robust", "voc", "varieties",
           "institution", "drawdown", "which countries", "ανθεκτικ", "θεσμ",
           "αντέχ", "επιβι"]),
    Skill("resilience_all", "Institutional resilience across ALL sectors",
          "Runs the institutional-resilience analysis once for every supported NACE "
          "sector and returns comparable per-sector results (resilience level, VoC R², "
          "sample, specification, full country table) plus a cross-sector interpretation "
          "and an explanatory diagram. Use when the question asks about resilience across "
          "all/every sector rather than one sector.",
          ["setup"],
          ["resilience across all sectors", "resilience in all sectors", "resilience of all sectors",
           "resilience in every sector", "all-sector resilience", "all sectors resilience",
           "cross-sector resilience", "sector-by-sector resilience",
           "ανθεκτικότητα σε όλους τους τομείς", "ανθεκτικότητα όλων των τομέων"]),
    Skill("resilience_discussion", "Discussion of existing resilience results (no new analysis)",
          "Interprets the structured resilience results ALREADY in the conversation or request context: "
          "levels vs in-sample R², labelled hypotheses with observable variables and tests, statistical "
          "limitations and an extended empirical agenda. Never runs a sector analysis, never fetches data; "
          "asks for the results when none are available. Used only when the user asks to discuss or interpret "
          "existing results (e.g. 'do not rerun the analysis').",
          [],
          []),
    Skill("capital_labour", "Capital–labour co-movement and automation (descriptive)",
          "EU KLEMS descriptive co-movement of real capital stock and employment/hours by sector (capital "
          "up/labour down, both up, both down, capital down/labour up) beside real value added, ICT-capital "
          "intensity, a data audit and an honest substitution status ('Not estimable with the available data' "
          "unless a capital user cost exists). Never infers automation or causality from investment and "
          "employment alone. Use for 'where does capital investment coincide with falling/rising employment', "
          "'capital–labour substitution' and 'which sectors are amenable to automation'.",
          [],
          []),
    Skill("user_game", "Your own 2x2 game (exact deterministic solution)",
          "Solves a 2x2 payoff table written in the question, exactly and in code: best responses, dominant "
          "strategies, every pure and mixed Nash equilibrium, Pareto efficiency and the largest joint payoff. Separate from the "
          "'competition' workflow, which solves KAIROS's own fixed EXPAND/HOLD/EXIT game. Selected by rule "
          "whenever a payoff table is present; never use it for a question without one.",
          [],
          []),
    Skill("source_diagnostic", "Source contribution (does each source add signal?)",
          "For the live nowcast, measure whether each data source adds INDEPENDENT "
          "information or just duplicates another: coverage, correlation with the "
          "common factor, redundancy, and unique variance per source.",
          ["setup"],
          ["source contribution", "which sources", "add signal", "redundant",
           "independent", "unique variance", "συνεισφορά πηγών", "πλεονάζ", "προσθέτουν σήμα", "ποιες πηγές", "πηγές προσθέτουν",
           "ανεξάρτητη πληροφορία"]),
    Skill("leading_diagnostic", "Leading-indicator diagnostic (what actually leads a crisis?)",
          "Tests each candidate leading indicator (OECD CLI, yield curve, ESI, and "
          "news sentiment) against the 2008/2020/2022 crises: is it elevated in the "
          "6 months BEFORE a crisis, or just coincident/no signal? Reports a "
          "separation score and verdict per indicator, live-data only.",
          ["setup"],
          ["leading indicator", "leads a crisis", "which indicator", "early warning",
           "predict a crisis", "yield curve", "news sentiment lead", "προηγείται",
           "έγκαιρη προειδοποίηση", "ποιος δείκτης", "προβλέπει κρίση"]),
    Skill("rl_evaluation", "RL evaluation (MADDPG vs baselines)",
          "Evaluate the trained competitive RL policy against random and static "
          "baselines on paired simulation seeds: mean return, standard error, and "
          "whether MADDPG's edge is statistically clear.",
          [],
          ["rl evaluation", "evaluate rl", "maddpg vs", "is the rl", "policy better",
           "αξιολόγηση rl", "πόσο καλό είναι το rl", "νικάει το rl"]),
    Skill("showcase", "Full framework showcase (everything on one sector)",
          "A SLOW (20-30 minute) framework DEMONSTRATION that runs all ~18 "
          "sub-analyses back to back for their own sake: forecast, nowcast, "
          "spillovers, supply chain, valuation, game theory + RL, robustness, the "
          "whole institutional-resilience programme, MC-2/MC-3, and an econometric "
          "analysis. This is NOT the way to answer an ordinary question, even a "
          "broad one like an investment recommendation — use "
          "'full_recommendation' for that (seconds, not minutes; gives the same "
          "kind of ranked answer). Only choose this if the user explicitly asks "
          "to see/demonstrate the whole framework, every capability, or a "
          "complete audit of the system itself.",
          [],
          ["everything", "full analysis", "show me everything", "complete analysis",
           "all capabilities", "πλήρης ανάλυση", "όλα", "τα πάντα", "συνολική εικόνα",
           "δείξε μου τα πάντα"]),
    Skill("news", "Recent economic news for a sector or country",
          "Recent LLM-extracted headlines (sentiment, event type, countries) from "
          "the persisted news aggregator store, for a sector, a named country, or "
          "the EU economy in general — Google News, GDELT article search, ECB "
          "press RSS. Use for 'what's happening', 'recent news', 'any news about "
          "X'. Reads the batch-refreshed store by default (may be empty if the "
          "aggregator hasn't run yet); if the question explicitly asks for it "
          "RIGHT NOW / LIVE ('now', 'τώρα', 'φέρε', 'live', 'fetch') it also runs "
          "one on-demand Google News fetch scoped to the named country/sector "
          "before answering, e.g. 'news about Germany now', 'φέρε νέα για τη "
          "Γερμανία τώρα'.",
          [],
          ["news", "headline", "recent news", "what's happening", "latest news",
           "any news about", "νέα", "ειδήσεις", "τελευταία νέα", "τι συμβαίνει",
           "φέρε νέα", "νέα τώρα", "live news", "fetch news"]),
    Skill("data_sources", "Data sources & transparency",
          "List every data source the system uses (EU KLEMS, Eurostat live, Google "
          "Trends, GDELT, ECB yield curve, World Bank...) and what each one feeds.",
          [],
          ["data sources", "what data", "which data", "where does the data",
           "πηγές", "τι δεδομένα", "ποια δεδομένα", "από πού"]),
    Skill("digital_twin", "Digital twin state (current, dated, comparable)",
          "The system's persisted estimate of the sector's EU network state as of "
          "a quarter: macro crisis probability, every cell's crisis probability, "
          "expected growth and supply-chain risk, plus provenance (sources, live "
          "or offline, code version, content hash). Also answers what CHANGED "
          "between two stored vintages. Use for 'what is the current state', "
          "'what changed since', 'show the twin'. NOT for hypothetical shocks — "
          "that is stress_test.",
          [],
          ["digital twin", "twin", "current state", "state of the system",
           "system state", "snapshot", "vintage", "what changed", "changed since",
           "since last", "ψηφιακό δίδυμο", "δίδυμο", "τρέχουσα κατάσταση",
           "κατάσταση του συστήματος", "τι άλλαξε", "στιγμιότυπο"]),
    Skill("variable_analysis", "Econometric analysis on any data variable",
          "Profile or relate ANY of the ~95 workbook variables (compensation, "
          "employment, hours, gross output, investment by asset type incl. R&D/IT/"
          "software, capital stocks...) for any NACE sector: descriptives, CAGR, "
          "stationarity; for pairs: correlations, fixed-effects elasticity, Granger.",
          ["setup"],
          ["variable", "analyse", "analyze", "relationship between", "elasticity",
           "correlat", "compensation", "wages", "hours worked", "gross output",
           "capital stock", "μεταβλητή", "ανάλυσε", "σχέση", "ελαστικότητα",
           "συσχέτιση", "αμοιβές", "μισθο", "ώρες εργασίας", "επενδύσεις σε"]),
    Skill("convergence", "Convergence vs institutions (catch-up test)",
          "Is fast crisis recovery explained by catch-up growth (initial GDP per "
          "capita) rather than institutions? Horse race: R2 of log GDP/capita vs "
          "VoC, and what VoC adds beyond GDP. Live World Bank + Eurostat.",
          ["setup"],
          ["convergence", "catch-up", "catch up", "gdp per capita", "initial gdp",
           "σύγκλιση", "κατά κεφαλήν", "αεπ", "φτωχότερ", "poorer countries"]),
    Skill("stress_test", "Stress scenario (what-if crisis simulation)",
          "One-shot what-if: apply a crisis scenario (2008-style, COVID-style, or "
          "a moderate shock) to growth and crisis probabilities and show stressed "
          "vs baseline NPV per country. For interactive sliders use the Strategy "
          "Lab page.",
          ["setup", "diagnostics", "nowcasting", "forecast"],
          ["what if", "scenario", "stress", "simulate", "shock", "like 2008",
           "like 2020", "τι θα γινόταν", "σενάριο", "αν είχαμε κρίση",
           "προσομοίωσε", "στρες", "σοκ"]),
    Skill("twin_montecarlo", "Batch Monte Carlo on the digital twin (distribution, not one scenario)",
          "Run MANY sampled crisis-probability shock scenarios against the stored twin at once "
          "(each with its own sampled shock size AND its own noise draw) and summarize the "
          "resulting DISTRIBUTION per cell — a 95% band and the probability of newly entering "
          "alert — instead of one fixed what-if. Use for 'run N scenarios', 'distribution of "
          "the shock', 'how uncertain is this', 'batch Monte Carlo on the twin'. For a single "
          "fixed shock use stress_test or digital_twin's what-if instead; for statistical CIs "
          "on resilience/forecast methods (not the twin) use bootstrap_mcs instead.",
          [],
          ["batch monte carlo", "monte carlo on the twin", "monte carlo στο δίδυμο",
           "distribution of the shock", "how uncertain is this shock", "confidence band",
           "run scenarios", "sample scenarios", "πόσα σενάρια", "κατανομή σεναρίων",
           "εύρος αβεβαιότητας", "πιθανοτικό σενάριο", "batch simulate"]),
    Skill("mc2_backtest", "MC-2: Monte Carlo crisis backtest (adaptive sims)",
          "How reliably does the forecasting & early-warning pipeline perform "
          "around crises? Thousands of bootstrap simulations (adaptive count until "
          "convergence) give distributions of RMSE, detection rate, false positives "
          "and calibration.",
          ["setup"],
          ["backtest", "mc-2", "mc2", "simulations", "detection rate",
           "false positive", "rmse", "calibration", "how reliable", "how accurate",
           "πόσο αξιόπιστ", "προσομοιώσεις", "ανίχνευση"]),
    Skill("bootstrap_mcs", "MC-3: Bootstrap confidence intervals + Model Confidence Set",
          "Statistical robustness via Monte Carlo resampling: block-bootstrap 95% "
          "confidence intervals on resilience differences between VoC groups, and "
          "a Hansen-Lunde-Nason Model Confidence Set over forecasting methods.",
          ["setup"],
          ["bootstrap", "confidence interval", "mcs", "model confidence", "mc-3",
           "monte carlo", "uncertainty", "resampling", "διάστημα εμπιστοσύνης",
           "μοντε καρλο", "αβεβαιότητα", "προσομοίωση"]),
    Skill("quarterly_resilience", "Quarterly resilience (larger sample, 5 crises)",
          "Crisis resilience per country on QUARTERLY Eurostat data across 5 "
          "crises (Dotcom, GFC, EuroDebt, COVID, Energy) — drawdown depth and "
          "whether VoC institutions explain it. Live Eurostat fetch.",
          ["setup"],
          ["quarterly", "τριμηνια", "five crises", "5 crises", "larger sample",
           "drawdown", "depth", "πτώση", "βάθος", "peak-to-trough"]),
    Skill("governance", "Governance (WGI) vs resilience",
          "Do continuous World Bank governance indicators (rule of law, government "
          "effectiveness, corruption control...) explain crisis resilience? Live "
          "WGI + Eurostat fetch.",
          ["setup"],
          ["governance", "wgi", "rule of law", "corruption", "world bank",
           "διακυβέρνηση", "διαφθορά", "κράτος δικαίου", "θεσμικοί δείκτες"]),
    Skill("recovery", "Recovery speed after crises",
          "How fast does each country's sector RECOVER to its pre-crisis peak "
          "(quarters), and do institutions (VoC / governance) explain recovery "
          "speed — the outcome VoC theory actually predicts. Live fetch.",
          ["setup"],
          ["recovery", "recover", "bounce back", "rebound", "how fast", "speed",
           "ανάκαμψη", "ανακάμπτ", "επανέρχ", "ταχύτητα", "πόσο γρήγορα"]),
    Skill("full_recommendation", "Full executive recommendation",
          "Run the complete 16-agent cycle and give a ranked recommendation.",
          list(AGENTS.keys()),
          ["recommend", "decide", "what should", "overall", "everything",
           "invest", "allocation", "portfolio", "where to", "pivot",
           "σύσταση", "απόφαση", "συνολικ", "τι να κάνω", "επενδύσ",
           "επένδυση", "στραφώ", "χαρτοφυλάκιο"]),
]
SKILL_BY_ID = {s.id: s for s in SKILLS}

# NACE single-letter sectors we support for cross-sector analysis
_KNOWN_SECTORS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L",
                  "M", "N", "O", "P", "Q", "R", "S"]
# friendly word -> sector letter, so users can say "manufacturing" or "finance"
_SECTOR_WORDS = {
    "manufacturing": "C", "industry": "C", "factory": "C",
    "ict": "J", "information": "J", "communication": "J", "tech": "J",
    "finance": "K", "financial": "K", "banking": "K", "insurance": "K",
    "kibs": "M", "professional": "M", "scientific": "M", "consulting": "M",
    "trade": "G", "retail": "G", "wholesale": "G",
    "construction": "F", "transport": "H", "education": "P", "health": "Q",
}

# EU KLEMS sub-sector codes actually present in the national_accounts/
# capital_accounts workbooks (see loader.available_sectors()'s "sub_sectors"
# list) — one level finer than the single-letter NACE sections above, e.g.
# "C10-C12" (food/beverages/tobacco) or "C31-C33" (furniture) instead of
# just "C" (all Manufacturing). load_cells()/load_panel() already match
# these verbatim against the workbook's "NACE Code" column — the only gap
# was this router never recognizing them in a free-text question. Keep in
# sync with loader.NACE_SECTORS/available_sectors() if the workbook changes.
_SUBSECTOR_CODES = {
    "C10-C12", "C13-C15", "C16-C18", "C19", "C20", "C20-C21", "C21",
    "C22-C23", "C24-C25", "C26", "C26-C27", "C27", "C28", "C29-C30",
    "C31-C33", "D-E", "G45", "G46", "G47", "H49", "H50", "H51", "H52", "H53",
    "J58-J60", "J61", "J62-J63", "L68A", "M-N", "O-Q", "Q86", "Q87-Q88", "R-S",
}

# Product/activity words -> the EU KLEMS sub-sector band they fall under.
# Fixes the "it should give different answers across sectors, not always
# the same large economy" problem for specific products/activities: a
# question about furniture now routes to C31-C33 (not generic "C"
# Manufacturing), ICT software to J62-J63 (not generic "J"), etc. — the
# finest level the EU KLEMS panel itself actually supports (growth/crisis/
# NPV numbers differ genuinely by band, not just by country). For true
# PRODUCT-level distinction within a band (e.g. yoghurt vs parmesan, both
# inside C10-C12) see _PRODUCT_NACE_CLASS / extract_rca_hint() below — the
# panel has no data finer than these bands, but the comparative-advantage
# (RCA) signal can go finer independently.
_SUBSECTOR_WORDS = {
    # C10-C12: food, beverages & tobacco
    "dairy": "C10-C12", "γαλακτοκομικ": "C10-C12",
    "yogurt": "C10-C12", "yoghurt": "C10-C12", "γιαούρτι": "C10-C12", "γιαουρτι": "C10-C12",
    "cheese": "C10-C12", "τυρί": "C10-C12", "τυρι": "C10-C12",
    "parmesan": "C10-C12", "παρμεζάνα": "C10-C12", "παρμεζανα": "C10-C12",
    "meat": "C10-C12", "κρέας": "C10-C12", "κρεας": "C10-C12",
    "cold cuts": "C10-C12", "αλλαντικά": "C10-C12", "αλλαντικα": "C10-C12",
    "cured meat": "C10-C12", "charcuterie": "C10-C12",
    "wine": "C10-C12", "κρασί": "C10-C12", "κρασι": "C10-C12",
    "beer": "C10-C12", "μπύρα": "C10-C12", "μπυρα": "C10-C12",
    "beverages": "C10-C12", "ποτά": "C10-C12", "ποτα": "C10-C12",
    "food products": "C10-C12", "τρόφιμα": "C10-C12", "τροφιμα": "C10-C12",
    # C13-C15: textiles, apparel, leather
    "textile": "C13-C15", "υφάσματα": "C13-C15", "υφασματα": "C13-C15",
    "clothing": "C13-C15", "ρούχα": "C13-C15", "ρουχα": "C13-C15", "apparel": "C13-C15",
    "leather": "C13-C15", "δέρμα": "C13-C15", "δερμα": "C13-C15",
    "footwear": "C13-C15", "υποδήματα": "C13-C15", "υποδηματα": "C13-C15",
    # C16-C18: wood, paper, printing
    "wood": "C16-C18", "ξύλο": "C16-C18", "ξυλο": "C16-C18",
    "paper": "C16-C18", "χαρτί": "C16-C18", "χαρτι": "C16-C18",
    "printing": "C16-C18", "εκτύπωση": "C16-C18", "εκτυπωση": "C16-C18",
    # C19: coke & refined petroleum
    "petroleum": "C19", "πετρέλαιο": "C19", "πετρελαιο": "C19",
    "refinery": "C19", "διύλιση": "C19", "διυλιση": "C19",
    # C20 / C21: chemicals vs pharma
    "chemicals": "C20", "χημικά": "C20", "χημικα": "C20",
    "pharmaceutical": "C21", "φαρμακευτικ": "C21", "φάρμακα": "C21", "φαρμακα": "C21",
    # C22-C23: rubber, plastics, non-metallic minerals
    "plastics": "C22-C23", "πλαστικ": "C22-C23",
    "rubber": "C22-C23", "ελαστικ": "C22-C23",
    "glass": "C22-C23", "γυαλί": "C22-C23", "γυαλι": "C22-C23",
    "cement": "C22-C23", "τσιμέντο": "C22-C23", "τσιμεντο": "C22-C23",
    # C24-C25: basic & fabricated metals
    "steel": "C24-C25", "χάλυβα": "C24-C25", "χαλυβα": "C24-C25",
    "aluminium": "C24-C25", "αλουμίνιο": "C24-C25", "αλουμινιο": "C24-C25",
    "metal": "C24-C25", "μέταλλα": "C24-C25", "μεταλλα": "C24-C25",
    # C26-C27: electronics & electrical equipment
    "electronics": "C26-C27", "ηλεκτρονικ": "C26-C27",
    "semiconductor": "C26-C27", "ημιαγωγ": "C26-C27",
    "electrical equipment": "C27", "ηλεκτρικ": "C27",
    # C28: machinery
    "machinery": "C28", "μηχανήματα": "C28", "μηχανηματα": "C28",
    # C29-C30: automotive & other transport equipment
    "automotive": "C29-C30", "αυτοκίνητα": "C29-C30", "αυτοκινητα": "C29-C30",
    "car manufacturing": "C29-C30", "shipbuilding": "C29-C30", "ναυπηγ": "C29-C30",
    # C31-C33: furniture, other manufacturing, repair
    "furniture": "C31-C33", "έπιπλα": "C31-C33", "επιπλα": "C31-C33",
    # G45/G46/G47: motor-vehicle trade / wholesale / retail
    "car dealership": "G45", "εμπόριο αυτοκινήτων": "G45", "εμποριο αυτοκινητων": "G45",
    "wholesale": "G46", "χονδρικό": "G46", "χονδρικο": "G46",
    "retail": "G47", "λιανικό": "G47", "λιανικο": "G47",
    # H49-H53: transport & storage sub-sectors
    "road transport": "H49", "οδικές μεταφορές": "H49", "οδικες μεταφορες": "H49",
    "water transport": "H50", "θαλάσσιες μεταφορές": "H50", "θαλασσιες μεταφορες": "H50",
    "air transport": "H51", "αεροπορικές μεταφορές": "H51", "αεροπορικες μεταφορες": "H51",
    "warehousing": "H52", "αποθήκευση": "H52", "αποθηκευση": "H52",
    "postal": "H53", "ταχυδρομ": "H53", "courier": "H53",
    # J58-J60/J61/J62-J63: media & publishing vs telecom vs software/IT
    "publishing": "J58-J60", "εκδόσεις": "J58-J60", "εκδοσεις": "J58-J60",
    "broadcasting": "J58-J60", "ραδιοτηλεόραση": "J58-J60", "ραδιοτηλεοραση": "J58-J60",
    "film": "J58-J60", "κινηματογράφ": "J58-J60", "κινηματογραφ": "J58-J60",
    "telecom": "J61", "τηλεπικοινωνί": "J61", "τηλεπικοινωνι": "J61",
    "software": "J62-J63", "λογισμικό": "J62-J63", "λογισμικο": "J62-J63",
    "computer programming": "J62-J63", "it services": "J62-J63",
    "προγραμματισμ": "J62-J63",
    # L68A: real estate
    "real estate": "L68A", "ακίνητα": "L68A", "ακινητα": "L68A",
    # Q86/Q87-Q88: health vs social work
    "hospital": "Q86", "νοσοκομ": "Q86", "healthcare": "Q86",
    "social work": "Q87-Q88", "κοινωνική πρόνοια": "Q87-Q88", "κοινωνικη προνοια": "Q87-Q88",
}

# Product words -> a FINER 4-digit (or 2-digit) SBS code than any
# _SUBSECTOR_WORDS band, for the comparative-advantage (RCA) signal only
# (see comparative_advantage.sector_specialization's nace_class/nace_group
# split, and agent_xai's `rca_nace_class` use). The EU KLEMS panel that
# drives growth/crisis/NPV has no data this fine — "yoghurt" and "parmesan"
# both land on the C10-C12 panel band above — but Eurostat's live SBS
# series does, so the specialization signal can still tell them apart even
# though the macro numbers can't. Matches the exact examples in
# comparative_advantage.py's own module docstring.
_PRODUCT_NACE_CLASS = {
    "yogurt": "C1051", "yoghurt": "C1051", "γιαούρτι": "C1051", "γιαουρτι": "C1051",
    "cheese": "C1051", "τυρί": "C1051", "τυρι": "C1051",
    "parmesan": "C1051", "παρμεζάνα": "C1051", "παρμεζανα": "C1051", "parmigiano": "C1051",
    "feta": "C1051", "φέτα": "C1051", "φετα": "C1051", "mozzarella": "C1051",
    "milk": "C1051", "γάλα": "C1051", "γαλα": "C1051",
    "dairy": "C1051", "γαλακτοκομικ": "C1051",
    # distilled spirits / oils & fats / bakery (each verified to have 19-22 of 23 countries of SBS data)
    "ouzo": "C1101", "ούζο": "C1101", "ουζο": "C1101", "tsipouro": "C1101", "spirits": "C1101", "vodka": "C1101", "whisky": "C1101",
    "olive oil": "C1041", "ελαιόλαδο": "C1041", "ελαιολαδο": "C1041",
    "bread": "C1071", "bakery": "C1071", "ψωμί": "C1071", "ψωμι": "C1071", "αρτοποιεί": "C1071", "αρτοποιει": "C1071",
    "jamon": "C1013", "champagne": "C1102",
    "meat": "C1013", "κρέας": "C1013", "κρεας": "C1013",
    "cold cuts": "C1013", "αλλαντικά": "C1013", "αλλαντικα": "C1013",
    "cured meat": "C1013", "charcuterie": "C1013", "salami": "C1013", "prosciutto": "C1013",
    "wine": "C1102", "κρασί": "C1102", "κρασι": "C1102",
    "beer": "C1105", "μπύρα": "C1105", "μπυρα": "C1105",
    "furniture": "C31", "έπιπλα": "C31", "επιπλα": "C31",
}


def extract_rca_hint(question: str) -> str | None:
    """A finer product-level SBS nace_class (e.g. "C1051" dairy) than
    extract_sectors() would return, if the question names a specific
    product in _PRODUCT_NACE_CLASS — else None (use the panel sector as-is).
    Only sharpens the comparative-advantage/RCA signal (agent_xai), never
    the panel itself — see _PRODUCT_NACE_CLASS's docstring."""
    q = question.lower()
    for w, code in _PRODUCT_NACE_CLASS.items():
        if w in q:
            return code
    return None

# EN + Greek country names -> ISO3, for the home country of a business (core/home_base.py). What a question asks
# about, adjectives included, is read by extract_countries() below.
# Covers the same 23-country EU KLEMS/VoC panel loader.py's VOC dict does —
# no reason for this router to recognize a country outside that panel.
_COUNTRY_WORDS = {
    "austria": "AUT", "αυστρία": "AUT", "αυστριας": "AUT",
    "belgium": "BEL", "βέλγιο": "BEL", "βελγιο": "BEL",
    "denmark": "DNK", "δανία": "DNK", "δανια": "DNK",
    "finland": "FIN", "φινλανδία": "FIN", "φινλανδια": "FIN",
    "germany": "DEU", "γερμανία": "DEU", "γερμανια": "DEU",
    "netherlands": "NLD", "ολλανδία": "NLD", "ολλανδια": "NLD",
    "sweden": "SWE", "σουηδία": "SWE", "σουηδια": "SWE",
    "france": "FRA", "γαλλία": "FRA", "γαλλια": "FRA",
    "italy": "ITA", "ιταλία": "ITA", "ιταλια": "ITA",
    "spain": "ESP", "ισπανία": "ESP", "ισπανια": "ESP",
    "portugal": "PRT", "πορτογαλία": "PRT", "πορτογαλια": "PRT",
    "greece": "GRC", "ελλάδα": "GRC", "ελλαδα": "GRC",
    "bulgaria": "BGR", "βουλγαρία": "BGR", "βουλγαρια": "BGR",
    "croatia": "HRV", "κροατία": "HRV", "κροατια": "HRV",
    "czech": "CZE", "τσεχία": "CZE", "τσεχια": "CZE",
    "estonia": "EST", "εσθονία": "EST", "εσθονια": "EST",
    "hungary": "HUN", "ουγγαρία": "HUN", "ουγγαρια": "HUN",
    "latvia": "LVA", "λετονία": "LVA", "λετονια": "LVA",
    "lithuania": "LTU", "λιθουανία": "LTU", "λιθουανια": "LTU",
    "poland": "POL", "πολωνία": "POL", "πολωνια": "POL",
    "romania": "ROU", "ρουμανία": "ROU", "ρουμανια": "ROU",
    "slovakia": "SVK", "σλοβακία": "SVK", "σλοβακια": "SVK",
    "slovenia": "SVN", "σλοβενία": "SVN", "σλοβενια": "SVN",
}

# Trigger words for the "news" skill's on-demand fetch (router.answer()):
# without one of these, a news question reads ONLY the persisted, batch-
# refreshed store (see news_aggregator.py's module docstring on why that
# split exists — a live fetch makes real network + LLM calls and shouldn't
# fire on every ordinary "any news?" question).
_LIVE_FETCH_WORDS = (
    "now", "right now", "fresh", "up to date", "up-to-date", "live",
    "fetch", "search for", "look up", "check now",
    "τώρα", "άμεσα", "φέρε", "ψάξε", "βρες", "ζωντανά",
)


def extract_countries(question: str) -> list[str]:
    """ISO3 codes of the countries the question asks about, by name or by adjective ("ελληνικούς κλάδους", "Greek
    firms"), in the order first mentioned (core/country_request.py)."""
    from .country_request import extract
    return extract(question)


# words that are an ordinary part of a sentence unless something next to them makes them a sector
_WORD_NEEDS = {"information": r"\s+(?:&|and)\s+communication|\s+(?:technolog|services|sector|industry)",
               "communication": r"\s*(?:s\b|\s+(?:sector|services|technolog|industry))",
               "trade": r"(?![- ]?offs?\b)"}


def _word_positions(word: str, q: str) -> list[tuple[int, int]]:
    """Whole-word starts of a sector/product word: "ict" is not in "predict", "tech" is in "technology"."""
    import re
    tail = _WORD_NEEDS.get(word, r"(?!\w)" if len(word) <= 3 else "")
    return [(m.start(), m.start() + len(word)) for m in re.finditer(rf"(?<!\w){re.escape(word)}(?:{tail})", q)]


def sector_words(question: str) -> dict[str, list[str]]:
    """Sectors named by a word ("furniture", "κατασκευές" ...), split by what the sentence says about them:
    {"requested": [...], "excluded": [...]}. Codes and the numbers of a what-if scenario are masked first, so
    "an increase in energy prices of 10%" describes a shock, never the energy sector."""
    from .scenario import mask as mask_scenario
    from .sector_request import mask_codes, role_at
    text = mask_scenario(mask_codes(question or ""))
    q = text.lower()
    if len(q) != len(text):                       # a few letters change length when lower-cased: positions must match
        text = q
    out: dict[str, list[str]] = {"requested": [], "excluded": []}
    # sub-sector/product words first, so "furniture" resolves to C31-C33, not just generic "C"
    for table in (_SUBSECTOR_WORDS, _SECTOR_WORDS):
        for w, sec in table.items():
            for a, b in _word_positions(w, q):
                role = role_at(text, a, b)
                bucket = out["excluded"] if role == "excluded" else None if role == "forbidden_only" else out["requested"]
                if bucket is not None and sec not in bucket:
                    bucket.append(sec)
    out["requested"] = [s for s in out["requested"] if s not in out["excluded"]]
    return out


def extract_sectors(question: str) -> list[str]:
    """The NACE sectors a question ASKS FOR, codes first (whole codes, in the user's order: "R–S" is the band
    R-S and "C10–C12" is never "C"), then friendly words like 'manufacturing' or 'furniture'.

    A sector that is ruled out ("εκτός του M") or named only to forbid choosing it alone ("μην επιλέξεις μόνο
    τον M") is not in the list, and neither is a letter used as a symbol ("N = no investment"): see
    core/sector_request.py for the reading rules and parse_constraints() for the rest of the structure."""
    from .sector_request import parse_constraints
    c = parse_constraints(question)
    found = [s for s in c["requested_sectors"]]
    for s in sector_words(question)["requested"]:
        if s not in found and s not in c["excluded_sectors"]:
            found.append(s)
    return found


# Build-vs-buy / greenfield-vs-M&A questions ("should I set up from scratch or
# acquire?") have exactly one place in KAIROS that can answer them honestly:
# full_recommendation, via fdi.py's real OECD net-FDI-flow signal plus its
# explicit "this is NOT a greenfield-vs-M&A split — no public source publishes
# that" caveat (see fdi.py's module docstring, decision.py's agent_output
# system prompt). No other skill even attempts this question, and the LLM
# router was observed picking 'startup_scaleup' for it (a country-ranking/
# timing skill, unrelated) — hence a hard precedence rule rather than leaving
# it to the LLM's judgment call, same convention as the variable-codes rule
# below.
_BUILD_VS_BUY_WORDS = (
    "greenfield", "brownfield", "m&a", "merger", "mergers", "acquisition",
    "acquisitions", "build vs buy", "build-vs-buy", "buy vs build",
    "buy-vs-build", "εξαγορ", "συγχών", "από το μηδέν", "απο το μηδεν",
    "απο μηδεν",
)


def _keyword_route(question: str, exclude: frozenset[str] = frozenset()) -> tuple[str, str]:
    q = question.lower()
    best, score = None, 0.0
    for s in SKILLS:
        if s.id in exclude:
            continue
        # weight by keyword length: specific phrases ("rule of law") outrank
        # generic single words ("crisis") that appear in many questions
        hits = sum(len(k) for k in s.keywords if k in q)
        if hits > score:
            best, score = s, hits
    if best is None:
        fallback = "full_recommendation" if "full_recommendation" not in exclude else None
        if fallback is None:
            # Every candidate (incl. the universal fallback) was excluded —
            # only reachable from answer()'s one-shot reroute, which always
            # excludes a single already-rejected skill, so some other skill
            # still remains; return the skill catalog's first entry rather
            # than crash.
            fallback = next(s.id for s in SKILLS if s.id not in exclude)
        return fallback, "No specific intent matched; running the full cycle."
    return best.id, f"Matched keywords for '{best.title}' (weight {score:.0f})."


# words that make a question a resilience question (as opposed to e.g. investment across all sectors)
_RESILIENCE_INTENT = ("resilien", "ανθεκτικ", "withstand", "varieties of capitalism", "voc ")


def route(question: str, exclude: frozenset[str] = frozenset()) -> dict:
    """Return {skill_id, rationale, source} for a question.

    `exclude`: skill ids to not consider — used by answer()'s one-shot
    reroute after critique_skill_choice() flags the first pick "questionable",
    so the retry can't just pick the same rejected skill again."""
    # A request to DISCUSS results that already exist ("do not rerun the analysis ...") must never reach a
    # computational workflow, whatever else the wording mentions (all sectors, R², variable names).
    from .resilience_discussion import is_discussion_request
    if "resilience_discussion" not in exclude and is_discussion_request(question):
        return {"skill_id": "resilience_discussion",
                "rationale": "Discussion/interpretation of existing structured results -> discussion-only "
                             "route (no analysis is rerun).",
                "source": "rule"}
    # A payoff table written in the question is solved by code (core/user_game.py); the fixed competition game and
    # the RL policy answer a different question.
    from .user_game import has_user_game
    if "user_game" not in exclude and has_user_game(question):
        return {"skill_id": "user_game",
                "rationale": "The question is about a game with its own payoffs -> exact deterministic solution of that game, or what is missing from it.",
                "source": "rule", "locked": True}
    # An explicit supply-chain disruption, imported-input cost shock or upstream exposure comes before the variable
    # rule below: such a question mentions "intermediate inputs" and "production" without asking for statistics on them.
    from .workflow_plan import is_supply_chain_request
    if "supply_chain_risk" not in exclude and is_supply_chain_request(question):
        return {"skill_id": "supply_chain_risk",
                "rationale": "Explicit supply-chain or imported-input shock question -> supply-chain workflow.",
                "source": "rule", "locked": True}
    from . import investment
    if "variable_analysis" not in exclude and investment.alone(question):
        return {"skill_id": "variable_analysis", "rationale": "Annual real investment by sector -> variable analysis of the investment volume.",
                "source": "rule", "locked": True}
    # Hard precedence: if the question names actual workbook variable codes
    # (VA_Q, COMP, I_RD...), it's an econometrics request — route there directly,
    # so "correlation" doesn't get pulled to cross-sector spillovers.
    try:
        from ..data.variables import extract_variable_codes
        if ("variable_analysis" not in exclude and len(extract_variable_codes(question)) >= 1
                and any(kw in question.lower() for kw in
                        ("corr", "συσχέτ", "matrix", "πίνακ", "elasticit", "ελαστικ",
                         "relationship", "σχέσ", "granger", "adf", "stationar", "στάσιμ",
                         "analyse", "analyze", "ανάλυσε", "μεταβλητ", "variable"))):
            return {"skill_id": "variable_analysis",
                    "rationale": "explicit data variables named", "source": "rule"}
    except Exception:  # noqa: BLE001
        pass
    # Capital–labour / automation questions have their own descriptive workflow; resilience questions never
    # reach it (is_capital_labour_request excludes them) and discussion-only requests were decided above.
    from .capital_labour import is_capital_labour_request
    if "capital_labour" not in exclude and is_capital_labour_request(question):
        return {"skill_id": "capital_labour",
                "rationale": "Capital–labour / automation question -> descriptive co-movement workflow "
                             "(substitution and automation are reported as not estimable / not assessed unless the data support them).",
                "source": "rule", "locked": True}
    if "full_recommendation" not in exclude and any(
            kw in question.lower() for kw in _BUILD_VS_BUY_WORDS):
        return {"skill_id": "full_recommendation",
                "rationale": "Greenfield-vs-acquisition/M&A question — only "
                             "full_recommendation surfaces real FDI-flow data "
                             "and the honest caveat that no public source "
                             "publishes a greenfield-vs-M&A split.",
                "source": "rule"}
    # A resilience question about ALL/every sector must reach the all-sectors workflow, not the
    # single-sector one (which would silently analyse one sector, usually M).
    from .resilience_all import wants_all_sectors
    if ("resilience_all" not in exclude and wants_all_sectors(question)
            and any(kw in question.lower() for kw in _RESILIENCE_INTENT)):
        return {"skill_id": "resilience_all",
                "rationale": "Resilience question covering all sectors -> all-sectors workflow "
                             "(one analysis per supported sector, then a cross-sector synthesis).",
                "source": "rule", "locked": True}
    # A resilience question that NAMES several sectors by code ("C10–C12, R–S and M") is the multi-sector
    # workflow over exactly those sectors — never a single-sector run on the first or on a stray letter.
    from .sector_request import multi_sector_request
    if "resilience_all" not in exclude and multi_sector_request(question):
        return {"skill_id": "resilience_all",
                "rationale": "Resilience question naming several sectors -> multi-sector workflow "
                             "over exactly the sectors named.",
                "source": "rule", "locked": True}
    # A workflow the question names, when it is the only one or already contains the others named, is not a model's choice:
    # a wrong guess here used to leave a supported workflow out and run another one.
    from .home_base import detect as home_base_of
    from .workflow_plan import direct_workflow
    direct = direct_workflow(question)
    if direct and direct not in exclude and not home_base_of(question, None)["existing_business"]:
        return {"skill_id": direct, "rationale": f"The question names this workflow -> {SKILL_BY_ID[direct].title}.",
                "source": "rule", "locked": True}
    llm = get_llm()
    if llm.available:
        catalog = "\n".join(f"- {s.id}: {s.title} — {s.description}"
                            for s in SKILLS if s.id not in exclude)
        out = llm.json(
            system=("You are a router for a strategic decision-support system. "
                    "Choose the single best skill to answer the user's question. "
                    "Prefer the most SPECIFIC skill that directly answers what was "
                    "asked, even for broad questions like an investment "
                    "recommendation — 'full_recommendation' is the targeted answer "
                    "for those. Some skills take 20-30 minutes (they say so in "
                    "their description); never choose one of those unless the "
                    "user explicitly asked for exactly that (e.g. a full "
                    "framework demo or audit).\n"
                    "Skills:\n" + catalog),
            user=(f'User question: "{question}"\n'
                  'Return {"skill_id": "<one id from the list>", '
                  '"rationale": "<one sentence why>"}'),
            agent="router",
        )
        if out and out.get("skill_id") in SKILL_BY_ID and out["skill_id"] not in exclude:
            return {"skill_id": out["skill_id"],
                    "rationale": out.get("rationale", ""), "source": "llm"}
    sid, why = _keyword_route(question, exclude)
    return {"skill_id": sid, "rationale": why, "source": "keyword"}


def _previous_vintage(sector: str, quarter: str):
    """The most recent stored twin for `sector` from a quarter before `quarter`,
    so "what changed?" compares against real history instead of re-syncing the
    same quarter and reporting no change."""
    from ..core import twin as TW
    earlier = [q for q in (p.stem.split("_", 2)[-1]
                           for p in TW.twin_dir().glob(f"twin_{sector}_*.json"))
               if q < quarter]
    return TW.load(sector, max(earlier)) if earlier else None


def run_skill(skill_id: str, sector: str = "M", quarter: str = current_quarter(),
              state: KairosState | None = None) -> KairosState:
    skill = SKILL_BY_ID[skill_id]
    s = state or new_state(sector, quarter)
    for name in skill.agents:
        s = AGENTS[name](s)
        critic_fn = CRITICS_AFTER.get(name)
        if critic_fn is not None:
            s = critic_fn(s)
    return s


# Skills whose answer doesn't depend on which sector is analysed — everything
# else runs on a sector-country panel, so with no sector in the question (and
# none passed by the caller) answer() asks instead of silently defaulting.
_SECTOR_AGNOSTIC_SKILLS = frozenset({
    "dgp_benchmark", "dgp_novelty", "source_diagnostic", "leading_diagnostic",
    "rl_evaluation", "news", "data_sources",
    "resilience_all",            # covers every sector by construction: never asks for one, never defaults to one
    "resilience_discussion",     # works on supplied structured results: no sector, no data
    "capital_labour",            # all sections unless sectors are named: never asks for one, never defaults to one
    "user_game",                 # the user's own payoffs: no sector, no data
})
# answers whose `sectors_used` is not a list of analysed sectors when none was named
_NO_SECTOR_RESULT = frozenset({"dgp_benchmark", "dgp_novelty", "rl_evaluation", "data_sources", "user_game",
                               "resilience_discussion"})

_COMPARES = re.compile(r"\bcompar\w*|\bversus\b|\bvs\.?(?!\w)|\bbetween\b|\bboth\b|σύγκρι\w*|συγκρ[ιί]\w*|μεταξύ|έναντι", re.I)

# "Which sector should I invest in?" — the question asks US to pick the sector.
_SECTOR_CHOICE_RE = None


def _asks_which_sector(question: str) -> bool:
    import re
    global _SECTOR_CHOICE_RE
    if _SECTOR_CHOICE_RE is None:
        _SECTOR_CHOICE_RE = re.compile(
            r"\b(which|what|best|top)\b[^?.]{0,40}\bsectors?\b"
            r"|\bsectors?\b[^?.]{0,40}\b(best|top|most)\b"
            r"|ποι(ο|ος|α|ον)\s+(τομ[έε]α|κλ[άα]δο)|σε\s+ποι(ο|ον)\s+(τομ[έε]α|κλ[άα]δο)",
            re.IGNORECASE)
    return bool(_SECTOR_CHOICE_RE.search(question))


def _which_sector_text(question: str) -> str:
    import re
    from ..data.loader import NACE_SECTORS
    options = ", ".join(f"{c} — {n}" for c, n in NACE_SECTORS.items())
    if re.search(r"[\u0370-\u03ff]", question):
        return ("Για αυτό το ερώτημα το KAIROS αναλύει έναν κλάδο κάθε φορά και δεν κατατάσσει τους κλάδους μεταξύ τους. Δεν διαλέγω κλάδο στη θέση σου. "
                "Γράψε ποιον να αναλύσω (π.χ. «κλάδος C»), ή ζήτησε σύγκριση ανθεκτικότητας σε όλους τους κλάδους.\n\nΔιαθέσιμοι τομείς: " + options)
    return ("For this question KAIROS analyses one sector at a time and does not rank sectors against each other. I will not pick one for you. "
            "Name the one to analyse (e.g. “sector C”), or ask for a resilience comparison across all sectors.\n\nAvailable sectors: " + options)


def _clarification_text(question: str) -> str:
    import re
    from ..data.loader import NACE_SECTORS
    options = ", ".join(f"{c} — {n}" for c, n in NACE_SECTORS.items())
    if re.search(r"[\u0370-\u03ff]", question):
        return ("Για ποιον τομέα να τρέξω την ανάλυση; Γράψε τον στο μήνυμά σου "
                "(π.χ. «τομέας C» ή «μεταποίηση»).\n\nΔιαθέσιμοι τομείς: " + options)
    return ("Which sector should I analyse? Name it in your message "
            "(e.g. “sector C” or “manufacturing”).\n\nAvailable sectors: " + options)


def answer(question: str, sector: str | None = None, quarter: str = current_quarter(),
           on_progress=None, home_country: str | None = None,
           skill_id: str | None = None, sector_locked: bool = False,
           no_home: bool = False, product_text: str | None = None,
           multi_sector: dict | None = None, context: dict | None = None) -> dict:
    """Answer one question with one workflow, or with a plan of several (core/workflow_plan.py), and attach the
    coverage contract and the review that follows from it (core/coverage.py). See _answer_one for the arguments."""
    from . import coverage as COV
    from .text_qa import question_language
    from .workflow_plan import main_request_unsupported, make_plan
    el = question_language(question) == "el"
    free = skill_id in (None, PLAN) and not _is_discussion(question)       # no single workflow was fixed by the caller
    plan = make_plan(question) if free else _with_investment(question, skill_id) if multi_sector is not None else None
    if plan is not None:
        result = _run_plan(plan, question, sector, quarter, on_progress, home_country, multi_sector)
    elif free and main_request_unsupported(question) is not None:
        # nothing the application has answers this: it says what is missing, and no other workflow runs in its place
        result = {"question": question, "skill_id": COV.UNSUPPORTED, "skill_title": "Unsupported request",
                  "rationale": "The main request has no workflow; nothing was run in its place.", "router_source": "rule",
                  "router_critic": {"verdict": "not_evaluated", "reasoning": "deterministic rule: no model call"}, "rerouted_from": None,
                  "agents_run": [], "state": {}, "sectors_used": []}
    else:
        result = _answer_one(question, sector=sector, quarter=quarter, on_progress=on_progress, home_country=home_country,
                             skill_id=skill_id, sector_locked=sector_locked, no_home=no_home, product_text=product_text,
                             multi_sector=multi_sector, context=context)
    asked = (multi_sector or {}).get("sectors")
    if asked is None and multi_sector is not None:       # the explicit all-sectors mode of the API
        from .resilience_all import resolve_requested
        asked = resolve_requested(None, multi_sector.get("scope", "sections"))[0]
    if asked is None and sector_locked and sector:       # the sector came from the user's own answer to a question
        asked = [sector]
    if asked is None:                                    # sectors given in words, or ruled out in words: the coverage of the codes cannot see them
        asked = result.get("resolved_sectors")
    result["coverage"] = COV.build(question, result, el, plan=plan, requested_sectors=asked, notes=result.pop("coverage_notes", None))
    result["router_critic"] = COV.review(result["coverage"], result.get("router_critic"), el, bool(result.pop("router_locked", False)))
    return result


def _is_discussion(question: str) -> bool:
    from .resilience_discussion import is_discussion_request
    return is_discussion_request(question)


def _with_investment(question: str, skill_id: str) -> dict | None:
    """The all-sectors mode of the API names one workflow. When its question also asks for annual real investment, that runs beside it,
    and so does every other workflow the question names."""
    from .investment import read
    from .workflow_plan import make_plan, requested_workflows
    if read(question) is None or skill_id == "variable_analysis":
        return None
    plan = make_plan(question) or {"mode": "combined", "run": [], "requested": requested_workflows(question), "named": requested_workflows(question)}
    return {**plan, **{k: list(dict.fromkeys([*plan[k], skill_id, "variable_analysis"])) for k in ("run", "requested", "named")}}


def _ask_variables(question: str, intended: str, **review) -> dict:
    """The question back when it asks for annual real investment and does not define a variable (core/investment.py)."""
    from .investment import clarification
    from .text_qa import question_language
    return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed",
            "rationale": "The question names annual real investment and does not define every variable.", "needs_clarification": True, "slot": "variables",
            "intended_skill": intended, "clarification": clarification(question, question_language(question) == "el"), "router_critic": None, "rerouted_from": None, **review}


def _ask_sectors(question: str, unknown: list[str], intended: str, **review) -> dict:
    """The question back when it lists something as a sector that is none (core/investment.unread)."""
    from .investment import _mentions, unread_clarification
    from .text_qa import question_language
    return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed", "rationale": "The question lists something as a sector that is not a known one.",
            "needs_clarification": True, "slot": "sector_codes", "intended_skill": intended, "router_critic": None, "rerouted_from": None,
            "clarification": unread_clarification(list(dict.fromkeys(m["code"] for m in _mentions(question))), unknown, question_language(question) == "el", reply=False), **review}


def _run_plan(plan: dict, question: str, sector: str | None, quarter: str, on_progress, home_country: str | None, multi_sector: dict | None = None) -> dict:
    """Run the planned workflows one after the other. One that fails is reported and never stops the others, and a
    single-sector workflow never decides a sector silently: it runs on the first sector the user named. In a general
    request without one it runs on the reference sector, which the answer states (or not at all, when the question
    excludes it); when the user named the workflows one by one, the answer asks for the sector. ``multi_sector``: the sectors of the
    API's own field, which come before the question's words."""
    from .cancel import JobCancelled
    from .obs import fields, get_logger
    from .sector_request import clarification_text, expand_all, parse_constraints
    from .text_qa import question_language
    from . import investment as INV
    from .workflow_plan import MULTI_SECTOR
    el = question_language(question) == "el"
    cons = parse_constraints(question)
    flow = INV.read(question) if "variable_analysis" in plan["run"] else None
    # the request's `sector` field names a sector, unless the question itself asks for every one
    named = (INV.named(question) if flow else cons["requested_sectors"]) or ([sector] if sector and not cons["all_sectors"] else [])
    if multi_sector is not None:
        from .resilience_all import resolve_requested
        named = resolve_requested(multi_sector.get("sectors"), multi_sector.get("scope", "sections"))[0]
    elif not named and not cons["all_sectors"] and not flow:   # "in manufacturing": a sector given as a word
        named = [s for s in extract_sectors(question) if s not in cons["excluded_sectors"]]
    if cons["unsupported"] and multi_sector is None:
        return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed",
                "rationale": "A sector code in the question is not supported.", "needs_clarification": True,
                "slot": "sector_codes", "intended_skill": plan["run"][0],
                "clarification": clarification_text({"unsupported": cons["unsupported"], "sectors": named}, el),
                "router_critic": None, "rerouted_from": None}
    unknown = INV.unread(question) if flow and multi_sector is None else []
    if unknown:
        return _ask_sectors(question, unknown, plan["run"][0])
    undefined = bool(flow and flow["missing"])       # annual real investment: compared with what, or in which asset?
    if undefined and plan["mode"] == "combined":
        return _ask_variables(question, PLAN)
    every = (*MULTI_SECTOR, "variable_analysis") if flow else MULTI_SECTOR       # investment is analysed in each sector of the request
    single = [w for w in plan["run"] if w not in every or (flow and w == "variable_analysis" and INV.scope(question) == "none")]
    if plan["mode"] == "combined" and not named and any(w != "showcase" and w not in _SECTOR_AGNOSTIC_SKILLS for w in single):
        # several workflows that analyse one sector each, and no sector: ask, never fill in the reference one
        return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed", "rationale": "No sector named in the question.",
                "needs_clarification": True, "slot": "sector", "intended_skill": PLAN, "clarification": _clarification_text(question),
                "router_critic": None, "rerouted_from": None}
    many = named or (INV.every(question) if flow else expand_all(cons["excluded_sectors"]))
    assumed: list[str] = []
    notes: list[dict] = []
    jobs_ = []
    one = named[0] if named else REFERENCE_SECTOR
    for wf in plan["run"]:
        if wf == "variable_analysis" and undefined:
            notes.append(_plan_note("investment_flows", el, "CLARIFICATION_REQUIRED", True, *INV.ASKED[flow["missing"]]))
            continue
        if wf in every:
            jobs_.append((wf, len(many), {"sector": None, "multi_sector": {"sectors": many, "scope": "sections"}}))
            continue
        steps = 18 if wf == "showcase" else 1
        if wf in _NO_SECTOR_RESULT:
            jobs_.append((wf, steps, {"sector": None, "sector_locked": True}))
            continue
        if wf == "leading_diagnostic":                 # groups of countries, whatever the sector; only its news indicator is read for one
            jobs_.append((wf, steps, {"sector": one, "sector_locked": True}))
            continue
        if not named and one in cons["excluded_sectors"]:
            notes.append(_plan_note(wf, el, "CLARIFICATION_REQUIRED", wf in plan["named"],
                                    f"τρέχει για έναν κλάδο και δεν ορίστηκε ποιος· ο κλάδος αναφοράς {one} εξαιρέθηκε και δεν επιλέχθηκε άλλος",
                                    f"it runs on one sector and none was named; the reference sector {one} is excluded and no other was chosen"))
            continue
        if not named and one not in assumed:
            assumed.append(one)
        rest = [s for s in many if s != one]
        if rest and (wf == "showcase" or plan["mode"] == "combined"):       # a general request says it once, for the showcase
            notes.append(_plan_note(wf, el, "WORKFLOW_LIMIT", bool(named),
                                    f"τρέχει για έναν κλάδο κάθε φορά· δεν έτρεξε για τους υπόλοιπους {len(rest)} κλάδους",
                                    f"it runs on one sector at a time; it did not run for the other {len(rest)} sectors", " [υπόλοιποι κλάδοι]" if el else " [other sectors]"))
        jobs_.append((wf, steps, {"sector": one, "sector_locked": True}))
    total, done, parts = sum(n for _, n, _ in jobs_), 0, []
    for wf, n, kw in jobs_:
        def progress(i, t, name, _base=done, _n=n, _wf=wf):
            if on_progress:
                on_progress(min(_base + max(i, 0), total), total, f"{_wf}: {name}")
        try:
            if n == 1:                                  # no steps of its own: say what starts (and stop here if the job was cancelled)
                progress(0, n, SKILL_BY_ID[wf].title)
            part = _answer_one(question, quarter=quarter, on_progress=progress, home_country=home_country, skill_id=wf, planned=True, **kw)
            part["brief"] = plan["mode"] == "all"       # its deterministic text stands without a model's narrative
        except JobCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            get_logger("plan").exception("planned workflow failed", extra=fields(workflow=wf, error_type=type(e).__name__))
            part = {"question": question, "skill_id": wf, "skill_title": SKILL_BY_ID[wf].title, "state": {},
                    "component_error": f"{type(e).__name__}"}
        parts.append(part)
        done += n
    used: list[str] = []
    for p in parts:
        used += [s for s in p.get("sectors_used") or [] if s not in used]
    titles = ", ".join(SKILL_BY_ID[w].title for w, _, _ in jobs_)
    return {"question": question, "skill_id": "multi_workflow", "skill_title": "Several workflows",
            "rationale": f"The question asks for several workflows -> plan: {titles}.", "router_source": "rule", "plan": plan,
            "router_critic": {"verdict": "not_evaluated", "reasoning": "deterministic plan: no model call"}, "rerouted_from": None,
            "agents_run": [], "state": {}, "components": parts, "sectors_used": used, "assumed_sectors": assumed, "coverage_notes": notes,
            "resolved_sectors": INV.unseen(question, many) if flow and multi_sector is None else None}


# The panel's documented default sector. It may stand in for a missing choice only in a plan, only for a workflow that
# cannot run without one, and only while the answer says so.
REFERENCE_SECTOR = "M"


# the skill id of a flow that waits for the sector of a plan (core/conversation.py passes it back unchanged)
PLAN = "multi_workflow"


def _plan_note(workflow: str, el: bool, code: str, explicit: bool, reason_el: str, reason_en: str, suffix: str = "") -> dict:
    from .coverage import label
    return {"workflow": workflow + suffix, "label": label(workflow, el) + suffix, "reason": reason_el if el else reason_en, "reason_code": code,
            "explicit": explicit}


def _answer_one(question: str, sector: str | None = None, quarter: str = current_quarter(),
                on_progress=None, home_country: str | None = None,
                skill_id: str | None = None, sector_locked: bool = False,
                no_home: bool = False, product_text: str | None = None,
                multi_sector: dict | None = None, context: dict | None = None, planned: bool = False) -> dict:
    """Full router pass: choose skill, run it, return result + transparency.

    `planned`: one part of a larger request. It must not write shared state, so the on-demand news search of
    `full_recommendation`, which adds to the news store, is left out.

    `sector=None` means the caller didn't pick one: the sector must then come
    from the question text, otherwise a `{"needs_clarification": True, ...}`
    result is returned instead of guessing a default."""
    # Discussion-only requests are answered from `context` (structured results already in the conversation)
    # and never reach the router critic, a sector slot, a data loader or any analysis.
    if skill_id in (None, "resilience_discussion"):
        from .resilience_discussion import discuss, is_discussion_request
        if skill_id == "resilience_discussion" or is_discussion_request(question):
            d = discuss(question, context)
            skill = SKILL_BY_ID["resilience_discussion"]
            base = {"question": question, "skill_id": skill.id, "skill_title": skill.title,
                    "rationale": "Discussion of existing structured results; no analysis was rerun.",
                    "router_source": "rule", "router_critic": {"verdict": "not_evaluated",
                                                               "reasoning": "discussion-only route: no model call"},
                    "rerouted_from": None}
            if d["status"] == "needs_input":
                return {**base, "skill_id": "clarify", "skill_title": "Clarification needed",
                        "needs_clarification": True, "slot": "structured_results",
                        "intended_skill": skill.id, "clarification": d["text"]}
            return {**base, "agents_run": [], "state": {}, "resilience_discussion": d,
                    "discussion_context": context, "sectors_used": d["sectors"]}
    # Conversation continuity (core/conversation.py): while a clarification flow is active the
    # orchestrator passes the skill chosen for the ORIGINAL question, so the router is bypassed —
    # a slot answer ("food", "Sector I") can never be re-routed to a different skill.
    # `sector_locked`: the sector was supplied as an explicit slot answer and wins over any
    # sector/product word the original question happens to contain.
    # every branch below reads extract_sectors(question); with a locked slot answer none of them
    # may override it from words in the original question
    _global_extract = globals()["extract_sectors"]
    extract_sectors = (lambda q: []) if sector_locked else _global_extract   # noqa: F841
    forced = skill_id if skill_id in SKILL_BY_ID else None
    if forced:
        decision = {"skill_id": forced, "source": "session",
                    "rationale": ("All-sectors mode requested explicitly." if forced == "resilience_all"
                                  else "Continuing the active conversation flow (router bypassed).")}
        skill = SKILL_BY_ID[forced]
        router_critic = {"verdict": "not_evaluated",
                         "reasoning": "router bypassed: clarification flow in progress"}
    else:
        decision = route(question)
        skill = SKILL_BY_ID[decision["skill_id"]]
        router_critic = critique_skill_choice(question, decision, skill.title, skill.description)
    # The critic above was previously pure transparency metadata — surfaced
    # to the caller but never acted on, so a question the critic itself
    # correctly flagged as mismatched (e.g. a build-vs-buy question routed to
    # the country-ranking 'startup_scaleup' skill) still got answered by the
    # wrong skill. One capped retry: exclude the rejected skill and ask again;
    # only switch if the retry *isn't itself* flagged "questionable" too, so
    # a genuinely ambiguous question can't flip-flop between two rejected
    # skills — this makes at most one extra LLM round-trip, never a loop.
    # A decision made by an explicit rule ("locked": the question names the workflow's own subject) is never
    # swapped for another workflow on a model's opinion: that would be a silent substitution.
    rerouted_from = None
    if not forced and not decision.get("locked") and router_critic.get("verdict") == "questionable":
        retry_decision = route(question, exclude=frozenset({decision["skill_id"]}))
        if retry_decision["skill_id"] != decision["skill_id"]:
            retry_skill = SKILL_BY_ID[retry_decision["skill_id"]]
            retry_critic = critique_skill_choice(
                question, retry_decision, retry_skill.title, retry_skill.description)
            if retry_critic.get("verdict") != "questionable":
                rerouted_from = {"skill_id": decision["skill_id"],
                                 "skill_title": skill.title,
                                 "reasoning": router_critic.get("reasoning")}
                decision, skill, router_critic = retry_decision, retry_skill, retry_critic
    from .resilience_all import wants_all_sectors
    from .sector_request import expand_all, parse_constraints
    cons = parse_constraints(question)
    if sector is not None and not sector_locked and sector in cons["excluded_sectors"]:
        sector = None                             # the question rules out the sector the request field carries
    if skill.id == "user_game":
        from .user_game import GameError, solve_question, unreadable
        return {"question": question, "skill_id": skill.id, "skill_title": skill.title, "rationale": decision["rationale"],
                "router_source": decision["source"], "router_critic": {"verdict": "not_evaluated", "reasoning": "rule: payoff table present"},
                "rerouted_from": None, "agents_run": [], "state": {}, "sectors_used": [],
                "user_game": solve_question(question) or unreadable(GameError(
                    "no payoff table that can be read", "η ερώτηση δεν δίνει πίνακα αποδοχών που να διαβάζεται", "no_table"))}
    if skill.id == "resilience" and not sector_locked and (
            wants_all_sectors(question) or (cons["forbid_single_sector"] and not cons["requested_sectors"])):
        # the single-sector workflow must never answer an all-sectors request, nor one that rules out a single sector
        skill = SKILL_BY_ID["resilience_all"]
        decision = {**decision, "skill_id": skill.id,
                    "rationale": "All-sectors resilience request -> all-sectors workflow."}
    from . import investment as INV
    flow = INV.read(question) if skill.id == "variable_analysis" else None      # annual real investment has its own variables
    if flow and flow["missing"]:
        return _ask_variables(question, skill.id, router_critic=router_critic, rerouted_from=rerouted_from)
    # every sector of the request: those of the plan, the user's own answer to a question, those the question names, or all it means
    flow_sectors = (((multi_sector or {}).get("sectors") or ([sector] if sector_locked and sector else INV.requested(question)) or ([sector] if sector else []))
                    if flow else [])
    named_request = None
    if skill.id in ("resilience", "resilience_all") and not sector_locked and forced != "resilience_all":
        from .sector_request import clarification_text, multi_sector_request
        from .text_qa import question_language
        named_request = multi_sector_request(question)
        if named_request and named_request["unsupported"]:
            # an unsupported / ambiguous code: ask, never run a different sector in its place
            return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed",
                    "rationale": "A sector code in the question is not supported.",
                    "needs_clarification": True, "slot": "sector_codes", "intended_skill": "resilience_all",
                    "clarification": clarification_text(named_request, question_language(question) == "el"),
                    "router_critic": router_critic, "rerouted_from": rerouted_from}
        if named_request:
            skill = SKILL_BY_ID["resilience_all"]
            decision = {**decision, "skill_id": skill.id,
                        "rationale": "Resilience question naming several sectors -> multi-sector workflow "
                                     "over exactly the sectors named."}
    unsupported_code = flow and cons["unsupported"] and not sector_locked and multi_sector is None
    unknown = INV.unread(question) if flow and not (sector_locked or multi_sector or unsupported_code) else []
    if unknown:
        return _ask_sectors(question, unknown, skill.id, router_critic=router_critic, rerouted_from=rerouted_from)
    if (sector is None and not extract_sectors(question) and not flow_sectors and skill.id not in _SECTOR_AGNOSTIC_SKILLS) or unsupported_code:
        if cons["unsupported"] and not sector_locked:       # a code that is not supported is named, never replaced
            from .sector_request import clarification_text as _codes_text
            from .text_qa import question_language
            return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed",
                    "rationale": "A sector code in the question is not supported.",
                    "needs_clarification": True, "slot": "sector_codes", "intended_skill": skill.id,
                    "clarification": _codes_text({"unsupported": cons["unsupported"], "sectors": cons["requested_sectors"] if flow else []}, bool(flow) and question_language(question) == "el"),
                    "router_critic": router_critic, "rerouted_from": rerouted_from}
        # No sector is chosen on the user's behalf, not even for "which sector should I ...?": the workflow
        # analyses one sector and does not rank them, so the answer says that and asks.
        return {"question": question, "skill_id": "clarify",
                "skill_title": "Clarification needed",
                "rationale": "No sector named in the question.",
                "needs_clarification": True, "slot": "sector", "intended_skill": skill.id,
                "clarification": (_which_sector_text(question) if _asks_which_sector(question) else _clarification_text(question)),
                "router_critic": router_critic, "rerouted_from": rerouted_from}
    context_only = sector is None           # a sector-agnostic workflow: "M" below only fills the state it carries along
    if sector is None:
        sector = REFERENCE_SECTOR
    extra = {}
    # Home-base awareness (core/home_base.py): a user who already runs a business
    # is not choosing among greenfield sites. "Where should I take my business?"
    # from such a user is a scale-up/relocation question even if the router sent
    # it to the generic recommendation.
    import re
    from . import home_base
    hb = home_base.detect(question, home_country)
    if no_home:      # the user could not name a home country: compare every market as greenfield
        hb = {**hb, "existing_business": False, "home_country": None}
    if (hb["existing_business"] and skill.id == "full_recommendation"
            and re.search(r"\b(where|which (country|countries|market|markets))\b|που\b|ποια (χωρα|αγορα)", home_base._norm(question))):
        skill = SKILL_BY_ID["startup_scaleup"]
        decision = {**decision, "skill_id": skill.id,
                    "rationale": "Existing business + 'where' question -> scale-up / relocation analysis."}
    if skill.id == "startup_scaleup" and hb["existing_business"] and hb["home_country"] is None:
        return {"question": question, "skill_id": "clarify",
                "skill_title": "Clarification needed",
                "rationale": "The question implies an existing business but names no home country.",
                "needs_clarification": True, "slot": "home_country", "intended_skill": skill.id,
                "clarification": home_base.clarification_text(question),
                "router_critic": router_critic, "rerouted_from": rerouted_from}
    extra["home_base"] = hb
    # A sector/sub-sector/product named directly in the question overrides
    # the caller-supplied `sector` (e.g. a UI dropdown default) — otherwise
    # "I make furniture, where should I produce it?" would silently analyze
    # whatever sector the dropdown happened to be left on instead of
    # furniture. Most skill branches below already did their own
    # extract_sectors() call for this reason; this makes it apply uniformly
    # (including the plain "else: run_skill(...)" skills that didn't).
    secs_named = extract_sectors(question)
    if secs_named and not sector_locked:
        sector, context_only = secs_named[0], False
    # the product-level RCA class comes from the question, or — when the product was only named in the user's
    # answer to a clarifying question ("feta") — from that answer, so the RCA does not depend on the wording
    rca_hint = extract_rca_hint(question) or (extract_rca_hint(product_text) if product_text else None)
    if skill.id == "resilience":
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.resilience import resilience_ranking, voc_explains_resilience
        extra["resilience"] = {"ranking": resilience_ranking(sec),
                               "voc": voc_explains_resilience(sec)}
        extra["sectors_used"] = [sec]
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "resilience_all":
        # Every supported sector, exactly once, from the sector registry. `sector` (which may
        # have defaulted to "M" above) is deliberately NOT used here.
        from ..core.resilience_all import run_all_sectors
        opts = multi_sector or {}
        wanted = opts.get("sectors") or (named_request["sectors"] if named_request else None)
        if wanted is None and multi_sector is None and cons["excluded_sectors"]:
            wanted = expand_all(cons["excluded_sectors"])
        ra = run_all_sectors(wanted, scope=opts.get("scope", "sections"), on_progress=on_progress)
        extra["resilience_all"] = ra
        extra["sectors_used"] = list(ra["requested_sectors"])
        state = {}
    elif skill.id == "capital_labour":
        from ..core import capital_labour as CL
        opts = multi_sector or {}
        req_ = CL.parse_request(question)
        if req_["unsupported"] and not opts.get("sectors"):
            # an unsupported code: ask, never run a different sector or an unrelated analysis
            return {"question": question, "skill_id": "clarify", "skill_title": "Clarification needed",
                    "rationale": "A sector code in the question is not supported.",
                    "needs_clarification": True, "slot": "sector_codes", "intended_skill": "capital_labour",
                    "clarification": CL.clarification_text(req_),
                    "router_critic": router_critic, "rerouted_from": rerouted_from}
        chosen = opts.get("sectors") or req_["sectors"] or None
        if chosen is None and multi_sector is None and cons["excluded_sectors"]:
            chosen = expand_all(cons["excluded_sectors"])
        cl = CL.run_capital_labour(chosen, scope=opts.get("scope", "sections"), on_progress=on_progress,
                                   countries=extract_countries(question))
        cl["request"] = {"intents": req_["intents"], "asks_unsupported_proxy": req_["asks_unsupported_proxy"]}
        extra["capital_labour"] = cl
        extra["sectors_used"] = list(cl["requested_sectors"])
        state = {}
    elif skill.id == "dgp_benchmark":
        from ..core.dgp_select import benchmark
        sel = "llm" if get_llm().available else "rule"
        extra["dgp_benchmark"] = benchmark(samples_per_dgp=30, selector=sel)
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "dgp_novelty":
        from ..core.dgp_select import benchmark_novelty
        sel = "llm" if get_llm().available else "rule"
        extra["dgp_novelty"] = benchmark_novelty(n_samples=30, selector=sel)
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "robustness":
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.advanced_econ import robustness_suite
        extra["robustness"] = robustness_suite(sec)
        extra["sectors_used"] = [sec]
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "cross_sector":
        secs = extract_sectors(question)
        if len(secs) == 0:
            # default to the thesis quartet if the user didn't name any
            secs = ["M", "J", "K", "C"]
        elif len(secs) == 1:
            # keep the named sector as target, pad with defaults for comparison
            secs = secs + [d for d in ["M", "J", "K", "C"] if d != secs[0]]
        from ..core.cross_sector import cross_sector_analysis
        extra["cross_sector"] = cross_sector_analysis(secs, target=secs[0])
        extra["sectors_used"] = secs
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))  # minimal context
    elif skill.id == "source_diagnostic":
        from .live_context import get_live, force_live
        # Same reasoning as convergence/quarterly_resilience below: this tool
        # is meaningless without live data, so force_live() overrides an
        # explicit live:false — surface that instead of silently ignoring it.
        if not get_live():
            extra["live_note"] = ("This analysis needs live nowcast source data and "
                                  "always fetches it — the 'Live data' toggle has no "
                                  "effect for this question.")
        force_live()
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.source_diagnostic import source_contribution
        extra["source_diag"] = source_contribution(sec)
        extra["sectors_used"] = [sec]
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "leading_diagnostic":
        from .live_context import get_live, force_live
        # Same reasoning as source_diagnostic/convergence above: OECD_CLI/
        # yield_curve/ESI are live-only fetchers with no offline synthetic
        # path, so force_live() and surface that the toggle has no effect.
        if not get_live():
            extra["live_note"] = ("This diagnostic needs live leading-indicator data and "
                                  "always fetches it — the 'Live data' toggle has no "
                                  "effect for this question.")
        force_live()
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.leading_diagnostic import diagnose_leading
        extra["leading_diag"] = diagnose_leading(news_sector=None if sec in cons["excluded_sectors"] else sec)
        # the indicators cover groups of countries: a sector is reported only when one of them, the news, was really read for it
        extra["sectors_used"] = list((extra["leading_diag"].get("scope") or {}).get("sectors") or [])
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "rl_evaluation":
        from ..rl.evaluate import rl_evaluation
        extra["rl_eval"] = rl_evaluation(episodes=200)
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "showcase":
        from .live_context import get_live
        # run_showcase() defaults to live=True and force_live()s internally
        # regardless of the request's toggle (it runs ~18 sub-analyses, most
        # of which need live data) — same as source_diagnostic/convergence
        # above, surface that instead of silently ignoring live:false.
        if not get_live():
            extra["live_note"] = ("This runs the full framework including several "
                                  "live-data-only analyses — the 'Live data' toggle "
                                  "has no effect here.")
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.showcase import run_showcase
        extra["showcase"] = run_showcase(sec, quarter, on_progress=on_progress)
        extra["sectors_used"] = [sec]
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "digital_twin":
        from ..core import twin as TW
        ql = question.lower()
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        # A twin question is a question about STORED state: read the vintage
        # rather than syncing a fresh one, so the answer cites the same
        # snapshot_id anything else that read the twin would have cited.
        current = TW.sync_or_load(sec, quarter)
        payload = {"state": current.to_dict(), "summary": current.summary_text()}
        if any(k in ql for k in ("changed", "change", "since", "άλλαξε", "από τότε")):
            prev = _previous_vintage(sec, quarter)
            payload["diff"] = (TW.diff(prev, current) if prev is not None else
                               {"error": "no earlier vintage stored for this sector yet"})
        extra["digital_twin"] = payload
        extra["sectors_used"] = [sec]
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "news":
        from ..core.news_aggregator import get_news_context, refresh_state, fetch_now
        ql = question.lower()
        secs = extract_sectors(question)
        sec = secs[0] if secs else None
        countries = extract_countries(question)
        country = countries[0] if countries else None
        # Only the persisted, batch-refreshed store by default (cheap: a disk
        # read). If the question explicitly asks for it right now/live, also
        # run one bounded on-demand fetch scoped to the named country/sector
        # before answering — see news_aggregator.fetch_now()'s docstring for
        # why this stays a single Google News call rather than a full sweep.
        live_fetch = (fetch_now(sector=sec, country=country)
                     if any(w in ql for w in _LIVE_FETCH_WORDS) else None)
        extra["news"] = {"articles": get_news_context(sector=sec, country=country, top_n=10),
                         "sector": sec, "country": country,
                         "live_fetch": live_fetch, "refresh": refresh_state()}
        extra["sectors_used"] = [sec] if sec else []
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "data_sources":
        from ..core.data_registry import SOURCES
        extra["data_sources"] = SOURCES
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "cross_country":
        from ..core.cross_country import cross_country_spillovers
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        extra["cross_country"] = cross_country_spillovers(sec)
        extra["sectors_used"] = [sec]
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "variable_analysis":
        from ..data.variables import extract_variable_codes
        from ..core.var_analysis import analyze_variables
        if flow:                                  # one analysis for each sector and each pair
            extra["var_analysis"] = INV.run(flow["investment"], INV.variables(question, flow), flow_sectors, on_progress)
            extra["sectors_used"] = list(extra["var_analysis"]["requested_sectors"])
            extra["resolved_sectors"] = INV.unseen(question, flow_sectors)
            state = {}
        else:
            secs = extract_sectors(question)
            sec = secs[0] if secs else sector
            codes = extract_variable_codes(question)
            extra["var_analysis"] = analyze_variables(codes, sector=sec)
            extra["sectors_used"] = [sec]
            from .state import new_state
            from ..agents.analytical import agent_setup
            state = agent_setup(new_state(sector, quarter))
    elif skill.id == "convergence":
        from .live_context import get_live, force_live
        # convergence_test()/fetch_gdp_per_capita() have no offline path at all
        # (deliberately — an "evidence tool" that refuses to fabricate rather
        # than silently degrading), so force_live() here doesn't actually
        # override anything the function itself checks; it always fetches
        # live regardless of the user's toggle. Surface that explicitly
        # instead of silently ignoring an explicit live:false request.
        if not get_live():
            extra["live_note"] = ("This analysis needs live World Bank/Eurostat data and "
                                  "always fetches it — the 'Live data' toggle has no "
                                  "effect for this question.")
        force_live()
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.convergence import convergence_test
        extra["convergence"] = convergence_test(sec)
        extra["sectors_used"] = [sec]
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "twin_montecarlo":
        import re
        from ..core import twin as TW
        from ..core import twin_mc as TWMC
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        # A Monte Carlo question is still a question about STORED state (like
        # digital_twin above) — read the vintage rather than syncing a fresh
        # one, so the batch is drawn against the same snapshot_id a plain
        # /twin read would cite.
        current = TW.sync_or_load(sec, quarter)
        ql = question.lower()
        m = re.search(r"(\d{2,4})\s*(σενάρι|scenario)", ql)
        n_scenarios = max(10, min(2000, int(m.group(1)))) if m else 300
        # Asymmetric/idiosyncratic-shock phrasing ("μια χώρα", "ασύμμετρ*",
        # "idiosyncratic", "πολιτική κρίση σε ..."): on top of the shared
        # systemic shock every scenario already applies, give each country
        # an independent per-scenario chance of its OWN extra shock — a
        # single fixed default strength/probability here (no per-country
        # NL extraction yet), reported in the response so it's never silent.
        idio_signal = bool(re.search(
            r"ασύμμετρ|idiosyncratic|μεμονωμέν|μια χώρα|μία χώρα|one country|"
            r"single country|specific country|συγκεκριμέν\w* χώρα", ql))
        idio_kwargs = ({"idio_prob": 0.15, "idio_crisis_prob_delta_mean": 0.3,
                       "idio_crisis_prob_delta_sd": 0.1} if idio_signal else {})
        extra["twin_mc"] = TWMC.simulate_batch(current, n_scenarios=n_scenarios, **idio_kwargs)
        extra["sectors_used"] = [sec]
        from .state import new_state
        state = new_state(sector, quarter)
    elif skill.id == "stress_test":
        ql = question.lower()
        if "2008" in ql or "gfc" in ql:
            shock, mult, name = -0.15, 2.5, "2008 GFC"
        elif "2020" in ql or "covid" in ql or "πανδημ" in ql:
            shock, mult, name = -0.20, 3.0, "2020 COVID"
        else:
            shock, mult, name = -0.10, 2.0, "moderate crisis"
        state = run_skill("forecast_growth", sector, quarter)
        extra["stress"] = {"preset": name, "growth_shock": shock,
                           "prob_multiplier": mult}
    elif skill.id == "mc2_backtest":
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.mc2_backtest import mc2_crisis_backtest
        # chat uses a lighter cap for responsiveness; CLI runs the full 20k
        extra["mc2"] = mc2_crisis_backtest(sec, tol=0.003, max_sims=5000)
        extra["sectors_used"] = [sec]
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "bootstrap_mcs":
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        from ..core.bootstrap_mcs import bootstrap_resilience_ci, mcs_forecast_methods
        extra["bootstrap_mcs"] = {"ci": bootstrap_resilience_ci(sec, n_boot=400),
                                  "mcs": mcs_forecast_methods(sec, n_boot=300)}
        extra["sectors_used"] = [sec]
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id in ("quarterly_resilience", "governance", "recovery"):
        from .live_context import get_live, force_live
        # Same as convergence above: these have no offline fallback at all,
        # so force_live() doesn't override anything the functions themselves
        # check — they always fetch live. Surface that when the user
        # explicitly asked for offline data instead of silently ignoring it.
        if not get_live():
            extra["live_note"] = ("This analysis needs live Eurostat/World Bank data and "
                                  "always fetches it — the 'Live data' toggle has no "
                                  "effect for this question.")
        force_live()
        secs = extract_sectors(question)
        sec = secs[0] if secs else sector
        extra["sectors_used"] = [sec]
        if skill.id == "quarterly_resilience":
            from ..core.quarterly_resilience import quarterly_voc_test
            extra["quarterly_resilience"] = quarterly_voc_test(sec)
        elif skill.id == "governance":
            from ..core.governance_resilience import governance_resilience
            extra["governance"] = governance_resilience(sec)
        else:
            from ..core.quarterly_resilience import recovery_voc_test
            extra["recovery"] = recovery_voc_test(sec)
            try:
                from ..core.governance_resilience import governance_recovery
                extra["recovery_governance"] = governance_recovery(sec)
            except Exception:  # noqa: BLE001
                pass
        from .state import new_state
        from ..agents.analytical import agent_setup
        state = agent_setup(new_state(sector, quarter))
    elif skill.id == "full_recommendation":
        from .state import new_state
        # home_country is threaded through for transparency; the CE_NPV ranking itself
        # still treats every country as greenfield (answer.py says so when it is set).
        init_state = new_state(sector, quarter, home_country=hb["home_country"],
                               question_mode=hb["mode"] if hb["home_country"] else None)
        if rca_hint:
            init_state["rca_nace_class"] = rca_hint
        state = run_skill(skill.id, sector, quarter, state=init_state)
        # Broad "where should I invest" / "I have a <product> company, where
        # should I sell it" questions often name no KAIROS sector at all — a
        # product like "energy drinks" has no NACE mapping here, and "which
        # sector should I invest in" is precisely asking US to name one. The
        # existing per-cell numbers plus explain()'s sector-scoped persisted
        # news (news_aggregator.get_news_context) already ground an answer
        # that DID name a sector; for one that didn't, do one quick LIVE
        # search on the question itself so the narrative has real-world
        # context to reason from instead of only the structured panel.
        #
        # Gated on "no sector named" rather than firing for every
        # full_recommendation question: this skill is also the keyword
        # router's default fallback for anything unmatched, so an
        # unconditional fetch here would fire a Google News call (+ added
        # latency) on totally unrelated questions too.
        if not extract_sectors(question) and not planned:
            from ..core.news_aggregator import fetch_now
            try:
                # extract=False: this is a fast grounding read, not a store
                # populate — skip the per-article LLM classification pass
                # (news_aggregator.refresh()'s expensive part) so this stays
                # a single synchronous Google News RSS call.
                extra["news"] = {"live_fetch": fetch_now(query=question, max_records=6,
                                                          extract=False),
                                 "query": question}
            except Exception:  # noqa: BLE001
                pass
    elif skill.id == "startup_scaleup":
        from .state import new_state
        init_state = new_state(sector, quarter, home_country=hb["home_country"],
                               question_mode=hb["mode"] if hb["home_country"] else None)
        if rca_hint:
            init_state["rca_nace_class"] = rca_hint
        state = run_skill(skill.id, sector, quarter, state=init_state)
    else:
        state = run_skill(skill.id, sector, quarter)
    # What was analysed is recorded from the run itself, for every workflow: the answer's sector labels, the API's
    # `sector` field and the coverage contract all read this, never the question's words again.
    if skill.id in _NO_SECTOR_RESULT or (context_only and "sectors_used" not in extra):
        extra["sectors_used"] = []
    else:
        extra.setdefault("sectors_used", [sector])
    if context_only and extra["sectors_used"] == [REFERENCE_SECTOR]:
        extra["assumed_sectors"] = [REFERENCE_SECTOR]        # nobody named it, so the answer says where it comes from
    if not cons["requested_sectors"] and not sector_locked:
        words = secs_named
        extra["requested_sector_words"] = (words if len(words) > 1 and _COMPARES.search(question) else
                                           [w for w in extra["sectors_used"] if w in words][:1])
    return {
        "question": question,
        "skill_id": skill.id,
        "skill_title": skill.title,
        "rationale": decision["rationale"],
        "router_source": decision["source"],
        "router_critic": router_critic,
        "router_locked": bool(decision.get("locked")),
        "rerouted_from": rerouted_from,
        "agents_run": skill.agents,
        "state": state,
        **extra,
    }
