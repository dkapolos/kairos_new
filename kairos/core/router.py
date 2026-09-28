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
    "ict": "J", "information": "J", "communication": "J", "tech": "J", "software": "J",
    "finance": "K", "financial": "K", "banking": "K", "insurance": "K",
    "kibs": "M", "professional": "M", "scientific": "M", "consulting": "M",
    "trade": "G", "retail": "G", "wholesale": "G",
    "construction": "F", "transport": "H", "education": "P", "health": "Q",
}

# EN + Greek country names -> ISO3, for scoping an on-demand news fetch
# (router.answer()'s "news" branch) to the country a question actually names.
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
    """ISO3 country codes named in the question (EN or Greek name), in the
    order first mentioned."""
    q = question.lower()
    found = []
    for w, iso3 in _COUNTRY_WORDS.items():
        if w in q and iso3 not in found:
            found.append(iso3)
    return found


def extract_sectors(question: str) -> list[str]:
    """Pull NACE sectors from a question. Recognizes single letters mentioned as
    'sector X' / 'sectors M, J' and friendly words like 'manufacturing'."""
    import re
    q = question.lower()
    found = []
    # explicit 'sector M' or 'sectors M, J and K'. Each letter is anchored with
    # \b so it must be a standalone token — without it, "sector manufacturing"
    # matched as sector M (grabbing just the word's first letter), and "sector
    # G risk"/"the sector M performance" spuriously pulled in the next word's
    # first letter too ("g r" / "m p"), adding bogus extra sectors.
    for m in re.findall(r"sectors?\s+([a-z]\b(?:\s*[,/&]\s*[a-z]\b|\s+and\s+[a-z]\b|\s+[a-z]\b)*)", q):
        for tok in re.split(r"[,/&]|\sand\s|\s+", m):
            tok = tok.strip().upper()
            if tok in _KNOWN_SECTORS and tok not in found:
                found.append(tok)
    # standalone capital letters in the ORIGINAL text like "M, J, K" — excludes
    # letters adjacent to '&' or another word-char, so common abbreviations like
    # "R&D" or "S&P" don't get silently misread as "sector R"/"sector S" (a real
    # bug: "relationship between R&D investment and value added" used to route
    # to sector R — Arts/entertainment — with no indication in the response that
    # a different sector than requested was actually used).
    # "I" and "A" are excluded outright: "I" is virtually always the English
    # pronoun ("Should I invest...", "Can I get...") and "A" is very often a
    # sentence-initial article ("A crisis in manufacturing?") — both verified
    # live to silently hijack completely unrelated questions onto sector I
    # (Accommodation & food) or A (Agriculture) instead of the sector the
    # question actually named. Sector A/I are still reachable via the explicit
    # "sector A"/"sector I" pattern above, or friendly words (hotels,
    # restaurants, tourism, hospitality, farming, agriculture, fishing).
    _PRONOUN_LIKE = {"I", "A"}
    for tok in re.findall(r"(?<![\w&])([A-Z])(?![\w&])", question):
        if tok in _PRONOUN_LIKE:
            continue
        if tok in _KNOWN_SECTORS and tok not in found:
            found.append(tok)
    # friendly words
    for w, sec in _SECTOR_WORDS.items():
        if w in q and sec not in found:
            found.append(sec)
    return found




def _catalog_text() -> str:
    return "\n".join(f"- {s.id}: {s.title} — {s.description}" for s in SKILLS)


def _keyword_route(question: str) -> tuple[str, str]:
    q = question.lower()
    best, score = None, 0.0
    for s in SKILLS:
        # weight by keyword length: specific phrases ("rule of law") outrank
        # generic single words ("crisis") that appear in many questions
        hits = sum(len(k) for k in s.keywords if k in q)
        if hits > score:
            best, score = s, hits
    if best is None:
        return "full_recommendation", "No specific intent matched; running the full cycle."
    return best.id, f"Matched keywords for '{best.title}' (weight {score:.0f})."


def route(question: str) -> dict:
    """Return {skill_id, rationale, source} for a question."""
    # Hard precedence: if the question names actual workbook variable codes
    # (VA_Q, COMP, I_RD...), it's an econometrics request — route there directly,
    # so "correlation" doesn't get pulled to cross-sector spillovers.
    try:
        from ..data.variables import extract_variable_codes
        if len(extract_variable_codes(question)) >= 1 and any(
            kw in question.lower() for kw in
            ("corr", "συσχέτ", "matrix", "πίνακ", "elasticit", "ελαστικ",
             "relationship", "σχέσ", "granger", "adf", "stationar", "στάσιμ",
             "analyse", "analyze", "ανάλυσε", "μεταβλητ", "variable")
        ):
            return {"skill_id": "variable_analysis",
                    "rationale": "explicit data variables named", "source": "rule"}
    except Exception:  # noqa: BLE001
        pass
    llm = get_llm()
    if llm.available:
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
                    "Skills:\n" + _catalog_text()),
            user=(f'User question: "{question}"\n'
                  'Return {"skill_id": "<one id from the list>", '
                  '"rationale": "<one sentence why>"}'),
            agent="router",
        )
        if out and out.get("skill_id") in SKILL_BY_ID:
            return {"skill_id": out["skill_id"],
                    "rationale": out.get("rationale", ""), "source": "llm"}
    sid, why = _keyword_route(question)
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


def answer(question: str, sector: str = "M", quarter: str = current_quarter(),
           on_progress=None) -> dict:
    """Full router pass: choose skill, run it, return result + transparency."""
    decision = route(question)
    skill = SKILL_BY_ID[decision["skill_id"]]
    router_critic = critique_skill_choice(question, decision, skill.title, skill.description)
    extra = {}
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
        extra["leading_diag"] = diagnose_leading(news_sector=sec)
        extra["sectors_used"] = [sec]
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
        state = run_skill(skill.id, sector, quarter)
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
        if not extract_sectors(question):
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
    else:
        state = run_skill(skill.id, sector, quarter)
    return {
        "question": question,
        "skill_id": skill.id,
        "skill_title": skill.title,
        "rationale": decision["rationale"],
        "router_source": decision["source"],
        "router_critic": router_critic,
        "agents_run": skill.agents,
        "state": state,
        **extra,
    }
