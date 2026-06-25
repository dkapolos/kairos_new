
## Walk-forward validation, resilience dashboard, MC-3 (new)

The institutional-resilience edge is now validated and visualised honestly:

```bash
# resilience scoring + walk-forward (out-of-sample) validation
python -m kairos.run resilience --sector M

# HTML dashboard of the edge (VoC colours, in-sample R², walk-forward verdict)
python -m kairos.run resilience-dashboard --sector M

# MC-3: block-bootstrap 95% CIs + Model Confidence Set
python -m kairos.run bootstrap-mcs --sector M
```

- **Walk-forward**: learns the VoC->resilience pattern on earlier crises only and
  predicts the next unseen crisis (Spearman ρ per held-out crisis). This is the
  honest test; in-sample R² overstates predictive power.
- **MC-3 bootstrap**: moving-block bootstrap CIs (preserve time dependence) +
  Hansen-Lunde-Nash Model Confidence Set for forecast methods.

Honest finding: in-sample institutions explain R²≈0.36-0.56 in knowledge sectors
(M/J/K), but walk-forward ρ≈0.16-0.26 and CME/MME bootstrap CIs overlap — the
signal points the right way but is weak on only 3 historical crises. Treat as
indicative, not proven.


## Institutional resilience scoring (the core product)

Measures, per sector-country cell, how well it withstood the historical crises
(2008 GFC, 2012 Euro debt, 2020 COVID) via real value-added drawdown, then tests
whether Varieties-of-Capitalism structure explains the differences.

```bash
python -m kairos.run resilience --sector K     # financial services
python -m kairos.run resilience --sector J     # ICT
```
Or in chat: "which countries are most resilient to crises in ICT?"

Empirical finding on the real EU KLEMS panel: VoC institutions explain resilience
strongly in services (R²≈0.46 ICT, 0.56 finance — CME economies most resilient)
but weakly in manufacturing (R²≈0.12), which is driven more by global value
chains than domestic institutions.

## Leading indicators (crisis timing)

`diagnose-leading` tests which signals actually lead crises. On the live panel,
the yield-curve spread leads (separation ≈1.16 SD) while the production index and
ESI are coincident/inverted. Fetchers: OECD CLI, ECB yield curve, Eurostat ESI.

```bash
KAIROS_NOWCAST_LIVE=1 python -m kairos.run diagnose-leading
```


### Data files — all now read as REAL data
Put these in `kairos/data/` and the loader reads them natively (no synthetic):
- `national_accounts_by_sector.xlsx` → VA_Q, EMP (sheet-per-sector, header row 2)
- `capital_accounts_by_sector.xlsx`  → I_GFCF (same layout)
- `CPI2025_Results.xlsx`              → CPI score (sheet "CPI Timeseries", header row 4, by ISO3; nearest-year fallback)
- `growth_proj_eci_rankings.csv`      → ECI (economic complexity)

Confirmed loading REAL data for CPI, ECI, EMP, I_GFCF, VA_Q across sectors
M, J, K, C, G. The CPI file needs the `calamine` engine (installed as a core dep)
because some builds trip openpyxl.

# KAIROS — Multi-Agent Strategic Decision-Support System

A runnable implementation of the KAIROS architecture: a **LangGraph orchestration**
of specialized agents (with a local **Ollama / Qwen3** LLM as the reasoning brain),
plus a **MADDPG multi-agent reinforcement-learning** competitive module.

Built to run on **Apple Silicon (M-series Mac)** — PyTorch uses the **MPS** backend,
no CUDA required. Ollama runs the LLM locally.

> Scope note: this is a *proof-of-concept skeleton*, not a production system. It runs
> end-to-end today on synthetic data and reads your real EU KLEMS / CPI / ECI files
> when present. Numbers it produces are illustrative until validated on real outcomes.

---

## 1. Prerequisites

### 1.1 Python
Python 3.10–3.12. Create a virtual environment:

```bash
cd kairos
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

### 1.2 Ollama + Qwen3 (the LLM brain)
Install Ollama from https://ollama.com (macOS app), then pull the model.
The **correct** Ollama tag is `qwen3:30b-a3b` (there is no "3.5"; "a3b" = MoE,
30.5B total / 3.3B active params). For better tool-following, the 2507 instruct
build is recommended:

```bash
# default used by this project:
ollama pull qwen3:30b-a3b

# (recommended, stronger instruction-following / tool use)
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M
```

Keep the server running in another terminal:
```bash
ollama serve
```

On a 32GB M5 the q4_K_M build (~19GB) fits comfortably alongside the OS.

### 1.3 Configure
Copy `.env.example` to `.env` and adjust if needed:
```bash
cp .env.example .env
```

---


### EU KLEMS file format (important)
The loader now reads the **real EU KLEMS layout**: one sheet per NACE sector,
with the title on row 1 and real headers on row 2 (`NACE Code, Geo Code, Country,
Year, COMP, EMP, ..., VA_Q`). Geo codes are Eurostat 2-letter (DE, EL, ...) and
are mapped to ISO3 automatically (EL→GRC, etc.). Sectors M, J, K, C, G all load
real VA_Q and EMP. Put `national_accounts_by_sector.xlsx` and
`capital_accounts_by_sector.xlsx` in `kairos/data/`. CPI/ECI/I_GFCF use synthetic
fallback until you add those files too.

## 2. Put your data in (optional — runs without it)

Drop your project files into `kairos/data/`. Recognized filenames:

| File | Used for |
|------|----------|
| `national_accounts_by_sector.xlsx` | VA_Q, EMP per country/sector/year |
| `capital_accounts_by_sector.xlsx`  | I_GFCF (capital input) |
| `CPI2025_Results.xlsx`             | Corruption Perceptions Index (institutional quality) |
| `growth_proj_eci_rankings.csv`     | ECI complexity + growth projections |
| `wgidataset_with_sourcedata2025.xlsx` | Worldwide Governance Indicators |
| `MSTI_sept2025.xlsx` / OECD MSTI    | R&D / innovation intensity |

If a file is missing, that feature is filled from a synthetic generator so the
pipeline always runs. The loader is column-tolerant: it searches for VA_Q, EMP,
I_GFCF, CPI, ECI, country, year, VoC headers case-insensitively.

---

## 3. Run

```bash
# A) 16-agent orchestration (now with REAL econometrics + nowcasting):
python -m kairos.run orchestrate --sector M --quarter 2022Q1

# B) Train the MADDPG competitive RL module:
python -m kairos.run train-maddpg --episodes 300

# C) 3-crisis historical validation (real backtest logic):
python -m kairos.run validate --sector M

# D) Everything wired together:
python -m kairos.run full --sector M --quarter 2022Q1
```



## Chat interface (LLM router)

Ask in plain language (English or Greek); the LLM picks which agents to run and
the answer shows **which agent it chose and why** (transparency by design).

```bash
# terminal chat (one question):
python -m kairos.run chat "Where is supply-chain risk highest?"
python -m kairos.run chat "which country has the highest value added?"
# Queries work in English and Greek (the router recognises both).

# full chat app with file upload + charts:
pip install -e ".[dashboard]"
streamlit run kairos/dashboard/chat.py
```

The chat app lets the user upload .xlsx/.csv data in the sidebar (saved to the
data dir), type a question, and see the routed skill, the rationale, the ordered
list of agents that ran, plus a table and chart. With Ollama running, the LLM
routes; without it, a transparent keyword router is used as fallback.




## MC-1: DGP generators + model-selection accuracy (new)

Seven data-generating processes with known ground truth (linear/OLS, EGLS,
GLSAR, cointegrated I(1), dynamic-GMM, structural-break, true-hybrid). A
diagnostic-driven selector classifies which family produced each sample, scored
as an accuracy benchmark (the thesis's "LLM selection accuracy" metric).

```bash
python -m kairos.run dgp-benchmark --samples 100 --selector rule
python -m kairos.run dgp-benchmark --samples 100 --selector llm   # uses Ollama
```
Rule selector reaches ~90% overall accuracy across the 7 families. The LLM
selector reads the same diagnostics and falls back to the rule selector if the
LLM is unavailable.

## Advanced econometrics / robustness suite (new)

Four thesis-grade robustness methods on the real EU KLEMS panel:
- **FMOLS** — Fully Modified OLS cointegrating vector (endogeneity-corrected)
- **VECM** — error-correction model (long-run vector + speed of adjustment α)
- **GMM** — Arellano-Bond dynamic-panel GMM (persistence ρ)
- **Hansen threshold** — single-threshold regression with γ* grid search

```bash
python -m kairos.run robustness --sector M
python -m kairos.run robustness --sector C --country DEU
```
Or in chat (the router picks the sector from your words):
```bash
python -m kairos.run chat "run FMOLS and VECM robustness checks for manufacturing"
```

## Forecasting & cross-sector analysis (new)

**LSTM forecaster (Agent 3)** — a real PyTorch LSTM trained per sector across the
country panel, with the VoC class as a static covariate. Runs on **MPS** (Apple
Silicon) or CPU automatically. Toggle vs the AR fallback:
```bash
KAIROS_FORECAST=lstm python -m kairos.run orchestrate --sector C   # default
KAIROS_FORECAST=ar   python -m kairos.run orchestrate --sector C   # AR fallback
```

**Cross-sector spillovers** — correlation matrix + Granger causality + OLS
spillover elasticities between ANY sectors you name (not hard-coded to M→J→K→C):
```bash
python -m kairos.run cross-sector --sectors M,J,K,C --target M
python -m kairos.run cross-sector --sectors C,J     --target C
```
Or just ask in chat — the router extracts the sectors from your question:
```bash
python -m kairos.run chat "how does manufacturing influence finance and ICT?"
```

### Dashboards
```bash
# standalone HTML (no server; open the file in a browser):
python -m kairos.run dashboard --sector M --quarter 2022Q1

# interactive Streamlit app:
pip install -e ".[dashboard]"
streamlit run kairos/dashboard/app.py
```
The HTML export needs internet only to load Plotly from CDN for the charts; the
tables and KPIs render offline.


### Sector coverage (all NACE sectors, not just M)
Live nowcasting now picks the right Eurostat dataset per sector:
- Services (M, J, K, G) → `sts_sepr_m` (Index of Services Production)
- Manufacturing (C), Construction (F) → `sts_inpr_m` (Industrial Production Index)

```bash
pip install -e ".[nowcast]"
# all sectors at once:
KAIROS_NOWCAST_LIVE=1 python -m kairos.run nowcast --sectors M,J,K,C,G
# a single sector through the full pipeline:
python -m kairos.run orchestrate --sector C --quarter 2022Q1
```
Each sector pulls its own production index + sector-specific Google Trends terms.
Note: financial/public services are excluded from sts_sepr_m by Eurostat, so for
K the activity proxy is weaker — the macro tone/trends signal carries more weight.

### Live nowcasting (your machine only)
The nowcasting agent uses synthetic high-frequency data by default. To pull
**real** Eurostat + Google Trends + GDELT data and run the Dynamic Factor Model:
```bash
pip install -e ".[nowcast]"
KAIROS_NOWCAST_LIVE=1 python -m kairos.run orchestrate --sector M --quarter 2022Q1
```
(Network access to Eurostat/Google/GDELT is required; if a source is down it
falls back to synthetic for that source and still produces a nowcast.)

Outputs (JSON recommendation, dashboard, RL curves, validation table) → `outputs/`.

## What is now REAL vs still a proxy

> Update: forecast, supply chain, NPV and XAI are now real models too. Install
> SHAP for exact Shapley values: `pip install -e ".[xai]"` (otherwise XAI uses
> permutation importance, a model-agnostic Shapley approximation).

| Component | Status |
|-----------|--------|
| Data loader (EU KLEMS / CPI / ECI / capital accounts) | **Real** — reads your files, year+sector filtered, builds continuous VoC Distance Index (VDI) |
| Diagnostics (Agent 1) | **Real** — ADF stationarity + production-function panel regression (HAC errors), per VoC |
| Crisis transmission (Agent 5) | **Real** — CRISIS elasticity by VoC (GIRF-amplification analogue) |
| Nowcasting (Agent 1.5) | **Real model** — Dynamic Factor Model; live fetchers for Eurostat/Trends/GDELT |
| Real Options (Agent 8) | **Real** — binomial lattice, backward induction |
| Game Theory / Nash (Agent 9) | **Real** — pure-strategy equilibria, crisis-adjusted payoffs |
| MADDPG competitive RL (Agent 9.5) | **Real** — centralized critic / decentralized actor, trains & converges |
| 3-Crisis validation | **Real** — pseudo-real-time backtest, lead-time + value-capture |
| Forecast (Agent 3) | **Real** — per-country AR(p) on Δln(VA_Q) + crisis overlay |
| Supply chain (Agent 4) | **Real** — HHI concentration + 3-tier bullwhip cascade |
| NPV (Agent 10) | **Real** — DCF with risk-adjusted WACC + Gordon terminal value |
| XAI (Agent 7.5/7.6) | **Real** — gradient-boosted surrogate + SHAP/permutation attribution + cross-validated R² + counterfactual search |

---

## 4. What maps to the thesis

| Thesis agent | Code |
|--------------|------|
| 0 Strategic setup … 11 Output | `kairos/agents/*.py` |
| 1.5 Nowcasting | `agents/nowcasting.py` |
| 8 Real Options | `agents/real_options.py` |
| 9 Game Theory (static Nash) | `agents/game_theory.py` |
| **9.5 Multi-Agent Competitive RL (MADDPG)** | `kairos/rl/maddpg.py` + `market_env.py` |
| LangGraph orchestration | `kairos/core/graph.py` |
| Ollama/Qwen brain | `kairos/core/llm.py` |

See `ARCHITECTURE.md` for the data flow.

## REST API (for a web frontend)

KAIROS ships a FastAPI server that exposes the engine to any frontend
(e.g. a React/Lovable chat UI).

```bash
# start the API (or double-click run_api.command on macOS)
uvicorn kairos.api:app --reload --port 8000
```

Endpoints:

- `GET /health` — status + LLM availability
- `GET /sectors` — available NACE sectors `[{code, name}]`
- `POST /ask` — body `{"question": "...", "sector": "M", "quarter": "2022Q1"}`
  returns `{skill_id, routed_to, text, table, chart}` as plain JSON.

Interactive docs: `http://localhost:8000/docs`.
CORS defaults to open; set `KAIROS_CORS_ORIGINS` to your UI domain in production.
