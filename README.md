# KAIROS

**An agentic AI framework for strategic foresight in EU productivity networks.**

KAIROS turns a plain-language question — *"where should I invest in IT services?"*,
*"do institutions explain crisis resilience?"* — into a full quantitative analysis
over real EU economic data: forecasts, crisis early-warning, cross-sector and
cross-country spillovers, supply-chain risk, valuation, competitive strategy, and
a rigorous institutional-resilience research programme. Every answer comes with its
numbers **and its uncertainty**.

It does the work of an experienced economic analyst in minutes instead of weeks,
and it is built to know — and state — its own limits.

![KAIROS architecture](docs/architecture.svg)

> **Decision-support analysis, not investment advice.** Outputs are model estimates
> with quantified uncertainty. No prediction has yet been validated against a live
> investment over time; the human makes the decision.

---

## What it does

A LangGraph orchestration of specialised agents, routed by a local LLM
(Ollama / Qwen3), with a MADDPG multi-agent reinforcement-learning module for
competitive strategy. The engine is reachable three ways: a **chat app**, a **CLI**,
and a **REST API** for web frontends.

Core capabilities (each is a chat skill *and* a CLI command):

| Area | What it answers |
|------|-----------------|
| **Forecasting** | Per-country growth projections with crisis overlay (AR / LSTM). |
| **Crisis nowcasting** | Live early-warning from high-frequency signals (yield curve, unemployment, policy uncertainty, credit spread, Eurostat activity). |
| **Cross-sector spillovers** | Within-country sector linkages — correlations, elasticities, Granger causality. |
| **Cross-country spillovers** | Within-sector country network — *which country leads?* — with the common EU trend removed to avoid spurious links. |
| **Supply-chain risk** | HHI concentration + multi-tier bullwhip cascade; highest-risk nodes. |
| **Valuation** | DCF NPV + real-options value, shown next to crisis probability (risk-aware). |
| **Competition (game theory + RL)** | Nash equilibria + a trained MADDPG policy that beats every static baseline. |
| **Institutional resilience** | Does Varieties-of-Capitalism structure explain crisis resilience? Annual, quarterly, governance (WGI) and recovery tests. |
| **Convergence** | Horse-race: does catch-up growth explain recovery better than institutions? |
| **Econometrics on demand** | ADF, correlation matrices, fixed-effects elasticities, Granger — on any of ~94 workbook variables. |
| **Validation** | Walk-forward backtests, bootstrap CIs (MC-3), adaptive Monte-Carlo backtest (MC-2), paired-seed RL evaluation. |
| **Digital twin** | A persisted, dated state of the sector's EU network — macro crisis probability, every cell's risk/growth/supply exposure, provenance and a content hash. Diff two vintages; run counterfactuals against it. |
| **Transparency** | Lists every data source and measures whether each adds independent signal. |

### A headline empirical finding

Built to *confirm* that institutions (Varieties of Capitalism) explain crisis
resilience, the framework **rejected that hypothesis** across four independent tests
on a clean panel of 23 countries × 5 crises. A convergence test then showed that
**initial GDP per capita explains recovery better than institutions** — catch-up
growth, not institutions. A defensible, publishable negative result, and a
demonstration that the framework is rigorous enough to refute its own author's
hypothesis.

---

## Quick start

### 1. Install

```bash
cd kairos
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[nowcast,xai,dashboard]"
```

Python 3.10–3.12. Runs on **Apple Silicon** (PyTorch uses the MPS backend, no CUDA
needed) and on CPU.

### 2. The LLM brain (Ollama + Qwen3)

Install [Ollama](https://ollama.com), then pull the model used by the project:

```bash
ollama pull qwen3.5:35b-a3b
ollama serve            # keep running in another terminal
```

Without Ollama, a transparent keyword router is used as a fallback — the system
still runs, it just doesn't phrase answers in natural language.

### 3. Add your data (optional)

Drop these into `kairos/data/` (see `kairos/data/README.md`):

| File | Used for |
|------|----------|
| `national_accounts_by_sector.xlsx` | value added, employment, 94 analyzable variables |
| `capital_accounts_by_sector.xlsx` | investment & capital stock by asset (R&D, IT, software…) |
| `CPI2025_Results.xlsx` | Corruption Perceptions Index |
| `growth_proj_eci_rankings.csv` | economic complexity + growth projections |

WGI governance, GDP per capita, and several nowcast sources are fetched **live**
from public APIs (World Bank, Eurostat, ECB, OECD) — no local file needed. With no
files at all, a synthetic generator keeps the pipeline runnable.

### 4. Run it

```bash
# Chat app (recommended): upload data, ask questions, see tables & charts
streamlit run kairos/dashboard/chat.py

# One-shot chat from the terminal
python -m kairos.run chat "Where should I invest in IT services?"

# Full orchestration for one sector
python -m kairos.run orchestrate --sector M --quarter 2022Q1
```

Queries work in **English and Greek** — the router recognises both.

---

## The three interfaces

### Chat app (Streamlit)
```bash
streamlit run kairos/dashboard/chat.py
```
Pick a sector, toggle live data, ask in plain language. Each answer shows the
routed skill, a natural-language explanation, and a table / chart where relevant.

### REST API (FastAPI) — for a web frontend
```bash
python3 run_api.py                      # or: uvicorn kairos.api:app --port 8000
                                         # or double-click run_api.command (macOS)
```
- `GET /health` — status + LLM availability
- `GET /sectors` — available NACE sectors `[{code, name}]`
- `POST /ask` — `{"question": "...", "sector": "M", "quarter": "2022Q1", "live": true}` →
  `{skill_id, routed_to, sector, text, table, chart, router_critic, critic}`
- `GET /twin` · `POST /twin/sync` · `GET /twin/history` · `GET /twin/diff` ·
  `POST /twin/simulate` — the digital twin (state, vintages, what-ifs)

Interactive docs at `http://localhost:8000/docs`. A ready React UI lives in
[`frontend/`](frontend/).

### CLI
```bash
python -m kairos.run --help
```
Selected commands:
```bash
python -m kairos.run showcase --sector M               # run the whole framework once
python -m kairos.run resilience --sector K             # institutional resilience + walk-forward
python -m kairos.run convergence --sector C            # catch-up vs institutions
python -m kairos.run cross-country --sector C          # EU productivity network
python -m kairos.run analyze --vars VA_Q,I_RD --sector C   # econometrics on any variables
python -m kairos.run mc2 --sector C                    # adaptive Monte-Carlo backtest
python -m kairos.run train-maddpg --episodes 1500      # train the competitive RL policy
python -m kairos.run rl-eval --episodes 300            # MADDPG vs baselines
python -m kairos.run source-diagnostic --sector C      # which sources add real signal
python -m kairos.run twin sync --sector M --live         # update the digital twin
python -m kairos.run twin show --sector M                # its current state + provenance
python -m kairos.run twin diff --sector M --from 2024Q1 --to 2025Q1   # what moved
python -m kairos.run twin simulate --sector M --crisis-delta 0.25     # what-if vs the twin
```
Live-data commands need `KAIROS_NOWCAST_LIVE=1` (Eurostat / World Bank / ECB / OECD).

---

## Web frontend (React)

A polished chat UI is in [`frontend/`](frontend/):

```bash
./start_kairos_web.command                  # or: double-click it (macOS)
```
Starts the API and the UI together, waits for both, opens the browser, and stops
both when the window closes. By hand, in two terminals:
```bash
python3 run_api.py                          # backend, in one terminal
cd frontend && npm install && npm run dev   # frontend → http://localhost:5173
```

Two pages, switched from the tabs at the top (or by URL — `#/chat`, `#/twin`,
so a twin view is linkable and Back works):

- **Chat** — ask anything; the router picks the agents.
- **Twin** — the digital twin: current state, per-cell table and chart, the
  vintage log with a two-vintage comparison, and what-if sliders that shock the
  twin without changing it. The sidebar's sector / quarter / live controls drive
  both views, so the twin you sync is the twin the chat answers from.

---

## How it works

A shared **state object** flows through an ordered pipeline of agents; each reads
what previous agents wrote and adds its own result — like the stages of a recursive
system of equations, where one stage's output is the next stage's input.

```
question → router (LLM) → setup → diagnostics → nowcasting → model selection
        → forecast → supply chain → transmission → real options → game theory
        → competitive RL → valuation → explanation → answer
```

Complex questions (an investment recommendation) run the full chain; targeted
questions (a single correlation matrix) route to just the relevant agent.

Two independent LLM "critic" nodes sit right after the model-selection and
executive-narrative steps — each re-reviews that decision and flags it
sound/questionable with its own reasoning (`kairos/agents/critic.py`), rather
than trusting the first LLM call blindly. The router's skill choice gets the
same treatment for every question. LangSmith tracing (optional, see
`.env.example`) makes every one of these LLM calls individually inspectable,
tagged by which agent made it.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full data flow.

---

## Validation & honesty

KAIROS is built to quantify its own uncertainty, not hide it:

- **Walk-forward backtests** — predictions use only past data (no look-ahead).
- **Bootstrap CIs (MC-3)** — moving-block bootstrap + Model Confidence Set.
- **Adaptive Monte Carlo (MC-2)** — runs until the simulation error converges.
- **Paired-seed RL evaluation** — MADDPG vs random/static baselines on identical seeds.
- **Source diagnostics** — every data source is checked for independent signal;
  redundant ones (e.g. OECD CLI for the nowcast) were measured and removed.

What it does **not** do: it has no realized track record yet; NPVs are relative,
not firm valuations; crisis probabilities are model outputs, not calibrated truth;
it doesn't know market prices, a specific company, or timing.

---

## Tests

```bash
pip install pytest
python -m pytest -q          # 24 tests
```

---

## License

MIT — see [LICENSE](LICENSE). KAIROS is a research and decision-support tool, not
investment advice. Data sources (EU KLEMS, Eurostat, World Bank, OECD, ECB) retain
their own licenses.
