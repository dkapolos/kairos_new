# KAIROS Architecture

## Two distinct "multi-agent" layers

The thesis uses "multi-agent" in two different senses. This codebase implements
both and keeps them separate:

### 1. LangGraph orchestration (the 16 agents)
A `StateGraph` runs analytical + decision agents in dependency order. A single
shared `KairosState` dict flows through every node; each agent reads what it
needs and writes its output under a namespaced key. The Ollama/Qwen LLM is the
reasoning brain for the agents that benefit from judgment (model selection,
executive narrative); everything else is deterministic.

```
setup → diagnostics → nowcasting → model_selection → model_selection_critic
      → forecast → supply_chain → transmission → real_options → game_theory
      → competitive_rl → npv → xai → output → output_critic
```

`model_selection_critic`/`output_critic` (`kairos/agents/critic.py`) are
independent LLM re-reviews of the node right before them — they don't feed
into any other agent's input, they only annotate `state["critic"]` with a
sound/questionable verdict + reasoning, so a bad LLM call is flagged rather
than silently trusted. The router (outside this graph, since routing picks
which agents to run before the graph starts) gets the same treatment via
`critique_skill_choice()`.

### 2. MADDPG competitive RL (Agent 9.5)
A *separate* multi-agent system: N market players, each a learning agent with its
own actor network and a centralized critic. No LLM here — pure PyTorch on MPS.
Trained offline in `MarketEnv` (a 16-step market game with a scripted crisis),
then its frozen policy is rolled out during orchestration to predict the
competitive stance.

```
MarketEnv (N players, crisis regime)
   ↓ experience
ReplayBuffer
   ↓ sample
MADDPG.update():  centralized critics Q_i(x, a_1..a_n) + decentralized actors π_i(o_i)
   ↓ trained
maddpg_policy.pt → loaded by Agent 9.5 at inference
```

## The digital twin (`core/twin.py`)

Everything else here computes state *ad hoc* — a question arrives, the panel is
reloaded, the nowcast refetched, per-cell probabilities derived, the answer
rendered, all of it discarded. Two identical questions minutes apart could be
answered off two different underlying states, and nothing recorded which state
any given answer saw.

A `TwinState` makes that state a first-class object: the model's estimate of one
sector's EU network at one point in time.

```
sync(sector, quarter)          -> pull state up to a quarter, persist the vintage
load(sector, quarter)          -> read back the exact state an answer used
diff(old, new)                 -> what moved; who crossed the alert line
simulate(twin, shocks...)      -> counterfactual against the twin, non-mutating
```

Stored at `outputs/twin/twin_<sector>_<quarter>.json`, with an append-only
`history_<sector>.jsonl` of vintages. Each state carries provenance: which
sources fed it, live or offline, the git SHA that produced it, and a
`snapshot_id` content-hashed over the state itself. The hash deliberately
excludes the sync timestamp and the code version, so re-syncing an unchanged
world reproduces the same id — "did anything actually move?" is one comparison,
not a field-by-field diff.

The per-cell projection (`project_cells`) lives here rather than in
`agents/analytical.py`, and `agent_nowcasting` calls it. One implementation
means a stored vintage and a live agent run can never disagree about what a
cell's crisis probability is.

`simulate()` re-derives the baseline from the stored state instead of reading it
off, so baseline and shocked runs pass through the same code with the same RNG
seed (seeded on sector+quarter) — every reported difference is caused by the
shock, not by resampling.

**Known limitation.** `nowcast(as_of=...)` truncates *fetched* sources to the
requested date, but its synthetic fallback (offline, or no source with enough
usable history) is generated over a fixed window and returned before that
truncation runs. Vintages built that way are labelled with a quarter they do not
actually reconstruct. The twin does not paper over this: `provenance.point_in_time`
is False with an explicit note whenever the cut failed to bind.

**Network diffusion of idiosyncratic shocks.** `simulate()`'s per-country
`idio_crisis_prob_delta` (a shock confined to one country, e.g. `{"HUN": 0.3}`)
now also spreads along `cross_country.py`'s significant Granger links between
countries: a shock aimed at one country nudges the countries it structurally
leads too, scaled by `diffusion_damping` (default 0.35). `network_diffusion=False`
reproduces the pre-diffusion behavior exactly. `twin_mc.simulate_batch()`
inherits this automatically since every scenario is one `simulate()` call.

**Scheduled sync + alerting.** `watch_once()` re-syncs one (sector, quarter)
and, only when a country newly crosses `ALERT_THRESHOLD` relative to the
previous vintage (via `diff()`'s own `entered_alert`), appends the event to
`outputs/twin/alerts_<sector>.jsonl` and best-effort POSTs it to
`KAIROS_TWIN_ALERT_WEBHOOK` if set. `python -m kairos.core.twin --loop 3600`
(or `watch_twin.command`, mirroring `refresh_news.command`) drives this on an
interval; `GET /twin/alerts` reads the persisted log.

**Multi-sector portfolio view.** `portfolio()` is a read-only (never syncs)
view across every sector's already-stored twin: which sector currently
carries the most systemic risk, and which countries are on alert in more than
one sector at the same quarter — a signal no single-sector twin can see on its
own. Sectors with no stored twin are reported as `sectors_missing`, not an
error. Exposed as `GET /twin/portfolio`.

**Calibration backtest** (`kairos/core/twin_calibration.py`). Compares every
stored vintage's `nowcast_growth`/`crisis_prob` against the REAL annual VA_Q
figure Eurostat eventually publishes for that country/year: `growth_calibration()`
reports MAE/bias/sign accuracy, `crisis_prob_calibration()` reports a
reliability curve + Brier score (crisis defined as realized growth below a
threshold). Honestly reports `usable: False` until a stored vintage has a
matching realized figure, rather than a 0-row metric. Exposed as
`GET /twin/calibration`.

## News aggregator (`core/news_aggregator.py`)

Every other live source in this codebase is numeric (Eurostat, ECB, World Bank,
GDELT *tone* — a single daily number). This adds actual article text: Google
News RSS (general + site-scoped for institutions whose own RSS blocks
non-browser clients), the GDELT DOC 2.0 API (article search, not the tone
timeline), and ECB's press RSS (the one institutional feed confirmed to answer
a plain `requests.get`). The LLM extracts structured signals per new article
(sectors, countries, event type, sentiment, one-line summary) via the same
`llm.json()` machinery the router uses.

It is batch/scheduled, not per-request: `refresh()` makes real network calls
(plus GDELT's server-side ~1 req/5s rate limit) and one LLM call per new
article, so it runs periodically (`refresh_news.command`, or
`python -m kairos.core.news_aggregator --loop 3600`) and persists to
`outputs/news/articles.jsonl` — content-addressed by a hash of the article URL,
same dedup philosophy as the twin's vintage log. Chat and nowcasting only ever
*read* that store:

```
news_context_text(sector)  -> recent headlines injected into answer.py's
                               explain() as grounding color (explicitly
                               labeled "unverified news", never blended with
                               the anti-hallucination-guarded computed numbers)
fetch_news_signal(sector)  -> a monthly sentiment Series, an additional
                               nowcasting._assemble() column — returns None
                               (same as every other fetcher) until enough
                               calendar months of refreshes have accumulated
```

**Known limitation.** A fresh install has zero history — `fetch_news_signal`
won't feed the nowcast at all until `refresh_news.command` has been running
for roughly a year of periodic refreshes. `news_context_text` is useful
immediately (it only needs *some* recent articles, not months of them).

## Data flow
`data/loader.py` builds the per sector-country cell table. It reads the real
EU KLEMS / CPI / ECI / WGI files when present (column-tolerant fuzzy matching),
otherwise synthesizes a plausible panel keyed by VoC class (CME/MME/DME) so the
pipeline always runs. Wire your exact column layout in `load_cells` where the
`_find_col` hooks already detect the headers.

## Known simplifications (this is a skeleton, not production)
- Nowcasting, transmission (GIRF), and supply-chain risk use transparent proxy
  formulas, not the full econometric estimation from the thesis.
- The competitive stance label in Agent 9.5 comes from the env's peak-crisis
  scenario, not yet conditioned on the specific decision cell — wire
  `competitive_rl` to the cell's crisis_prob to couple them.
- NPV is a toy 5-year discounting; replace with your real cash-flow model.
- RL trains on a synthetic `MarketEnv`; the sim-to-real gap is the central
  validity caveat (see thesis §8.6).

## Where to extend first
1. Point `data/loader.py` at your real spreadsheets (finish the merge in the
   `national_accounts` / `capital_accounts` hooks).
2. Replace the nowcasting proxy with a real MIDAS/Kalman factor model on
   monthly Eurostat + Google Trends data — this is the commercially testable core.
3. Only then deepen the RL (offline CQL on logged decisions).
