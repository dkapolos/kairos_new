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
