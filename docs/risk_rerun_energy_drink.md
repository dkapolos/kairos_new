# KAIROS risk-adjusted ranking, sector C10-C12

## A. Currency-normalized NPV (what the pipeline now uses)

posture {'risk_appetite': 0.4, 'time_horizon': 0.6, 'stakeholder': 0.5} -> lambda=0.80, DCF horizon 5y, Nash payoff -0.41

### Gate + CE_NPV ranking

| rank | country | gate | NPV | CE_NPV | crisis p | VaR5 | resilience | gate reason |
|---|---|---|---|---|---|---|---|---|
| 1 | DEU | GREEN | 151.5 | 102.1 | 21% | -10.4% | 83 |  |
| 2 | FRA | YELLOW | 98.8 | 58.6 | 30% | -8.1% | 100 |  |
| 3 | NLD | GREEN | 49.8 | 34.4 | 22% | -6.7% | 96 |  |
| 4 | ITA | YELLOW | 65.5 | 33.2 | 35% | -11.6% | 58 |  |
| 5 | AUT | GREEN | 25.4 | 18.5 | 17% | -9.5% | 99 |  |
| 6 | BEL | YELLOW | 24.1 | 14.6 | 29% | -8.9% | 85 |  |
| 7 | SWE | GREEN | 16.9 | 11.8 | 19% | -9.9% | 70 |  |
| 8 | DNK | GREEN | 14.0 | 9.5 | 21% | -9.2% | 97 |  |
| 9 | POL | YELLOW | 19.4 | 7.0 | 41% | -20.1% | 45 |  |
| 10 | FIN | GREEN | 9.7 | 6.6 | 22% | -10.0% | 54 |  |
| 11 | PRT | YELLOW | 8.0 | 4.1 | 38% | -7.0% | 84 |  |
| 12 | CZE | YELLOW | 6.8 | 3.0 | 40% | -12.2% | 59 |  |
| 13 | GRC | YELLOW | 8.4 | 2.6 | 49% | -18.0% | 42 |  |
| 14 | LTU | YELLOW | 3.0 | 1.5 | 38% | -9.8% | 90 |  |
| 15 | HUN | YELLOW | 4.2 | 1.4 | 44% | -20.6% | 93 |  |
| 16 | HRV | YELLOW | 2.2 | 0.7 | 50% | -13.8% | 46 |  |
| 17 | SVK | YELLOW | 2.2 | 0.6 | 43% | -28.3% | 42 |  |
| 18 | EST | YELLOW | 1.2 | 0.6 | 29% | -18.6% | 66 |  |
| 19 | SVN | YELLOW | 1.3 | 0.6 | 38% | -11.1% | 77 |  |
|  | ESP | RED | 46.6 | 20.2 | 41% | -13.7% | 13 | resilience 13 < 20 |
|  | ROU | RED | 13.0 | 4.2 | 46% | -19.3% | 10 | resilience 10 < 20 |
|  | LVA | RED | 1.1 | 0.4 | 42% | -19.2% | 0 | resilience 0 < 20 |
|  | BGR | RED | 1.5 | 0.2 | 56% | -29.5% | 85 | crisis prob 56% > 50% |

### Unit check

comparable: **True** (currency normalized: True; factor 10x; median VA/worker 40.3 k EUR)
- Currency mismatch caught and normalized to EUR: HUN (HUF, VA/worker 114x median in native units; NPV 1,475.5 -> 4.2 EUR), SWE (SEK, VA/worker 15x median in native units; NPV 177.5 -> 16.9 EUR), CZE (CZK, VA/worker 13x median in native units; NPV 179.0 -> 6.8 EUR), DNK (DKK, VA/worker 10x median in native units; NPV 104.3 -> 14.0 EUR).

### Sensitivity (posture sweep)

| risk_appetite | top 5 (time_horizon, stakeholder at default) |
|---|---|
| 0 | DEU > FRA > ITA > NLD > AUT |
| 0.2 | DEU > FRA > ITA > NLD > AUT |
| 0.4 | DEU > FRA > NLD > ITA > AUT |
| 0.6 | DEU > FRA > NLD > ITA > AUT |
| 0.8 | DEU > FRA > NLD > ITA > AUT |
| 1 | DEU > FRA > NLD > ITA > AUT |

One parameter at a time, top 3:

- risk_appetite: 0 -> DEU > FRA > ITA; 0.2 -> DEU > FRA > ITA; 0.4 -> DEU > FRA > NLD; 0.6 -> DEU > FRA > NLD; 0.8 -> DEU > FRA > NLD; 1 -> DEU > FRA > NLD
- time_horizon: 0.2 -> DEU > FRA > NLD; 0.4 -> DEU > FRA > NLD; 0.6 -> DEU > FRA > NLD; 0.8 -> DEU > FRA > NLD; 1 -> DEU > FRA > NLD
- stakeholder: 0 -> DEU > FRA > ITA; 0.25 -> DEU > FRA > NLD; 0.5 -> DEU > FRA > NLD; 0.75 -> DEU > FRA > NLD; 1 -> DEU > FRA > NLD

Switchover on risk_appetite: **none (the #1 never flips between 0 and 1)**
#1 share over the 150-point grid: {'DEU': 1.0}

**ROBUST: DEU is #1 in 100% of the 150-point posture grid and the #1 never flips as risk_appetite moves 0 -> 1.**

## B. As reported before the fix: raw national-currency NPV (INVALID, shown to reproduce the bug)

posture {'risk_appetite': 0.4, 'time_horizon': 0.6, 'stakeholder': 0.5} -> lambda=0.80, DCF horizon 5y, Nash payoff -0.41

### Gate + CE_NPV ranking

| rank | country | gate | NPV | CE_NPV | crisis p | VaR5 | resilience | gate reason |
|---|---|---|---|---|---|---|---|---|
| 1 | HUN | YELLOW | 1,475.5 | 490.9 | 44% | -20.6% | 93 |  |
| 2 | SWE | GREEN | 177.5 | 123.7 | 19% | -9.9% | 70 |  |
| 3 | DEU | GREEN | 151.5 | 102.1 | 21% | -10.4% | 83 |  |
| 4 | CZE | YELLOW | 178.9 | 78.8 | 40% | -12.2% | 59 |  |
| 5 | DNK | GREEN | 104.3 | 71.2 | 21% | -9.2% | 97 |  |
| 6 | FRA | YELLOW | 98.8 | 58.6 | 30% | -8.1% | 100 |  |
| 7 | NLD | GREEN | 49.8 | 34.4 | 22% | -6.7% | 96 |  |
| 8 | ITA | YELLOW | 65.5 | 33.2 | 35% | -11.6% | 58 |  |
| 9 | POL | YELLOW | 86.3 | 31.3 | 41% | -20.1% | 45 |  |
| 10 | AUT | GREEN | 25.4 | 18.5 | 17% | -9.5% | 99 |  |
| 11 | BEL | YELLOW | 24.1 | 14.6 | 29% | -8.9% | 85 |  |
| 12 | FIN | GREEN | 9.7 | 6.6 | 22% | -10.0% | 54 |  |
| 13 | PRT | YELLOW | 8.0 | 4.1 | 38% | -7.0% | 84 |  |
| 14 | GRC | YELLOW | 8.4 | 2.6 | 49% | -18.0% | 42 |  |
| 15 | LTU | YELLOW | 3.0 | 1.5 | 38% | -9.8% | 90 |  |
| 16 | HRV | YELLOW | 2.2 | 0.7 | 50% | -13.8% | 46 |  |
| 17 | SVK | YELLOW | 2.2 | 0.6 | 43% | -28.3% | 42 |  |
| 18 | EST | YELLOW | 1.2 | 0.6 | 29% | -18.6% | 66 |  |
| 19 | SVN | YELLOW | 1.3 | 0.6 | 38% | -11.1% | 77 |  |
|  | ROU | RED | 63.0 | 20.5 | 46% | -19.3% | 10 | resilience 10 < 20 |
|  | ESP | RED | 46.6 | 20.2 | 41% | -13.7% | 13 | resilience 13 < 20 |
|  | LVA | RED | 1.1 | 0.4 | 42% | -19.2% | 0 | resilience 0 < 20 |
|  | BGR | RED | 2.9 | 0.4 | 56% | -29.5% | 85 | crisis prob 56% > 50% |

### Unit check

comparable: **False** (currency normalized: False; factor 10x; median VA/worker 66.1 k EUR)
- NPVs MAY NOT BE COMPARABLE: value added per worker deviates more than 10x from the median for HUN (114x), SWE (15x), CZE (13x), DNK (10x) (without currency normalization) — check the units of VA_Q for these countries before trusting the ranking.

### Sensitivity (posture sweep)

| risk_appetite | top 5 (time_horizon, stakeholder at default) |
|---|---|
| 0 | HUN > SWE > DEU > CZE > DNK |
| 0.2 | HUN > SWE > DEU > CZE > DNK |
| 0.4 | HUN > SWE > DEU > CZE > DNK |
| 0.6 | HUN > SWE > DEU > CZE > DNK |
| 0.8 | HUN > SWE > DEU > DNK > CZE |
| 1 | HUN > SWE > DEU > DNK > CZE |

One parameter at a time, top 3:

- risk_appetite: 0 -> HUN > SWE > DEU; 0.2 -> HUN > SWE > DEU; 0.4 -> HUN > SWE > DEU; 0.6 -> HUN > SWE > DEU; 0.8 -> HUN > SWE > DEU; 1 -> HUN > SWE > DEU
- time_horizon: 0.2 -> HUN > SWE > DEU; 0.4 -> HUN > SWE > DEU; 0.6 -> HUN > SWE > DEU; 0.8 -> HUN > SWE > DEU; 1 -> HUN > SWE > DEU
- stakeholder: 0 -> HUN > SWE > DEU; 0.25 -> HUN > SWE > DEU; 0.5 -> HUN > SWE > DEU; 0.75 -> HUN > SWE > DEU; 1 -> HUN > SWE > DEU

Switchover on risk_appetite: **none (the #1 never flips between 0 and 1)**
#1 share over the 150-point grid: {'HUN': 0.933, 'SWE': 0.067}

**ROBUST: HUN is #1 in 93% of the 150-point posture grid and the #1 never flips as risk_appetite moves 0 -> 1.**


---

## Notes: contract changes (14-agent pipeline stays consistent)

Reproduce this report: `KAIROS_NO_LLM=1 python -m kairos.core.risk_scoring C10-C12`.

| Agent / module | Change | Compatibility |
|---|---|---|
| **Agent 10** `agent_npv` / `core/npv.npv_panel` | `expanded_npv`, `static_npv`, `option_value`, `pv_*` are now **EUR** (were national currency). New keys: `currency`, `native_currency`, `fx_per_eur`, `expanded_npv_native`. New param `horizon` (default 5 = old behaviour). | Same keys, same shape; values for CZ/DK/HU/PL/RO/SE/BG change. Opt-out: `KAIROS_NPV_NORMALIZE_CURRENCY=0`. |
| **Agent 10** (outputs) | Adds `state["risk_ranking"]` (DataFrame), `state["npv_check"]`, `state["sensitivity"]`. Wrapped in try/except: on failure the plain NPV output is unchanged. | Additive; `KairosState` has the new optional keys. |
| **Agent 7.5/7.6** `agent_xai` / `xai.explain` | New optional arg `top_cell_override`: the focus cell is now the CE_NPV #1 that passes the gate (was NPV z-score + RCA blend). Falls back to the old pick if no risk ranking exists. | Backward compatible. FEATURES / surrogate unchanged (the trained DQN's `N_FEATURES` still holds). |
| **Agent 11** `agent_output` | `recommendation` gains `ce_npv` and `competitive_stance_scope`; the LLM prompt and fallback narrative now say the stance is sector-level. | Additive. |
| `answer.py` `full_recommendation` | Table columns: added `rank`, `ce_npv`, `gate_reasons`; `light` is now GREEN/YELLOW (passed) or RED/BLACK (excluded). Still has `light, exp_growth, crisis_prob, VaR5, resilience, expanded_npv, payback_years, rca`. Chart now plots `ce_npv`. | Frontend reading old columns keeps working; the sort order differs. |
| `answer.py` / `xai.py` RCA | RCA no longer influences the full-recommendation ranking (spec: rank purely on CE_NPV). Still displayed. `startup_scaleup` keeps its own RCA-blended ranking. | Behavioural change, deliberate. |

### Things that did not behave as the task description expected

1. **The Hungary figure was a currency error, not a scoring problem.** EU KLEMS `VA_Q` is in millions of *national currency*; HU/CZ/SE/DK/PL/RO/BG were compared in HUF/CZK/SEK/... against euro-area countries in EUR. Independent evidence: value added per worker is 7,507 for HU vs 40-100 for euro peers (ratio 114x ≈ HUF/EUR). After conversion (base-year-2020 average rates, since `VA_PI=100` in 2020) HUN's NPV is 4.2 not 1,475.5.
2. **So the "expected" outcome (HUN #1 by default, AUT #1 at higher risk appetite) does not hold.** On valid numbers DEU is #1 in 150/150 posture points and HUN is #15. On the invalid raw numbers (section B) HUN is #1 in 93% of the grid and AUT never wins: with bounded penalties a 58x NPV gap cannot be overturned by any risk_appetite in [0, 1], which is exactly the point of removing the kill-switch. There is **no switchover** in either case; I did not tune lambda to manufacture one.
3. NPV still scales with sector size (project scale = VA_Q/1000), so absolute NPV favours big economies by construction. The unit check therefore tests value added *per worker*, not raw NPV spread; raw NPV outliers (DEU 15.6x, FRA 10.2x the median) are reported as `npv_outliers` but are genuine size.
4. **Parameter semantics.** Per the spec, `risk_appetite` 1.0 = *more* downside penalty (it behaves as risk aversion). `time_horizon` -> DCF explicit horizon (0.6 -> 5y). `stakeholder` scales the supply-chain and Nash penalty caps (0.5 = as configured). The Nash equilibrium is one per sector, so its penalty is the same fraction for every country and cannot change the ranking.
5. HR is assumed to be in EUR (VA/worker 27k, consistent with LV/SK; as HRK it would be 3.6k) and BG in BGN. Both are inferred, not documented in the KLEMS release notes; worth confirming.
