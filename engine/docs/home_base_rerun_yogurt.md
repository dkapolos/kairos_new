# KAIROS home-base evaluation

question: I have a yogurt company, where should I take the business to scale up?

home country: **GRC**, mode: **stay_vs_foreign**, RCA weight 0.5, entry cost per foreign market 0.90 SD (setup 0.25 + regulatory 0.15 + distribution 0.35 + brand 0.15), home credit 0.4 SD

### (a) STAY & STRENGTHEN vs best foreign option

Head-to-head: STAY & STRENGTHEN in GRC scores +2.59 (attractiveness +2.19 + home credit +0.40, no entry cost) vs best foreign option DNK +2.37 (attractiveness +3.27 - entry cost 0.90). STAY wins by 0.23 SD: DNK's market advantage does not outweigh the cost of entering it from scratch. DNK would only tie if its entry cost were at most 0.68 (configured: 0.90).

| rank | country | option | alloc | growth | crisis p | attractiveness | entry cost | home credit | net score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GRC | STAY & STRENGTHEN | 7.0% | -4.5% | 49% | +2.19 | 0.00 | 0.40 | +2.59 |
| 2 | DNK | EXPAND/RELOCATE | 17.2% | -1.1% | 21% | +3.27 | 0.90 | 0.00 | +2.37 |
| 3 | LVA | EXPAND/RELOCATE | 11.7% | -2.8% | 42% | +2.41 | 0.90 | 0.00 | +1.51 |

### (b) RCA for every country in the comparison

- **GRC**: 2.65 (specialized, above 1)
- **DNK**: n/a (no Eurostat SBS data for this country; treated as panel mean 1.01 in the blend)
- **LVA**: 1.60 (specialized, above 1)
- if DNK's missing RCA were 0.5 -> #1 GRC, 1 -> #1 GRC, 1.5 -> #1 DNK

### (c) RCA-weight sensitivity

| RCA weight | #1 | option | top 5 |
|---|---|---|---|
| 0.3 | DNK | EXPAND/RELOCATE | DNK > GRC > LVA > ITA > POL |
| 0.5 | GRC | STAY & STRENGTHEN | GRC > DNK > LVA > ITA > POL |
| 0.7 | GRC | STAY & STRENGTHEN | GRC > DNK > LVA > LTU > ITA |

Change points of the #1 over weight 0-1.5: DNK -> GRC at **0.43**

**WEIGHT-SENSITIVE: the #1 changes inside the swept range [0.3, 0.7] (DNK -> GRC at weight 0.43); GRC is #1 at the default 0.5, so do not read it as a single confident winner.**

### (d) Final recommendation logic

Bottom line: GRC (stay & strengthen) at default settings, but the result is weight-sensitive (the #1 changes DNK -> GRC at RCA weight 0.43) and dependent on DNK's unknown RCA (0.5: GRC, 1: GRC, 1.5: DNK) and a close call (margin 0.23 SD) — not a single confident winner.


---

## Notes

Reproduce: `KAIROS_NO_LLM=1 python -m kairos.core.home_base GRC` (live Eurostat/nowcast data).

**Inputs differ slightly from the figures quoted in the bug report.** Allocation and RCA match
(DNK 17%, LVA 12% vs 11%, GRC 7%, RCA 1.60 / 2.65). Growth and crisis probability are live and have
moved (DNK growth -1.1% / crisis 21% here vs +0.3% / 10%; GRC -4.5% / 49% vs -3.0% / 37%). The
ranking uses allocation + RCA only, so the call is unaffected, but the numbers are not identical.

**What the bug actually was, in the data.** DNK's RCA is *missing* (Eurostat SBS has no value for it), not
"below 1". It was silently replaced by the panel mean (1.01) and then dropped from the printed output
because the text only printed non-null RCA. Now every country shows its RCA or an explicit `n/a`,
and the output states what the imputation was.

### How to read the result
- STAY wins by only 0.23 SD, and flips to DNK if the RCA weight drops below 0.43, if DNK's unknown RCA is
  in fact above ~1.2 (GRC stays #1 up to 1.20, DNK from 1.25), or if the entry cost is below 0.68 SD.
  The answer therefore says "not a single confident winner".
- **The home advantage is what decides this case.** With no entry cost and no home credit (what the
  system effectively did before) DNK is #1 at the default weight 0.5, and GRC only overtakes it above RCA
  weight 0.86. The 1.30 SD structural advantage (0.90 entry + 0.40 credit) is a *configured judgment*,
  not an estimate. Change it with `KAIROS_ENTRY_COST_*`, `KAIROS_HOME_CREDIT`,
  `KAIROS_ENTRY_COST_OVERRIDES`; the break-even entry cost (0.68) is reported so the conclusion can be
  checked against your own view of those costs.

### Agent / contract changes

| Where | Change | Compatibility |
|---|---|---|
| `KairosState` / `new_state` | New optional keys `home_country` (ISO3 or None), `question_mode` (`stay_vs_foreign` / `expand_abroad` / None), `option_evaluation`. | Additive; defaults None. No agent reads them except the answer layer. |
| `router.answer(..., home_country=None)` | Detects an existing business + home country from the wording (EN/GR) or the argument. Business implied but no country -> asks. A "where/which country" question from an existing business is rerouted `full_recommendation` -> `startup_scaleup`. | New kwarg, default None. Questions with no business wording behave as before. |
| Agent 3.5 `portfolio_rl` and every other agent | **Unchanged.** Entry costs and the STAY option are applied after the agents, in `home_base.evaluate()`, on the table the answer layer already builds. | None. Retraining the PPO policy is not needed. |
| `answer.py` `startup_scaleup` | Table gains `option`, `base_score`, `entry_cost`, `net_score`, `rca_status`, `rank`; chart is `net_score`. | Frontend reading `country`, `rl_allocation`, `rca`, `growth`, `crisis_prob` still works. |
| `answer.py` `full_recommendation` (CE_NPV) | Takes `home_country` into state and says explicitly that its ranking is greenfield. **The STAY-vs-EXPAND comparison is not implemented for the CE_NPV ranking**: its score is in EUR while entry costs here are in SD units of the allocation+RCA blend. A CE-NPV version would need entry costs as a fraction of NPV (a separate parameter set). | Deliberate scope limit. |
| API `/ask`, `/ask/async` | `AskRequest.home_country` (validated, 422 if unknown); response gains `home_country` and `option_evaluation` (head-to-head, RCA sensitivity, missing-RCA scenarios, bottom line). | Additive. The frontend does not send `home_country` yet, so it must be named in the question text. |
| `xai.RCA_RANKING_WEIGHT` | Now reads `CFG.rca_weight` (`KAIROS_RCA_WEIGHT`, default 0.5). | Same default. |

**Consistency with the CE_NPV rework:** both live in separate modules and both are additive to state;
the CE_NPV ranking (`risk_ranking`, gate, `ce_npv`) is untouched. The two rankings use different scores
on purpose: CE_NPV answers "where is a production site worth most in EUR", the allocation+RCA blend answers
"where should a founder expand/relocate". They can disagree (DEU #1 in one, GRC/DNK in the other).
