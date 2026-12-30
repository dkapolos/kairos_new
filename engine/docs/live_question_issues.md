# Issues found by asking the live application four questions

On 2026-12-25 (Athens) four questions, and one adaptation of the first, were put to the live application. The
questions are kept verbatim in `tests/live_questions.py`. Nine behaviours were recorded. This page gives, for each,
the file, the function and the cause in commit `b90550e`, the test that reproduces it, and the state after the fix.

All 16 tests of `tests/test_live_question_regressions.py` were written before any change and fail on `b90550e`.
They use stubs only: no network, no hosted model, no production job.

| # | Behaviour | Where | Cause | Test | State |
|---|---|---|---|---|---|
| 1 | "Μην επιλέξεις σιωπηρά μόνο τον κλάδο M" analysed M | `core/router.py` `extract_sectors`; `core/sector_request.py` `_scan` | Every code-shaped mention was a request; nothing read what the sentence says about it | `test_issue_1_*` | fixed |
| 2 | The strategy symbol N of a game became sector N | the same two functions | Any standalone capital A–S except A and I was a sector | `test_issue_2_*` | fixed |
| 3 | The answer announced sector D and analysed M | `core/conversation.py` `_run`, with `sector_resolver.product_hint` | The announcement came from a separate keyword guess ("ενέργειας") and not from the result | `test_issue_3_*` | fixed |
| 4 | Workflows that did not run and an ignored +20%/+10% scenario were not mentioned | `core/router.py` `answer`, `core/showcase.py`, `core/answer.py` `_summarize` | One skill per question; no record of what was requested | `test_issue_4_*` | fixed: declared. The scenario itself remains unsupported |
| 5 | An imported-input cost shock ran `variable_analysis` | `core/router.py` `route` | The rule "explicit variables named" ran first, and matches the words "ενδιάμεσων" and "παραγωγή" together with "Ανάλυσε" | `test_issue_5_*` | fixed: routing. The shock itself remains unsupported |
| 6 | The model solved the user's 2x2 game next to KAIROS's own fixed game | `core/answer.py` `explain`; `agents/strategy.py` `agent_game_theory` | No code read the user's payoffs; the narrative step filled the gap | `test_issue_6_*` | fixed |
| 7 | The automatic review said "sound" for incomplete answers | `agents/critic.py` `critique_skill_choice` | The review judged only the skill choice, by a model, and never saw what ran | `test_issue_7_*` | fixed |
| 8 | GRC −5.2% → −3.5% and EST +1.6% → +3.3% between two runs, unexplained | `core/lstm_forecaster.py` `train_lstm_forecaster`; `agents/analytical.py` `agent_nowcasting`, `agent_forecast` | See below | `test_issue_8_*` | partly fixed: future changes are traceable. The cause of this one is unresolved |
| 9 | "Διασυλαδική", "Α αυτά", stray code fences, "αποδεικνύει" | `core/answer.py` `translate_deterministic_text` | Deterministic English text was translated by a model | `test_issue_9_*` | fixed |

## Issue 8: what is known and what is not

Two sources of an unexplained change exist in the code of `b90550e`.

1. **Unseeded training.** An instance without a cached model trained one from whatever random state the process had.
   Two trainings on identical data gave forecasts that differ by about 1.3 percentage points for every country at
   once (`test_issue_8_retraining_*` on the old code). The initial weights are now a function of the sector and the
   model configuration.
2. **Several fetches in one answer.** Each step of a showcase fetched the live sources again, and a failed fetch is
   not cached. Two steps of the same answer could therefore rest on different inputs. One request now uses one
   nowcast and one set of foreign-investment series.

Neither is shown to be the cause of the change observed. In both live runs the valuation of DEU was identical
(€1,253.2 million, CE-NPV €1,152.0 million, crisis probability 3.7%). That valuation uses the forecast of DEU, so the
model weights and the inputs of that step were the same in the two runs, while the forecast step differed. The runs
recorded no crisis index, source list, model hash or job identifier for the forecast step. The cause stays
**unresolved**; it must not be attributed to the crisis index or to retraining.

From now on every forecast carries a record of its inputs (`core/provenance.py`), and a difference from the last
recorded run is explained input by input, or reported as unexplained.

## Points left open by the second run, and their state

The same questions were put to production again on 2026-12-25, on revision `kairos-api-00028-zah` (commit `156926f`).
Every acceptance check passed, and five further points were recorded. Their tests are in
`tests/test_country_and_sources.py`; no calculation, parameter or validated result was changed.

| Point | Where | Cause | State |
|---|---|---|---|
| "ελληνικούς κλάδους" was not read as Greece, and the coverage did not say when a workflow had no figure for the country of the question | `core/country_request.py` (new), `core/coverage.py`, `api.py` `_country_note` | Only country names were recognised, by substring, and no part of the contract mentioned a country | fixed: names, inflections and adjectives of the 23 countries, not languages ("στα ελληνικά"). `coverage.countries` lists the workflows with and without figures. The answer copies the country's values from the structured results |
| The crisis index moved from 0.071 to 0.46 within a quarter of an hour because GDELT and YieldCurve answered again | `core/live_cache.py`, `core/nowcasting.py`, `core/provenance.py` | A source that does not answer leaves the panel, and the index depends on which series are in it | reduced and declared: a source keeps its last download for up to a day on the same instance, with its time in the answer. If two runs still rest on different sources, the answer says that their index values are not directly comparable. A new instance has no earlier download |
| IMF_WEO was listed under "did not answer" in every run | `core/nowcasting.py` `_source_status` | A source that answered with an annual series, too sparse for a monthly panel, was reported like one that was silent | fixed: `unavailable_sources` and `excluded_sources` are separate |
| A rank correlation of 1.00 over four sectors | `core/capital_labour.py` `compare`, `core/greek_text.py` | The statistic was stated for three sectors or more | fixed: stated in the text for eight sectors or more. The structured value stays, with `reported_in_text` |
| The text of an answer and its structured record named different earlier forecasts | `core/provenance.py` `register_forecast` | The showcase computes the forecast several times, and each one was compared with the one before it | fixed: one baseline per request, from an earlier request |
| English labels, table headers and routing line around a Greek answer | `src/components/kairos/labels.ts`, `core/greek_text.py` `routed` | The interface had one language | fixed: they follow the language of the answer. `router_rationale` keeps the router's own words |

A user's shock (+20%, +10%) is still not computed: no workflow accepts one, and the answer says so.

## Reasons and statuses, after the third run

In the third production run (2026-12-25, revision `kairos-api-00031-tir`, commit `63c589b`) every acceptance check passed,
and four of the five answers had the same status, `partial`. That word covered different cases: a method the application
does not have, a workflow that would write shared state, and a workflow that exists, only reads, and had not been run.
The tests are in `tests/test_coverage_reasons.py`. No calculation, parameter or validated result was changed.

| Point | Where | Cause | State |
|---|---|---|---|
| One status for different reasons | `core/coverage.py` | `kind` had three values, and any gap gave `partial` | fixed: eight reason codes, one for each unmet item, and five statuses that follow from them |
| "Run every workflow" left out five read-only workflows (`institutions`, `leading_diagnostic`, `rl_evaluation`, `bootstrap_mcs` with its Model Confidence Set, `full_recommendation`) | `core/workflow_plan.py`, `core/router.py` `_run_plan` | A plan could hold three workflows only; the others were reported as "ask separately" | fixed: they run in the same answer. Inside a plan `full_recommendation` does not add to the news store |
| Two single-sector workflows named together: one ran and the other was reported as missing | the same | The plan did not accept them, and a model chose one | fixed: both run; without a sector the answer asks for it |
| A workflow named in the question was chosen by a model | `core/router.py` `route` | No rule read the names | fixed: an explicit name is a rule. Advice for a business keeps its own route |
| A question that is only about an unsupported method or shock ran a neighbouring workflow | `core/workflow_plan.py` `main_request_unsupported` | Every question had to end in a workflow | fixed: `unsupported_request`, with what the method would need and no figure |
| After three answers that name no sector, the analysis ran on sector M | `core/conversation.py` `_fill_slot` | A stated default ended the loop | fixed: the question stays open. A product word of the original question is still used, and stated |

The +20% and +10% shocks, HC3, leave-one-out and the bootstrap of the institutional model are still not computed. Their
answers now say `UNAPPLIED_SCENARIO` and `UNSUPPORTED_METHOD`.

## A documented game, on 2026-12-30

A published 2x2 game (American Airlines and United Airlines, profits estimated by a model) was put to the live application
once, on revision `kairos-api-00034-cir`, commit `8a9a47c`. The question is `Q5` in `tests/live_questions.py`, verbatim. The
equilibrium, dominance and sums agreed with an independent solution. Five things around them were wrong. The tests are in
`tests/test_user_game_outputs.py`. No equilibrium or payoff changed: the solver of `8a9a47c` and this one give the same
results on 3,256 synthetic games.

| Point | Where | Cause | State |
|---|---|---|---|
| Estimated payoffs were called hypothetical | `core/user_game.py` `text`, `payoffs_are` | One fixed sentence for every game | fixed: `payoff_provenance`, read from the question |
| No Pareto-efficient outcomes and no interpretation, although the question asks for both | `core/user_game.py` `solve` | Neither was implemented | fixed: `pareto_efficient`, `pareto_dominated`, `interpretation` |
| Coverage said `complete` and the review `sound`, with two results missing | `core/coverage.py` | Coverage compared workflows, not the results inside one | fixed for this workflow: `coverage.outputs` |
| The largest sum of two firms' profits was called socially optimal | `core/user_game.py` `social_optimum` | Wrong term: passengers are not in the sum | fixed: `max_joint_payoff`, with what it includes and excludes |
| No player names, route, period or unit, and 4.1 written as 41/10 | `core/user_game.py` `text`, `table` | Only strategy names were read; every number was printed as a fraction | fixed: `core/game_context.py`, decimals as given |
