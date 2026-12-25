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
