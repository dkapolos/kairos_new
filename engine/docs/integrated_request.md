# The integrated request: every output shown, or its reason named

A general question ("run every workflow, including the robustness checks, game theory and the Nash equilibrium ...") was put to the
application on 2026-12-30 and again on 2026-12-31. Its answer was rejected both times: it left out results it had computed and never
said so. This page lists what was wrong, where it came from, what changed, and what was deliberately left to a decision.

The questions are `Q1` and `Q1_ADAPTED` of `tests/live_questions.py`, unchanged (SHA-256 `a9f516df…`, `98f42f76…`).

## What was wrong and why

| # | Seen in the answer | Root cause |
|---|---|---|
| 1 | No Nash equilibrium, although the competition workflow is listed as executed | The showcase computes the fixed game (`game_theory`), and both of its texts printed only the stance of the RL policy. The Greek line even gave that stance under the name of the game |
| 2 | No robustness estimate, although the robustness workflow is listed as executed | FMOLS, VECM, GMM and Hansen were computed and had no line in either text. The same held for the source diagnostic, the cross-country network, the out-of-sample test and the bootstrap intervals of the showcase |
| 3 | Coverage "complete with disclosed limitations" in spite of 1 and 2 | A workflow counted as covered when its step had no top-level error. Nothing compared the text with the outputs, an error inside one of several estimates was not looked at, and an empty result counted as a result |
| 4 | A game of the user's own was missing from "all workflows" without a word | `user_game` was on the list of things a general request cannot mean |
| 5 | "Unsupported requests: stress test, +20%, +10%", while the record says `supported: true` | One sentence of the opening served four different reasons |
| 6 | Leading indicators "for the EU" in one place and "on the reference sector M" in another | The router wrote the sector of the news query as the analysed sector, and the text had a fixed "for the EU". The area of each series, which can be a fallback of the one asked for, was recorded nowhere |
| 7 | No data, parameters, kind of result or summary by sector, though the question asks for them | These are requests about the report, and no code read them |

## What changed

- **Request plan** (`core/request_plan.py`, `coverage.request_plan`). One row for every single output that was asked for:
  `requested_output`, `required_capability`, `supporting_workflow`, `executed`, `output_location`, `result`, `unmet_reason`,
  `narrative_disclosed`. The rows come from the question and the structured results. The final text is then compared with them.
- **A line for every output.** Each step of the showcase has a line for each of its outputs, in Greek and in English, from the same
  extracted numbers (`request_plan.step_values`). An estimate that failed is named with the module's own reason.
- **An omission lowers the status.** An output that has a result and is not in the text becomes an unmet item (`EXECUTION_ERROR`,
  "it was computed, but the text of the answer does not show it"), the status becomes `incomplete_execution`, and the text is written
  again so that it says so itself.
- **Nash.** The equilibrium of the fixed game is given with the payoffs of both players, as KAIROS's own game with payoffs set by the
  system. It never stands in for a game of the user: without players, strategies and payoffs in the question, `user_game` is listed as
  `CLARIFICATION_REQUIRED`. With a payoff table inside a larger request, `user_game` now runs next to the others.
- **Scenario.** What the results record as applied is the one source. "Unsupported" is said only of `UNSUPPORTED_METHOD` items. The
  preset stress test is "supported, but not run", and each input of the question is applied or not applied, never both and never neither.
- **Scope of the leading indicators.** Each fetched series carries the area that answered. Every indicator gives its area or sector, its
  period and its number of months. A series without an area is reported as such. A sector is reported only when an indicator was read for one.
- **The report itself.** When a general request asks for it, the answer gives data, parameters, kind (observed, exploratory,
  scenario-based) and limits by workflow (`core/workflow_facts.py`), and one comparative line by sector. Every value is copied.
- **Checks of the words.** `coverage.narrative_conflicts` also finds a supported workflow called unsupported, a scenario said to be
  applied that no result records (and the reverse), and a sector or an area that the leading indicators do not have.

No analytical calculation, payoff, dataset, threshold or endpoint changed. The new fields of `coverage` are additive.

## How "Nash equilibrium" is read in a question without payoffs

The question names game theory and the Nash equilibrium and gives no players, strategies or payoffs. Two things follow, and both are
in the answer: the equilibrium of the game that the application has, under its own name, and the statement that a game of the user's own
needs the missing information. The second does not make the execution incomplete, like the scale-up plan that needs a business.

## DECISION_REQUIRED

### 1. Two equilibria in the penalty of the investment ranking

`core/risk_scoring.py::nash_payoff` takes the payoff of the first player in the first equilibrium of the fixed game. For a crisis level
above 0.5 and below 2/3 the game has two, (EXPAND, EXIT) and (EXIT, EXPAND), and they lead to the two ends of the penalty.

| Crisis level | Equilibria | Payoff used now | Penalty now | Mean of the equilibria | Worst equilibrium |
|---|---|---|---|---|---|
| 0.20 | (EXPAND, EXPAND) | 0.20 | 0 | 0 | 0 |
| 0.345 | (EXPAND, EXPAND) | -0.38 | 38% of the cap | same | same |
| 0.45 | (EXPAND, EXPAND) | -0.80 | 80% of the cap | same | same |
| 0.55 | two | 1.80 | 0 | 0 (mean 0.40) | the whole cap (payoff -1) |
| 0.60 | two | 1.60 | 0 | 0 (mean 0.30) | the whole cap (payoff -1) |
| 0.70 | (HOLD, HOLD) | 0.25 | 0 | 0 | 0 |

The cap is 5% of |NPV| at a neutral posture and 10% at the highest stakeholder weight. On the saved panel of sector M the choice
between no penalty and the whole penalty leaves the order of the 23 countries unchanged at a neutral posture and moves six positions
at the highest stakeholder weight.

No document or test of the application says which equilibrium the penalty should follow, so nothing was changed. Options: keep the first
one and state it, take the mean (same penalty as today everywhere in that region), or take the worst one (more cautious, whole penalty
in that region). `tests/test_integrated_request.py` records the present behaviour.

### 2. Units of the robustness suite

FMOLS and VECM run on the country with the largest real value added **in national currency**, which for sector M is Hungary, and the
Hansen threshold is one number over panels in different currencies. The text now names the country and the unit. Choosing the country
after a conversion to euro, or estimating the threshold on a common unit, would change the estimates and was not done.

## Known limits

- The adaptation of the question names the digital twin, its Monte Carlo and MC-1. They are supported and cannot run inside one answer
  with others, so that execution is `incomplete_execution` by design and says which three are missing.
- The robustness suite holds FMOLS, VECM, GMM and Hansen. HC3 errors, leave-one-out and a bootstrap of the institutional model do not
  exist in the application and are `UNSUPPORTED_METHOD`.
- The comparison of a line with the text is exact. Where the text had to be translated, a line counts as shown when all its numbers are
  in its section.
- Annual real investment is compared with employment or hours for one sector at a time. A comparison across sectors in one request is a
  `WORKFLOW_LIMIT` with `supported: true`, and the execution is then `incomplete_execution` by the rule that already held for a one-sector
  workflow asked for several sectors. This is the case of question 4. See "Annual real investment" below.
- "Complete" is about coverage. It is not a scientific validation.

## Annual real investment

`capital_labour` rests on the real capital stock. A question that asks for annual real investment asks for the flow, and
`variable_analysis` has it. `core/investment.py` reads such a request and `workflow_plan.make_plan` decides what runs.

| The question names | What runs | What the record says |
|---|---|---|
| One sector, and employment, hours or both | `variable_analysis` on the investment volume (`Iq_GFCF`, or the asset the question names) and each measure (`EMP`, `H_EMP`), next to `capital_labour` and any other workflow the question names | One row for each pair in `request_plan` (`investment_employment`, `investment_hours`), with the numbers of the text |
| One sector and no measure of labour | `variable_analysis` on the investment volume alone | `variable_analysis` |
| "Labour" without a measure, or a kind of asset that is not one series | Nothing. The answer asks which | `CLARIFICATION_REQUIRED`, slot `variables` |
| No sector | Nothing. The answer asks for it, then runs the whole request | `CLARIFICATION_REQUIRED`, slot `sector` |
| Several sectors, all, or "in which sectors", together with labour or resilience | `capital_labour`, `resilience_all` | `investment_flows`: `WORKFLOW_LIMIT` |

- A pair without data is `MISSING_DATA` and one that broke is `EXECUTION_ERROR`; the other pair stays in the answer. Both make the execution
  incomplete. If the routing ever left a one-sector request out, that would be a `ROUTING_ERROR`. No rule of the status changed, and
  `investment_flows` has no `UNSUPPORTED_METHOD` any more.
- The answer gives the correlation of annual growth rates and the elasticity within countries with its R². It leaves out the correlation of
  levels and the Granger test of the same analysis, because investment is in national currency and both would mostly compare currencies.
- "Real investment" used to select the current-price series (`I_GFCF`) in `variable_analysis`. It now selects the volume. `analyze_variables`
  itself computes what it did; it also returns the years of a pair.
- Not changed: when the question uses the word "correlation" for several sectors, `variable_analysis` runs on the first one, names the
  others as a `WORKFLOW_LIMIT`, and lists `capital_labour` as a `ROUTING_ERROR`; the profile of one variable gives an "EU trend" over a
  mean of national currencies.

## Tests

`tests/test_investment_flow.py`: the eight combinations of four sectors and two pairs with the real analysis on synthetic panels, against
numbers computed in another way; the words against the structured result; the questions back; the failures; the comparison across sectors;
the plans of the other questions. With `KAIROS_KLEMS_TEST_DIR` it also checks the eight pairs on the real workbooks.

`tests/test_integrated_request.py`, on the verbatim questions: the equilibrium with its payoffs or the reason it is missing, each
robustness estimate or its reason, no contradiction about the scenario, the scope of the leading indicators in six cases, the words
against the structured result, an omission put back on purpose, and the earlier locked questions with their earlier answers.
`tests/accept_answers.py` makes the same checks on the answers of a running service.
