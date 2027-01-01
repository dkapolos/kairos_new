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
- "Complete" is about coverage. It is not a scientific validation.

## Annual real investment

`capital_labour` rests on the real capital stock. A question that asks for annual real investment asks for the flow, and
`variable_analysis` has it. `core/investment.py` reads such a request, decides which sectors it is about, analyses each sector and each
pair on its own, and writes the lines of the answer from the results.

| The question names | What runs | What the record says |
|---|---|---|
| One sector, and employment, hours or both | `variable_analysis` on the investment volume (`Iq_GFCF`, or the asset the question names) and each measure (`EMP`, `H_EMP`), next to `capital_labour` and any other workflow the question names | One row for each pair in `request_plan`: `investment_employment`, `investment_hours` |
| Several sectors, all of them, "by sector", "in which sectors", or all without some | The same in every one of them, whether they are given as codes, as words or as both | One row for each sector and pair: `investment_employment [F]` |
| No measure of labour, or growth "by country" | `variable_analysis` on the investment volume alone, in each sector: the growth rate of countries | `investment_growth`, or `investment_growth [F]` |
| Another variable, in a question about investment only | That variable with the investment volume | `investment_<code>` |
| "Labour" without a measure, or a kind of asset that is not one series | Nothing. The answer asks which | `CLARIFICATION_REQUIRED`, slot `variables` |
| No sector, or one that cannot be read | Nothing. The answer asks for it, then runs the whole request in every sector of the reply | `CLARIFICATION_REQUIRED`, slot `sector` |
| A code that the application does not have | Nothing. The answer names it and asks | `CLARIFICATION_REQUIRED`, slot `sector_codes` |

How the sectors are read (`investment._mentions`). Codes and words are read once, in the order of the text, and a list may mix them: "sectors
C13-C15 and food manufacturing", "F versus manufacturing". One sector said twice is one (`F (construction)`, "retail trade", "manufacturing of
furniture"), and the finer name counts: "food manufacturing" is C10-C12. A list shares what is said of its first item, so "all sectors except
construction and manufacturing" leaves out both. "Sector F and all the others" is every sector, and one word beside "sectors" ("the
tourism sectors") is that one sector. Every item of a reply to "which sector?", and of a list that
follows "sectors" or "all except", has to be a sector. If one is not ("the sectors construction and gardening"), nothing runs: the answer names
it and asks for all of them again. The sectors of a "change" and those of the API's own fields replace the ones in the question, and every
workflow that the question names still runs. What merely follows a list ("in
constant prices", "and a short comment") is no reason to ask: a known sector after it, a capital letter, the form of the word, a last word that
is a sector ("medical tourism") or its place right after "sectors" has to show that a name is meant. Without such a sign the last item may be a
sector or not ("sectors F, M and luxury goods", "sectors F, M and medians"). The sectors that are known run then, and the answer lists that item
as not recognised (`unread_sector_...`, `CLARIFICATION_REQUIRED`, status `complete_with_disclosed_limitations`), unless it is one of the usual
endings in `_NO_ITEM`.

The same holds for a list with its word at the end ("the construction, luxury goods and tourism sectors", "στον κατασκευαστικό και τον
ναυτιλιακό κλάδο").

Limits: after a list that an "and" has closed ("sectors F and M, luxury goods"), after codes with a comma alone ("F, M, luxury goods") and
elsewhere in a question ("in construction and gardening"), a word that is no known name cannot be told from the rest of the sentence, and the
answer does not mention it. The answer always lists the sectors it analysed.

In the API, `sectors` and `all_sectors` with `sector_scope` choose the sectors, as they do for the other workflows. The body has one more
field, `investment_flows`, with the sectors asked for, completed and failed, and every cell. It is present only when this analysis ran.

### One calculation

Every cell (a sector and a pair) is one call of `var_analysis.analyze_variables` for that sector. There is no other formula for several
sectors, and `core/investment.py` computes nothing. What is copied from the result:

| Figure | How the application computes it | In the application since |
|---|---|---|
| `growth_correlation` | One pooled correlation of annual growth rates for each sector, as defined below | `a95bdec`, 11/12/2026 |
| `fe_loglog_elasticity` | Least squares on logarithms with country fixed effects, first variable on the second | `a95bdec` |
| `fe_within_r2` | The share of the variation within countries that the same regression explains | `a95bdec` |
| `cagr_top5`, `cagr_bottom5` | Investment alone: growth of each country from its first to its last year, the five fastest and the five slowest | `a95bdec` |

The correlation is defined in three steps:

1. Growth rates are computed first inside each country's series of the sector.
2. The rates, which have no unit, are joined across countries, only within the same sector.
3. They give one pooled, descriptive correlation for the sector.

So it is not a mean of correlations of single countries: none is computed. Levels, national currencies and different sectors are never pooled.
The elasticity and its R² come from the same function and are descriptive too, not causal estimates. The answer says this for one sector and
for several, in the text and in `method`, next to the number of countries and observations. That number, n, counts the country-years that both
series share. The first year of a country has no rate, so the correlation uses fewer.

The elasticity is that of the first variable with respect to the second, and the order is the one the question asks for: "the elasticity of
employment with respect to real investment", "regress employment on real investment", "the effect of real investment on employment" and "how
does real investment affect employment" all give the elasticity of employment. The words choose which regression is shown. They do not make
it an estimate of an effect. A question that asks for both directions ("and vice versa") gets two rows, and the second one ends in
`_reverse`. A question that names no direction keeps the order it had: investment first when labour is named in words, else the order of the
codes. The correlation and the R² are the same in both directions. The forms that are read are in `_DIRECTION`, `_GIVEN` and `_ROLE` of
`core/investment.py`. A direction put in other words counts as none. The line always says which elasticity it is.

Every other variable beside the investment gets a row of its own: real value added, gross output, intermediate inputs, the capital stock and
labour compensation, by word or by code (`investment_va_q` and so on). In a larger request the value added and the capital stock belong to the
resilience and the capital-labour analysis, unless the question names them after the investment ("real investment with employment and value
added"). What the workbooks do not have by sector, such as productivity, exports or inflation, is listed as `MISSING_DATA` and the answer says
so. This works for the names in `_NO_SERIES`. Another word that is no variable of the application is not recognised. A question that asks for
a relation and names no second variable that the application has, or that names two kinds of asset, is asked back.

The one addition is a count: `analyze_variables` also returns how many observations the elasticity uses (`n_loglog`), because a logarithm
needs positive values. The line shows it when it is smaller than n.

An earlier version of this change also gave the median trend growth of each sector for 2000 to 2019. It was a new statistic, so it was
taken out.

Each result has `sector`, `variables`, `period`, `observations`, `method` and `units` beside its figures. The `output_location` of its row
is the section and the head of its own line. The units of the workbooks were checked against the same series of Eurostat (`nama_10_a64_e`,
`nama_10_a64_p5`; Austria, section A, 1995): thousand persons, thousand hours, million units of national currency. The reference year of
the volumes is 2020: that year the volume equals the current price.

### What is not given

Investment is in national currency. So there is no trend of a European mean, no correlation of levels and no Granger test, and the answer
says so. `analyze_variables` still computes them, and they are discarded here. When the question asks for one of them by name, or whether
investment rose or fell in a whole sector, that is an unmet request with `UNSUPPORTED_METHOD`. The figures are
co-movement, not a cause, substitution or automation.

### What did not run

- A cell without data is `MISSING_DATA`, one that broke is `EXECUTION_ERROR`. It is listed by itself (`investment_hours [M]`; with one sector
  `variable_analysis [investment_hours]`) in the record, in its row and in the text, and every other cell stays in the answer. Either one
  makes the execution incomplete. If the routing ever left investment out, that would be a `ROUTING_ERROR`.
- A code that is not valid is asked about. In the API field `sectors` nobody can be asked, so its cells are `CLARIFICATION_REQUIRED` and the
  other sectors run.
- No rule of the status and no other reason changed.

Question 4 runs `resilience_all`, `capital_labour` and `variable_analysis` in its four sectors. What is left unmet is HC3, leave-one-out
and the bootstrap of the institutional model, so its status is `complete_with_disclosed_limitations`. This is about coverage. It does not
say that the answer was accepted.

### Not changed

- "Real investment", and the code of an investment volume (`Iq_GFCF`), select this analysis. Plain "investment" is what it was. With
  employment it is `capital_labour`, whose answer says that it is the stock and not the flow. Alone it is the current-price series
  (`I_GFCF`) of `variable_analysis`: one sector, the others named as a `WORKFLOW_LIMIT`, and an "EU trend" over a mean of national
  currencies. The same holds for the other variables of the workbooks.
- `capital_labour` calls a code that is not valid in the API field `sectors` an "unsupported sector code", with `EXECUTION_ERROR`. The check
  of the words then asks for a second look (`questionable`), as it did before.

## Tests

`tests/test_investment_flow.py`: one sector, with the real analysis on synthetic panels, against numbers computed in another way.
`tests/test_investment_sectors.py`: several and all sectors; question 4 word for word; every cell against the analysis of its sector alone;
duplicates and order; every figure in the line of its own cell; what is not given; one missing series, one broken cell, all of them; the
questions back. With `KAIROS_KLEMS_TEST_DIR` both also read the real workbooks, and every cell of the 19 sections and of question 4 is
compared with a calculation outside the application. `tests/test_release_script.py`: the release needs every question of
`tests/accept_answers.py`, once, and no other.

`tests/test_integrated_request.py`, on the verbatim questions: the equilibrium with its payoffs or the reason it is missing, each
robustness estimate or its reason, no contradiction about the scenario, the scope of the leading indicators in six cases, the words
against the structured result, an omission put back on purpose, and the earlier locked questions with their earlier answers.
`tests/accept_answers.py` makes the same checks on the answers of a running service.
