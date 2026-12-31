# Game workflows: inventory, defects and validation

What the application offers a user as game theory, what each part computes, and the defects that a systematic check of
`main` at `bf67ce2` found. Defects 1–20 were recorded with their inputs before any code was changed; 21–23 came up while the
fixes were being checked, and were recorded before their own fix.

## Inventory

| | `user_game` | `competition` |
|---|---|---|
| Whose game | The one written in the question | KAIROS's own fixed 3x3 game (EXPAND, HOLD, EXIT). The payoffs are set in the code and shifted by the crisis level of the sector |
| Accepts | Four payoff pairs, named players and strategies, unit, period, declared origin | A sector and a quarter. No payoffs from the user |
| Computes | Best responses, dominance, every pure and mixed equilibrium, continua, Pareto comparison, sum of payoffs, in exact fractions | Pure-strategy equilibria of the fixed game. Next to it, the action of a trained reinforcement-learning policy in a simulated market, which is not an equilibrium |
| Code | `core/game_table.py` (reading), `core/game_context.py` (declarations, requested results), `core/user_game.py` (solution and words) | `agents/strategy.py::agent_game_theory`, `agents/decision.py::agent_competitive_rl` |
| Words | `user_game.text()`, from the structured solution only. No language model | `answer.py` (English) and `greek_text.py` (Greek). A model may add an explanation, which the narrative checks can withhold |
| API | `user_game`, `coverage.outputs`, `table`, `units` | The common answer fields |
| Interface | `GamePanel.tsx`, `AnswerMeta.tsx` | The common answer view |
| Promised results | The nine outputs of `game_context.OUTPUTS` | Pure-strategy equilibria and the stance of the policy |

The fixed game also runs inside `full_recommendation`, `startup_scaleup` and `showcase`, and the Streamlit dashboard shows
its record. There it is one input of a larger answer, not a game answer. No other named game (prisoner's dilemma and so on)
is built in: a question must give its payoffs. Modules that only share the vocabulary (`rl/`, the agents of the
pipeline, forecasting) are not game workflows and were left out.

## Defects of `bf67ce2`

The solver itself had none: on all 6,561 games with payoffs in {-1, 0, 1} and on 6,000 random games it agreed with the
independent oracle (`tests/game_oracle.py`) on every result. The fixed game agreed with the oracle at 2,001 crisis levels.
In the table, `T(x)` is the prisoner's dilemma `(A,B) = (0,5), (B,A) = (5,0), (B,B) = (1,1)` with `(A,A) = x`.

| # | Input | Expected | Actual | Type and component | Root cause |
|---|---|---|---|---|---|
| 1 | `T((1,2,3))`, `T((1, 2, 3))`, `T((1,5,2))` | An error: three values in one cell | Solved as (1.2, 3), (1, 2) and (1.5, 2), coverage `complete` | parser | The pattern matched the start of a cell and did not require the cell to end. A comma was both a decimal point and a separator |
| 2 | `(1,000, 2,000)`, `(1,000,000, 2)` | 1000000 where the grouping is clear, a question where it is not | Solved as (1, 2) and (1, 0) | parser | Same |
| 3 | `T((NaN, 1))`, `T((inf, 1))`, `T((x, 1))`, `T((1))` | The cell is named and the value called not finite, not a number, or missing | "the payoff table is incomplete: no payoff for (A,A)" | parser | A cell that did not match was treated as absent |
| 4 | All four cells non-numeric, NaN, percentages or currency; one cell only | An error about this table | Routed to `competition` or another workflow, which answers with KAIROS's own fixed game | parser, routing | The question counted as a game only when two cells could already be read |
| 5 | Payoffs as `[[(3,3),(0,5)],[(5,0),(1,1)]]`, as two matrices, as a Markdown table or in prose; "solve the prisoner's dilemma" without payoffs | A request for the four outcomes in the supported form | Same as 4 | routing | Same |
| 6 | Strategies called `64` and `48`, or `Low price` and `High price` | Solved | Same as 4 | parser | A name was one word that starts with a letter |
| 7 | `(1e6, 2e6)`, `(1e-9, 2e-9)`, `(.5, 1)` | Solved | Same as 4, or "incomplete" | parser | Only plain decimals were read |
| 8 | A payoff of 5,000 digits; two payoffs of 401 digits with a decimal elsewhere | An error about the size; a solution | `ValueError` and `OverflowError`, so HTTP 500 | parser, narrative | No limit on the length of a number. Rounding through `float` |
| 9 | `A = attack`, `A = abstain`, `B = build` | A question about the two meanings of A | Solved with the first meaning | parser | The first definition was taken without looking for a second |
| 10 | `(A,A)` with a Latin and a Greek capital alpha | Solved: the reader sees one name | "the table names 3 row and 3 column strategies" | parser | Names were compared by code point |
| 11 | Interior equilibrium with p = 3/100003 | A probability that is visibly not 0 | "probability ≈ 0.0000 and ≈1.0000" | narrative | Four decimals for every number |
| 12 | Any game with a continuum of equilibria, asked for expected payoffs | The payoffs along the continuum | No payoffs, and coverage lists `mixed_expected_payoffs` as delivered | solver record, coverage | `equilibrium_continua` had no payoffs, and `delivered()` checked an empty list |
| 13 | Matching pennies | "There is a Nash equilibrium, in mixed strategies" | The interpretation says only that there is no equilibrium in pure strategies | narrative | The interpretation did not look at mixed equilibria or continua |
| 14 | A game with one pure equilibrium | "No completely mixed equilibrium, and no other one" | "There is no equilibrium in genuinely mixed strategies" | narrative | One phrase for different statements |
| 15 | Two outcomes in one Greek sentence | «Τα (D,L) και (D,R) δεν είναι ισορροπίες» | «Το (D,L) και (D,R) δεν είναι ισορροπία» | narrative | The sentences were written for one outcome |
| 16 | A 3x3 table; an incomplete table | `UNSUPPORTED_METHOD`; `CLARIFICATION_REQUIRED` | `EXECUTION_ERROR` for both, status `incomplete_execution` | coverage | Every unread table was treated as a failed run |
| 17 | A solved game and "give the maximin strategies", "iterated elimination", "rationalizable strategies", "Bayesian Nash equilibrium" | The method is listed as unsupported | Coverage `complete`, review `sound` | coverage | The list of methods the solver does not have was short |
| 18 | "Find all the mixed-strategy equilibria of the KAIROS competition game" | Mixed equilibria are listed as unsupported there | Coverage `complete`, review `sound` | coverage | The outputs of the fixed game were never compared with the request |
| 19 | `competition` in English | "KAIROS's own fixed game, pure strategies only" | "the Nash equilibrium ... is: X", also when there are two (crisis level between 0.5 and 0.67) | narrative | The English text did not say whose game it is or what was searched |
| 20 | Any solved game with a mixed equilibrium | The panel shows it | The panel shows only pure equilibria; for matching pennies it reads "none" | interface | The panel had no row for mixed equilibria, continua or dominance |
| 21 | A strategy described as "bootstrap the firm" | Nothing is requested by a description | "bootstrap checks of the institutional model" listed as an unmet request | coverage | The search for unsupported requests read the definitions of the strategies |
| 22 | An English question with strategies α and β | An answer in English | An answer in Greek | narrative | One Greek letter made a question Greek |
| 23 | "Give all Nash equilibria" of a game with a mixed one | Pure and mixed equilibria listed as requested | Only `pure_nash_equilibria`, so a missing mixed result would leave coverage `complete` | coverage | "Nash" was read as "pure Nash" |

## Fixes

Every fix is at the cause, and no result is special-cased.

- **Reading (1–10).** `core/game_table.py` replaces the single pattern. It finds the cells first and then reads each one whole:
  two finite numbers, or an error that names the cell. A comma or point with two readings ("1,250") is read only when
  another payoff of the table settles it. A question is about a game of its own when it has a payoff cell and a word of game
  theory, two cells, payoffs in another notation or in prose, or a named classic game to be solved. Such a question never
  reaches the fixed game. The notations that are not read (matrices, Markdown tables, prose) get a request for the four outcomes.
- **Numbers (8, 11).** Rounding is done in integers. A number that is not whole is never shown as one: more decimals, then
  a power of ten.
- **Equilibria (12–14).** The end points of a continuum carry their expected payoffs. `equilibrium_summary` has the kind
  (`unique`, `multiple`, `continuum`, `every_profile`), the count, whether a completely mixed equilibrium exists, and the
  sentences that both the answer and the interface print.
- **Coverage (16–18, 21, 23).** An unread table is `clarification_required`; a larger game is `unsupported_request`. Five more
  kinds of method are recognised as unsupported. Results asked of the fixed game that it does not compute are listed.
- **Words (15, 19, 22)** and **interface (20)** follow from the record.

## How it is checked

`tests/game_oracle.py` solves a game by enumerating supports, in exact fractions, and imports nothing from the application.
It is itself checked against the definition of equilibrium on 556 games, point by point. `tests/test_game_validation.py` then
compares:

- all 6,561 games with payoffs in {-1, 0, 1}, every result and the wording of the whole answer in both languages;
- 3,000 random games with whole numbers, fractions and decimals up to a million;
- 14 named games, among them the documented American Airlines and United Airlines one, with results written by hand;
- 1,200 random games under new names and another order of strategies, exchanged players, and a positive affine change of one
  player's payoffs;
- the fixed game at 2,001 crisis levels;
- 24 spellings of numbers, 46 tables or requests that must be refused, and long or hostile input;
- 20,000 random edits of one cell: it is read with every digit it has, or refused;
- coverage through the API, including a supported result that goes missing.

`tests/test_user_game_outputs.py` keeps the digest of 3,256 games solved by the engine of 8a9a47c: no equilibrium, probability,
payoff, dominance or sum changed.

## Known limits

- Two players with two strategies each, static, complete information. Matrices, Markdown tables and prose are not read.
- The fixed game is searched for pure-strategy equilibria only. Its payoffs are set by the system and are not estimates.
- For a crisis level between 0.5 and 2/3 the fixed game has two asymmetric equilibria. `core/risk_scoring.py::nash_payoff` uses
  the first one, (EXPAND, EXIT), in the small competition penalty of the investment ranking. No document says which of the two it
  should follow, so this is an open decision, with its effect on the ranking, in `docs/integrated_request.md`.
- "Is this a game of the user's own?" and "which results are asked for?" are decided by rules on Greek and English
  phrasings. An unusual wording can be missed; `coverage.outputs` shows what was understood.
