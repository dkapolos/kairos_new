# Answer-layer contracts after the verdict / consistency fixes

Which module each fix touched, so the 14-agent pipeline contracts stay documented.
Data flows `agents → state → core/answer.summarize → api._run_ask`; the two new
modules are pure (no I/O) and sit in the answer layer.

| # | Fix | Module (layer) | Contract change |
|---|-----|----------------|-----------------|
| 1 | Verdict coherence | `core/verdict.py::compose_verdict` (composition) | Reads `risk_ranking` (Agent 10), `option_exercise_rl.by_country` (Agent 8.5) and `competitive_rl.recommended_competitive_stance` (Agent 9.5). Emits ONE stance `EXERCISE/HOLD/ABANDON` + headline. `summarize()` puts the headline first and returns `summary["verdict"]`. Agent 11 (`agents/decision.py`) calls the same function and passes `verdict`/`verdict_stance` into the focus-cell prompt, so the deep-dive cannot disagree with the headline. |
| 1 | Consistency check | `core/verdict.py::check_verdict_consistency`, `answer.validate_narrative` | Narrative sentiment (recommend/enter) vs stance (abandon/exit), EN + EL, both directions. |
| 2 | Chart-data leak | `frontend/src/App.jsx::ChartView` (rendering); `core/text_qa.py::strip_chart_residue` + `api._run_ask` (defence in depth) | Root cause: Recharts draws axis ticks as SVG `<text>`, which landed in copied/extracted text between the text block and the table. Chart is now `role="img"` + `aria-label`, `user-select:none`. The backend text never contained the ticks (verified on the baseline); it additionally strips tick-only line runs. |
| 3 | RCA consistency | `agents/decision.py::agent_xai` (Agent 7.5), `core/verdict.py::check_rca_consistency`, `core/answer.py` table | `comparative_advantage_used` is now `False` whenever the CE-NPV #1 overrides the xai pick (RCA never entered that ranking). Table shows RCA or `n/a (unavailable)`. Narrative may not claim RCA influence; any RCA value cited must be in the table. |
| 4 | Per-euro ranking | `core/npv.py` (adds `invested_capital`), `core/risk_scoring.py::score/rank` (adds `ce_npv_per_eur`, `rank_per_eur`), `verdict.views_summary` | `npv_panel` output gains `invested_capital` (EUR million, = the payback buy-in = one year of project revenue). The ranking frame gains `capital`, `ce_npv_per_eur`, `rank_per_eur`. Table shows both rank columns; text names both leaders and which one the headline relies on (absolute). |
| 5 | Units in prose | `core/verdict.py::money/pct`, `core/answer.py`, `agents/decision.py::_fallback_narrative`, explain prompt rule 8 | NPV/CE-NPV/capital are `€X million` (EUR million); percentages always one decimal; table fractions rounded to 3 decimals so prose and table agree exactly. `table_units` added to the API response. |
| 6 | Trade-data outliers | `core/verdict.py::flag_yoy/sanitize_yoy`, `agents/decision.py` (target markets + FDI) | |YoY| > 100 % is moved to `yoy_artifact_pct` with a note before any LLM sees it, and flagged inline where printed. |
| 7 | Text QA | `core/text_qa.py` (`check_scripts`, `check_sentences`, `check_numbers`), `answer.explain_validated`, `api._run_ask` | `explain()` → validate → regenerate with the violations as feedback (≤ 3 attempts) → withhold the narrative if it still fails. API response gains `qa {passed, attempts, violations, withheld, notes}`. The English focus-cell deep-dive is held to the same checks and withheld on failure. |
| 8 | Missing values | `core/verdict.py::fill_missing/missing_reason`, `core/answer.py` | Every null table cell carries its reason (`n/a — no recovery within the 20-year horizon`, `excluded (gate)`, …). |

API additions (all optional, backward compatible): `verdict`, `table_units`, `qa`.

Limits worth knowing
- `check_numbers` checks percentages that sit next to a metric cue (crisis, growth, VaR) against the
  mentioned country's table value; it does not check money figures or unrelated percentages.
- The consistency checks are lexical (EN/EL phrase lists). They catch the observed failure modes, not
  every paraphrase; a miss is possible, a false alarm costs one regeneration.
- Verdict/RCA/number checks apply to `full_recommendation`; the script and truncation checks apply to
  every skill that goes through `explain()`.
- The `EXERCISE` verdict deliberately tolerates a sector-level `DEFENSIVE EXIT` competitive stance
  (reported as a caveat), matching run A where the cell action was EXERCISE.

Later additions (`coverage`, `provenance`, `sections`, `user_game`) are described in `docs/operations.md` §13.
