# Discussion-only resilience interpretation

**Defect.** "Do not rerun the analysis. Using only the structured results above, …" was routed to
`resilience_all`, which recomputed and repeated the same deterministic output.

**Behaviour.** `kairos/core/resilience_discussion.py` adds the skill `resilience_discussion`:

* `is_discussion_request` recognises a request to discuss or interpret results that already exist
  (an explicit "do not rerun", or a pointer to existing results plus a discussion/hypothesis verb).
  It is checked first in `router.route()` and at the top of `router.answer()`, so it beats all-sector
  wording, the all-sector flags and the router critic.
* The structured results come from `resilience_context` on `/ask` (the `cross_sector` object of an earlier
  answer) or from `session.resilience_results`, a compact digest every all-sector answer now stores.
  Both shapes are accepted. Missing values stay missing.
* With no usable results the answer is a clarification (`slot: structured_results`). Nothing is rerun.
* The text separates resilience level (mean drawdown), in-sample fit (R²), hypotheses and findings;
  gives at most two labelled hypotheses per sector, each with an observable and a test; states the
  sample-size, variance, leverage, confidence-interval, crisis-specificity and small-sample-R² limits
  from the structured values; and ends with three hypotheses, an extended country–sector–crisis
  specification, fixed effects and interactions, parsimony, bootstrap/leave-one-out checks and
  adjusted or out-of-sample measures.
* `check_discussion` validates every number and label against the structured results and rejects
  unlabelled or invented mechanisms, evidence claims, citations and wrong equal/unequal sample-size wording.

No analysis, data loader, network client, model call or job queue is reachable from this path
(tests arm tripwires on all of them). `/ask/async` still creates a job by its contract; use `/ask`.
