# Conversation layer: where state lives and what each module guarantees

The agent count and topology are defined in `kairos/core/router.py` (`SKILLS`, `AGENTS`) and
`kairos/agents/*`; nothing here depends on how many agents there are, because **no agent sees the
conversation**. Agents keep receiving plain slots exactly as before.

## Where session state lives

```
client (frontend/src/App.jsx)           echoes `session` back with every request
   │
api._run_ask  ──►  core/conversation.converse(message, session)   ◄── the ORCHESTRATOR owns Session
                        │  slot filling · router bypass · defaults · non-answer rescue
                        ▼
                   router.answer(original_question, sector=…, home_country=…, skill_id=…, sector_locked=…, no_home=…)
                        ▼
                   agents (setup … output)      — slots in, results out; no session
```

* `core/session.py::Session` — `{original_question, home_country, sector, section, sector_locked,
  pending_clarification, skill_id, suggested_sector, sector_list_shown, fail_counts, last_fuzzy, turns,
  answered_clarifications}`. It is **returned in every `/ask` response (`session`) and echoed by the client**;
  the server holds no per-user state, so it survives a restart and works with several instances (Cloud Run
  `--max-instances 1` is needed only for the job store, not for conversations).
* Agents and skills are stateless with respect to the conversation. The only conversation-aware code is
  `conversation.py` (turn logic) and the three new parameters of `router.answer()`.

## Contracts that changed

| Where | Change |
|---|---|
| `router.answer(..., skill_id=None, sector_locked=False, no_home=False)` | `skill_id` **bypasses `route()` and the critic** (continuity); `sector_locked` makes a slot-answered sector beat sector/product words in the original question for every skill branch; `no_home` compares all markets as greenfield. |
| clarification results | now carry `slot` (`"home_country"` / `"sector"`) and `intended_skill`, so the orchestrator can remember the skill the flow belongs to. |
| `POST /ask`, `/ask/async` | request: optional `session`. response: `session`, `slot`, and `text` is prefixed with the orchestrator's one-line notes (fuzzy-match confirmation, stated defaults, apology). |
| `core/nace.py` | ground-truth `SECTIONS` (asserted equal to `data/loader.NACE_SECTORS`), `check_nace_facts()`. `explain` prompt rule 13 states the table. |
| `core/sector_resolver.py` | `resolve_sector()` (verbatim entry → letter → exact label → full label inside text → synonym → near-miss), `confirm_line()`, `product_hint()`. |
| `core/text_qa.py` | `repair_scripts()` (stray Latin letters inside a Greek word, e.g. «συγκritικές» → «συγκριτικές»); `check_scripts()` now also guards the translation path (`translate_deterministic_text`: repair → check → one retry → fall back to the source text). |
| `core/origin.py` + `core/home_base.py` | `score_options/evaluate(..., origin=rule)`; `origin_adj` column; `ranked_without_origin` counterfactual; break-even and head-to-head text include the origin term. |
| `core/showcase.py` | one `verdict` for the whole showcase (same `compose_verdict`), listed first in the key findings; money in EUR million. |
| `core/verdict.py::compose_scaleup_verdict` | the scale-up / relocation answer now opens with ONE stance (EXERCISE / HOLD / ABANDON) built from the chosen option, the timing rule and the option-exercise policy, so the bottom line cannot say “expand” next to “WAIT”; a sector-level DEFENSIVE EXIT is a caveat. The narrative is held to the same check. |

## Turn rules (core/conversation.py)

1. While `pending_clarification` is set, the message is the **answer** to it; the router is not consulted. An explicit
   topic change («new question», or a long message ending in “?”) resets the flow and keeps only the home country.
2. When every slot is filled the **original** question is re-run with the accumulated slots and `skill_id` forced.
3. A fuzzy sector match (“food” → C) is confirmed in one line and the analysis proceeds; “change” reopens only the sector slot.
4. The raw NACE list is shown at most once (on request, or after a second miss with no suggestion). Two misses fall back
   to a stated default (the product-word suggestion, else sector M) — never a third question.
5. A turn whose text matches the non-answer patterns (variable-code dumps, “specify a variable”, “insufficient data”)
   after the user answered ≥ 1 clarification is replaced by an apology + `rescue()` (scale-up / full recommendation with the
   accumulated slots).

**Deliberate policy (from the replay spec).** Inside an active clarification flow a product word in the original
question (“yogurt”) is only a *pre-suggestion* for the sector question; the slot is filled by the user's reply. A question
that needs no clarification still uses product words directly. `conversation.AUTO_APPLY_HINT_IN_FLOW = True` would apply the
hint immediately and make the yogurt conversation two turns instead of three.

## Origin-premium layer (core/origin.py)

Registry of `OriginRule(key, keywords, origin, premium_sd, abroad_discount_sd, rca_boost, basis, evidence)`. Magnitudes are
**judgment defaults in SD units of the allocation+RCA blend** (like the entry costs), overridable with
`KAIROS_ORIGIN_OVERRIDES`; the legal facts are in `basis`. The layer adds `+premium` to the origin country, `−discount` to every
other country (including the user's home base), and multiplies the effective RCA weight. It never fixes a winner: the answer
states why the origin country wins, or, if it still loses, by how many SD and where it would rank without the premium.

## Not covered / known limits

* The conversation layer is exercised end-to-end for the scale-up and “which sector” flows; other skills that ask nothing are
  unchanged.
* Sector words come from a hand-built synonym map (EN + EL); an unseen word falls through to the defaults rule, not a guess.
* The non-answer detector is lexical; it catches the observed failures (variable codes, “insufficient data”), not every dead end.
* Product origin applies to the registered products only; magnitudes are assumptions, not estimates.
