# KAIROS engine — production operations

Cloud Run service `kairos-api`, project `kairos-api-aa6ab8`, region `europe-west1`.
Nothing in this file contains a secret value.

## 1. What lives where

| What | Where | Access |
|---|---|---|
| Licensed source datasets (`*.xlsx`, `*.csv`, OECD/MSTI/WGI workbooks) | `gs://kairos-api-aa6ab8-data/data/` | runtime SA: read-only |
| Trained policies, forecasters, RCA caches (formerly baked in the image) | `gs://kairos-api-aa6ab8-data/models/` | runtime SA: read-only |
| Runtime state: Twin vintages, history, alert logs, news store | `gs://kairos-api-aa6ab8-state/state/{twin,news}/` | runtime SA: read/write |
| Durable async jobs | `gs://kairos-api-aa6ab8-state/state/jobs/` (7-day retention) | runtime SA |
| Pre-migration backup of the production image's data and models | `gs://kairos-api-aa6ab8-backup/prod-image-5251d0f/` | owner only |
| Secrets | Secret Manager: `kairos-api-key`, `kairos-gemini-api-key`, `kairos-proxy-signing-key` | runtime SA: accessor |

All buckets: uniform access, public access prevention **enforced**, versioning on `data` and
`backup`. Licensed data is never in Git, never in the image, never public. Runtime state and
licensed data are separate buckets with separate service-account roles.

Service accounts: `kairos-runtime` (the service runs as it), `kairos-invoker` (identity of
Cloud Tasks and Cloud Scheduler; holds no storage or secret roles).

## 2. Start-up behaviour

1. `assets.restore()` copies `data/` and `models/` from the data bucket to local disk, verifying
   each object's MD5. With `KAIROS_REQUIRE_DATA=1` the container **refuses to start** if a required
   dataset is missing (the loader would otherwise silently fall back to a synthetic panel) — also when
   `KAIROS_DATA_BUCKET` is unset or blank, the bucket is empty or unreachable, or credentials are
   missing. With a bucket configured, any error reaching it aborts start-up. The reason (file names,
   exception type, never credentials) is logged and the container exits, so Cloud Run never routes
   traffic to it.
2. `persist.restore()` copies Twin/news state from the state bucket (existing local files win).
3. Writes are write-through: every Twin vintage, history/alert line, news append and news state
   file is uploaded **before the request returns**, with a Cloud Storage generation precondition.
   Logs are written with `persist.append_lines` (only the new lines are merged into the newest stored
   content, retried on conflict) and pruned with `persist.rewrite_lines` (the transform is re-applied
   to the newest stored content), so another instance's append is never lost and a pruned line is never
   resurrected; a per-file lock orders the local half. A failed upload fails the request loudly.

Required datasets: `national_accounts_by_sector.xlsx`, `capital_accounts_by_sector.xlsx`,
`CPI2025_Results.xlsx`, `growth_proj_eci_rankings.csv` (read by `kairos/data/loader.py`,
`variables.py`). `MSTI_sept2025.xlsx`, `wgidataset_with_sourcedata-2025.xlsx`, the OECD STI workbook
and `ert_bil_eur_a…xlsx` are present in production but not read by current code (FX rates are
hard-coded in `core/fx.py`); they are migrated for fidelity.

## 3. Recovery

* **Instance/revision lost, bucket intact:** nothing to do; the next instance restores state.
* **Bad write to a state object:** the state bucket is not versioned (cost); restore Twin/news
  files from a periodic copy, or re-run `POST /twin/sync` (vintages are reproducible from data).
  Enable versioning with `gcloud storage buckets update gs://kairos-api-aa6ab8-state --versioning`
  if point-in-time recovery of state is required.
* **Dataset or model object damaged:** the data bucket is versioned
  (`gcloud storage ls -a gs://kairos-api-aa6ab8-data/data/<file>`, then copy the older generation
  back). The original files are also in the backup bucket.
* **Roll back the service:** see §8.

## 4. Durable async jobs

`POST /ask/async` and `POST /news/refresh` create a job object and a Cloud Tasks task
(`kairos-jobs` queue) that calls `POST /internal/jobs/{id}/run` on this service, authenticated by
a Google OIDC token from `kairos-invoker` (audience = the trusted service URL the task is sent to).
`GET /jobs/{id}` is unchanged for the frontend: `{status, progress, result, error, created_at}`.

* One worker holds a **lease** (90 s, renewed every 20 s by heartbeat). A second task for the same
  job only watches; it never runs the analysis twice.
* If an instance dies, the lease expires; the next task retry, a poll, or `/internal/jobs/sweep`
  re-queues the job. It restarts from the beginning, at most 3 runs, then becomes
  `status: "error"` with an explicit "interrupted N times" message. A known job never 404s.
* Analyses longer than one Cloud Tasks attempt (30 min) are covered by consecutive watch
  attempts (queue allows 12 attempts, about 5 h).
* Queue limit: `KAIROS_JOBS_MAX_ACTIVE` (default 20) pending+running jobs, then HTTP 429 with
  `Retry-After: 60`. The limit is enforced by **slot objects** (`jobs-active/slot-NNN`, created with
  `if_generation_match=0`, so exactly one concurrent request gets each slot); there is no count-then-add.
* Each slot records `job_id` and `reserved_at`. `create()` reserves the slot *before* writing the job record,
  so the sweeper leaves a slot without a record alone for `RESERVATION_GRACE_S` (120 s) and then reclaims it
  with a generation-checked delete (never a slot that has since changed hands). `create()` then *finalizes*
  the reservation with its own generation-checked write before dispatching, which bumps the slot's
  generation: a sweeper that inspected the slot before the record existed can no longer delete it. If the slot
  is gone or taken, only that job's own record is removed and the request is refused (`QueueFull`).
* A job whose Cloud Tasks dispatch fails is **not** lost and does not return a 500: the job keeps its
  slot and id (`dispatch_failed`), the caller gets the id, and the next poll or sweep re-dispatches it
  immediately (task names are deterministic and the lease admits one runner, so a retry cannot run the
  analysis twice). After 5 failed dispatches it becomes `error` and frees its slot.
* A worker that loses its lease raises `JobCancelled` from its progress callback, checked on every call;
  long handlers must let it propagate. The showcase does, and so does the news refresh (checkpoints before
  each fetch, before each LLM extraction and immediately before the append, prune and state writes) and the
  Twin sync (before each sector). Cancellation is cooperative: work already inside one fetch, one LLM call or
  one sector finishes, and a write issued in the instant between the last check and the lease being taken
  cannot be recalled (there is no fencing token on the bucket writes).
* News downloads (RSS, Google News, GDELT) have a hard **total** deadline (`_FEED_TIMEOUT_S`, 20 s) and an
  8 MB cap. At the deadline the caller shuts down and closes the response socket (urllib3 >= 2.3
  `HTTPResponse.shutdown()`, pinned) so the helper thread's blocked read ends, then waits up to 3 s for it to
  exit; a source that trickles bytes yields "no articles" and leaves no thread or connection behind. Residual
  limit: while a server is still sending the response *headers* there is no response object to interrupt; that
  phase is bounded only by the connect/read timeouts. News records are
  deduplicated by article id against the newest stored content inside the serialized append.
* Error handling on start-up paths (`assets.restore`, `persist.restore`, state uploads) raises a fresh error
  outside the `except` block, so no credential-bearing original exception is chained into logs or tracebacks. Cloud Tasks runs at most 4 jobs at once.
* Keep `--max-instances 1` while Twin reads are served from instance-local disk.
* Jobs are retained 7 days (bucket lifecycle rule).

## 5. Rate limiting

The Lovable server proxy derives a keyed, pseudonymous per-visitor id from the platform-supplied
client address and signs it (`X-Kairos-Caller`, `-Ts`, `-Sig`, HMAC-SHA256 with
`KAIROS_PROXY_SIGNING_KEY`). The engine limits **per signed caller**; a missing, stale (>5 min) or
forged signature falls back to the connecting address — `X-Forwarded-For` is never trusted.
A global ceiling (`KAIROS_GLOBAL_RATE_LIMIT_PER_MIN`, default 120) caps the expensive routes
regardless of callers. Per-caller limits are unchanged (`KAIROS_RATE_LIMIT` etc.).
The proxy activates signing only when the `KAIROS_PROXY_SIGNING_KEY` secret exists in Lovable.

## 6. Secrets and key rotation

Cloud Run reads `KAIROS_API_KEY`, `KAIROS_GEMINI_API_KEY` and `KAIROS_PROXY_SIGNING_KEY` from
Secret Manager (`--set-secrets`), never from plain environment values.
Rotation of `KAIROS_API_KEY` (no downtime):

1. Add a new version of `kairos-api-key`; add the old value as secret `kairos-api-key-previous`.
2. Deploy with `KAIROS_API_KEY` = new, `KAIROS_API_KEY_PREVIOUS` = old (both accepted).
3. Update the Lovable server secret `KAIROS_API_KEY`; update Vercel / kairosdecisions.life builds
   (they embed the key as `VITE_KAIROS_API_KEY`) and redeploy them.
4. Verify traffic uses the new key (old-key requests are visible as authenticated-with-previous
   only in the absence of 401s; check logs), then deploy without `KAIROS_API_KEY_PREVIOUS` and
   delete `kairos-api-key-previous`.

## 7. Scheduler

| Job | Schedule (UTC) | Endpoint | Effect |
|---|---|---|---|
| `kairos-twin-sync` | `5 */6 * * *` | `POST /internal/schedule/twin-sync` | `watch_once` for `KAIROS_SYNC_SECTORS` (default `M`): sync + alert check |
| `kairos-news-refresh` | `35 */6 * * *` | `POST /internal/schedule/news-refresh` | news fetch + LLM extraction of new articles |
| `kairos-jobs-sweep` | `*/10 * * * *` | `POST /internal/jobs/sweep` | re-queue/fail stalled jobs (safety net; polls also recover) |

Authentication: OIDC token from `kairos-invoker`, verified in-app; no secret in any scheduler
header. Change an interval: `gcloud scheduler jobs update http kairos-twin-sync --location
europe-west1 --schedule "0 * * * *"`. Pause: `gcloud scheduler jobs pause <name> --location
europe-west1`. The previous local scripts ran hourly; six-hourly is the conservative cloud default.

## 8. Build, deploy, rollback

Build and test (nothing is deployed):

    gcloud builds submit engine --config engine/cloudbuild.yaml --region europe-west1 \
      --project kairos-api-aa6ab8 --substitutions _TAG=<tag>,_COMMIT=$(git rev-parse HEAD)

The pipeline builds the image and runs the full suite inside it as the non-root runtime user
(uid 10001) before pushing. Package versions are pinned to the production image in
`engine/constraints.txt`.

Candidate revision with no traffic, reachable at `https://<tag>---<service-url-host>`:

    gcloud run deploy kairos-api --image <image> --region europe-west1 --no-traffic --tag <tag> \
      --service-account kairos-runtime@kairos-api-aa6ab8.iam.gserviceaccount.com ...

Promote: `gcloud run services update-traffic kairos-api --region europe-west1 --to-revisions <rev>=100`.

**Rollback (seconds, no rebuild):**

    gcloud run services update-traffic kairos-api --region europe-west1 \
      --to-revisions kairos-api-00005-mm8=100

`kairos-api-00005-mm8` is the pre-upgrade production revision (image
`…/kairos-api@sha256:5251d0f741267286afe8b006c1641fadbf2fca349c5361026c474713cd17a448`); it is
kept. It does not use the buckets, so rolling back leaves state in the bucket untouched.

## 9. State after the 2026-12-11 upgrade

* Live revision: `kairos-api-00015-diy` (image `…/kairos-api@sha256:cee4524d10a723b0b690f54e0f8e81b329d75c670afbf698bacb639e834927f3`,
  built and tested by Cloud Build as uid 10001: 286 tests). Rollback revision: `kairos-api-00005-mm8`.
* **Rotation status (2026-12-12).** The Lovable server secrets `KAIROS_API_KEY` (new key) and
  `KAIROS_PROXY_SIGNING_KEY` are set by the owner and the Lovable project is republished. The Vercel site
  `kairos-lemon-two` was checked: its public bundle still embeds the **old** key, and the owner has not
  changed it. Therefore **old-key retirement is pending**: `KAIROS_API_KEY_PREVIOUS` stays active, no
  further revision has been deployed, and traffic is unchanged (`kairos-api-00015-diy`).
  `/health/details` (source only, not yet deployed) will expose non-secret counters `identity.*` and
  `previous_key_accepted`, to confirm which key generation clients use and whether visitor signatures
  arrive as valid, forged or absent. Retire the old key only after Vercel is updated or retired:
  deploy a no-traffic revision without `KAIROS_API_KEY_PREVIOUS`, run health/Chat/jobs/CORS/auth checks,
  promote, then disable `kairos-api-key` version 1 and delete `kairos-api-key-previous`.
* **Original staging note — key rotation is staged, not finished.** `KAIROS_API_KEY` is Secret Manager version 2 of `kairos-api-key`;
  the old key is accepted as `KAIROS_API_KEY_PREVIOUS` (`kairos-api-key-previous`). Finish by updating the
  Lovable server secret `KAIROS_API_KEY` and the Vercel `VITE_KAIROS_API_KEY` build variable (kairos-lemon-two),
  redeploying them, then deploying a revision without `KAIROS_API_KEY_PREVIOUS` and disabling version 1.
* The Lovable proxy only sends per-visitor rate-limit identity once the Lovable secret
  `KAIROS_PROXY_SIGNING_KEY` is set to the value of Secret Manager `kairos-proxy-signing-key`.
* The Lovable app reads Twin snapshots, history, alerts and news status from Lovable Cloud, not from the engine
  (`src/lib/kairos/engine.server.ts`); engine-side persistence does not change that. Publishing engine state to
  Lovable Cloud needs `lovable_bridge.install()` plus the ingest URL/secret, which are not configured.
* **Twin tab data source (checked 2026-12-12 via the proxy endpoints it reads):** `GET /api/kairos/twin?sector=M`
  returns 404 "No twin has been saved in Lovable Cloud", history and alerts are empty and news status has
  `last_refresh: null`. These come from Lovable Cloud, separate from the engine's bucket-backed state; engine
  persistence has not updated them. The tab itself could not be opened in a browser (site blocked for the
  automation extension).
* The old Cloud Build source-upload zips in `run-sources-kairos-api-aa6ab8-europe-west1` contain `public.env`
  (never read). Delete them only after the old key is retired; the private backup bucket is not to be deleted.

## 10. Tests that touch the Twin

`TW.sync(..., live=False)` is **not offline**: the comparative context (RCA, business demography, FDI, export
partners) always reads public Eurostat/FDI sources, each silently dropping out when unreachable or rate-limited,
and the snapshot id covers whatever arrived. Tests that assert snapshot stability use the `no_network` fixture
(`tests/conftest.py`) so every source is absent both times; `test_twin_snapshot_id_covers_the_live_comparative_context`
demonstrates the mechanism deterministically. Production behaviour is unchanged.

## 11. Trusted service URLs (task targets and OIDC audiences)

The target of a queued task and the audience of incoming invoker tokens come only from server configuration,
never from the request's `Host` header (a name ending in `.run.app` can belong to anyone, and a task carries an
invoker-account OIDC token):

* `KAIROS_SERVICE_URL` — the canonical service URL (required for durable jobs).
* `KAIROS_ALLOWED_SERVICE_URLS` — optional comma-separated extra URLs, e.g. a tagged candidate revision that
  should run its own jobs (`https://<tag>---<service-host>`). Entries must be plain `https://host` origins
  (no path, port, credentials or wildcard); anything else is ignored with a warning.

A request's `Host` can only *select among* these URLs. Any other host resolves to the canonical URL. With nothing
configured the service fails closed: `/ask/async` and `/news/refresh` return 503 (no job, slot or task is created)
and `/internal/*` return 503 without verifying a token. `TaskQueue.enqueue` independently refuses an untrusted URL
before any Cloud Tasks call. A stalled job whose stored URL is no longer trusted (e.g. a removed candidate) is
re-queued to the canonical URL. To test a candidate revision's own jobs, deploy it with its tag URL in
`KAIROS_ALLOWED_SERVICE_URLS`; production's scheduler audience and targets already equal `KAIROS_SERVICE_URL`.

## 12. All-sectors resilience (`resilience_all`)

The institutional-resilience workflow answers for one sector. **All-sectors mode** runs that same,
unchanged analysis (`resilience_ranking` + `voc_explains_resilience` + the full `cell_resilience` table) once per
requested sector and returns comparable results plus a cross-sector interpretation
(`kairos/core/resilience_all.py`). No calculation, resilience definition, regression specification or VoC
classification changed.

**Exactly which codes run.** Every code is its own analysis (`level` = `section` or `band`):

| `sector_scope` (with `all_sectors: true`) | codes executed |
|---|---|
| `sections` (default) | the 19 NACE sections `A`–`S` (`nace.SECTIONS`): A B C D E F G H I J K L M N O P Q R S |
| `bands` | the 33 EU KLEMS sub-sector bands the router whitelists: C10-C12 C13-C15 C16-C18 C19 C20 C20-C21 C21 C22-C23 C24-C25 C26 C26-C27 C27 C28 C29-C30 C31-C33 D-E G45 G46 G47 H49 H50 H51 H52 H53 J58-J60 J61 J62-J63 L68A M-N O-Q Q86 Q87-Q88 R-S |
| `all` | the 19 sections, then the 33 bands (52 analyses) |
| `sectors: [...]` (implies the mode) | exactly the listed codes, e.g. `["C10-C12", "R-S", "M"]` runs three separate analyses |

A band is never reduced to its section: `C10-C12` is not `C`, and `R-S` is not `R` or `S`. A code that is not a
section or a whitelisted band is reported in `unsupported_sectors` (`failure_kind: unsupported_code`), is not
analysed and not replaced, and makes the result `partial`. A supported band with no rows in the EU KLEMS workbook
fails with `failure_kind: no_source_data`. Sections and bands overlap (`C10-C12` lies within `C`; `R-S` spans `R` and
`S`): both are analysed, and `comparison.heterogeneity.overlapping_sectors` and the narrative say they are not
independent observations. Each sector runs exactly once, sequentially by default (`KAIROS_ALLSECTORS_WORKERS`, hard
cap 4); the progress callback runs before each sector so a durable job stops when it loses its lease.

**How to ask.** `POST /ask` with `"all_sectors": true` (optionally `"sector_scope"`), or `"sectors": [...]`; or a
resilience question about all/every sector, which the router sends to the skill. `all_sectors`/`sectors` take
precedence over `sector`; the answer's `sector` is `null`. Requests without these fields are unchanged.

**Data coverage (`kairos/core/data_coverage.py`).** `data.loader` silently fills any missing value-added
observation, CPI score or ECI value with synthetic numbers. For every sector the response reports
`data_coverage`: `source_rows`, `synthetic_rows`, `panel_rows`, `row_coverage_ratio`, `countries_with_source` and
`country_coverage_ratio`, `synthetic_rows_in_crisis_windows`, per-covariate (CPI, ECI) synthetic countries, and
whether synthetic values entered the drawdowns (`synthetic_in_resilience_level`) or R² (`synthetic_in_r2`). Synthetic
rows outside the crisis windows are counted but do not enter the result. A sector is `evidence_class: observed` only
if neither does; otherwise it is `exploratory` (with `evidence_reasons`). Exploratory sectors keep their full
structured output and warnings but are **excluded from `comparison`, every ranking and every comparative sentence**;
they are listed separately in `exploratory_results` and in an "Exploratory results" section of the narrative. A sector
with no source rows at all fails instead of being analysed on synthetic data. When provenance is not available
nothing is assumed observed.

**Response.** Additive keys `cross_sector` and `sectors`. `cross_sector.status` is `complete`, `partial` or `failed`;
`failed_sectors` carries a sanitized reason and `kind`; successful sectors are always kept. Per sector:
`resilience_level` (mean drawdown, comparable across sectors), `explanatory_power` (R², n, specification),
`uncertainty` (p-values; `available: false` when absent), `crises`, the complete `country_table`, extremes, VoC groups,
`data_coverage`, `evidence_class`, `warnings`. The 0-100 `resilience_score` is min-max normalised *within* a sector and
is never compared across sectors.

**Narrative.** Deterministic, written only from the structured result, with levels, R² and sample/specification
differences kept apart and a conceptual diagram. `check_consistency` validates every sector's R², mean drawdown, n,
country count, source-row count and label (also wired into `validate_narrative`), rejects a ranking that includes an
exploratory sector, and requires the synthetic-data limitation to be disclosed when it applies.

**Limits.** Descriptive and in-sample; R² rests on about 23 countries; figures are the annual EU KLEMS panel's (3
crises), not the quarterly module's. The coverage probe mirrors the loader's selection rules (verified in tests
against `load_panel`) rather than instrumenting it, so a future loader change needs the probe updated.

**Free-text sector lists (`core/sector_request.py`).** A resilience question that names two or more sector codes
("…across C10–C12, R–S and M…") becomes the same request as `sectors: ["C10-C12","R-S","M"]` — exactly those
sectors, in the user's order, through the same workflow (router rule in `route()`, and a switch in `answer()` for a
single-sector pick). Every dash spelling (`-`, `–`, `—`, `‑`, `−`) is a range separator; `R–S` is one band and
`C10–C12` is never `C`; `R&D`, `R²`, `U.S.` and quarter ranges such as `Q1–Q2` are not sectors; `I`/`A` count only
inside an explicit list. A code-shaped mention that is not supported (`X99`, `C10–C13`, `R–T`) produces a
clarification (slot `sector_codes`) and runs nothing — no neighbouring sector is substituted. Without resilience
intent the question is routed as before. Sectors named only by words ("manufacturing and finance") are not read as a
list; use codes or `sectors`. The clarification is written in the language of the question.

**Validation against the real EU KLEMS workbook (2026-12-13, owner's local copy, read-only, aggregates only).**
`sectors: ["C10-C12","R-S","M"]` ran as three separate analyses in about 17 s; all three were `observed` (621 of 621
panel rows real, 23 of 23 countries, 3 of 3 crises, regression n = 23). `sector_scope: "all"` (52 analyses) completed in
about 68 s sequentially (about 55 s with 3 workers, identical results apart from the recorded worker count), peak
memory about 0.6 GB: 40 sectors `observed`, 12 `exploratory` (each missing real value-added rows for one or two
countries inside the crisis windows; CPI and ECI were complete). The full run is slow enough for `/ask/async`
(its progress callback reports one step per sector); use that, not `/ask`, for `all`. When many sectors are compared the
narrative states the number of overlapping pairs and leaves the list in `comparison.heterogeneity.overlapping_sectors`.

## 13. Coverage, custom games, provenance and text checks

Added after four questions put to the live application exposed nine issues; the cause and the test of each are in
`docs/live_question_issues.md`. No calculation, parameter or validated result was changed.

| Module | What it does |
|---|---|
| `core/sector_request.py` | Reads what a sentence says about a sector code: requested, excluded ("εκτός του M"), or "not only M" (M stays allowed). Single letters count only in a sector context, so `N = μη επένδυση` is not sector N. |
| `core/workflow_plan.py` | Lists the workflows a question asks for, and those it names one by one. Several named workflows run one after the other. A request for every workflow runs `resilience_all`, `capital_labour`, `showcase`, and the read-only workflows the showcase does not contain (`GENERAL`). News refresh and the Twin are never part of a plan because they store state; MC-1 and the diffusion test are left out for their cost. |
| `core/investment.py` | Reads a request for annual real investment (the flow, not the capital stock) and analyses it in one, several or all sectors, each sector and each pair on its own. Reports no European trend and no correlation of levels, because investment is in national currency. Asks when the measure, the kind of asset or the sector is not defined. See `docs/integrated_request.md`. |
| `core/scenario.py` | Reads the shocks a user states (for example +20% on imported inputs). No workflow accepts such an input, so each one is reported as not applied. |
| `core/coverage.py` | Compares what was asked with what the structured result contains, gives each unmet item one reason code, and derives the status and the automatic review from those items. See "Coverage status" below. |
| `core/country_request.py` | Reads the country of the question (names and adjectives, not languages) and copies its values from each structured result. A workflow without a figure for it is listed as a disclosed limitation. |
| `core/user_game.py` | Solves a 2x2 game given by the user, in exact arithmetic, without a model: best responses, dominance, every equilibrium, Pareto-efficient outcomes and the largest sum of payoffs, with a short interpretation. The fixed `competition` game is a different workflow and is unchanged. |
| `core/game_table.py` | Decides whether a question is about a game of its own and reads its payoff table, cell by cell. A table that cannot be read exactly is refused with the reason. |
| `core/game_context.py` | Reads by rule what the question declares about that game (players, route, period, unit, origin of the payoffs) and which results it asks for. See "A user's own game" below. |
| `core/provenance.py` | Job and request ID, `K_REVISION`, the image's commit, the reference quarter, and the inputs of each forecast with their dates and hashes. |
| `core/greek_text.py`, `core/narrative_guards.py` | Greek templates for the deterministic answers, and the claims a narrative may not make. |

**API additions (all additive).** `coverage`, `provenance`; for a plan, `skill_id: "multi_workflow"` with `sections`
and `sectors`; for a custom game, `skill_id: "user_game"` with `user_game`. `routed_to` is in the language of the answer
and `router_rationale` keeps the router's own words. `sector` is the sector that was analysed, or
`null` when there was none or more than one; the value sent by the client stays in `requested_sector`.

**Coverage status.** `coverage.unmet_requests` lists every requested item that was not met, with one of eight reason
codes: `ROUTING_ERROR`, `EXECUTION_ERROR`, `MISSING_DATA`, `UNSUPPORTED_METHOD`, `UNAPPLIED_SCENARIO`,
`SIDE_EFFECT_BLOCKED`, `CLARIFICATION_REQUIRED`, `WORKFLOW_LIMIT`. The module's docstring defines them. The status follows
from the list:

| `coverage_status` | When | Automatic review |
|---|---|---|
| `complete` | Every requested workflow ran, on the requested sectors, with the requested parameters | `sound` |
| `complete_with_disclosed_limitations` | Every supported workflow ran; the rest is unsupported, or a declared limit of a request for every workflow | `sound_with_disclosed_limits` |
| `incomplete_execution` | A supported workflow failed, had no data, or was named and did not run | `incomplete` |
| `unsupported_request` | Nothing the application has answers the main request. No workflow is started and no figure is given | `unsupported` |
| `clarification_required` | A sector or another input is missing | `not_evaluated` |

A workflow that the user names is never counted as a declared limit. "Run every workflow" does not include the Twin, its
Monte Carlo, the news refresh, MC-1 or the diffusion test, and the answer says so; the same request with the Twin named
is an incomplete execution. A model's doubt about the choice of workflow lowers the review to `questionable`, except when
an explicit rule made the choice. `review()` derives the status again from the items, so a wrong status in the record
cannot produce `sound`.

The words are held to the record: `narrative_conflicts()` compares the opening, the two lists and the claims of coverage
with the contract. If a model's narrative disagrees, the answer is written again without it (`qa.coverage_conflicts`).
`data_limitations` names simulated or synthetic inputs, and `suggested_question` is one question that an existing
workflow answers in full. It is offered and never asked in the user's place.

Interfaces built before these values show an unknown status as empty text, so publish the interface before promoting the
engine. The older `kind` field is still sent.

`violations()` names a record that breaks these rules (`complete` with something unmet, a status that its items do not
give, `sound` for anything but `complete`). `build()` and `review()` never produce one. The API checks every answer and
works a broken record out again from its items.

**A user's own game.** `user_game` holds the solution, and the text and the interface panel are written from it.

- *Origin of the payoffs.* `payoff_provenance.type` is `hypothetical`, `observed_monetary` or `model_based_estimated`. It is
  read from what the question says about its payoffs, with negations ("not observed profits") respected, and no model can
  change it. Without a declaration the payoffs are read as hypothetical and the answer says that no origin was declared.
  Estimates and observations are described as such only when the question names a source. Contradictory declarations, or a
  source without a word on what the payoffs are, leave the type empty and no description is chosen. KAIROS does not check the source, and says so. The Greek sentence says "econometric model" only when
  the question names an econometric or empirical basis.
- *Pareto efficiency.* Outcome A is Pareto-efficient when no outcome B of the table gives each player at least as much and at
  least one of them strictly more. `pareto_efficient` lists these outcomes and `pareto_dominated` lists, for each other one,
  the outcomes that dominate it. The comparison is over the four outcomes of the table, not over mixed strategies.
- *Largest sum of payoffs.* `max_joint_payoff` (called `social_optimum` until this version) carries what the sum includes and
  excludes. It is never called a social optimum: that would need a welfare model with data on people outside the game.
- *Reading the table.* Each cell is two finite numbers or an error that names the cell. Nothing is completed or guessed, and a
  question about a game of its own never falls back to the fixed competition game. `status: "unreadable"` comes with `problem`,
  `reason_code` and the message in both languages: a table to correct is `CLARIFICATION_REQUIRED`, a game of another size
  `UNSUPPORTED_METHOD`.
- *Equilibria.* `equilibrium_summary` says whether the equilibrium is unique, how many there are and whether one is completely
  mixed (both players use both strategies). "No completely mixed equilibrium" is never written as "no mixed equilibrium" or
  "no equilibrium". A continuum carries the expected payoffs at its end points.
- *Names, units and numbers* are copied from the question. A game given in decimals is reported in decimals. A probability
  whose decimal form does not end is shown rounded with "≈", and the record keeps the exact fraction. A game given in whole
  numbers or fractions keeps exact fractions.
- *Coverage.* `coverage.outputs` lists the results the question asks for and those the solution contains, read from the record.
  A supported result that was asked for and is missing is an `EXECUTION_ERROR` and leaves the execution incomplete. A method
  the solver does not have (correlated equilibrium, sequential or repeated games, incomplete information, maximin, iterated
  elimination, refinements, bargaining, welfare analysis) is an `UNSUPPORTED_METHOD`. So is a result asked of the fixed game
  that it does not compute, such as its mixed equilibria.
- *Validation.* `docs/game_validation.md` has the inventory of the game workflows, the defects found and how they are checked.

**Live sources of the crisis index.** The index depends on which sources are in its panel. A source that does not answer
keeps its last download for up to a day (`nowcasting.REUSE_S`), in the memory of the instance only, and the answer names
it with its time. `crisis_index` lists apart the sources that did not answer (`unavailable_sources`), those that answered
with a series the panel cannot use (`excluded_sources`; IMF_WEO is annual) and those reused (`reused_sources`).

**Forecast provenance.** Every forecast is compared with the last one an earlier request recorded on the same instance for
the same sector, quarter and data mode (`<out_dir>/forecast_provenance/`). `change.same_sources` says whether the two
indices rest on the same sources. A change is explained input by input, or reported as
unexplained. The record is local to an instance: it is not uploaded to a bucket, so the first forecast of a new
instance has nothing to compare with and says so.

**Limits.** Complete coverage means that the requested workflows returned a result, not that the result is
scientifically valid. The parsers read Greek and English phrasings covered by the tests; an unusual wording can still be
misread, and the coverage block then shows the reading that was used. Narrative guards are phrase lists and miss
paraphrases.

## 14. Releasing the engine

Merging to `main` and publishing from Lovable update the repository and the interface. **Neither deploys the engine**:
Cloud Run keeps serving its current revision until the steps below. They are run by the owner, from a clean checkout of
the merged commit, for example in Cloud Shell.

    bash engine/release.sh candidate    # build and test the image, deploy it without traffic, ask the acceptance questions
    bash engine/release.sh promote      # only after a passing candidate; asks for the word "promote" before moving traffic
    bash engine/release.sh rollback     # back to the revision that served before

`candidate` trusts its own tag URL through `KAIROS_ALLOWED_SERVICE_URLS`, so that it runs its own jobs. `promote` deploys
the same image digest without that variable, checks that it is gone, moves the traffic and asks the questions again on
the serving revision. Both steps read the questions of this commit from `tests/accept_answers.py --list` and go on only
when each of them was asked once, no other was, and every check passed. `KAIROS_SERVICE_URL` is already set in
production, because durable jobs need it, and is left as it is. No secret, bucket, scheduler or queue is changed.

Evidence (questions, answers, identifiers, hashes, the result of each check) stays in `~/kairos-release`; the key is
never stored. The acceptance run talks to the service itself. It cannot go through the public site, whose proxy
refuses requests that do not come from its own pages. To see which revision answers there, ask a question on the site
and read the line under the answer.
