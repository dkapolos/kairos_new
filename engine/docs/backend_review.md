# KAIROS backend review

Scope: the Python FastAPI engine in this folder, as deployed on Google Cloud Run.
Nothing was deployed and no Cloud Run setting or secret was changed. The changes
below exist only in this source tree until you deploy them (section 6).

What was and was not verified is stated in section 4.

## 1. Audit findings, by severity

### High

**H1. Digital Twin and news state live on the container's own disk.**
`KAIROS_OUT_DIR=/app/outputs` (DEPLOY.md) is inside the image. With
`--min-instances 0`, every scale-to-zero, restart or new revision starts again from
the files baked into the image: vintages, the alert log and the news store written
since the last deploy are lost. Not changed (it needs an infrastructure decision).
Options: mount a Cloud Storage bucket at `/app/outputs`, or publish each save to
Lovable Cloud with the existing `lovable_bridge.py`.

**H2. Two Eurostat fetchers can never succeed with `eurostat` 1.1.1.**
`leading_indicators.py` (economic sentiment, `EI_BSSI_M_R2`) and
`quarterly_resilience.py` (`namq_10_a10`) call `eurostat.get_data_df(code, timeout=20)`.
Version 1.1.1 rejects any keyword other than `filter_pars`, `verbose`, `reverse_time`
with an `AssertionError`, which the surrounding `except Exception` swallows, so both
return "no data" every time. `nowcasting.py` already documents this exact trap.
Not changed: repairing it would bring a data source back and therefore change
analytical output. It needs your decision. (Confirmed against 1.1.1, the version
`eurostat>=1.0` resolves to today; the version in the running image was not inspected.)

**H3. The API key has been shipped to browsers.**
DEPLOY.md configures `VITE_KAIROS_API_KEY` for the Vercel frontend, which puts the
key in the public JavaScript bundle. Anyone who loaded that site can call the
protected endpoints directly. The Lovable frontend keeps the key server-side, so
once the Vercel build is retired the key should be rotated (section 6, step 5).

**H4. Dependencies are not reproducible.**
Every dependency is a lower bound (`>=`) and torch is unpinned, so each image build
resolves whatever is newest that day. Two builds of the same commit can differ in
numpy, pandas, statsmodels or torch, which is the most likely way a numerical result
changes without a code change. Not pinned here, because the correct pins are the
versions in the image that is running now, not today's (section 6, step 1).

**H5. Rate limiting does not distinguish callers.**
`slowapi` keys on the socket peer address. Behind Cloud Run's front end, and now
behind the Lovable server that forwards every request, all users share one address
and therefore one budget (20 questions a minute in total). Not changed: trusting
`X-Forwarded-For` instead would be a change to rate-limiting behaviour and can be
spoofed unless restricted to known proxies.

### Medium

**M1. A feed that never answers could hang a news refresh forever.** Fixed (2.5).
**M2. Failed jobs left no trace.** Only the first 500 characters of the message
reached the caller; the traceback was discarded. Fixed (2.2).
**M3. Swallowed exceptions were invisible.** `_compose_answer` dropped narrative and
translation failures with `pass`. Fixed (2.1). Roughly 120 other
`except Exception` blocks across `core/` behave the same way; they are the
"never crash on a down source" design and were left alone.
**M4. Unexpected errors returned a plain-text 500.** The frontend's twin screen
calls `res.json()` first, so the user saw a JSON parse error. Fixed (2.1).
**M5. The live-data cache grew without limit.** Fixed (2.3).
**M6. Pruning the news store was not crash-safe** and could drop a concurrent
append. Fixed (2.5).
**M7. API key comparison was not constant-time.** Fixed (2.1).
**M8. Jobs exist only in one process's memory.** This is why `--max-instances 1` is
required; an instance restart loses running jobs and the client polls a 404. Up to
4 jobs run at once and further ones queue with no limit. Not changed (architecture).
**M9. Nothing in the service runs the periodic twin sync or news refresh.** Both
are `--loop` command-line programs. On Cloud Run they only happen if something
external calls `POST /twin/sync` and `POST /news/refresh` (for example Cloud
Scheduler). Not verified whether such a schedule exists.
**M10. `POST /news/refresh` accepts any list of strings as `sectors`**, each of
which becomes a Google News query. Behind the API key; left as is because
rejecting unknown values would change the endpoint's accepted input.

### Low

**L1.** The container runs as root, has no pinned base-image digest and no
`.dockerignore` (the last one is added).
**L2.** `httpx` is used directly by `core/llm.py` for Gemini but was only installed
because other packages depend on it. Now declared (2.6).
**L3.** CORS defaults to `*` when `KAIROS_CORS_ORIGINS` is unset. DEPLOY.md sets it;
the live service's value was not inspected. Behaviour unchanged.
**L4.** `KAIROS_API_KEY` and `KAIROS_GEMINI_API_KEY` are plain environment
variables, readable by anyone who can view the Cloud Run service (section 7).
**L5.** `/twin`, `/twin/history`, `/twin/diff`, `/twin/alerts`, `/twin/portfolio`,
`/twin/calibration`, `/news/status`, `/models`, `/sectors`, `/health` need no key.
This is the existing design (public economic data); unchanged.
**L6.** Console output uses `rich` colour markup, which arrives in Cloud Logging as
unstructured text. Left in place; new logging is separate (2.1).

### Slow or memory-heavy paths (measured where stated)

- The `showcase` skill chains about 18 analyses; the code documents 25+ minutes.
- `POST /twin/sync` with `live=true` makes about 13 external fetches in sequence,
  each with a 15 to 30 second timeout (Eurostat's library default is 120 seconds).
- The first request after idle loads the EU KLEMS workbooks (about a minute per
  DEPLOY.md); they are then cached in memory for the life of the instance.
- A news refresh sleeps 6 seconds between GDELT queries and makes one model call
  per new article, up to 80.
- The test suite (239 tests, offline, no model) takes 3 to 7 minutes here,
  dominated by the orchestration and RL smoke tests.
- No endpoint was profiled against production data or load.

## 2. Improvements implemented

None of these touches an analytical method, a number, routing, a request schema or
an existing response body, with one exception stated in 2.1 (the body of an
unexpected 500).

**2.1 `kairos/api.py`**
- API key check uses `hmac.compare_digest`. Same accept and reject outcomes.
- New request log: one line per request with method, path, status and duration.
  The query string, headers and body are never logged. Successful job polls are
  logged at DEBUG.
- Every response carries `X-Request-ID` (a supplied one is reused if it is a plain
  token, otherwise generated). Additive header.
- An unexpected exception is logged with its traceback and answered with status
  500 and `{"detail": "internal server error", "request_id": "..."}` instead of
  plain text. Status code unchanged; internals are not returned.
- Narrative and translation failures are logged as warnings; the answer is still
  returned exactly as before.
- New `GET /health/details` (API key required): storage present and writable, twin
  file count, job counts, cache size, uptime, configured rate limits. Read-only.
  `GET /health` is unchanged.

**2.2 `kairos/core/jobs.py`** Job completion and failure are logged with job id,
duration and, on failure, the traceback. New `stats()` for diagnostics, which also
drops jobs older than the existing one-hour limit. Job results and the polling
contract are unchanged.

**2.3 `kairos/core/live_cache.py`** At most 256 entries; the oldest are evicted
first, under a lock. An entry is only ever served while younger than its own time
limit, so eviction can only cause a repeat fetch, never a different result.

**2.4 `kairos/core/obs.py` (new)** The logger. JSON lines on Cloud Run (detected
through `K_SERVICE`) so `severity` and the fields are filterable; plain text
locally. Optional variables: `KAIROS_LOG_FORMAT` (`json` or `text`),
`KAIROS_LOG_LEVEL` (default `INFO`). No existing variable changes meaning.

**2.5 `kairos/core/news_aggregator.py`**
- Feeds are downloaded with a 20 second limit and then given to the same
  `feedparser` parser. A slow or failing feed still means "no articles from that
  source", as before.
- Pruning writes a temporary file and swaps it in, so a stop mid-write cannot
  empty the store. Appending and pruning take turns under a lock.
- The atomic writer now always writes UTF-8 (article titles are stored unescaped).

**2.6 `pyproject.toml`** `httpx>=0.25` declared. It was already installed; this
does not change what gets installed.

**2.7 `.dockerignore` (new)** Keeps `.env` files, tests, docs and caches out of the
build context. The Dockerfile itself is unchanged (see 5).

## 3. Files changed

- `kairos/api.py`
- `kairos/core/jobs.py`
- `kairos/core/live_cache.py`
- `kairos/core/news_aggregator.py`
- `kairos/core/obs.py` (new)
- `pyproject.toml`
- `.dockerignore` (new)
- `tests/test_api_contract.py` (new)
- `docs/backend_review.md` (new, this file)

## 4. Tests and build

- Existing suite, before any API change: 214 passed.
- New `tests/test_api_contract.py`: 25 tests covering the public read endpoints,
  the API key on every protected route, the async job lifecycle with progress,
  validation errors, twin read and sync pass-through, default CORS, the rate limit,
  and one regression test for each change in section 2.
- The API was started with `uvicorn` and exercised over HTTP: `/health`,
  `/health/details`, a rejected unauthenticated `/ask/async`, and a full
  `/ask/async` plus `/jobs/{id}` round trip in offline, no-model mode, which
  returned the same result keys the frontend reads.

Limits of this verification:
- **The container was not built.** No Docker is available in this workspace.
- Tests ran on Python 3.13 with today's newest dependency versions, not on the
  Python 3.11 image or the versions in production.
- Nothing was run against Gemini, the live data sources, or the Cloud Run service.

## 5. Remaining risks and recommendations not applied

- H1 to H5 and M8 to M10 above are open.
- Dockerfile, recommended but not applied because it could not be built here:
  a non-root user owning `/app/outputs`; `--constraint constraints.txt` on both
  `pip install` lines; a pinned torch version; `CMD` using `${PORT:-8000}`.
- The JSON 500 body and the `X-Request-ID` header are new on the wire. The Lovable
  frontend reads `detail` and ignores unknown headers; any other client that
  matched the old plain-text 500 body would need to adapt.
- Request logging adds one line per request. At INFO this is small; set
  `KAIROS_LOG_LEVEL=WARNING` to silence it without a code change.

## 6. Optional: deploying a new Cloud Run revision

Run from this folder with `outputs/` present, as for previous deploys. None of this
has been done.

1. Record the versions that are running now, so the new image can match them:

       gcloud run services describe kairos-api --region europe-west1 \
         --format='value(spec.template.spec.containers[0].image)'
       docker run --rm <that image> pip freeze > constraints.txt

   Keep `constraints.txt`; to use it, add `-c constraints.txt` to the two
   `pip install` lines in the Dockerfile and `COPY constraints.txt ./` before them.
2. Note the current revision name for rollback:

       gcloud run revisions list --service kairos-api --region europe-west1 --limit 3

3. Deploy without sending traffic, keeping every existing setting and variable
   (omitting `--set-env-vars` keeps the current ones):

       gcloud run deploy kairos-api --source . --region europe-west1 --no-traffic --tag review

4. Check the tagged URL printed by the command:

       curl https://review---<service-host>/health
       curl -H "X-API-Key: <key>" https://review---<service-host>/health/details
       curl -X POST -H "X-API-Key: <key>" -H "Content-Type: application/json" \
         -d '{"question":"Is there a crisis signal in manufacturing?"}' \
         https://review---<service-host>/ask/async
   then poll `/jobs/<job_id>` and compare the answer with the current revision's.
   Jobs are per instance, so poll the same tagged URL you started the job on.
5. Move traffic:

       gcloud run services update-traffic kairos-api --region europe-west1 --to-latest

   If the key is to be rotated (H3), do it after this step and enter the same new
   value in the Lovable project's `KAIROS_API_KEY` secret.

## 7. Rollback

- Traffic: `gcloud run services update-traffic kairos-api --region europe-west1
  --to-revisions <previous-revision>=100`. Takes effect in seconds; the previous
  revision's image and variables are untouched by a new deploy.
- With step 3's `--no-traffic`, a bad revision never receives users, so there is
  nothing to roll back unless step 5 was run.
- Running jobs are lost on any traffic switch, as on any restart (M8).
- Disk state written by the new revision is not carried back (H1); it would not
  have survived a restart either.
- Source: the changes are one commit in this repository; reverting it restores the
  previous files.

## 8. Prepared, not applied: moving secrets to Secret Manager

    gcloud services enable secretmanager.googleapis.com
    printf '%s' "<current value>" | gcloud secrets create kairos-api-key --data-file=-
    printf '%s' "<current value>" | gcloud secrets create kairos-gemini-api-key --data-file=-
    SA=$(gcloud run services describe kairos-api --region europe-west1 \
          --format='value(spec.template.spec.serviceAccountName)')
    for s in kairos-api-key kairos-gemini-api-key; do
      gcloud secrets add-iam-policy-binding $s \
        --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor
    done
    gcloud run services update kairos-api --region europe-west1 --no-traffic --tag secrets \
      --remove-env-vars KAIROS_API_KEY,KAIROS_GEMINI_API_KEY \
      --set-secrets KAIROS_API_KEY=kairos-api-key:latest,KAIROS_GEMINI_API_KEY=kairos-gemini-api-key:latest

The application reads the same variable names, so no code changes. Check the
`secrets` tagged URL as in section 6 step 4, then move traffic. To undo, route
traffic back to the previous revision, which still has the plain variables. Use the
existing values when creating the secrets so the Lovable frontend keeps working;
rotate separately. If `KAIROS_KIMI_API_KEY` or `LANGSMITH_API_KEY` are set on the
service, treat them the same way.
