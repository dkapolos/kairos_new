# Kairos migration status

## Ready
The original React chat and all digital-twin panels are migrated to TanStack, with shared conversation state, native routes, preserved palette, chart components, source API contracts, mobile controls and page metadata. The complete Python scientific engine, tests, contracts and deployment instructions are preserved under `engine/` without executing imported scripts.

Lovable Cloud contains snapshot, full vintage, alert, news and refresh-state tables. Reads of snapshots, vintage history, alerts and refresh status use Cloud. Writes require the verified engine ingestion callback. No economic records, auth accounts, workbooks or original news store were included in the archive.

## Needed before live scientific verification
1. The existing Python engine HTTPS URL. The preserved scientific NumPy/PyTorch/LangGraph/Ollama workload cannot execute inside Lovable's Worker. Host the engine using its original deployment instructions; do not substitute generated narrative for its quantitative results.
2. Configure `KAIROS_ENGINE_URL` on Lovable securely. If the original engine requires an API key, first establish verified caller access; never lend a shared privileged engine key to anonymous visitors. Existing direct API consumers retain the original URLs and authentication.
3. Configure the same `KAIROS_INGEST_SECRET` securely on Lovable and the engine host. Set `KAIROS_LOVABLE_INGEST_URL` on the host to the published app origin plus `/api/public/kairos/ingest`. Start the engine from `engine/` with `uvicorn lovable_bridge:app --host 0.0.0.0 --port 8000`. Provider keys remain on the Python engine host.
4. Existing state: upload `outputs/twin/` JSON/JSONL and `outputs/news/` JSON/JSONL (check the host's configured output directory). Sanitize exports using the migration inspector before importing. Upload the source economic XLSX workbooks and CSV input files; these are missing, not replaced with live-looking synthetic rows.
5. Scientific diffs, simulations, portfolio, calibration and news still read the original engine's local recovery stores. Move these read paths to Cloud before declaring persistence cutover complete; current bridge publishes new output but does not claim full storage replacement. The scheduled watcher and news refresh must install the same bridge on their Python host, and existing external webhook targets must be verified.
6. Verify an actual analysis, async-job progress, live sync, Cloud read-back after reload, vintage comparison, counterfactual, Monte Carlo, calibration, news refresh and existing alert webhook. Verify count and relation preservation after importing original records. Test transient-publication failure/retry and concurrent publication before storage cutover.

## Auth
The supplied app has no account/profile/role store; source authorization is an optional engine API key. No first-login password migration is applicable unless an external user store is later supplied. Do not invent accounts or silently add a different access boundary.

## Verified so far
Desktop and mobile Chat/Digital twin navigation, 19-sector selection, quarter controls, native page metadata, honest missing-engine analysis error and Cloud-backed empty-state reads. These checks do not verify scientific outputs or retained providers.