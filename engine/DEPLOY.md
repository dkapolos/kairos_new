# Cloud deployment (Vercel + Google Cloud Run)

Frontend on Vercel, API on Cloud Run. The cloud backend serves only the hosted
LLMs (Gemini, Kimi): `KAIROS_CLOUD_ONLY=1`, no Ollama. Ollama/Qwen stays on
your own machine (run the API locally for that).

## 1. API on Cloud Run
Needs a Google Cloud project with billing enabled and `gcloud` logged in.

    gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
    gcloud run deploy kairos-api --source . --region europe-west1 \
      --allow-unauthenticated --port 8000 --cpu 2 --memory 4Gi --timeout 900 \
      --min-instances 0 --max-instances 1 --concurrency 16 \
      --no-cpu-throttling --cpu-boost \
      --set-env-vars "^@^KAIROS_CLOUD_ONLY=1@KAIROS_CLOUD_DEFAULT_MODEL=gemini-3.5-flash-lite@KAIROS_DATA_DIR=kairos/data@KAIROS_OUT_DIR=/app/outputs@KAIROS_CORS_ORIGINS=https://<your-app>.vercel.app@KAIROS_API_KEY=<random>@KAIROS_GEMINI_API_KEY=<key>"

Run it locally: the trained policies in `outputs/*.pt` are gitignored and are
uploaded from your checkout (`.gcloudignore` skips the ~600 MB of Eurostat `*.tsv`).

- `--max-instances 1` is required: jobs (`/ask/async`, `/jobs/{id}`) live in the
  memory of one instance.
- `--no-cpu-throttling` keeps background jobs running after the first response;
  it bills while the instance is up. Set a budget alert in Billing.
- If the first deploy fails with `artifactregistry.repositories.get` denied on a
  brand-new project, wait a minute (IAM propagation) or create the repo:
  `gcloud artifacts repositories create cloud-run-source-deploy --repository-format=docker --location=europe-west1`
- For Vercel per-deployment URLs also set `KAIROS_CORS_ORIGIN_REGEX`.
- The first request after idle wakes the instance and loads the data (~1 min);
  a full recommendation then takes about a minute more.

Check: `curl https://<service-url>/health`

## 2. Frontend
In Vercel: root directory `frontend`, env vars
`VITE_KAIROS_API=<Cloud Run service URL>` and
`VITE_KAIROS_API_KEY=<same value as KAIROS_API_KEY>`, then Redeploy.

Caveat: a key in a Vite env var is visible in the browser bundle. It only stops
casual abuse; the rate limits are the real protection for a public demo.

## Fly.io (alternative, needs a card)
`fly.toml` and `Dockerfile` deploy the same API to Fly.io. A trial account stops
machines after 5 minutes and caps them at 2 cores; add a card to lift that.
`fly deploy` must run locally because `outputs/*.pt` is gitignored.
