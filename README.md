# KAIROS

Strategic-foresight analysis for EU productivity networks: a plain-language
question goes in, and a quantitative answer comes out with its numbers **and its
uncertainty**. This repository unifies the two halves of the system.

| Part | Location | Stack | Hosted on |
|------|----------|-------|-----------|
| **Web app** (Chat + Digital Twin) | repository root, `src/` | TanStack Start, React, Tailwind, Lovable Cloud | Lovable / Cloudflare Workers |
| **Scientific engine** | [`engine/`](engine/) | Python, FastAPI, PyTorch, LangGraph | Google Cloud Run (owner-deployed) |

The Lovable app is the **only** frontend. The earlier Vite/Vercel frontend is retired;
it remains in the old `kairos` repository (`dkapolos/kairos`).

## Architecture

```
Browser ──► Lovable app (src/)  ──server proxy──►  FastAPI engine (engine/)
              Chat · Digital Twin                   forecasting, nowcasting, spillovers,
              (workspace stays mounted              supply-chain risk, valuation, twin
              in the root layout)                          │
                      ▲                                    │ signed ingestion callback
                      └──────── Lovable Cloud ◄────────────┘ (economic snapshots)
```

- The browser never talks to the engine directly. Requests go through a server-side
  proxy that uses a fixed upstream URL and injects the engine API key from encrypted
  project secrets; browser-supplied hosts and keys are ignored.
- Workers cannot run Python, PyTorch or Ollama, so the engine stays an externally
  hosted service.
- Persistence writes are accepted only from the verified engine ingestion callback;
  unpublished records never reach public readers.

See [`AGENTS.md`](AGENTS.md) for the project rules and
[`engine/ARCHITECTURE.md`](engine/ARCHITECTURE.md) for the engine internals.

## Repository layout

```
src/            Lovable web app (routes, components/kairos, server proxy)
supabase/       Lovable-managed database migrations  (do not edit by hand)
engine/         Python FastAPI scientific engine
  kairos/       engine package (agents, core, api.py, rl, validation)
  tests/        engine tests (incl. API contract tests)
  docs/         engine docs, incl. backend_review.md
  Dockerfile, fly.toml, DEPLOY.md, pyproject.toml, .env.example
```

## Web app

Requires Node.js and bun (or npm).

```sh
bun install
bun run dev      # local development
bun run test     # vitest
bun run lint
bun run build
```

The root `.env` is managed by Lovable and holds only publishable client keys.
Do not add secrets to it; engine credentials live in Lovable's encrypted Secrets.

## Engine

```sh
cd engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,nowcast,news,dashboard]"   # torch: see the Dockerfile
cp .env.example .env         # local only; never committed
python run_api.py            # serves the REST API on :8000
python -m pytest tests
```

Engine changes are limited to operational ones (logging, timeouts, tests, docs) that
leave endpoints, schemas and numerical results unchanged. The review, its findings and
the deploy/rollback steps are in [`engine/docs/backend_review.md`](engine/docs/backend_review.md);
deployment steps are in [`engine/DEPLOY.md`](engine/DEPLOY.md). The owner deploys Cloud
Run revisions after approval.

Runtime state (`outputs/`: trained models, twin vintages, news and FDI caches) is
generated per machine and gitignored.

## Disclaimer

Decision-support analysis, not investment advice. Outputs are model estimates with
quantified uncertainty; the human makes the decision.

Licence: see [`engine/LICENSE`](engine/LICENSE).
