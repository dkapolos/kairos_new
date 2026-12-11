<!-- LOVABLE:BEGIN -->
> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `get_connector_setup_url` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.
<!-- LOVABLE:END -->

## Kairos architecture
- Derive sitemap URLs from required route-level sitemap decisions, excluding APIs and non-page routes; omit lastmod without authoritative page timestamps so discovery stays accurate as routes change.
- Keep the original React workspace mounted in the root layout and use TanStack content routes for Chat and Digital twin, so conversation state survives navigation.
- Keep migrated interface styling and palette in the global semantic design system, so both source screens retain their shared theme.
- Preserve the Python scientific engine under `engine/` as externally hosted source; Workers cannot execute Python, PyTorch, or local Ollama processes.
- Limit `engine/` edits to operational changes (logging, timeouts, tests, docs) that leave endpoints, schemas and numerical results unchanged, and never deploy it; the owner deploys Cloud Run revisions after approval. Findings and deploy/rollback steps live in `engine/docs/backend_review.md`.
- Route first-party engine requests through a fixed server-side upstream URL, never a browser-provided host, so private API keys stay server-side and SSR remains safe.
- Inject engine credentials only inside the server proxy from encrypted project secrets and ignore browser-supplied keys, so the application can authorize use without disclosing credentials.
- Only accept Cloud persistence writes from the verified engine ingestion callback; snapshot reads keep the original public economic-data boundary.
- Gate economic persistence reads on explicit publication status, default database inserts to private, and propagate trusted ingestion visibility to snapshots; unpublished records must never reach public readers.
- In server code use only fetch options the published Workers runtime supports (`redirect` is "follow" or "manual", never "error"); unsupported options throw only after publishing, so the preview hides the failure.
- Keep Kairos redesign work presentational: restyle through the global design tokens and markup in `src/components/kairos/`, leaving requests, polling, session and routing logic untouched, so analysis behaviour stays identical.
- Share Kairos icons through `src/components/kairos/Icon.jsx` and chart styling through the constants in `TwinView.jsx`, and lay out engine answer text without dropping words, so both views stay consistent and analysis content is never altered.
