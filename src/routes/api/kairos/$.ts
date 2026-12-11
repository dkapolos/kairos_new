import { createFileRoute } from "@tanstack/react-router";

export const Route = createFileRoute("/api/kairos/$")({
  staticData: { sitemap: false },
  server: { handlers: {
    GET: async ({ request, params }) => { const { proxyEngine } = await import("@/lib/kairos/engine.server"); return proxyEngine(request, params._splat ?? ""); },
    POST: async ({ request, params }) => { const { proxyEngine } = await import("@/lib/kairos/engine.server"); return proxyEngine(request, params._splat ?? ""); },
  } },
});
