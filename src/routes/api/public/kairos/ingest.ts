import { createFileRoute } from "@tanstack/react-router";
import { ingestSchema, snapshotSchema, alertSchema } from "@/lib/kairos/contracts";
import type { Json } from "@/integrations/supabase/types";

async function matchesSecret(actual: string, expected: string) {
  const encoder = new TextEncoder();
  const [a, b] = await Promise.all([crypto.subtle.digest("SHA-256", encoder.encode(actual)), crypto.subtle.digest("SHA-256", encoder.encode(expected))]);
  const aa = new Uint8Array(a), bb = new Uint8Array(b);
  let mismatch = 0;
  for (let i = 0; i < aa.length; i++) mismatch |= (aa[i] ?? 0) ^ (bb[i] ?? 0);
  return mismatch === 0;
}

export const Route = createFileRoute("/api/public/kairos/ingest")({
  staticData: { sitemap: false },
  server: { handlers: { POST: async ({ request }) => {
    const expected = process.env['KAIROS_INGEST_SECRET'];
    const actual = request.headers.get("Authorization")?.replace(/^Bearer /, "");
    if (!expected || !actual || !(await matchesSecret(actual, expected))) return Response.json({ detail: "Unauthorized engine." }, { status: 401 });
    const text = await request.text();
    if (text.length > 2000000) return Response.json({ detail: "Payload too large." }, { status: 413 });
    let parsed: unknown;
    try { parsed = JSON.parse(text); } catch { return Response.json({ detail: "Invalid JSON." }, { status: 400 }); }
    const result = ingestSchema.safeParse(parsed);
    if (!result.success) return Response.json({ detail: "Invalid engine payload." }, { status: 422 });
    const data = result.data;
    const { supabaseAdmin: db } = await import("@/integrations/supabase/client.server");
    const failures: unknown[] = [];
    if (data.kind === "twin") {
      const snapshot = snapshotSchema.safeParse(data.snapshot);
      if (!snapshot.success) return Response.json({ detail: "Invalid snapshot." }, { status: 422 });
      const s = snapshot.data;
      const history = data.history;
      if (history['quarter'] !== s.quarter || history['snapshot_id'] !== s.snapshot_id || history['vintage'] !== s.vintage) return Response.json({ detail: "Vintage does not match snapshot." }, { status: 422 });
      const vintage = await db.from("twin_vintages").upsert({ sector: s.sector, quarter: s.quarter, vintage: s.vintage, snapshot_id: s.snapshot_id, payload: history as NonNullable<Json>, snapshot: data.snapshot as NonNullable<Json>, is_public: data.is_public });
      failures.push(vintage.error);
      const latest = await db.from("twin_vintages").select("snapshot,snapshot_id,vintage,is_public").eq("sector", s.sector).eq("quarter", s.quarter).order("vintage", { ascending: false }).limit(1).maybeSingle();
      failures.push(latest.error);
      if (latest.data) {
        const saved = await db.from("twin_snapshots").upsert({ sector: s.sector, quarter: s.quarter, vintage: latest.data.vintage, snapshot_id: latest.data.snapshot_id, payload: latest.data.snapshot, is_public: latest.data.is_public });
        failures.push(saved.error);
      }
    } else if (data.kind === "alert") {
      const alert = alertSchema.safeParse(data.alert);
      if (!alert.success) return Response.json({ detail: "Invalid alert." }, { status: 422 });
      const saved = await db.from("twin_alerts").upsert({ sector: alert.data.sector, quarter: alert.data.quarter, ts: alert.data.ts, payload: data.alert as NonNullable<Json>, is_public: data.is_public });
      failures.push(saved.error);
    } else if (data.kind === "news") {
      if (data.records.some(r => typeof r['id'] !== "string" || !r['id'])) return Response.json({ detail: "News records need an original ID." }, { status: 422 });
      if (data.records.length) {
        const saved = await db.from("news_articles").upsert(data.records.map(r => ({ id: String(r['id']), payload: r as NonNullable<Json> })));
        failures.push(saved.error);
      }
    } else {
      const saved = await db.from("news_refresh_states").upsert({ id: "latest", payload: data.state as NonNullable<Json>, is_public: data.is_public });
      failures.push(saved.error);
    }
    if (failures.some(Boolean)) return Response.json({ detail: "Cloud could not save this engine publication." }, { status: 503 });
    return Response.json({ saved: true });
  } } },
});
