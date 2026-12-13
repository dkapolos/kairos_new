import { createClient } from "@supabase/supabase-js";
import type { Database } from "@/integrations/supabase/types";
import { enginePathSchema, sectorSchema, quarterSchema } from "./contracts";

function publicClient() {
  return createClient<Database>(import.meta.env['VITE_SUPABASE_URL'], import.meta.env['VITE_SUPABASE_PUBLISHABLE_KEY'], {
    auth: { persistSession: false, autoRefreshToken: false },
    global: { fetch: (input, init) => {
      const headers = new Headers(init?.headers);
      headers.delete("Authorization");
      headers.set("apikey", import.meta.env['VITE_SUPABASE_PUBLISHABLE_KEY']);
      return fetch(input, { ...init, headers });
    } },
  });
}

async function hmacHex(key: string, message: string): Promise<string> {
  const k = await crypto.subtle.importKey("raw", new TextEncoder().encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", k, new TextEncoder().encode(message));
  return Array.from(new Uint8Array(sig), (b) => b.toString(16).padStart(2, "0")).join("");
}

// The engine's rate limits are per caller. Every visitor reaches it through this one
// server, so identify the visitor here: a keyed, pseudonymous id derived from the
// platform-supplied client address (never a browser-supplied header), signed so the
// engine can tell it came from this proxy and not from a client with the shared key.
async function callerHeaders(request: Request): Promise<Record<string, string>> {
  const signingKey = process.env['KAIROS_PROXY_SIGNING_KEY'];
  const address = request.headers.get("cf-connecting-ip");
  if (!signingKey || !address) return {};
  const id = (await hmacHex(signingKey, `caller:${address}`)).slice(0, 32);
  const ts = String(Math.floor(Date.now() / 1000));
  return { "X-Kairos-Caller": id, "X-Kairos-Caller-Ts": ts, "X-Kairos-Caller-Sig": await hmacHex(signingKey, `${id}.${ts}`) };
}

export async function proxyEngine(request: Request, path: string): Promise<Response> {
  if (!enginePathSchema.safeParse(path).success) return Response.json({ detail: "Unknown Kairos endpoint." }, { status: 404 });
  const url = new URL(request.url);
  // Discovered from the supplied production website and verified via /health,
  // /models and /sectors. A host override remains server-controlled.
  const upstream = process.env['KAIROS_ENGINE_URL'] ?? "https://kairos-api-98705497093.europe-west1.run.app";
  // Cloud is authoritative for stored snapshots. Legacy engine records must be explicitly imported.
  if (request.method === "GET" && ["twin", "twin/history", "twin/alerts", "news/status"].includes(path)) {
    const db = publicClient();
    if (path === "news/status") {
      const { data, error } = await db.from("news_refresh_states").select("payload").eq("id", "latest").maybeSingle();
      if (error) return Response.json({ detail: "Unable to read saved news status." }, { status: 503 });
      return Response.json(data?.payload ?? { last_refresh: null });
    }
    const sector = sectorSchema.safeParse(url.searchParams.get("sector") ?? "M");
    const quarter = url.searchParams.get("quarter");
    if (!sector.success || (quarter && !quarterSchema.safeParse(quarter).success)) return Response.json({ detail: "Invalid sector or reference quarter." }, { status: 422 });
    if (path === "twin") {
      let query = db.from("twin_snapshots").select("payload").eq("sector", sector.data).order("vintage", { ascending: false }).limit(1);
      if (quarter) query = query.eq("quarter", quarter);
      const { data, error } = await query.maybeSingle();
      if (error) return Response.json({ detail: "Unable to read the saved twin." }, { status: 503 });
      if (data) return Response.json(data.payload);
      return Response.json({ detail: "No twin has been saved in Lovable Cloud for this sector yet." }, { status: 404 });
    }
    if (path === "twin/history") {
      const { data, error } = await db.from("twin_vintages").select("payload").eq("sector", sector.data).order("vintage").limit(1000);
      if (error) return Response.json({ detail: "Unable to read saved vintages." }, { status: 503 });
      return Response.json({ sector: sector.data, vintages: data.map(row => row.payload) });
    }
    const rawLimit = url.searchParams.get("limit");
    const limit = rawLimit ? Number(rawLimit) : 1000;
    if (!Number.isInteger(limit) || limit < 1 || limit > 1000) return Response.json({ detail: "Alert limit must be between 1 and 1000." }, { status: 422 });
    const { data, error } = await db.from("twin_alerts").select("payload").eq("sector", sector.data).order("ts", { ascending: false }).limit(limit);
    if (error) return Response.json({ detail: "Unable to read saved alerts." }, { status: 503 });
    return Response.json({ sector: sector.data, alerts: data.map(row => row.payload).reverse() });
  }
  if (!upstream) return Response.json({ detail: "The Kairos analysis engine is not connected yet. Live analysis and sync require the hosted Python engine." }, { status: 503 });
  const base = new URL(upstream);
  if (base.protocol !== "https:" || base.username || base.password) return Response.json({ detail: "Kairos needs a valid HTTPS engine address." }, { status: 503 });
  if (request.method !== "GET") {
    const origin = request.headers.get("origin");
    if (origin !== url.origin) return Response.json({ detail: "Cross-site engine requests are not allowed." }, { status: 403 });
    if (Number(request.headers.get("content-length") ?? 0) > 1000000) return Response.json({ detail: "Request is too large." }, { status: 413 });
  }
  // The owner explicitly permits everyone with app access to use analysis.
  // Keep the shared engine credential server-side; never return it to clients.
  const headers = new Headers({ "Content-Type": "application/json", "ngrok-skip-browser-warning": "1" });
  const engineKey = process.env['KAIROS_API_KEY'];
  if (engineKey) headers.set("X-API-Key", engineKey);
  for (const [name, value] of Object.entries(await callerHeaders(request))) headers.set(name, value);
  if (!engineKey && (request.method !== "GET" || path.startsWith("jobs/"))) {
    return Response.json({ detail: "Kairos analysis is waiting for the app owner to connect the engine key securely." }, { status: 503 });
  }
  try {
    const target = new URL(`${base.href.replace(/\/$/, "")}/${path}${url.search}`);
    const body = request.method === "GET" ? undefined : await request.text();
    if (body && body.length > 1000000) return Response.json({ detail: "Request is too large." }, { status: 413 });
    const response = await fetch(target, { method: request.method, headers, ...(body !== undefined ? { body } : {}), signal: AbortSignal.timeout(120000), redirect: "manual" });
    // The published runtime rejects redirect: "error", so refuse redirects by hand:
    // the engine credential must never follow one to another host.
    if (response.status >= 300 && response.status < 400) return Response.json({ detail: "The Kairos engine address redirected. No analysis result is available." }, { status: 502 });
    return new Response(response.body, { status: response.status, headers: { "Content-Type": response.headers.get("Content-Type") ?? "application/json", "Cache-Control": "no-store" } });
  } catch (error) {
    console.error("Kairos engine request failed", path, error instanceof Error ? `${error.name}: ${error.message}` : "unknown error");
    return Response.json({ detail: "The Kairos engine could not be reached. No analysis result is available." }, { status: 502 });
  }
}
