import { afterEach, describe, expect, it, vi } from "vitest";
import { proxyEngine } from "@/lib/kairos/engine.server";

afterEach(() => { vi.unstubAllEnvs(); vi.unstubAllGlobals(); });

describe("Kairos app-access analysis", () => {
  it("allows an app visitor without sign-in and keeps the engine key on the server", async () => {
    vi.stubEnv("KAIROS_API_KEY", "test-engine-key");
    const remote = vi.fn().mockResolvedValue(Response.json({ job_id: "test-job" }, { status: 202 }));
    vi.stubGlobal("fetch", remote);
    const response = await proxyEngine(new Request("https://kairos.test/api/kairos/ask/async", {
      method: "POST", headers: { origin: "https://kairos.test", "X-API-Key": "untrusted-browser-key" },
      body: JSON.stringify({ question: "Which economic sources do you use?" }),
    }), "ask/async");
    expect(response.status).toBe(202);
    const init = remote.mock.calls[0]?.[1] as RequestInit | undefined;
    expect(new Headers(init?.headers).get("X-API-Key")).toBe("test-engine-key");
    expect(response.headers.get("X-API-Key")).toBeNull();
    expect(await response.json()).toEqual({ job_id: "test-job" });
  });
  it("does not give the shared engine credential to a cross-site analysis request", async () => {
    vi.stubEnv("KAIROS_API_KEY", "test-engine-key");
    const remote = vi.fn();
    vi.stubGlobal("fetch", remote);
    const response = await proxyEngine(new Request("https://kairos.test/api/kairos/ask/async", {
      method: "POST", headers: { origin: "https://other.test" }, body: "{}",
    }), "ask/async");
    expect(response.status).toBe(403);
    expect(remote).not.toHaveBeenCalled();
  });
});
describe("Kairos engine connection on the published runtime", () => {
  it("only uses fetch redirect modes the published runtime supports", async () => {
    const remote = vi.fn().mockResolvedValue(Response.json({ status: "ok" }));
    vi.stubGlobal("fetch", remote);
    const response = await proxyEngine(new Request("https://kairos.test/api/kairos/health"), "health");
    expect(response.status).toBe(200);
    const init = remote.mock.calls[0]?.[1] as RequestInit | undefined;
    expect(["follow", "manual"]).toContain(init?.redirect);
  });
  it("refuses to pass an engine redirect on to the visitor", async () => {
    vi.stubEnv("KAIROS_API_KEY", "test-engine-key");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 302, headers: { Location: "https://other.test/" } })));
    const response = await proxyEngine(new Request("https://kairos.test/api/kairos/health"), "health");
    expect(response.status).toBe(502);
    expect(response.headers.get("Location")).toBeNull();
  });
});

describe("Kairos per-visitor rate-limit identity", () => {
  const ask = (headers: Record<string, string>) => new Request("https://kairos.test/api/kairos/ask/async", {
    method: "POST", headers: { origin: "https://kairos.test", ...headers }, body: JSON.stringify({ question: "Hello there" }),
  });
  const forwarded = async (headers: Record<string, string>) => {
    const remote = vi.fn().mockResolvedValue(Response.json({ job_id: "j" }, { status: 202 }));
    vi.stubGlobal("fetch", remote);
    await proxyEngine(ask(headers), "ask/async");
    return new Headers((remote.mock.calls[0]?.[1] as RequestInit).headers);
  };
  it("signs a pseudonymous per-visitor id from the platform-supplied address", async () => {
    vi.stubEnv("KAIROS_API_KEY", "k"); vi.stubEnv("KAIROS_PROXY_SIGNING_KEY", "signing-secret");
    const a = await forwarded({ "cf-connecting-ip": "203.0.113.7" });
    const b = await forwarded({ "cf-connecting-ip": "203.0.113.8" });
    const again = await forwarded({ "cf-connecting-ip": "203.0.113.7" });
    expect(a.get("X-Kairos-Caller")).toMatch(/^[0-9a-f]{32}$/);
    expect(a.get("X-Kairos-Caller")).not.toBe(b.get("X-Kairos-Caller"));
    expect(a.get("X-Kairos-Caller")).toBe(again.get("X-Kairos-Caller"));
    expect(a.get("X-Kairos-Caller")).not.toContain("203.0.113");
    expect(a.get("X-Kairos-Caller-Sig")).toMatch(/^[0-9a-f]{64}$/);
  });
  it("ignores caller headers supplied by the browser", async () => {
    vi.stubEnv("KAIROS_API_KEY", "k"); vi.stubEnv("KAIROS_PROXY_SIGNING_KEY", "signing-secret");
    const h = await forwarded({ "cf-connecting-ip": "203.0.113.7", "X-Kairos-Caller": "forged", "X-Kairos-Caller-Sig": "forged" });
    expect(h.get("X-Kairos-Caller")).not.toBe("forged");
    expect(h.get("X-Kairos-Caller-Sig")).not.toBe("forged");
  });
  it("sends no caller identity when no signing key is configured", async () => {
    vi.stubEnv("KAIROS_API_KEY", "k");
    const h = await forwarded({ "cf-connecting-ip": "203.0.113.7" });
    expect(h.get("X-Kairos-Caller")).toBeNull();
  });
});

describe("Kairos discussion-only follow-up through the proxy", () => {
  it("forwards the follow-up and session verbatim to /ask/async and returns the inline discussion unchanged", async () => {
    vi.stubEnv("KAIROS_API_KEY", "test-engine-key");
    const followup = "Do not rerun the analysis. Using only the structured results above, write the deeper discussion and three testable hypotheses.";
    const session = { resilience_results: { status: "complete", sectors: [{ sector: "M", r2: 0.364 }] } };
    const inline = { job_id: null, status: "done", inline: true, result: { skill_id: "resilience_discussion", text: "Discussion of the existing resilience results" } };
    const remote = vi.fn().mockResolvedValue(Response.json(inline, { status: 200 }));
    vi.stubGlobal("fetch", remote);
    const response = await proxyEngine(new Request("https://kairos.test/api/kairos/ask/async", {
      method: "POST", headers: { origin: "https://kairos.test" },
      body: JSON.stringify({ question: followup, quarter: "2022Q1", live: false, session }),
    }), "ask/async");
    expect(response.status).toBe(200);
    expect(String(remote.mock.calls[0]?.[0])).toMatch(/\/ask\/async$/);
    expect(JSON.parse(String((remote.mock.calls[0]?.[1] as RequestInit).body))).toEqual({ question: followup, quarter: "2022Q1", live: false, session });
    expect(await response.json()).toEqual(inline);
  });
});
