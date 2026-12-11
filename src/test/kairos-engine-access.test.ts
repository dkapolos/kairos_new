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
