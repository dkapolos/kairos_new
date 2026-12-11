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