import { describe, expect, it, vi } from "vitest";

import { pollJob, type PollOptions } from "@/components/kairos/pollJob";

const job = (body: object) => new Response(JSON.stringify(body), { status: 200 });
const busy = (status = 429) => new Response("Rate exceeded.", { status });

function run(answers: (Response | Error)[], extra: Partial<PollOptions> = {}) {
  const slept: number[] = [];
  const read = vi.fn(async () => {
    const a = (answers.length > 1 ? answers.shift() : answers[0]) as Response | Error;
    if (a instanceof Error) throw a;
    return a.clone();
  });
  const onProgress = vi.fn();
  const done = pollJob({
    read,
    onProgress,
    alive: () => true,
    pollMs: 1500,
    sleep: async (ms) => void slept.push(ms),
    ...extra,
  });
  return { done, read, onProgress, slept };
}

describe("reading a job that runs in the service", () => {
  it("returns the result and reports progress", async () => {
    const r = run([
      job({ status: "running", progress: { step: 1 } }),
      job({ status: "done", result: { text: "ok" } }),
    ]);
    await expect(r.done).resolves.toEqual({ text: "ok" });
    expect(r.onProgress).toHaveBeenCalledWith({ step: 1 });
    expect(r.slept).toEqual([1500]);
  });

  it("keeps reading while the service is busy, more slowly each time", async () => {
    const r = run([
      busy(),
      busy(503),
      new TypeError("network"),
      job({ status: "running" }),
      job({ status: "done", result: 1 }),
    ]);
    await expect(r.done).resolves.toBe(1);
    expect(r.slept).toEqual([3000, 6000, 12000, 1500]);
  });

  it("gives up after a long unbroken failure, with what the service said", async () => {
    const r = run([busy()]);
    await expect(r.done).rejects.toThrow("Server responded 429");
    expect(r.slept.reduce((a, b) => a + b, 0)).toBeGreaterThanOrEqual(180_000);
    expect(Math.max(...r.slept)).toBe(15_000);
  });

  it("does not repeat a refusal or a failed job", async () => {
    const gone = run([new Response(JSON.stringify({ detail: "unknown job" }), { status: 404 })]);
    await expect(gone.done).rejects.toThrow("unknown job");
    expect(gone.read).toHaveBeenCalledTimes(1);
    const failed = run([job({ status: "error", error: "no data" })]);
    await expect(failed.done).rejects.toThrow("no data");
  });

  it("stops when the page is closed", async () => {
    let open = true;
    const r = run([job({ status: "running" })], {
      alive: () => open,
      sleep: async () => {
        open = false;
      },
    });
    await expect(r.done).rejects.toThrow("cancelled");
    expect(r.read).toHaveBeenCalledTimes(1);
  });
});
