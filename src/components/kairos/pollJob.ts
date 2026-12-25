// Reads a background job until it finishes. The job runs in the service, not in this page, so a read that fails for a
// moment says nothing about the job: while the only instance is busy, Cloud Run answers 429 ("Rate exceeded.") or 503 and
// the analysis goes on. Such a read is repeated, more slowly each time, and only a long unbroken run of them gives up.
export const TRANSIENT_STATUS: ReadonlySet<number> = new Set([408, 425, 429, 502, 503, 504]);

type Job = { status: string; result?: unknown; error?: string | null; progress?: unknown };

export interface PollOptions {
  /** GET the job; rejects only when the request itself failed */
  read: () => Promise<Response>;
  onProgress: (progress: unknown) => void;
  /** false once nobody is looking at the page any more */
  alive: () => boolean;
  pollMs: number;
  maxWaitMs?: number;
  giveUpMs?: number;
  sleep?: (ms: number) => Promise<void>;
}

const pause = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

async function message(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
  } catch {
    /* not JSON: the generic message below */
  }
  return `Server responded ${res.status}`;
}

export async function pollJob({
  read,
  onProgress,
  alive,
  pollMs,
  maxWaitMs = 15_000,
  giveUpMs = 180_000,
  sleep = pause,
}: PollOptions): Promise<unknown> {
  let wait = pollMs;
  let failingFor = 0; // ms waited since the last successful read
  while (alive()) {
    let res: Response | null = null;
    try {
      res = await read();
    } catch (e) {
      if (failingFor >= giveUpMs) throw e;
    }
    if (res?.ok) {
      const job = (await res.json()) as Job;
      if (job.status === "done") return job.result;
      if (job.status === "error") throw new Error(job.error || "job failed");
      onProgress(job.progress ?? null);
      wait = pollMs;
      failingFor = 0;
    } else {
      if (res && (!TRANSIENT_STATUS.has(res.status) || failingFor >= giveUpMs))
        throw new Error(await message(res));
      wait = Math.min(maxWaitMs, wait * 2);
      failingFor += wait;
    }
    await sleep(wait);
  }
  throw new Error("cancelled");
}
