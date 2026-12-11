import { describe, expect, it } from "vitest";
import { ingestSchema } from "@/lib/kairos/contracts";

describe("verified engine publication", () => {
  const publications = [
    { kind: "twin", snapshot: {}, history: {} },
    { kind: "alert", alert: {} },
    { kind: "news_state", state: {} },
  ];

  it.each(publications)("preserves unpublished $kind records", (publication) => {
    const parsed = ingestSchema.parse({ ...publication, is_public: false });
    expect("is_public" in parsed && parsed.is_public).toBe(false);
  });

  it.each(publications)("preserves existing engine publication for $kind", (publication) => {
    const parsed = ingestSchema.parse(publication);
    expect("is_public" in parsed && parsed.is_public).toBe(true);
  });

  it.each(publications)("rejects non-boolean $kind visibility", (publication) => {
    expect(ingestSchema.safeParse({ ...publication, is_public: "false" }).success).toBe(false);
  });
});