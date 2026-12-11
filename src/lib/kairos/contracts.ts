import { z } from "zod";

export const sectorSchema = z.string().regex(/^[A-S]$/);
export const quarterSchema = z.string().regex(/^\d{4}Q[1-4]$/);
export const enginePathSchema = z.string().regex(/^(health|sectors|models|twin(?:\/(sync|history|diff|simulate(?:\/batch)?|alerts|portfolio|calibration))?|news\/(status|refresh|fetch)|ask(?:\/async)?|jobs\/[A-Za-z0-9_-]{1,100})$/);
const object = z.record(z.string(), z.unknown());
export const ingestSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("twin"), snapshot: object, history: object, is_public: z.boolean().default(true) }),
  z.object({ kind: z.literal("alert"), alert: object, is_public: z.boolean().default(true) }),
  z.object({ kind: z.literal("news"), records: z.array(object).max(500) }),
  z.object({ kind: z.literal("news_state"), state: object, is_public: z.boolean().default(true) }),
]);
export const snapshotSchema = z.object({ sector: sectorSchema, quarter: quarterSchema, snapshot_id: z.string().min(1).max(128), vintage: z.string().datetime({ offset: true }) }).passthrough();
export const alertSchema = z.object({ sector: sectorSchema, quarter: quarterSchema, ts: z.string().datetime({ offset: true }) }).passthrough();
