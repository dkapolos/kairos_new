import { createClient } from "@supabase/supabase-js";
import { describe, expect, it } from "vitest";
import type { Database } from "@/integrations/supabase/types";

// Run only with temporary fixtures prepared for a database-access check.
// Ordinary local test runs do not depend on a connected database.
describe.skipIf(process.env['KAIROS_RLS_INTEGRATION'] !== "1")("published economic record access", () => {
  const marker = "__kairos_security_check_20261211";
  const tables = ["news_refresh_states", "twin_alerts", "twin_vintages", "twin_snapshots"] as const;

  it.each(tables)("hides private records and exposes published records in %s", async (table) => {
    const key = import.meta.env['VITE_SUPABASE_PUBLISHABLE_KEY'];
    const db = createClient<Database>(import.meta.env['VITE_SUPABASE_URL'], key, {
      auth: { persistSession: false, autoRefreshToken: false, storageKey: `kairos-security-${table}` },
      global: { fetch: (input, init) => {
        const headers = new Headers(init?.headers);
        headers.delete("Authorization");
        headers.set("apikey", key);
        return fetch(input, { ...init, headers });
      } },
    });
    const { data, error } = table === "news_refresh_states"
      ? await db.from(table).select("payload,is_public").in("id", [marker + "_private", marker + "_public"])
      : await db.from(table).select("payload,is_public").eq("sector", marker);
    expect(error).toBeNull();
    expect(data).toEqual([{ payload: { security_test: "published" }, is_public: true }]);
  });
});