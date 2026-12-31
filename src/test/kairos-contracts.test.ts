import { describe, expect, it } from "vitest";
import { enginePathSchema, snapshotSchema, sectorSchema, quarterSchema } from "@/lib/kairos/contracts";
import { currentQuarter } from "@/components/kairos/config";
import { chartCaption, columnLabel } from "@/components/kairos/labels";

describe("Preserved Kairos contracts", () => {
  it("keeps all 19 original NACE sectors", () => {
    for (const code of "ABCDEFGHIJKLMNOPQRS") expect(sectorSchema.safeParse(code).success).toBe(true);
    expect(sectorSchema.safeParse("T").success).toBe(false);
  });
  it("uses the actual current quarter rather than a fixed vintage", () => {
    expect(currentQuarter(new Date(2026, 11, 11))).toBe("2026Q4");
    expect(currentQuarter(new Date(2027, 0, 1))).toBe("2027Q1");
  });
  it("preserves the original quarterly reference format", () => {
    expect(quarterSchema.safeParse("2021Q2").success).toBe(true);
    expect(quarterSchema.safeParse("2021Q5").success).toBe(false);
  });
  it("allows source scientific endpoints but cannot proxy arbitrary paths", () => {
    expect(enginePathSchema.safeParse("twin/simulate/batch").success).toBe(true);
    expect(enginePathSchema.safeParse("ask/async").success).toBe(true);
    expect(enginePathSchema.safeParse("jobs/job_123").success).toBe(true);
    expect(enginePathSchema.safeParse("../admin").success).toBe(false);
    expect(enginePathSchema.safeParse("https://example.com").success).toBe(false);
  });
  it("requires the source snapshot identity and dated vintage", () => {
    const snapshot = { sector: "M", quarter: "2026Q4", snapshot_id: "original-hash", vintage: "2026-12-11T11:18:00+00:00" };
    expect(snapshotSchema.safeParse(snapshot).success).toBe(true);
    expect(snapshotSchema.safeParse({ ...snapshot, snapshot_id: "" }).success).toBe(false);
  });
  it("names the columns of real investment in Greek and not in English", () => {
    const pair = "sector name pair growth_correlation fe_loglog_elasticity fe_within_r2 n_obs n_loglog";
    const trend = "n_countries years investment_trend measure_trend n_countries_trend";
    const alone = "country lowest lowest_trend highest highest_trend";
    for (const c of `${pair} ${trend} ${alone}`.split(" ")) {
      expect(columnLabel(c, "el")).not.toBe(c);
      expect(columnLabel(c, "en")).toBe(c);
    }
    const caption = chartCaption("investment_trend", "country", "el");
    expect(caption.name).toBe("Ρυθμός πραγματικών επενδύσεων");
    expect(caption.by).toBe("ανά χώρα");
  });
});
