import { QueryClient } from "@tanstack/react-query";
import { createRouter } from "@tanstack/react-router";
import { describe, expect, it } from "vitest";
import { routeTree } from "@/routeTree.gen";
import { sitemapStaticPaths, sitemapXML } from "@/lib/sitemap";

describe("Kairos sitemap", () => {
  it("includes both public pages and excludes APIs and the sitemap endpoint", () => {
    const router = createRouter({ routeTree, context: { queryClient: new QueryClient() } });
    expect(sitemapStaticPaths(router)).toEqual(["/", "/twin"]);
  });

  it("uses the public domain without fabricated modification dates", () => {
    const xml = sitemapXML("https://kairosdecisions.life", [{ path: "/" }, { path: "/twin" }]);
    expect(xml).toContain("<loc>https://kairosdecisions.life/</loc>");
    expect(xml).toContain("<loc>https://kairosdecisions.life/twin</loc>");
    expect(xml).not.toContain("<lastmod>");
  });

  it("rejects paths outside the site", () => {
    expect(() => sitemapXML("https://kairosdecisions.life", [{ path: "//other.example/" }])).toThrow("Invalid sitemap path");
  });
});