import { createFileRoute } from "@tanstack/react-router";

export const Route = createFileRoute("/twin")({
  staticData: { sitemap: true },
  head: () => ({ meta: [
    { title: "Digital Twin — KAIROS" },
    { name: "description", content: "Inspect Kairos sector snapshots, country crisis probabilities, vintage comparisons and counterfactual Monte Carlo scenarios." },
    { property: "og:title", content: "Digital Twin — KAIROS" },
    { property: "og:description", content: "Explore the dated state of an EU sector network, its provenance, uncertainty and what-if scenarios." },
    { property: "og:type", content: "website" },
    { name: "twitter:card", content: "summary_large_image" },
  ] }),
  component: () => null,
});