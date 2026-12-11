import { createFileRoute } from "@tanstack/react-router";

// The home route ships no og:image, so serve-time hosting can inject the
// project's social preview (explicit og:image or latest screenshot).
export const Route = createFileRoute("/")({
  staticData: { sitemap: true },
  head: () => ({ meta: [
    { title: "KAIROS — EU Strategic Foresight" },
    { name: "description", content: "Ask Kairos about EU sectors and countries, economic forecasts, crisis risk, resilience and strategic investment." },
    { property: "og:title", content: "KAIROS — EU Strategic Foresight" },
    { property: "og:description", content: "Economic decision support with quantified uncertainty for European sectors and countries." },
    { property: "og:type", content: "website" },
    { name: "twitter:card", content: "summary_large_image" },
  ] }),
  component: Index,
});

// IMPORTANT: Replace this placeholder. See ./README.md for routing conventions.
function Index() {
  return null;
}
