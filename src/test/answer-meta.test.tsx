import { render, screen, within, fireEvent, waitFor, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  CoveragePanel,
  ProvenanceRows,
  RunLine,
  type Coverage,
  type Provenance,
} from "@/components/kairos/AnswerMeta";
import KairosApp from "@/components/kairos/App.jsx";

vi.mock("@tanstack/react-router", () => ({
  useNavigate: () => () => {},
  useRouterState: () => "/",
}));

const partial: Coverage = {
  coverage_status: "partial",
  language: "el",
  components: [
    {
      workflow: "resilience_all",
      label: "θεσμική ανθεκτικότητα ανά κλάδο",
      sectors: ["C10-C12", "R-S", "M", "F"],
      status: "completed",
    },
    {
      workflow: "showcase",
      label: "επίδειξη πλαισίου σε έναν κλάδο",
      sectors: [],
      status: "failed",
    },
  ],
  not_executed: [
    {
      workflow: "hc3_standard_errors",
      label: "τυπικά σφάλματα HC3",
      reason: "εκτός των λειτουργιών της τρέχουσας εφαρμογής",
      kind: "unsupported",
    },
    { workflow: "news", label: "ειδήσεις", reason: "γράφει στο κοινό αρχείο", kind: "skipped" },
  ],
  analyzed_sectors: ["C10-C12", "R-S", "M", "F"],
  missing_sectors: ["N"],
  excluded_sectors: ["K"],
  assumed_sectors: ["M"],
  unapplied_scenario_inputs: [
    {
      label: "κόστος ενέργειας +10%",
      reason: "Καμία διαθέσιμη ροή δεν δέχεται αυτή την παράμετρο.",
    },
  ],
  meaning: "Η κάλυψη δείχνει τι εκτελέστηκε, όχι αν ένα αποτέλεσμα είναι επιστημονικά επικυρωμένο.",
};
const run: Provenance = {
  job_id: "3f1c9a7e5b2d4c60",
  request_id: "b6852339052e4ee3",
  request_id_origin: "server",
  service_revision: "kairos-api-00042-abc",
  code_commit: "b90550efee11409d1343a7b911ab4aa8a6325af3",
  code_commit_source: "image build",
  reference_quarter: "2026Q4",
  generated_at: "2026-12-25T02:43:31+00:00",
  forecast: {
    crisis_index: {
      value: 0.41,
      source_as_of: "2026-11-30",
      sources: ["EPU"],
      unavailable_sources: ["IMF_WEO"],
    },
    model: { name: "LSTM", weights_sha256: "0123456789abcdef" },
  },
  unavailable: {},
};

const row = (root: HTMLElement, name: string) =>
  within(root).getByText(name).parentElement as HTMLElement;

afterEach(cleanup);

describe("coverage panel", () => {
  it("shows what ran, what did not and why, the sectors, and the scenario inputs not applied", () => {
    render(<CoveragePanel coverage={partial} />);
    const box = screen.getByTestId("coverage") as HTMLDetailsElement;
    expect(box.open).toBe(true);
    expect(box.querySelector("summary")).toHaveTextContent("Κάλυψη: μερική");
    expect(row(box, "Εκτελέστηκαν")).toHaveTextContent("θεσμική ανθεκτικότητα ανά κλάδο");
    expect(row(box, "Εκτελέστηκαν")).toHaveTextContent(
      "επίδειξη πλαισίου σε έναν κλάδο (χωρίς αποτέλεσμα)",
    );
    expect(row(box, "Δεν εκτελέστηκαν")).toHaveTextContent(
      "τυπικά σφάλματα HC3 (δεν υποστηρίζεται): εκτός των λειτουργιών της τρέχουσας εφαρμογής",
    );
    expect(row(box, "Δεν εκτελέστηκαν")).toHaveTextContent(
      "ειδήσεις (δεν εκτελέστηκε): γράφει στο κοινό αρχείο",
    );
    expect(row(box, "Κλάδοι που αναλύθηκαν")).toHaveTextContent(
      "C10-C12, R-S, M (κλάδος αναφοράς, δεν ορίστηκε στην ερώτηση), F",
    );
    expect(row(box, "Κλάδοι που δεν αναλύθηκαν")).toHaveTextContent("N");
    expect(row(box, "Κλάδοι που εξαιρέθηκαν")).toHaveTextContent("K");
    expect(row(box, "Παράμετροι σεναρίου που δεν εφαρμόστηκαν")).toHaveTextContent(
      "κόστος ενέργειας +10%",
    );
    expect(box).toHaveTextContent("όχι αν ένα αποτέλεσμα είναι επιστημονικά επικυρωμένο");
  });

  it("stays closed and lists no gap when coverage is complete", () => {
    render(
      <CoveragePanel
        coverage={{
          coverage_status: "complete",
          language: "en",
          components: [
            { workflow: "user_game", label: "your own 2x2 game", sectors: [], status: "completed" },
          ],
        }}
      />,
    );
    const box = screen.getByTestId("coverage") as HTMLDetailsElement;
    expect(box.open).toBe(false);
    expect(box).toHaveTextContent("Coverage: complete");
    expect(within(box).queryByText("Did not run")).toBeNull();
    expect(row(box, "Sectors analysed")).toHaveTextContent("none");
  });

  it("renders nothing for an engine that does not send coverage, or while a question is being clarified", () => {
    const { container, rerender } = render(<CoveragePanel coverage={undefined} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<CoveragePanel coverage={{ ...partial, awaiting_clarification: true }} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("run identifiers", () => {
  it("shows the job, the revision and the time the backend recorded", () => {
    render(<RunLine provenance={run} />);
    expect(screen.getByTestId("run-line")).toHaveTextContent(
      "Job 3f1c9a7e5b2d4c60Revision kairos-api-00042-abc2026-12-25 02:43:31 UTC",
    );
  });

  it("falls back to the request ID and says when the revision is unknown", () => {
    render(<RunLine provenance={{ ...run, job_id: null, service_revision: null }} />);
    expect(screen.getByTestId("run-line")).toHaveTextContent(
      "Request b6852339052e4ee3Revision unknown",
    );
  });

  it("lists every identifier, with the engine's reason beside an unknown one", () => {
    const { container } = render(
      <dl>
        <ProvenanceRows
          provenance={{
            ...run,
            service_revision: null,
            request_id_origin: "client",
            unavailable: { service_revision: "not running on Cloud Run" },
          }}
        />
      </dl>,
    );
    expect(row(container, "Job ID")).toHaveTextContent("3f1c9a7e5b2d4c60");
    expect(row(container, "Request ID")).toHaveTextContent("b6852339052e4ee3 (set by the client)");
    expect(row(container, "Service revision")).toHaveTextContent(
      "unknown (not running on Cloud Run)",
    );
    expect(row(container, "Code commit")).toHaveTextContent(
      "b90550efee11409d1343a7b911ab4aa8a6325af3 (image build)",
    );
    expect(row(container, "Crisis index")).toHaveTextContent("0.41, data through 2026-11-30");
    expect(row(container, "Sources without an answer")).toHaveTextContent("IMF_WEO");
    expect(row(container, "Forecast model")).toHaveTextContent("LSTM, weights 0123456789abcdef");
  });
});

describe("chat", () => {
  let jobs: Record<string, unknown>;
  beforeEach(() => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
    Element.prototype.scrollTo = () => {};
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        const u = String(url);
        const body = u.endsWith("/ask/async")
          ? { job_id: run.job_id }
          : u.includes("/jobs/")
            ? jobs
            : u.endsWith("/sectors")
              ? [{ code: "M", name: "Professional services" }]
              : { models: ["stub"], default: "stub" };
        return { ok: true, status: 200, json: async () => body } as Response;
      }),
    );
  });
  afterEach(() => vi.unstubAllGlobals());

  const ask = async (q: string) => {
    render(<KairosApp />);
    const box = screen.getByRole("textbox");
    fireEvent.change(box, { target: { value: q } });
    fireEvent.keyDown(box, { key: "Enter" });
  };

  it("shows a partial answer with its warning, its coverage and the run that produced it", async () => {
    jobs = {
      status: "done",
      result: {
        skill_id: "multi_workflow",
        text: "Μερική κάλυψη.",
        routed_to: "plan",
        model: "stub",
        session: null,
        router_critic: {
          verdict: "partial",
          reasoning: "Μερική κάλυψη: 2 ζητούμενα δεν εκτελέστηκαν.",
        },
        coverage: partial,
        provenance: run,
      },
    };
    await ask("Εκτέλεσε την πλήρη ανάλυση");
    await waitFor(() => expect(screen.getByTestId("coverage")).toBeInTheDocument());
    const note = screen.getByText(/Automatic review: partial/).closest(".kx-review");
    expect(note).toHaveClass("kx-badge-warn");
    expect(screen.queryByText(/Automatic review: sound/)).toBeNull();
    expect(screen.getByTestId("run-line")).toHaveTextContent("kairos-api-00042-abc");
    expect(screen.getByText("Job ID").parentElement).toHaveTextContent("3f1c9a7e5b2d4c60");
  });

  it("keeps the job ID of a failed run and claims nothing else about it", async () => {
    jobs = { status: "error", error: "analysis failed" };
    await ask("Εκτέλεσε την πλήρη ανάλυση");
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("analysis failed"));
    expect(screen.getByTestId("run-line")).toHaveTextContent(
      "Job 3f1c9a7e5b2d4c60Revision unknown",
    );
  });
});
