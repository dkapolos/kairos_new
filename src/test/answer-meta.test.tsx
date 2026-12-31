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
// what the current engine sends: a status of five, and one reason code for each item
const limits: Coverage = {
  ...partial,
  coverage_status: "complete_with_disclosed_limitations",
  components: (partial.components ?? []).slice(0, 1),
  missing_sectors: [],
  not_executed: [
    {
      workflow: "hc3_standard_errors",
      label: "τυπικά σφάλματα HC3",
      reason: "εκτός των λειτουργιών της τρέχουσας εφαρμογής",
      reason_code: "UNSUPPORTED_METHOD",
      kind: "unsupported",
    },
    {
      workflow: "digital_twin",
      label: "ψηφιακό δίδυμο",
      reason: "δεν εκτελείται μαζί με άλλες ροές",
      reason_code: "SIDE_EFFECT_BLOCKED",
      kind: "skipped",
    },
  ],
  data_limitations: [
    { input: "supplier_shares", text: "τα μερίδια προμηθευτών είναι προσομοιωμένα" },
  ],
  suggested_question: "Υπολόγισε τα διαστήματα bootstrap (MC-3) για τον κλάδο F.",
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

  it("gives each unmet item its own reason code, and shows data limits and the next question", () => {
    render(<CoveragePanel coverage={limits} />);
    const box = screen.getByTestId("coverage") as HTMLDetailsElement;
    expect(box.open).toBe(true);
    expect(box.querySelector("summary")).toHaveTextContent(
      "Κάλυψη: πλήρης για όσα υποστηρίζονται, με δηλωμένα όρια",
    );
    const list = row(box, "Δεν εκτελέστηκαν");
    expect(list).toHaveTextContent(
      "τυπικά σφάλματα HC3 (μη υποστηριζόμενη μέθοδος, UNSUPPORTED_METHOD)",
    );
    expect(list).toHaveTextContent(
      "ψηφιακό δίδυμο (θα έγραφε σε κοινά δεδομένα, SIDE_EFFECT_BLOCKED)",
    );
    expect(row(box, "Περιορισμοί δεδομένων")).toHaveTextContent("προσομοιωμένα");
    expect(row(box, "Ερώτηση που απαντιέται πλήρως")).toHaveTextContent("MC-3");
  });

  it("lists the results inside a larger answer and those that its text does not show", () => {
    const output = (requested_output: string, label: string, shown: boolean, executed = true) => ({
      requested_output,
      label,
      kind: "result" as const,
      executed,
      narrative_disclosed: shown,
    });
    render(
      <CoveragePanel
        coverage={{
          ...limits,
          coverage_status: "incomplete_execution",
          components: [
            {
              workflow: "showcase",
              label: "επίδειξη πλαισίου",
              sectors: ["M"],
              status: "completed",
            },
            { workflow: "rl_evaluation", label: "αξιολόγηση RL", sectors: [], status: "completed" },
          ],
          request_plan: [
            output("showcase", "επίδειξη πλαισίου", true),
            output("fixed_game_nash", "ισορροπία Nash του σταθερού παιγνίου", true),
            output("robustness_vecm", "έλεγχος robustness, VECM", false),
            output("user_game", "το δικό σου παίγνιο 2×2", true, false),
          ],
          undisclosed: [
            { item: "robustness_vecm", label: "έλεγχος robustness, VECM", reason: "υπολογίστηκε" },
          ],
          countries: [
            {
              country: "GRC",
              name: "Ελλάδα",
              with_result: ["showcase"],
              without_result: [],
              not_about_a_country: ["rl_evaluation"],
            },
          ],
        }}
      />,
    );
    const box = screen.getByTestId("coverage") as HTMLDetailsElement;
    const given = row(box, "Ζητούμενα που δόθηκαν");
    expect(given).toHaveTextContent("ισορροπία Nash του σταθερού παιγνίου");
    expect(given).not.toHaveTextContent("VECM");
    expect(given).not.toHaveTextContent("το δικό σου παίγνιο");
    expect(given).not.toHaveTextContent("επίδειξη πλαισίου");
    expect(row(box, "Υπολογίστηκαν, αλλά δεν παρουσιάζονται στο κείμενο")).toHaveTextContent(
      "έλεγχος robustness, VECM",
    );
    expect(row(box, "Χώρα της ερώτησης")).toHaveTextContent("Δεν αφορά καμία χώρα: αξιολόγηση RL");
  });

  it("says why a requested sector was not analysed", () => {
    render(
      <CoveragePanel
        coverage={{
          coverage_status: "incomplete_execution",
          language: "en",
          components: [
            {
              workflow: "forecast_growth",
              label: "growth forecast",
              sectors: ["M"],
              status: "completed",
            },
          ],
          analyzed_sectors: ["M"],
          missing_sectors: ["J"],
          sector_issues: [
            {
              sector: "J",
              reason_code: "WORKFLOW_LIMIT",
              reason: "the workflow analyses one sector at a time and ran on M",
            },
          ],
        }}
      />,
    );
    const box = screen.getByTestId("coverage");
    expect(box).toHaveTextContent("Coverage: incomplete execution");
    expect(row(box, "Sectors not analysed")).toHaveTextContent(
      "J (limit of the workflow: the workflow analyses one sector at a time and ran on M)",
    );
  });

  it.each([
    ["complete", "complete"],
    ["complete_with_disclosed_limitations", "supported analysis complete, with declared limits"],
    ["incomplete_execution", "incomplete execution"],
    ["unsupported_request", "unsupported request"],
    ["partial", "partial"],
    ["failed", "no result"],
  ] as const)("names the status %s, new or stored", (status, name) => {
    render(<CoveragePanel coverage={{ coverage_status: status, language: "en" }} />);
    expect(screen.getByTestId("coverage").querySelector("summary")).toHaveTextContent(
      new RegExp(`Coverage: ${name}$`),
    );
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

  it("says for which workflows the country of the question has figures", () => {
    render(
      <CoveragePanel
        coverage={{
          ...partial,
          countries: [
            {
              country: "GRC",
              name: "Ελλάδα",
              with_result: ["resilience_all"],
              without_result: ["showcase"],
            },
          ],
        }}
      />,
    );
    expect(row(screen.getByTestId("coverage"), "Χώρα της ερώτησης")).toHaveTextContent(
      "Ελλάδα. Τιμές από: θεσμική ανθεκτικότητα ανά κλάδο. Χωρίς χωριστό αποτέλεσμα από: επίδειξη πλαισίου σε έναν κλάδο",
    );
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

  it("names the sources that were reused or left out, in the language of the answer", () => {
    const forecast = {
      crisis_index: {
        value: 0.41,
        source_as_of: "2026-11-30",
        sources: ["GDELT"],
        excluded_sources: ["IMF_WEO"],
        reused_sources: [{ source: "GDELT", downloaded_at: "2026-12-25T10:00:00+00:00" }],
      },
    };
    const { container } = render(
      <dl>
        <ProvenanceRows
          lang="el"
          provenance={{
            ...run,
            code_commit: null,
            forecast,
            unavailable: { code_commit: "the build did not record a commit" },
          }}
        />
      </dl>,
    );
    expect(row(container, "Δείκτης κρίσης")).toHaveTextContent("0,41, δεδομένα έως 2026-11-30");
    expect(row(container, "Απάντησαν αλλά δεν μπήκαν στον δείκτη")).toHaveTextContent("IMF_WEO");
    expect(row(container, "Χρησιμοποιήθηκε η τελευταία λήψη για")).toHaveTextContent(
      "GDELT (2026-12-25 10:00:00 UTC)",
    );
    expect(row(container, "Έκδοση κώδικα (commit)")).toHaveTextContent(
      "άγνωστο (η δημιουργία του image δεν κατέγραψε commit)",
    );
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
    const note = screen.getByText(/Αυτόματος έλεγχος: ελλιπής/).closest(".kx-review");
    expect(note).toHaveClass("kx-badge-warn");
    expect(screen.queryByText(/Αυτόματος έλεγχος: χωρίς κενά/)).toBeNull();
    expect(screen.getByTestId("run-line")).toHaveTextContent("kairos-api-00042-abc");
    expect(screen.getByText("Κωδικός εκτέλεσης (job ID)").parentElement).toHaveTextContent(
      "3f1c9a7e5b2d4c60",
    );
  });

  const reviewed = (verdict: string, coverage: Coverage, text: string) => ({
    status: "done",
    result: {
      skill_id: "multi_workflow",
      text,
      routed_to: "plan",
      model: "stub",
      session: null,
      router_critic: { verdict, reasoning: "λόγος" },
      coverage,
      provenance: run,
    },
  });

  it("shows declared limits as information and an incomplete execution as a warning", async () => {
    jobs = reviewed(
      "sound_with_disclosed_limits",
      limits,
      "Ολοκληρώθηκε η υποστηριζόμενη ανάλυση.",
    );
    await ask("Σύγκρινε τους κλάδους");
    const note = await screen.findByText(/χωρίς κενά στα υποστηριζόμενα, με δηλωμένα όρια/, {
      selector: ".kx-review span",
    });
    expect(note.closest(".kx-review")).not.toHaveClass("kx-badge-warn");
    cleanup();
    jobs = reviewed(
      "incomplete",
      { ...limits, coverage_status: "incomplete_execution" },
      "Η εκτέλεση δεν ολοκληρώθηκε.",
    );
    await ask("Σύγκρινε τους κλάδους");
    const warning = await screen.findByText(/Αυτόματος έλεγχος: η εκτέλεση δεν ολοκληρώθηκε/, {
      selector: ".kx-review span",
    });
    expect(warning.closest(".kx-review")).toHaveClass("kx-badge-warn");
    expect(screen.queryByText(/χωρίς κενά/)).toBeNull();
  });

  const answer = (text: string, language: "el" | "en") => ({
    status: "done",
    result: {
      skill_id: "resilience_all",
      text,
      routed_to: "x",
      model: "stub",
      session: null,
      router_critic: { verdict: "sound", reasoning: "r" },
      coverage: { coverage_status: "complete", language },
      provenance: run,
      table: { columns: ["sector", "mean_drawdown", "new_key"], rows: [["M", 0.041, 1]] },
      chart: { x: "sector", y: "mean_drawdown", data: [{ sector: "M", mean_drawdown: 0.041 }] },
    },
  });

  it("frames a Greek answer in Greek: role, review, details, run line, table headers, decimals", async () => {
    jobs = answer("Η μέση πτώση είναι μικρή.", "el");
    await ask("Πόσο ανθεκτικός είναι ο κλάδος M;");
    await waitFor(() => expect(screen.getAllByText("Μέση πτώση")).toHaveLength(2)); // chart and table
    expect(screen.getByText(/ανά κλάδο/)).toBeInTheDocument();
    for (const text of ["Ερώτηση", "Ανάλυση", "Κλάδος", "0,041", "Στοιχεία της ανάλυσης"])
      expect(screen.getByText(text)).toBeInTheDocument();
    expect(screen.getByText("new_key")).toBeInTheDocument(); // an unknown key is shown, not hidden
    expect(screen.getByTestId("run-line")).toHaveTextContent("Εκτέλεση 3f1c9a7e5b2d4c60");
    const chat = screen.getByText("Ανάλυση").closest(".kx-msg") as HTMLElement;
    for (const word of ["Analysis details", "Automatic review", "Routed to", "Revision "])
      expect(chat).not.toHaveTextContent(word);
  });

  it("keeps English labels and the engine's own column names in an English answer", async () => {
    jobs = answer("The mean fall is small.", "en");
    await ask("How resilient is sector M?");
    await waitFor(() => expect(screen.getAllByText("mean_drawdown")).toHaveLength(2));
    expect(screen.getByText(/by sector/)).toBeInTheDocument();
    expect(screen.getByText("0.041")).toBeInTheDocument();
    expect(screen.getByText("Analysis details")).toBeInTheDocument();
    expect(screen.getByTestId("run-line")).toHaveTextContent("Job 3f1c9a7e5b2d4c60");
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
