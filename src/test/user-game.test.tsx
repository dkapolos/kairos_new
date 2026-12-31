import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CoveragePanel, type Coverage } from "@/components/kairos/AnswerMeta";
import KairosApp from "@/components/kairos/App.jsx";
import { GamePanel, type UserGame } from "@/components/kairos/GamePanel";
// the engine's own answer to the documented question (engine/tests/test_user_game_outputs.py keeps it in step)
import answer from "./fixtures/user-game-answer.json";
import mixed from "./fixtures/user-game-mixed.json";

vi.mock("@tanstack/react-router", () => ({
  useNavigate: () => () => {},
  useRouterState: () => "/",
}));

const game = answer.user_game as unknown as UserGame;
const row = (box: HTMLElement, name: string) => {
  const dt = [...box.querySelectorAll("dt")].find((e) => e.textContent === name);
  if (!dt) throw new Error(`no row "${name}"`);
  return dt.nextElementSibling as HTMLElement;
};
const FRACTION = /(?<![\d./])\d+\/\d+(?![\d./])/;
const WELFARE = /κοινωνικά βέλτιστ|κοινωνικό βέλτιστ|social(ly)? optim/i;

describe("the panel of a user's own game", () => {
  it("shows who plays, where, when, in what unit and where the payoffs come from", () => {
    render(<GamePanel game={game} lang="el" />);
    const box = screen.getByTestId("game");
    expect(row(box, "Παίκτες")).toHaveTextContent(
      "American Airlines (γραμμή)United Airlines (στήλη)",
    );
    expect(row(box, "Διαδρομή")).toHaveTextContent("Σικάγο–Λος Άντζελες");
    expect(row(box, "Περίοδος")).toHaveTextContent("Q3 1985 (τρίτο τρίμηνο 1985)");
    expect(row(box, "Στρατηγικές")).toHaveTextContent("Μεγάλη = 64 χιλιάδες επιβάτες ανά τρίμηνο");
    expect(row(box, "Στρατηγικές")).toHaveTextContent("Μικρή = 48 χιλιάδες επιβάτες ανά τρίμηνο");
    expect(row(box, "Μονάδα των αποδοχών")).toHaveTextContent(
      "εκατομμύρια δολάρια ΗΠΑ ανά τρίμηνο",
    );
    expect(row(box, "Φύση των αποδοχών")).toHaveTextContent(
      "Οι αποδοχές είναι εκτιμήσεις οικονομετρικού υποδείγματος, όχι απευθείας παρατηρημένα κέρδη.",
    );
    expect(box).toHaveTextContent("Perloff (2006)");
    expect(box).not.toHaveTextContent(/υποθετικ/i);
  });

  it("shows the equilibrium, the Pareto comparison and the largest sum, in decimals", () => {
    render(<GamePanel game={game} lang="el" />);
    const box = screen.getByTestId("game");
    expect(row(box, "Ισορροπίες Nash σε καθαρές στρατηγικές")).toHaveTextContent(
      "(Μεγάλη, Μεγάλη)",
    );
    expect(row(box, "Αποτελέσματα Pareto-efficient")).toHaveTextContent(
      "(Μεγάλη, Μικρή), (Μικρή, Μεγάλη), (Μικρή, Μικρή)",
    );
    expect(row(box, "Αποτελέσματα Pareto-dominated")).toHaveTextContent(
      "(Μεγάλη, Μεγάλη), από (Μικρή, Μικρή)",
    );
    const sum = row(box, "Μέγιστο άθροισμα αποδοχών των δύο παικτών");
    expect(sum).toHaveTextContent("9,2 εκατομμύρια δολάρια ΗΠΑ ανά τρίμηνο: (Μικρή, Μικρή).");
    expect(sum).toHaveTextContent("Δεν περιλαμβάνει πλεόνασμα καταναλωτών");
    expect(box.textContent?.replace(/doi \S+/g, "")).not.toMatch(FRACTION);
    expect(box).not.toHaveTextContent(WELFARE);
  });

  it("names the dominant strategy of each player and says that there is no other equilibrium", () => {
    render(<GamePanel game={game} lang="el" />);
    const box = screen.getByTestId("game");
    expect(row(box, "Κυρίαρχες στρατηγικές")).toHaveTextContent(
      "American Airlines: Μεγάλη (αυστηρά κυρίαρχη)United Airlines: Μεγάλη (αυστηρά κυρίαρχη)",
    );
    const rest = row(box, "Μικτές στρατηγικές και πλήθος ισορροπιών");
    expect(rest).toHaveTextContent("ακριβώς μία ισορροπία Nash, το (Μεγάλη,Μεγάλη)");
    expect(rest).toHaveTextContent("Δεν υπάρχει πλήρως μικτή (εσωτερική) ισορροπία");
  });

  it("shows every equilibrium of a game that also has a mixed one, in decimals", () => {
    render(<GamePanel game={mixed.user_game as unknown as UserGame} lang="el" />);
    const box = screen.getByTestId("game");
    expect(row(box, "Ισορροπίες Nash σε καθαρές στρατηγικές")).toHaveTextContent("(Α, Α), (Β, Β)");
    const rest = row(box, "Μικτές στρατηγικές και πλήθος ισορροπιών");
    expect(rest).toHaveTextContent("με πιθανότητα ≈0,7143");
    expect(rest).toHaveTextContent("Αναμενόμενες αποδοχές: ≈0,7143 και ≈0,7143");
    expect(rest).toHaveTextContent("συνολικά 3 ισορροπίες Nash");
    expect(row(box, "Κυρίαρχες στρατηγικές")).toHaveTextContent("γραμμή: καμίαστήλη: καμία");
    expect(row(box, "Μέγιστο άθροισμα αποδοχών των δύο παικτών")).toHaveTextContent(
      "3,5: (Α, Α), (Β, Β).",
    );
    expect(box.textContent).not.toMatch(FRACTION);
  });

  it("uses the English statement in an English answer", () => {
    render(<GamePanel game={game} lang="en" />);
    const box = screen.getByTestId("game");
    expect(row(box, "Nature of the payoffs")).toHaveTextContent(
      "Model-based estimated payoffs, not directly observed profits.",
    );
    expect(row(box, "Largest sum of the two players’ payoffs")).toHaveTextContent("9.2");
  });

  it("leaves out what the question did not declare, and sources of a hypothetical game", () => {
    render(
      <GamePanel
        game={{
          status: "solved",
          payoff_provenance: {
            type: "hypothetical",
            declared: true,
            sources: ["Somebody (2000)"],
            statement: { el: "Υποθετικές μονάδες.", en: "Hypothetical units." },
          },
          players: null,
          route: null,
          period: null,
          payoff_unit: null,
          pure_nash_equilibria: [],
        }}
      />,
    );
    const box = screen.getByTestId("game");
    expect([...box.querySelectorAll("dt")].map((e) => e.textContent)).toEqual([
      "Nature of the payoffs",
      "Pure-strategy Nash equilibria",
    ]);
    expect(row(box, "Pure-strategy Nash equilibria")).toHaveTextContent("none");
  });

  it("renders nothing for another answer, an unread table or an answer of an earlier engine", () => {
    const { container, rerender } = render(<GamePanel game={undefined} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<GamePanel game={{ status: "unreadable" }} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<GamePanel game={{ status: "solved", pure_nash_equilibria: [["N", "N"]] }} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("coverage of a game", () => {
  it("lists the requested results that were delivered", () => {
    render(<CoveragePanel coverage={answer.coverage as unknown as Coverage} />);
    const given = row(screen.getByTestId("coverage"), "Ζητούμενα που δόθηκαν");
    expect(given.querySelectorAll("li")).toHaveLength(7);
    expect(given).toHaveTextContent("αποτελέσματα Pareto-efficient");
    expect(given).toHaveTextContent("ερμηνεία και όρια");
  });

  it("names a requested result that is missing under what did not run, not under what was delivered", () => {
    const label = "αποτελέσματα Pareto-efficient";
    render(
      <CoveragePanel
        coverage={{
          coverage_status: "incomplete_execution",
          language: "el",
          outputs: {
            requested: ["pure_nash_equilibria", "pareto_efficient"],
            delivered: ["pure_nash_equilibria"],
            labels: { pure_nash_equilibria: "ισορροπίες Nash", pareto_efficient: label },
          },
          not_executed: [
            {
              workflow: "pareto_efficient",
              label,
              reason: "λείπει από το αποτέλεσμα",
              reason_code: "EXECUTION_ERROR",
              kind: "failed",
            },
          ],
        }}
      />,
    );
    const box = screen.getByTestId("coverage");
    expect(row(box, "Ζητούμενα που δόθηκαν")).toHaveTextContent(/^ισορροπίες Nash$/);
    expect(row(box, "Δεν εκτελέστηκαν")).toHaveTextContent(
      `${label} (σφάλμα εκτέλεσης, EXECUTION_ERROR): λείπει από το αποτέλεσμα`,
    );
  });
});

describe("a game that was not solved", () => {
  const unmet = (code: string, supported: boolean) => ({
    language: "el" as const,
    not_executed: [
      {
        workflow: "user_game",
        label: "παίγνιο με περισσότερους από δύο παίκτες ή δύο στρατηγικές",
        reason: "υποστηρίζονται μόνο παίγνια 2×2",
        reason_code: code,
        supported,
        kind: "unsupported",
      },
    ],
  });

  it("is an unsupported request when the game is larger, and shows no panel", () => {
    render(
      <>
        <GamePanel game={{ status: "unreadable" }} lang="el" />
        <CoveragePanel
          coverage={
            {
              coverage_status: "unsupported_request",
              ...unmet("UNSUPPORTED_METHOD", false),
            } as unknown as Coverage
          }
        />
      </>,
    );
    expect(screen.queryByTestId("game")).toBeNull();
    expect(screen.getByTestId("coverage")).toHaveTextContent("UNSUPPORTED_METHOD");
    expect(screen.getByTestId("coverage")).not.toHaveTextContent("Κάλυψη: πλήρης");
  });

  it("asks for a correction in the text alone, without a coverage panel", () => {
    render(
      <CoveragePanel
        coverage={
          {
            coverage_status: "clarification_required",
            awaiting_clarification: true,
            ...unmet("CLARIFICATION_REQUIRED", true),
          } as unknown as Coverage
        }
      />,
    );
    expect(screen.queryByTestId("coverage")).toBeNull();
  });
});

describe("a game in the chat", () => {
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
          ? { job_id: "job-1" }
          : u.includes("/jobs/")
            ? { status: "done", result: { ...answer, session: null, model: "stub" } }
            : u.endsWith("/sectors")
              ? [{ code: "M", name: "Professional services" }]
              : { models: ["stub"], default: "stub" };
        return { ok: true, status: 200, json: async () => body } as Response;
      }),
    );
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it("shows the text, the table with its unit, the panel and complete coverage of one answer", async () => {
    render(<KairosApp />);
    const box = screen.getByRole("textbox");
    fireEvent.change(box, { target: { value: "Λύσε το παίγνιο" } });
    fireEvent.keyDown(box, { key: "Enter" });
    await waitFor(() => expect(screen.getByTestId("game")).toBeInTheDocument());
    const table = screen.getByRole("table");
    expect(table).toHaveTextContent(
      "American Airlines / United Airlines (εκατομμύρια δολάρια ΗΠΑ ανά τρίμηνο)",
    );
    expect(table).toHaveTextContent("(4,1; 4,1)");
    expect(table).toHaveTextContent("(5,1; 3,8)");
    expect(screen.getByTestId("coverage")).toHaveTextContent("Κάλυψη: πλήρης");
    const text = document.querySelector(".kx-text") as HTMLElement;
    expect(text).toHaveTextContent("όχι απευθείας παρατηρημένα κέρδη");
    expect(text).not.toHaveTextContent(WELFARE);
    expect(text.textContent?.replace(/doi \S+/g, "")).not.toMatch(FRACTION);
  });
});
