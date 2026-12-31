/**
 * The user's own 2x2 game, as the engine's structured record describes it (`user_game`).
 *
 * Players, route, period, units and the nature of the payoffs are what the question declared and the engine
 * carried through. The panel shows the record next to the answer's text; it computes and infers nothing, and a
 * field the question did not declare is left out.
 */
import { Icon, ICONS } from "./Icon.jsx";
import type { Lang } from "./labels";

type Words = { el: string; en: string };
type Dominant = { strategy: string | null; kind: "strict" | "weak" | "none" };
export type UserGame = {
  status: string;
  payoff_provenance?: {
    type: "hypothetical" | "observed_monetary" | "model_based_estimated" | null;
    declared: boolean;
    sources?: string[];
    statement: Words;
  };
  players?: { row: string; column: string } | null;
  route?: string | null;
  period?: { quarter: string; as_written: string } | null;
  payoff_unit?: string | null;
  labels?: Record<string, string>;
  dominant_strategies?: { row: Dominant; column: Dominant };
  pure_nash_equilibria?: string[][];
  /** Every other equilibrium and how many there are in all, in the engine's own sentences. */
  equilibrium_summary?: { lines: { el: string[]; en: string[] } };
  pareto_efficient?: string[];
  pareto_dominated?: Record<string, string[]>;
  max_joint_payoff?: { profiles: string[]; joint_payoff: string; shown?: Words; scope: Words };
};

const TEXT = {
  en: {
    title: "The game",
    players: "Players",
    row: "row",
    column: "column",
    route: "Route",
    period: "Period",
    strategies: "Strategies",
    unit: "Unit of the payoffs",
    origin: "Nature of the payoffs",
    sources: "Sources named in the question, not checked by KAIROS",
    dominant: "Dominant strategies",
    strict: "strictly dominant",
    weak: "weakly dominant",
    nash: "Pure-strategy Nash equilibria",
    mixed: "Mixed strategies and number of equilibria",
    efficient: "Pareto-efficient outcomes",
    dominated: "Pareto-dominated outcomes",
    by: "by",
    sum: "Largest sum of the two players’ payoffs",
    none: "none",
  },
  el: {
    title: "Το παίγνιο",
    players: "Παίκτες",
    row: "γραμμή",
    column: "στήλη",
    route: "Διαδρομή",
    period: "Περίοδος",
    strategies: "Στρατηγικές",
    unit: "Μονάδα των αποδοχών",
    origin: "Φύση των αποδοχών",
    sources: "Πηγές που αναφέρει η ερώτηση, χωρίς έλεγχο από το KAIROS",
    dominant: "Κυρίαρχες στρατηγικές",
    strict: "αυστηρά κυρίαρχη",
    weak: "ασθενώς κυρίαρχη",
    nash: "Ισορροπίες Nash σε καθαρές στρατηγικές",
    mixed: "Μικτές στρατηγικές και πλήθος ισορροπιών",
    efficient: "Αποτελέσματα Pareto-efficient",
    dominated: "Αποτελέσματα Pareto-dominated",
    by: "από",
    sum: "Μέγιστο άθροισμα αποδοχών των δύο παικτών",
    none: "καμία",
  },
} as const;

export function GamePanel({
  game,
  lang = "en",
}: {
  game?: UserGame | null | undefined;
  lang?: Lang;
}) {
  // an answer of an earlier engine has no provenance record: its text stands alone
  if (!game || game.status !== "solved" || !game.payoff_provenance) return null;
  const t = TEXT[lang];
  const { players, payoff_provenance: origin, max_joint_payoff: top } = game;
  const labels = Object.entries(game.labels ?? {});
  const dominated = Object.entries(game.pareto_dominated ?? {});
  const nash = (game.pure_nash_equilibria ?? []).map(([r, c]) => `(${r}, ${c})`);
  const spaced = (profile: string) => profile.replace(",", ", ");
  const number = (v: string) => (lang === "el" ? v.replace(".", ",") : v);
  const written = game.period?.as_written;
  const dominant = ({ strategy, kind }: Dominant) =>
    strategy && kind !== "none" ? `${strategy} (${t[kind]})` : t.none;
  const rows: [string, string | string[]][] = [];
  if (players)
    rows.push([t.players, [`${players.row} (${t.row})`, `${players.column} (${t.column})`]]);
  if (game.route) rows.push([t.route, game.route]);
  if (game.period)
    rows.push([
      t.period,
      written && written !== game.period.quarter
        ? `${game.period.quarter} (${written})`
        : game.period.quarter,
    ]);
  if (labels.length) rows.push([t.strategies, labels.map(([name, words]) => `${name} = ${words}`)]);
  if (game.payoff_unit) rows.push([t.unit, game.payoff_unit]);
  rows.push([t.origin, origin.statement[lang]]);
  if (origin.declared && origin.type !== "hypothetical" && origin.sources?.length)
    rows.push([t.sources, origin.sources]);
  if (game.dominant_strategies) {
    const { row, column } = game.dominant_strategies;
    rows.push([
      t.dominant,
      [
        `${players?.row ?? t.row}: ${dominant(row)}`,
        `${players?.column ?? t.column}: ${dominant(column)}`,
      ],
    ]);
  }
  rows.push([t.nash, nash.join(", ") || t.none]);
  if (game.equilibrium_summary) rows.push([t.mixed, game.equilibrium_summary.lines[lang]]);
  if (game.pareto_efficient) rows.push([t.efficient, game.pareto_efficient.map(spaced).join(", ")]);
  if (dominated.length)
    rows.push([
      t.dominated,
      dominated.map(([x, above]) => `${spaced(x)}, ${t.by} ${above.map(spaced).join(", ")}`),
    ]);
  if (top)
    rows.push([
      t.sum,
      `${top.shown?.[lang] ?? number(top.joint_payoff)}${game.payoff_unit ? ` ${game.payoff_unit}` : ""}: ${top.profiles.map(spaced).join(", ")}. ${top.scope[lang]}`,
    ]);
  return (
    <details className="kx-details kx-coverage" lang={lang} data-testid="game" open>
      <summary>
        <Icon d={ICONS.chevron} />
        {t.title}
      </summary>
      <dl>
        {rows.map(([name, value]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>
              {Array.isArray(value) ? (
                <ul>
                  {value.map((v) => (
                    <li key={v}>{v}</li>
                  ))}
                </ul>
              ) : (
                value
              )}
            </dd>
          </div>
        ))}
      </dl>
    </details>
  );
}
