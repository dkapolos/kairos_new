/**
 * What an answer covered and where it came from, as the engine recorded it.
 *
 * Both panels only display structured fields of the answer (`coverage`, `provenance`). Nothing here is
 * inferred from the question or from the answer's text, and a value the engine could not establish is
 * shown as unknown, with the engine's reason, never left out.
 */
import type { ReactNode } from "react";

import { Icon, ICONS } from "./Icon.jsx";
import { LABELS, type Lang } from "./labels";

/** Why one requested item was not met. One code for each case, never one for all (engine: core/coverage.py). */
export type ReasonCode =
  | "ROUTING_ERROR"
  | "EXECUTION_ERROR"
  | "UNSUPPORTED_METHOD"
  | "UNAPPLIED_SCENARIO"
  | "MISSING_DATA"
  | "SIDE_EFFECT_BLOCKED"
  | "CLARIFICATION_REQUIRED"
  | "WORKFLOW_LIMIT";
type Missing = {
  workflow: string;
  label: string;
  reason: string;
  reason_code?: ReasonCode;
  kind: "unsupported" | "skipped" | "failed";
};
type Input = { label?: string; text?: string; reason?: string };
export type Coverage = {
  coverage_status:
    | "complete"
    | "complete_with_disclosed_limitations"
    | "incomplete_execution"
    | "unsupported_request"
    | "clarification_required"
    // answers stored by an earlier engine
    | "partial"
    | "failed";
  language?: "el" | "en";
  awaiting_clarification?: boolean;
  components?: { workflow: string; label: string; sectors: string[]; status: string }[];
  not_executed?: Missing[];
  requested_sectors?: string[];
  analyzed_sectors?: string[];
  excluded_sectors?: string[];
  missing_sectors?: string[];
  assumed_sectors?: string[];
  applied_scenario_inputs?: Input[];
  unapplied_scenario_inputs?: Input[];
  countries?: {
    country: string;
    name?: string;
    with_result: string[];
    without_result: string[];
    not_about_a_country?: string[];
  }[];
  sector_issues?: { sector: string; reason_code: ReasonCode; reason: string }[];
  data_limitations?: { input: string; text: string }[];
  /** the single results of a user's own game: what the question asks for and what the solution contains */
  outputs?: { requested: string[]; delivered: string[]; labels: Record<string, string> };
  /** every single output of a larger request: whether it has a result and whether the text shows it (engine: core/request_plan.py) */
  request_plan?: {
    requested_output: string;
    label: string;
    kind: "result" | "scenario_input" | "method" | "report";
    executed: boolean;
    narrative_disclosed: boolean | null;
  }[];
  /** outputs that were computed and that the text does not show */
  undisclosed?: { item: string; label: string; reason: string }[];
  suggested_question?: string | null;
  meaning?: string;
};
export type Provenance = {
  job_id: string | null;
  request_id: string | null;
  request_id_origin?: "server" | "client" | null;
  service_revision: string | null;
  code_commit: string | null;
  code_commit_source?: string | null;
  reference_quarter?: string | null;
  generated_at?: string | null;
  forecast?: {
    computed_at?: string | null;
    crisis_index?: {
      value: number | null;
      source_as_of?: string | null;
      sources?: string[];
      unavailable_sources?: string[];
      excluded_sources?: string[];
      reused_sources?: { source: string; downloaded_at: string }[];
    };
    model?: { name?: string | null; weights_sha256?: string | null };
  } | null;
  unavailable?: Record<string, string>;
};

const TEXT = {
  en: {
    title: "Coverage",
    status: {
      complete: "complete",
      complete_with_disclosed_limitations: "supported analysis complete, with declared limits",
      incomplete_execution: "incomplete execution",
      unsupported_request: "unsupported request",
      clarification_required: "needs a clarification",
      partial: "partial",
      failed: "no result",
    },
    ran: "Ran",
    outputs: "Requested results delivered",
    lost: "Computed, but not shown in the text",
    sectors: "Sectors analysed",
    excluded: "Excluded sectors",
    missing: "Sectors not analysed",
    applied: "Scenario inputs applied",
    unapplied: "Scenario inputs not applied",
    notRun: "Did not run",
    none: "none",
    assumed: "reference sector, not named in the question",
    noResult: "no result",
    country: "Country in the question",
    figures: "figures from",
    noFigures: "no separate result from",
    noCountry: "about no country",
    data: "Data limitations",
    next: "A question that can be answered in full",
    kind: { unsupported: "not supported", skipped: "not run", failed: "failed" },
    code: {
      ROUTING_ERROR: "routing error",
      EXECUTION_ERROR: "execution error",
      UNSUPPORTED_METHOD: "unsupported method",
      UNAPPLIED_SCENARIO: "scenario not applied",
      MISSING_DATA: "missing data",
      SIDE_EFFECT_BLOCKED: "it would write shared state",
      CLARIFICATION_REQUIRED: "needs a clarification",
      WORKFLOW_LIMIT: "limit of the workflow",
    },
  },
  el: {
    title: "Κάλυψη",
    status: {
      complete: "πλήρης",
      complete_with_disclosed_limitations: "πλήρης για όσα υποστηρίζονται, με δηλωμένα όρια",
      incomplete_execution: "η εκτέλεση δεν ολοκληρώθηκε",
      unsupported_request: "μη υποστηριζόμενο αίτημα",
      clarification_required: "χρειάζεται διευκρίνιση",
      partial: "μερική",
      failed: "χωρίς αποτέλεσμα",
    },
    ran: "Εκτελέστηκαν",
    outputs: "Ζητούμενα που δόθηκαν",
    lost: "Υπολογίστηκαν, αλλά δεν παρουσιάζονται στο κείμενο",
    sectors: "Κλάδοι που αναλύθηκαν",
    excluded: "Κλάδοι που εξαιρέθηκαν",
    missing: "Κλάδοι που δεν αναλύθηκαν",
    applied: "Παράμετροι σεναρίου που εφαρμόστηκαν",
    unapplied: "Παράμετροι σεναρίου που δεν εφαρμόστηκαν",
    notRun: "Δεν εκτελέστηκαν",
    none: "κανένας",
    assumed: "κλάδος αναφοράς, δεν ορίστηκε στην ερώτηση",
    noResult: "χωρίς αποτέλεσμα",
    country: "Χώρα της ερώτησης",
    figures: "τιμές από",
    noFigures: "χωρίς χωριστό αποτέλεσμα από",
    noCountry: "δεν αφορά καμία χώρα",
    data: "Περιορισμοί δεδομένων",
    next: "Ερώτηση που απαντιέται πλήρως",
    kind: { unsupported: "δεν υποστηρίζεται", skipped: "δεν εκτελέστηκε", failed: "απέτυχε" },
    code: {
      ROUTING_ERROR: "σφάλμα δρομολόγησης",
      EXECUTION_ERROR: "σφάλμα εκτέλεσης",
      UNSUPPORTED_METHOD: "μη υποστηριζόμενη μέθοδος",
      UNAPPLIED_SCENARIO: "σενάριο που δεν εφαρμόστηκε",
      MISSING_DATA: "έλλειψη δεδομένων",
      SIDE_EFFECT_BLOCKED: "θα έγραφε σε κοινά δεδομένα",
      CLARIFICATION_REQUIRED: "χρειάζεται διευκρίνιση",
      WORKFLOW_LIMIT: "όριο της ροής",
    },
  },
} as const;

export function CoveragePanel({ coverage }: { coverage?: Coverage | null | undefined }) {
  if (!coverage || coverage.awaiting_clarification) return null;
  const lang = coverage.language === "el" ? "el" : "en";
  const t = TEXT[lang];
  const {
    components = [],
    not_executed = [],
    analyzed_sectors = [],
    excluded_sectors = [],
    missing_sectors = [],
    assumed_sectors = [],
  } = coverage;
  const { applied_scenario_inputs = [], unapplied_scenario_inputs = [], countries = [] } = coverage;
  const { sector_issues = [], data_limitations = [], outputs } = coverage;
  const { request_plan = [], undisclosed = [] } = coverage;
  // the results inside a larger answer that are not workflows of their own, such as the equilibrium of the fixed game
  const shown = request_plan.filter(
    (r) =>
      r.kind === "result" &&
      r.executed &&
      r.narrative_disclosed &&
      !components.some((c) => c.workflow === r.requested_output),
  );
  const given = outputs?.requested.filter((o) => outputs.delivered.includes(o)) ?? [];
  const why = (code: ReasonCode | undefined, kind: Missing["kind"]) =>
    code ? `${t.code[code]}, ${code}` : t.kind[kind];
  const names = (workflows: string[]) =>
    workflows.map((w) => components.find((c) => c.workflow === w)?.label ?? w).join(", ");
  const status = coverage.coverage_status;
  return (
    <details
      className="kx-details kx-coverage"
      lang={lang}
      data-testid="coverage"
      open={status !== "complete"}
    >
      <summary>
        <Icon d={ICONS.chevron} />
        {t.title}: {t.status[status] ?? status}
      </summary>
      <dl>
        {components.length > 0 && (
          <Row name={t.ran}>
            {components.map((c) => (
              <li key={c.workflow}>
                {c.label}
                {c.status === "failed" ? ` (${t.noResult})` : ""}
              </li>
            ))}
          </Row>
        )}
        {outputs && given.length > 0 && (
          <Row name={t.outputs}>
            {given.map((o) => (
              <li key={o}>{outputs.labels[o] ?? o}</li>
            ))}
          </Row>
        )}
        {shown.length > 0 && (
          <Row name={t.outputs}>
            {shown.map((r) => (
              <li key={r.requested_output}>{r.label}</li>
            ))}
          </Row>
        )}
        {undisclosed.length > 0 && (
          <Row name={t.lost}>
            {undisclosed.map((u) => (
              <li key={u.item}>{u.label}</li>
            ))}
          </Row>
        )}
        <div>
          <dt>{t.sectors}</dt>
          <dd>
            {analyzed_sectors.length
              ? analyzed_sectors
                  .map((s) => (assumed_sectors.includes(s) ? `${s} (${t.assumed})` : s))
                  .join(", ")
              : t.none}
          </dd>
        </div>
        {missing_sectors.length > 0 && (
          <div>
            <dt>{t.missing}</dt>
            <dd>
              {missing_sectors
                .map((s) => {
                  const issue = sector_issues.find((i) => i.sector === s);
                  return issue ? `${s} (${t.code[issue.reason_code]}: ${issue.reason})` : s;
                })
                .join(", ")}
            </dd>
          </div>
        )}
        {excluded_sectors.length > 0 && (
          <div>
            <dt>{t.excluded}</dt>
            <dd>{excluded_sectors.join(", ")}</dd>
          </div>
        )}
        {countries.length > 0 && (
          <Row name={t.country}>
            {countries.map((c) => (
              <li key={c.country}>
                {c.name ?? c.country}
                {c.with_result.length > 0 && `. ${cap(t.figures)}: ${names(c.with_result)}`}
                {c.without_result.length > 0 && `. ${cap(t.noFigures)}: ${names(c.without_result)}`}
                {!!c.not_about_a_country?.length &&
                  `. ${cap(t.noCountry)}: ${names(c.not_about_a_country)}`}
              </li>
            ))}
          </Row>
        )}
        {applied_scenario_inputs.length > 0 && (
          <Row name={t.applied}>
            {applied_scenario_inputs.map((i, k) => (
              <li key={k}>{i.label ?? i.text}</li>
            ))}
          </Row>
        )}
        {unapplied_scenario_inputs.length > 0 && (
          <Row name={t.unapplied}>
            {unapplied_scenario_inputs.map((i, k) => (
              <li key={k}>
                {i.label ?? i.text}
                {i.reason ? `. ${i.reason}` : ""}
              </li>
            ))}
          </Row>
        )}
        {not_executed.length > 0 && (
          <Row name={t.notRun}>
            {not_executed.map((m) => (
              <li key={m.workflow}>
                {m.label} ({why(m.reason_code, m.kind)}): {m.reason}
              </li>
            ))}
          </Row>
        )}
        {data_limitations.length > 0 && (
          <Row name={t.data}>
            {data_limitations.map((d) => (
              <li key={d.input}>{d.text}</li>
            ))}
          </Row>
        )}
        {coverage.suggested_question && (
          <div>
            <dt>{t.next}</dt>
            <dd>{coverage.suggested_question}</dd>
          </div>
        )}
      </dl>
      {coverage.meaning && <p className="kx-metanote">{coverage.meaning}</p>}
    </details>
  );
}

type RunProps = { provenance?: Provenance | null | undefined; lang?: Lang };

/** One visible line: which job produced the answer, on which deployed revision, and when. */
export function RunLine({ provenance, lang = "en" }: RunProps) {
  if (!provenance) return null;
  const t = LABELS[lang];
  const { job_id, request_id, service_revision, generated_at } = provenance;
  return (
    <p className="kx-runline" lang={lang} data-testid="run-line">
      <span>{job_id ? `${t.job} ${job_id}` : `${t.request} ${request_id ?? t.unknown}`}</span>
      <span>
        {t.revision} {service_revision ?? t.unknown}
      </span>
      {generated_at && <span>{utc(generated_at)}</span>}
    </p>
  );
}

/** The rows of "Analysis details" that identify the run and the inputs of its forecast. */
export function ProvenanceRows({ provenance, lang = "en" }: RunProps) {
  if (!provenance) return null;
  const p = provenance;
  const t = LABELS[lang];
  const ci = p.forecast?.crisis_index;
  const model = p.forecast?.model;
  const commitSource = p.code_commit_source
    ? (t.commitSource[p.code_commit_source] ?? p.code_commit_source)
    : "";
  const rows: [string, string][] = [
    [t.jobId, known(p, "job_id", lang)],
    [
      t.requestId,
      known(p, "request_id", lang) +
        (p.request_id && p.request_id_origin === "client" ? ` (${t.byClient})` : ""),
    ],
    [t.serviceRevision, known(p, "service_revision", lang)],
    [
      t.codeCommit,
      known(p, "code_commit", lang) + (p.code_commit && commitSource ? ` (${commitSource})` : ""),
    ],
  ];
  if (p.reference_quarter) rows.push([t.quarter, p.reference_quarter]);
  if (p.generated_at) rows.push([t.generated, utc(p.generated_at)]);
  if (model)
    rows.push([
      t.forecastModel,
      `${model.name ?? t.unknown}, ${t.weights} ${model.weights_sha256 ?? t.unknown}`,
    ]);
  if (ci) {
    rows.push([
      t.crisisIndex,
      `${ci.value == null ? t.unknown : number(ci.value, lang)}, ${t.dataThrough} ${ci.source_as_of ?? t.unknown}`,
    ]);
    rows.push([t.liveSources, ci.sources?.join(", ") || t.none]);
    if (ci.unavailable_sources?.length)
      rows.push([t.noAnswerSources, ci.unavailable_sources.join(", ")]);
    if (ci.excluded_sources?.length) rows.push([t.excludedSources, ci.excluded_sources.join(", ")]);
    if (ci.reused_sources?.length)
      rows.push([
        t.reusedSources,
        ci.reused_sources.map((s) => `${s.source} (${utc(s.downloaded_at)})`).join(", "),
      ]);
  }
  return (
    <>
      {rows.map(([name, value]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </>
  );
}

function known(
  p: Provenance,
  key: "job_id" | "request_id" | "service_revision" | "code_commit",
  lang: Lang,
) {
  const why = p.unavailable?.[key];
  const t = LABELS[lang];
  return p[key] ?? (why ? `${t.unknown} (${t.why[why] ?? why})` : t.unknown);
}

const number = (v: number, lang: Lang) => (lang === "el" ? String(v).replace(".", ",") : String(v));
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

function utc(iso: string) {
  const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:\+00:00|Z)$/.exec(iso);
  return m ? `${m[1]} ${m[2]} UTC` : iso;
}

function Row({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div>
      <dt>{name}</dt>
      <dd>
        <ul>{children}</ul>
      </dd>
    </div>
  );
}
