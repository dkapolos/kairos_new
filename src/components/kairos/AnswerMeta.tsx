/**
 * What an answer covered and where it came from, as the engine recorded it.
 *
 * Both panels only display structured fields of the answer (`coverage`, `provenance`). Nothing here is
 * inferred from the question or from the answer's text, and a value the engine could not establish is
 * shown as unknown, with the engine's reason, never left out.
 */
import type { ReactNode } from "react";

import { Icon, ICONS } from "./Icon.jsx";

type Missing = {
  workflow: string;
  label: string;
  reason: string;
  kind: "unsupported" | "skipped" | "failed";
};
type Input = { label?: string; text?: string; reason?: string };
export type Coverage = {
  coverage_status: "complete" | "partial" | "failed";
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
    };
    model?: { name?: string | null; weights_sha256?: string | null };
  } | null;
  unavailable?: Record<string, string>;
};

const TEXT = {
  en: {
    title: "Coverage",
    complete: "complete",
    partial: "partial",
    failed: "no result",
    ran: "Ran",
    sectors: "Sectors analysed",
    excluded: "Excluded sectors",
    missing: "Sectors not analysed",
    applied: "Scenario inputs applied",
    unapplied: "Scenario inputs not applied",
    notRun: "Did not run",
    none: "none",
    assumed: "reference sector, not named in the question",
    noResult: "no result",
    kind: { unsupported: "not supported", skipped: "not run", failed: "failed" },
  },
  el: {
    title: "Κάλυψη",
    complete: "πλήρης",
    partial: "μερική",
    failed: "χωρίς αποτέλεσμα",
    ran: "Εκτελέστηκαν",
    sectors: "Κλάδοι που αναλύθηκαν",
    excluded: "Κλάδοι που εξαιρέθηκαν",
    missing: "Κλάδοι που δεν αναλύθηκαν",
    applied: "Παράμετροι σεναρίου που εφαρμόστηκαν",
    unapplied: "Παράμετροι σεναρίου που δεν εφαρμόστηκαν",
    notRun: "Δεν εκτελέστηκαν",
    none: "κανένας",
    assumed: "κλάδος αναφοράς, δεν ορίστηκε στην ερώτηση",
    noResult: "χωρίς αποτέλεσμα",
    kind: { unsupported: "δεν υποστηρίζεται", skipped: "δεν εκτελέστηκε", failed: "απέτυχε" },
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
  const { applied_scenario_inputs = [], unapplied_scenario_inputs = [] } = coverage;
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
        {t.title}: {t[status]}
      </summary>
      <dl>
        <Row name={t.ran}>
          {components.map((c) => (
            <li key={c.workflow}>
              {c.label}
              {c.status === "failed" ? ` (${t.noResult})` : ""}
            </li>
          ))}
        </Row>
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
            <dd>{missing_sectors.join(", ")}</dd>
          </div>
        )}
        {excluded_sectors.length > 0 && (
          <div>
            <dt>{t.excluded}</dt>
            <dd>{excluded_sectors.join(", ")}</dd>
          </div>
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
                {m.label} ({t.kind[m.kind]}): {m.reason}
              </li>
            ))}
          </Row>
        )}
      </dl>
      {coverage.meaning && <p className="kx-metanote">{coverage.meaning}</p>}
    </details>
  );
}

/** One visible line: which job produced the answer, on which deployed revision, and when. */
export function RunLine({ provenance }: { provenance?: Provenance | null | undefined }) {
  if (!provenance) return null;
  const { job_id, request_id, service_revision, generated_at } = provenance;
  return (
    <p className="kx-runline" data-testid="run-line">
      <span>{job_id ? `Job ${job_id}` : `Request ${request_id ?? "unknown"}`}</span>
      <span>Revision {service_revision ?? "unknown"}</span>
      {generated_at && <span>{utc(generated_at)}</span>}
    </p>
  );
}

/** The rows of "Analysis details" that identify the run and the inputs of its forecast. */
export function ProvenanceRows({ provenance }: { provenance?: Provenance | null | undefined }) {
  if (!provenance) return null;
  const p = provenance;
  const ci = p.forecast?.crisis_index;
  const model = p.forecast?.model;
  const rows: [string, string][] = [
    ["Job ID", known(p, "job_id")],
    [
      "Request ID",
      known(p, "request_id") +
        (p.request_id && p.request_id_origin === "client" ? " (set by the client)" : ""),
    ],
    ["Service revision", known(p, "service_revision")],
    [
      "Code commit",
      known(p, "code_commit") +
        (p.code_commit && p.code_commit_source ? ` (${p.code_commit_source})` : ""),
    ],
  ];
  if (p.reference_quarter) rows.push(["Reference quarter", p.reference_quarter]);
  if (p.generated_at) rows.push(["Generated", utc(p.generated_at)]);
  if (model)
    rows.push([
      "Forecast model",
      `${model.name ?? "unknown"}, weights ${model.weights_sha256 ?? "unknown"}`,
    ]);
  if (ci) {
    rows.push([
      "Crisis index",
      `${ci.value ?? "unknown"}, data through ${ci.source_as_of ?? "unknown"}`,
    ]);
    rows.push(["Live sources", ci.sources?.join(", ") || "none"]);
    if (ci.unavailable_sources?.length)
      rows.push(["Sources without an answer", ci.unavailable_sources.join(", ")]);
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

function known(p: Provenance, key: "job_id" | "request_id" | "service_revision" | "code_commit") {
  const why = p.unavailable?.[key];
  return p[key] ?? (why ? `unknown (${why})` : "unknown");
}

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
