import { useNavigate, useRouterState } from "@tanstack/react-router";
import { Button } from "@/components/ui/button";
import React, { useState, useRef, useEffect, useCallback } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, ReferenceLine,
} from "recharts";

import TwinView from "./TwinView.jsx";
import { CoveragePanel, ProvenanceRows, RunLine } from "./AnswerMeta";
import { Icon, ICONS } from "./Icon.jsx";
import { LABELS, answerLang, chartCaption, columnLabel } from "./labels";
import { API, AUTH_HEADERS, PALETTE, currentQuarter } from "./config";

/**
 * KAIROS — chat UI + digital-twin view
 * Connects to the FastAPI backend (kairos/api.py):
 *   GET  {API}/sectors   -> [{code, name}]
 *   POST {API}/ask       -> {skill_id, routed_to, text, table, chart}
 *   GET/POST {API}/twin* -> the digital twin (see TwinView.jsx)
 *
 * API URL, auth header and palette live in config.js — shared with TwinView.
 */

const JOB_POLL_MS = 1500;

// Mirrors kairos/data/loader.py's NACE_SECTORS — every one of these has real
// backing data (verified: all 19 have a matching EU KLEMS sheet + 23 real
// cells each, not synthetic placeholders). Used as the initial/offline
// fallback so the picker never collapses to just "M" while the API is
// unreachable — useSectors() below still prefers the live list once the API
// answers, in case sectors are ever added/removed without a frontend deploy.
const FALLBACK_SECTORS = [
  { code: "A", name: "Agriculture, forestry & fishing" },
  { code: "B", name: "Mining & quarrying" },
  { code: "C", name: "Manufacturing" },
  { code: "D", name: "Electricity & gas" },
  { code: "E", name: "Water supply & waste" },
  { code: "F", name: "Construction" },
  { code: "G", name: "Wholesale & retail trade" },
  { code: "H", name: "Transportation & storage" },
  { code: "I", name: "Accommodation & food service" },
  { code: "J", name: "Information & communication" },
  { code: "K", name: "Financial & insurance" },
  { code: "L", name: "Real estate" },
  { code: "M", name: "Professional, scientific & technical (KIBS)" },
  { code: "N", name: "Administrative & support services" },
  { code: "O", name: "Public administration & defence" },
  { code: "P", name: "Education" },
  { code: "Q", name: "Human health & social work" },
  { code: "R", name: "Arts, entertainment & recreation" },
  { code: "S", name: "Other services" },
];


const STARTERS = [
  "Where should I invest in IT services?",
  "Is there a crisis signal in manufacturing?",
  "Do institutions explain crisis resilience?",
  "Show me a full analysis of sector M",
];
// Presentation only: the kind of analysis each starter question leads to.
const STARTER_TOPICS = ["Investment", "Early warning", "Resilience", "Sector briefing"];

// Two real pages, addressed by the URL hash: #/chat and #/twin.
//
// A plain useState toggle made the twin a mode of the chat page rather than a
// place — no browser Back, and no link you could send someone ("open the twin
// for sector M"). The hash keeps that without pulling in a router: it is the
// only part of the URL a static dev/preview server ignores, so #/twin still
// serves index.html and React decides what to render.
function useHashRoute() {
  const pathname = useRouterState({ select: (state) => state.location.pathname });
  const navigate = useNavigate();
  const view = pathname === "/twin" ? "twin" : "chat";
  const go = useCallback((v) => navigate({ to: v === "twin" ? "/twin" : "/" }), [navigate]);
  useEffect(() => {
    if (window.location.hash.toLowerCase().startsWith("#/twin")) {
      navigate({ to: "/twin", replace: true });
      window.history.replaceState(null, "", "/twin");
    }
  }, [navigate]);
  return [view, go];
}

function useModels() {
  // Same "never collapse to nothing while the API is slow/unreachable, retry
  // with backoff" pattern as useSectors() above.
  const [models, setModels] = useState([]);
  const [defaultModel, setDefaultModel] = useState(null);
  const [modelsLive, setModelsLive] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let attempt = 0;
    const tryFetch = () => {
      fetch(`${API}/models`, { headers: { ...AUTH_HEADERS } })
        .then((r) => r.json())
        .then((d) => {
          if (cancelled || !Array.isArray(d.models) || !d.models.length) throw new Error("empty");
          setModels(d.models);
          setDefaultModel(d.default);
          setModelsLive(true);
        })
        .catch(() => {
          if (cancelled || modelsLive) return;
          attempt += 1;
          setTimeout(tryFetch, Math.min(10000, 2000 * attempt));
        });
    };
    tryFetch();
    return () => { cancelled = true; };
  }, [modelsLive]);

  return { models, defaultModel, modelsLive };
}

function useSectors() {
  // Starts from the full static list (not []) so the dropdown never
  // collapses to a single sector while the API is slow/unreachable — it used
  // to fall back to just "M" on any fetch failure and never retry, so a page
  // load slightly before `uvicorn`/`run_api.py` was ready would silently
  // strand the user on one sector for the rest of the session.
  const [sectors, setSectors] = useState(FALLBACK_SECTORS);
  const [live, setLive] = useState(false); // true once we've heard from the real API

  useEffect(() => {
    let cancelled = false;
    let attempt = 0;
    const tryFetch = () => {
      fetch(`${API}/sectors`, { headers: { ...AUTH_HEADERS } })
        .then((r) => r.json())
        .then((d) => {
          if (cancelled || !Array.isArray(d) || !d.length) throw new Error("empty");
          setSectors(d);
          setLive(true);
        })
        .catch(() => {
          if (cancelled || live) return;
          // retry with backoff (2s, 4s, 6s, ... capped at 10s) instead of
          // giving up after one failed attempt
          attempt += 1;
          setTimeout(tryFetch, Math.min(10000, 2000 * attempt));
        });
    };
    tryFetch();
    return () => { cancelled = true; };
  }, [live]);

  return { sectors, sectorsLive: live };
}

function SignalMark({ size = 26 }) {
  // tiny oscilloscope-style signature glyph
  return (
    <svg width={size} height={size} viewBox="0 0 26 26" fill="none" aria-hidden>
      <rect x="1" y="1" width="24" height="24" rx="5" stroke={PALETTE.teal} strokeWidth="1.2" opacity="0.5" />
      <path d="M3 16 L8 16 L10 7 L13 19 L16 11 L18 16 L23 16"
        stroke={PALETTE.teal} strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

function DataTable({ table, units, lang = "en" }) {
  if (!table || !table.columns) return null;
  const t = LABELS[lang];
  const show = (s) => (lang === "el" ? String(s).replace(".", ",") : s);
  const fmt = (v) =>
    typeof v === "number"
      ? Number.isInteger(v) ? v : show(v.toFixed(Math.abs(v) < 1 ? 3 : 2))
      : v === null || v === undefined ? "—" : String(v);
  return (
    <div className="kx-tablewrap" tabIndex={0} role="group" aria-label={t.table}>
      <table className="kx-table">
        <thead>
          <tr>{table.columns.map((c, i) => (
            <th key={i} scope="col" title={units?.[c] || undefined}
              className={typeof table.rows[0]?.[i] === "number" ? "num" : undefined}>
              {columnLabel(c, lang)}{units?.[c] ? <small className="kx-unit"> ({units[c]})</small> : null}
            </th>
          ))}</tr>
        </thead>
        <tbody>
          {table.rows.slice(0, 24).map((row, ri) => (
            <tr key={ri}>{row.map((v, ci) => (
              <td key={ci} className={typeof v === "number" ? "num" : undefined}>{fmt(v)}</td>
            ))}</tr>
          ))}
        </tbody>
      </table>
      {table.rows.length > 24 && (
        <div className="kx-tablenote">+{table.rows.length - 24} {t.moreRows}</div>
      )}
    </div>
  );
}

function ChartView({ chart, unit, lang = "en" }) {
  if (!chart || !chart.data || !chart.data.length) return null;
  const { x, y, data } = chart;
  const vals = data.map((d) => d[y]).filter((v) => typeof v === "number");
  const max = Math.max(...vals, 0), min = Math.min(...vals, 0);
  // Recharts draws its axis ticks (0 / 150 / 300 / 467.91 / DEU / NLD ...) as SVG <text>.
  // Those are part of the picture, not of the answer: role="img" + aria-label gives screen
  // readers one description instead of the raw ticks, and .kx-chart's user-select:none keeps
  // them out of copy/paste and out of any text extraction of the message.
  const { name: yName, by } = chartCaption(y, x, lang);
  const label = `${yName}${unit ? ` (${unit})` : ""} ${by}: ` +
    data.slice(0, 5).map((d) => `${d[x]} ${typeof d[y] === "number" ? d[y] : "n/a"}`).join(", ");
  return (
    <figure className="kx-chart" role="img" aria-label={label}>
      <figcaption className="kx-chartcap">
        <span><strong>{yName}</strong>{unit ? ` (${unit})` : ""} {by}</span>
      </figcaption>
      <ResponsiveContainer width="100%" height={Math.min(56 + data.length * 30, 460)}>
        <BarChart data={data} layout="vertical" margin={{ top: 8, right: 24, bottom: 8, left: 4 }}>
          <CartesianGrid horizontal={false} stroke={PALETTE.line} />
          <XAxis type="number" domain={[min < 0 ? "auto" : 0, max > 0 ? "auto" : 0]}
            tick={{ fill: PALETTE.soft, fontSize: 12 }} tickLine={false}
            tickFormatter={(v) => (typeof v !== "number" ? v
              : lang === "el" ? String(Number(v.toPrecision(3))).replace(".", ",") : String(Number(v.toPrecision(3))))}
            stroke={PALETTE.line} />
          <YAxis type="category" dataKey={x} width={76} interval={0} tickLine={false}
            tick={{ fill: PALETTE.text, fontSize: 12 }} stroke={PALETTE.line} />
          {min < 0 && <ReferenceLine x={0} stroke={PALETTE.soft} />}
          <Tooltip
            cursor={{ fill: PALETTE.wash }}
            contentStyle={{ background: PALETTE.surface, border: `1px solid ${PALETTE.line}`,
              borderRadius: 8, color: PALETTE.text, fontSize: 13 }}
            labelStyle={{ color: PALETTE.soft }} itemStyle={{ color: PALETTE.text }}
            formatter={(v) => [unit && typeof v === "number" ? `${v} ${unit}` : v, yName]} />
          <Bar dataKey={y} radius={[0, 2, 2, 0]} maxBarSize={22}>
            {data.map((d, i) => (
              <Cell key={i} fill={d[y] < 0 ? PALETTE.warn : PALETTE.teal} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </figure>
  );
}

/** Bold runs written as **text** by the engine. */
function inline(text) {
  return String(text).split(/(\*\*[^*\n]+\*\*)/).map((part, i) =>
    part.length > 4 && part.startsWith("**") && part.endsWith("**")
      ? <strong key={i}>{part.slice(2, -2)}</strong> : part);
}

/**
 * Lays out the engine's plain-text answer for reading: paragraphs, bullet
 * lines ("• " / "- ") and "## " headings. Presentation only — every word of
 * the answer is kept; just the list and heading markers become structure.
 */
function AnswerText({ text }) {
  const blocks = [];
  let open = null;
  for (const line of String(text).split("\n")) {
    if (!line.trim()) { open = null; continue; }
    const bullet = /^\s*[•\-*]\s+(.*)$/.exec(line);
    const heading = /^\s*#{1,6}\s+(.*)$/.exec(line);
    if (heading) { blocks.push({ type: "h", lines: [heading[1]] }); open = null; continue; }
    const type = bullet ? "ul" : "p";
    if (!open || open.type !== type) { open = { type, lines: [] }; blocks.push(open); }
    open.lines.push(bullet ? bullet[1] : line);
  }
  return (
    <div className="kx-text">
      {blocks.map((b, i) => {
        if (b.type === "h") return <h3 key={i}>{inline(b.lines[0])}</h3>;
        if (b.type === "ul") {
          return <ul key={i}>{b.lines.map((l, j) => <li key={j}>{inline(l)}</li>)}</ul>;
        }
        return (
          <p key={i} className={i === 0 && blocks.length > 1 ? "lead" : undefined}>
            {inline(b.lines.join("\n"))}
          </p>
        );
      })}
    </div>
  );
}

function Message({ m }) {
  if (m.role === "user") {
    return (
      <div className="kx-msgrow user">
        <div className="kx-msg">
          <div className="kx-role">{LABELS[answerLang(null, m.text)].question}</div>
          <div className="kx-question">{m.text}</div>
        </div>
      </div>
    );
  }
  const lang = answerLang(m.coverage, m.text);
  const t = LABELS[lang];
  const verdictName = (v) => t.verdict[v] ?? v;
  const review = m.routerCritic && m.routerCritic.verdict && m.routerCritic.verdict !== "not_evaluated"
    ? m.routerCritic : null;
  const hasDetails = m.routed_to || m.model || review || m.rerouted_from || m.provenance;
  return (
    <div className="kx-msgrow bot">
      <div className="kx-msg">
        <div className="kx-author">
          <SignalMark size={18} />
          <span>KAIROS</span>
          <span className="kx-role">{m.error && !m.text ? t.noAnswer : t.analysis}</span>
        </div>
        {/* Anything that questions the answer stays in view, above it. */}
        {m.rerouted_from && (
          <div className="kx-review kx-badge-warn" role="note">
            <Icon d={ICONS.reroute} />
            <span>{t.rerouted} '{m.rerouted_from.skill_title}' ({t.review.toLowerCase()}: {m.rerouted_from.reasoning})</span>
          </div>
        )}
        {review && review.verdict !== "sound" && (
          <div className="kx-review kx-badge-warn" role="note">
            <Icon d={ICONS.warning} />
            <span>{t.review}: {verdictName(review.verdict)}
              {review.reasoning ? ` — ${review.reasoning}` : ""}</span>
          </div>
        )}
        {m.verdict?.stance && (
          <div className={`kx-verdict kx-verdict-${m.verdict.stance}`}>
            <span className="kx-verdict-label">{t.stance}</span>
            <strong>{m.verdict.stance}</strong>
            <span className="kx-verdict-on">
              {m.verdict.defensive ? `${t.leastBad}: ${m.verdict.least_bad}` : m.verdict.cell}
            </span>
          </div>
        )}
        {m.text && <AnswerText text={m.text} />}
        {m.chart && <ChartView chart={m.chart} unit={m.units?.[m.chart.y]} lang={lang} />}
        {m.table && <DataTable table={m.table} units={m.units} lang={lang} />}
        {m.error && <div className="kx-error" role="alert">{m.error}</div>}
        <CoveragePanel coverage={m.coverage} />
        {hasDetails && (
          <details className="kx-details">
            <summary><Icon d={ICONS.chevron} />{t.details}</summary>
            <dl>
              {m.routed_to && <div><dt>{t.routedTo}</dt><dd>{m.routed_to}</dd></div>}
              {m.model && <div><dt>{t.model}</dt><dd>{m.model}</dd></div>}
              {review && (
                <div>
                  <dt>{t.review}</dt>
                  <dd>{verdictName(review.verdict)}{review.reasoning ? ` — ${review.reasoning}` : ""}</dd>
                </div>
              )}
              {m.rerouted_from && (
                <div><dt>{t.rerouted}</dt><dd>{m.rerouted_from.skill_title}</dd></div>
              )}
              <ProvenanceRows provenance={m.provenance} lang={lang} />
            </dl>
          </details>
        )}
        <RunLine provenance={m.provenance} lang={lang} />
      </div>
    </div>
  );
}

export default function App() {
  const { sectors, sectorsLive } = useSectors();
  const { models, defaultModel, modelsLive } = useModels();
  const [sector, setSector] = useState("M");
  const [quarter, setQuarter] = useState(currentQuarter());
  const [live, setLive] = useState(true);
  // "" means "use the server default" until the user actually picks one —
  // avoids sending a model name back to the server before we know it's a
  // real, currently-pulled model (see _validate_model in kairos/api.py,
  // which 422s on an unrecognized model).
  const [model, setModel] = useState("");
  const [advanced, setAdvanced] = useState(false);
  // "chat" asks questions; "twin" reads the stored system state. One app, two
  // pages: the sidebar's quarter/live controls drive both. The twin's sector is
  // picked on the twin page itself; in chat the user names the sector in the
  // question (the backend resolves it from the text).
  const [view, go] = useHashRoute();
  const [messages, setMessages] = useState([]);
  // Conversation state: the engine returns `session` with every answer; echoing it back means a reply to a
  // clarifying question ("Germany", "food") is merged into the original question instead of re-routed.
  const [session, setSession] = useState(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(null);
  const scrollRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, busy]);

  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);

  // Polls a background job (started via /ask/async) until it finishes.
  // Slow skills like "showcase" (~18 sub-analyses, can take 25+ minutes) used
  // to block a single synchronous fetch with no feedback — now the request
  // returns a job id immediately and this reports step-by-step progress.
  const pollJob = useCallback(async (jobId) => {
    while (mountedRef.current) {
      const res = await fetch(`${API}/jobs/${jobId}`, { headers: { ...AUTH_HEADERS } });
      if (!res.ok) {
        let detail = `Server responded ${res.status}`;
        try {
          const body = await res.json();
          detail = body?.detail || detail;
        } catch { /* non-JSON error body — keep the generic message */ }
        throw new Error(detail);
      }
      const job = await res.json();
      if (job.status === "done") return job.result;
      if (job.status === "error") throw new Error(job.error || "job failed");
      setProgress(job.progress || null);
      await new Promise((r) => setTimeout(r, JOB_POLL_MS));
    }
    throw new Error("cancelled");
  }, []);

  const send = useCallback(async (text) => {
    const q = (text ?? input).trim();
    if (!q || busy) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    setBusy(true);
    setProgress(null);
    let jobId = null;
    try {
      const res = await fetch(`${API}/ask/async`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...AUTH_HEADERS },
        // omit `model` entirely when unset, rather than sending "" — the
        // backend treats a missing/null model as "use the server default"
        // (AskRequest.model: str | None = None) but "" would fail
        // _validate_model as an unrecognized model name.
        body: JSON.stringify({ question: q, quarter, live, ...(model ? { model } : {}),
          ...(session ? { session } : {}) }),
      });
      if (!res.ok) {
        // The engine DID respond (e.g. a 422 validation error, or a 500) —
        // surface what it actually said instead of a generic "can't reach
        // the server" message, which used to fire for this case too.
        let detail = `Server responded ${res.status}`;
        try {
          const body = await res.json();
          detail = Array.isArray(body?.detail)
            ? body.detail.map((e) => e.msg).join("; ")
            : body?.detail || body?.error || detail;
        } catch { /* non-JSON error body — keep the generic message */ }
        throw new Error(detail);
      }
      const { job_id, result } = await res.json();
      jobId = job_id || null;
      // a discussion of results already in the session is answered inline (no job to poll)
      const d = result ?? await pollJob(job_id);
      setSession(d.session || null);
      setMessages((m) => [...m, {
        role: "bot", text: d.text, table: d.table, chart: d.chart,
        units: d.table_units, verdict: d.verdict,
        routed_to: d.routed_to, error: d.error, routerCritic: d.router_critic,
        model: d.model, rerouted_from: d.rerouted_from,
        coverage: d.coverage, provenance: d.provenance,
      }]);
    } catch (e) {
      setMessages((m) => [...m, {
        role: "bot",
        error: e instanceof TypeError
          ? "The Kairos analysis engine is not connected yet. Your question has not been analysed."
          : e.message,
        // a failed job still has an identifier to report; everything else about the run is unknown
        provenance: jobId ? { job_id: jobId, request_id: null, service_revision: null, code_commit: null } : undefined,
      }]);
    } finally {
      setBusy(false);
      setProgress(null);
    }
  }, [input, busy, quarter, live, model, pollJob, session]);

  // Presentation only: on narrow screens the settings sidebar is a drawer.
  const [settingsOpen, setSettingsOpen] = useState(false);
  const sideRef = useRef(null);
  const settingsBtnRef = useRef(null);
  const closeSettings = useCallback(() => {
    setSettingsOpen(false);
    settingsBtnRef.current?.focus();
  }, []);
  useEffect(() => {
    if (!settingsOpen) return undefined;
    sideRef.current?.querySelector(".kx-side-close")?.focus();
    const onEsc = (e) => { if (e.key === "Escape") closeSettings(); };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [settingsOpen, closeSettings]);

  const brand = (
    <div className="kx-brand">
      <SignalMark />
      <div>
        <div className="kx-wordmark">KAIROS</div>
        <div className="kx-tagline">EU strategic foresight</div>
      </div>
    </div>
  );

  const onKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  };

  return (
    <div className={`kx-root${settingsOpen ? " settings-open" : ""}`}>
      <div className="kx-backdrop" onClick={closeSettings} aria-hidden="true" />

      {/* Sidebar — a fixed column on desktop, a drawer on narrow screens */}
      <aside className="kx-side" id="kx-settings" aria-label="Settings" ref={sideRef}>
        <div className="kx-side-top">
          {brand}
          <Button variant="kairos" className="kx-iconbtn kx-side-close" onClick={closeSettings}
            aria-label="Close settings">
            <Icon d={ICONS.close} />
          </Button>
        </div>

        <dl className="kx-status" aria-label="System status">
          <div>
            <dt>Engine</dt>
            <dd className={modelsLive ? "ok" : "warn"} role="status">
              <i className="kx-dot" aria-hidden="true" />
              {modelsLive ? "Connected" : "Analysis engine not connected"}
            </dd>
          </div>
          <div>
            <dt>Model</dt>
            <dd>{model || defaultModel || "—"}</dd>
          </div>
          <div>
            <dt>Sectors</dt>
            <dd>{sectorsLive ? `${sectors.length} available` : "Offline list"}</dd>
          </div>
        </dl>

        <div className="kx-group">
          <div className="kx-group-title">Settings</div>

          <label className="kx-field">
            <span>Model</span>
            <select value={model} disabled={busy || !models.length}
              onChange={(e) => setModel(e.target.value)}>
              <option value="">
                {defaultModel ? `Default (${defaultModel})` : "Default"}
              </option>
              {models.filter((m) => m !== defaultModel).map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>

          <label className="kx-toggle">
            <span className="kx-toggle-text">
              <span>Live data</span>
              <small>Use live nowcast sources</small>
            </span>
            <input type="checkbox" role="switch" checked={live} disabled={busy}
              onChange={(e) => setLive(e.target.checked)} />
          </label>

          <Button variant="kairos" className={`kx-advbtn${advanced ? " open" : ""}`}
            aria-expanded={advanced} aria-controls="kx-advanced"
            onClick={() => setAdvanced((a) => !a)}>
            <Icon d={ICONS.chevron} />
            <span>Advanced settings</span>
          </Button>
          {advanced && (
            <label className="kx-field" id="kx-advanced">
              <span>Reference quarter</span>
              <input value={quarter} disabled={busy}
                onChange={(e) => setQuarter(e.target.value)} placeholder={currentQuarter()} />
              <small>Uses only data available up to this quarter — leave as the current
                quarter for the latest nowcast, or set an earlier one (e.g. 2021Q2) to see
                what the system would have said then.</small>
            </label>
          )}
          {busy && (
            <small className="kx-side-note" role="status">
              Settings locked while an answer is in progress — changing quarter/live
              mid-request could produce an answer that doesn't match what's shown here.
            </small>
          )}
        </div>

        <div className="kx-side-foot">
          Decision-support analysis,<br />not investment advice.
        </div>
      </aside>

      {/* Main */}
      <main className="kx-main">
        <div className="kx-topbar">
          {brand}
          <Button variant="kairos" className="kx-iconbtn" ref={settingsBtnRef}
            aria-expanded={settingsOpen} aria-controls="kx-settings"
            onClick={() => setSettingsOpen(true)}>
            <Icon d={ICONS.settings} />
            <span>Settings</span>
            {!modelsLive && <i className="kx-dot warn" aria-label="Analysis engine not connected" />}
          </Button>
        </div>

        {/* Navigation stays enabled while a question is in flight: the request
            and its messages live in this component, so coming back to Chat
            finds the answer waiting. */}
        <nav className="kx-tabs" aria-label="Views">
          <Button variant="kairos" className={view === "chat" ? "on" : ""}
            aria-current={view === "chat" ? "page" : undefined}
            onClick={() => go("chat")}>Chat</Button>
          <Button variant="kairos" className={view === "twin" ? "on" : ""}
            aria-current={view === "twin" ? "page" : undefined}
            onClick={() => go("twin")}>Digital twin</Button>
          {busy && view === "twin" && (
            <span className="kx-tabs-note" role="status">
              <i className="kx-dot pulse" aria-hidden="true" />answering in Chat…
            </span>
          )}
        </nav>

        {view === "twin" ? (
          <TwinView sector={sector} sectors={sectors} sectorsLive={sectorsLive}
            onSectorChange={setSector} quarter={quarter} live={live} />
        ) : (
        <>
        <div className="kx-thread" ref={scrollRef}>
          {messages.length === 0 && (
            <div className="kx-welcome">
              <div className="kx-eyebrow">EU strategic foresight</div>
              <h1>What should we analyse?</h1>
              <p>KAIROS analyses EU sectors and countries — forecasts, crisis risk,
                resilience, competition and valuation. Every answer comes with its
                numbers and its uncertainty.</p>

              <h2 className="kx-label">Start with a question</h2>
              <div className="kx-chips">
                {STARTERS.map((s, i) => (
                  <Button variant="kairos" key={s} className="kx-chip" onClick={() => send(s)}
                    aria-label={s}>
                    <span className="kx-chip-body">
                      <span className="kx-chip-topic">{STARTER_TOPICS[i]}</span>
                      <span className="kx-chip-text">{s}</span>
                    </span>
                    <Icon d={ICONS.arrow} />
                  </Button>
                ))}
              </div>

              <Button variant="kairos" className="kx-twincard" onClick={() => go("twin")}>
                <span className="kx-twincard-body">
                  <span className="kx-twincard-label">Digital twin</span>
                  <span className="kx-twincard-text">
                    Read the stored state of an EU sector's network — current readings,
                    what changed since last time, and what-if scenarios.
                  </span>
                </span>
                <span className="kx-twincard-go">Open <Icon d={ICONS.arrow} /></span>
              </Button>
            </div>
          )}
          {messages.map((m, i) => <Message key={i} m={m} />)}
          {busy && (
            <div className="kx-msgrow bot">
              <div className="kx-msg kx-thinking" role="status">
                <div className="kx-author">
                  <SignalMark size={18} /><span>KAIROS</span>
                  <span className="kx-role">Working</span>
                </div>
                <div className="kx-thinking-line">
                  <span className="kx-dots" aria-hidden="true"><i /><i /><i /></span>
                  <span className="kx-progress-text">
                    {progress
                      ? `Step ${progress.step} / ${progress.total} · ${progress.name}`
                      : "Analysing…"}
                  </span>
                </div>
                {progress && progress.total > 0 && (
                  <div className="kx-progressbar" aria-hidden="true">
                    <div style={{ width: `${Math.min(100, (progress.step / progress.total) * 100)}%` }} />
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="kx-composer">
          <div className="kx-composer-box">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKey}
              rows={1}
              aria-label="Your question"
              aria-describedby="kx-hint"
              placeholder="Ask about an EU sector or country…"
            />
            <Button variant="kairos" className="kx-send" onClick={() => send()}
              disabled={busy || !input.trim()} aria-busy={busy}>
              {busy ? "Analysing…" : <>Analyse<Icon d={ICONS.arrow} /></>}
            </Button>
          </div>
          <div className="kx-hint" id="kx-hint">
            <span className="kx-hint-keys">
              <kbd>Enter</kbd> to send · <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
            </span>
            <span>Name the sector in your question · English and Greek supported</span>
          </div>
        </div>
        </>
        )}
      </main>
    </div>
  );
}
