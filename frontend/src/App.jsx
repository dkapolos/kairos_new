import React, { useState, useRef, useEffect, useCallback } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
} from "recharts";

import TwinView from "./TwinView.jsx";
import { API, AUTH_HEADERS, PALETTE, currentQuarter } from "./config.js";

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

// Two real pages, addressed by the URL hash: #/chat and #/twin.
//
// A plain useState toggle made the twin a mode of the chat page rather than a
// place — no browser Back, and no link you could send someone ("open the twin
// for sector M"). The hash keeps that without pulling in a router: it is the
// only part of the URL a static dev/preview server ignores, so #/twin still
// serves index.html and React decides what to render.
function useHashRoute() {
  const read = () => {
    if (typeof window === "undefined") return "chat";
    const route = window.location.hash.replace(/^#\/?/, "").split("?")[0];
    // Lower-cased so a hand-typed or auto-capitalised "#/Twin" still lands on
    // the twin instead of silently falling back to chat.
    return route.toLowerCase() === "twin" ? "twin" : "chat";
  };
  const [view, setView] = useState(read);
  useEffect(() => {
    const onHash = () => setView(read());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  // Navigate by writing the hash, never by setting state directly — otherwise
  // the URL and what's on screen drift apart and Back stops matching the page.
  const go = useCallback((v) => {
    window.location.hash = v === "twin" ? "#/twin" : "#/chat";
  }, []);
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

function DataTable({ table, units }) {
  if (!table || !table.columns) return null;
  const fmt = (v) =>
    typeof v === "number"
      ? Number.isInteger(v) ? v : v.toFixed(Math.abs(v) < 1 ? 3 : 2)
      : v === null || v === undefined ? "—" : String(v);
  return (
    <div className="kx-tablewrap">
      <table className="kx-table">
        <thead>
          <tr>{table.columns.map((c, i) => (
            <th key={i} title={units?.[c] || undefined}>
              {c}{units?.[c] ? <small className="kx-unit"> ({units[c]})</small> : null}
            </th>
          ))}</tr>
        </thead>
        <tbody>
          {table.rows.slice(0, 24).map((row, ri) => (
            <tr key={ri}>{row.map((v, ci) => <td key={ci}>{fmt(v)}</td>)}</tr>
          ))}
        </tbody>
      </table>
      {table.rows.length > 24 && (
        <div className="kx-tablenote">+{table.rows.length - 24} more rows</div>
      )}
    </div>
  );
}

function ChartView({ chart, unit }) {
  if (!chart || !chart.data || !chart.data.length) return null;
  const { x, y, data } = chart;
  const vals = data.map((d) => d[y]).filter((v) => typeof v === "number");
  const max = Math.max(...vals, 0), min = Math.min(...vals, 0);
  // Recharts draws its axis ticks (0 / 150 / 300 / 467.91 / DEU / NLD ...) as SVG <text>.
  // Those are part of the picture, not of the answer: role="img" + aria-label gives screen
  // readers one description instead of the raw ticks, and .kx-chart's user-select:none keeps
  // them out of copy/paste and out of any text extraction of the message.
  const label = `${y}${unit ? ` (${unit})` : ""} by ${x}: ` +
    data.slice(0, 5).map((d) => `${d[x]} ${typeof d[y] === "number" ? d[y] : "n/a"}`).join(", ");
  return (
    <div className="kx-chart" role="img" aria-label={label}>
      <ResponsiveContainer width="100%" height={Math.min(40 + data.length * 22, 360)}>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 18, bottom: 4, left: 8 }}>
          <CartesianGrid horizontal={false} stroke={PALETTE.line} />
          <XAxis type="number" domain={[Math.min(min, 0), max]} tick={{ fill: PALETTE.soft, fontSize: 11 }}
            stroke={PALETTE.line} />
          <YAxis type="category" dataKey={x} width={64} tick={{ fill: PALETTE.soft, fontSize: 11 }}
            stroke={PALETTE.line} />
          <Tooltip
            cursor={{ fill: "#ffffff08" }}
            contentStyle={{ background: PALETTE.surface, border: `1px solid ${PALETTE.line}`,
              borderRadius: 8, color: PALETTE.text, fontSize: 12 }}
            labelStyle={{ color: PALETTE.soft }} />
          <Bar dataKey={y} radius={[0, 3, 3, 0]}>
            {data.map((d, i) => (
              <Cell key={i} fill={d[y] < 0 ? PALETTE.warn : PALETTE.teal} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="kx-chartcap">{y}{unit ? ` · ${unit}` : ""} by {x}</div>
    </div>
  );
}

function Message({ m }) {
  const isUser = m.role === "user";
  return (
    <div className={`kx-msgrow ${isUser ? "user" : "bot"}`}>
      <div className="kx-msg">
        {!isUser && m.routed_to && (
          <div className="kx-badge">routed · {m.routed_to}</div>
        )}
        {!isUser && m.model && (
          <div className="kx-badge">model · {m.model}</div>
        )}
        {!isUser && m.rerouted_from && (
          <div className="kx-badge kx-badge-warn">
            ↻ rerouted from '{m.rerouted_from.skill_title}' (automatic review: {m.rerouted_from.reasoning})
          </div>
        )}
        {!isUser && m.routerCritic && m.routerCritic.verdict && m.routerCritic.verdict !== "not_evaluated" && (
          <div className={`kx-badge ${m.routerCritic.verdict === "questionable" ? "kx-badge-warn" : ""}`}>
            {m.routerCritic.verdict === "sound" ? "✓" : "⚠"} automatic review: {m.routerCritic.verdict}
            {m.routerCritic.reasoning ? ` — ${m.routerCritic.reasoning}` : ""}
          </div>
        )}
        {!isUser && m.verdict?.stance && (
          <div className={`kx-verdict kx-verdict-${m.verdict.stance}`}>
            stance · {m.verdict.stance}
            {m.verdict.defensive ? ` · least-bad: ${m.verdict.least_bad}` : ` · ${m.verdict.cell}`}
          </div>
        )}
        {m.text && <div className="kx-text">{m.text}</div>}
        {m.chart && <ChartView chart={m.chart} unit={m.units?.[m.chart.y]} />}
        {m.table && <DataTable table={m.table} units={m.units} />}
        {m.error && <div className="kx-error">{m.error}</div>}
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

  useEffect(() => () => { mountedRef.current = false; }, []);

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
      const { job_id } = await res.json();
      const d = await pollJob(job_id);
      setSession(d.session || null);
      setMessages((m) => [...m, {
        role: "bot", text: d.text, table: d.table, chart: d.chart,
        units: d.table_units, verdict: d.verdict,
        routed_to: d.routed_to, error: d.error, routerCritic: d.router_critic,
        model: d.model, rerouted_from: d.rerouted_from,
      }]);
    } catch (e) {
      setMessages((m) => [...m, {
        role: "bot",
        error: e instanceof TypeError
          ? `Couldn't reach the KAIROS engine at ${API}. Make sure the API is running (python3 run_api.py).`
          : e.message,
      }]);
    } finally {
      setBusy(false);
      setProgress(null);
    }
  }, [input, busy, quarter, live, model, pollJob, session]);

  const onKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  };

  return (
    <div className="kx-root">
      <style>{CSS}</style>

      {/* Sidebar */}
      <aside className="kx-side">
        <div className="kx-brand">
          <SignalMark />
          <div>
            <div className="kx-wordmark">KAIROS</div>
            <div className="kx-tagline">EU strategic foresight</div>
          </div>
        </div>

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
          {!modelsLive && (
            <small style={{ color: PALETTE.warn }}>
              Not connected to the API yet — model list unavailable; retrying…
            </small>
          )}
        </label>

        <label className="kx-toggle">
          <input type="checkbox" checked={live} disabled={busy}
            onChange={(e) => setLive(e.target.checked)} />
          <span>Live data</span>
        </label>

        <button className="kx-advbtn" onClick={() => setAdvanced((a) => !a)}>
          {advanced ? "▾" : "▸"} Advanced
        </button>
        {advanced && (
          <label className="kx-field">
            <span>Reference quarter</span>
            <input value={quarter} disabled={busy}
              onChange={(e) => setQuarter(e.target.value)} placeholder={currentQuarter()} />
            <small>Uses only data available up to this quarter — leave as the current
              quarter for the latest nowcast, or set an earlier one (e.g. 2021Q2) to see
              what the system would have said then.</small>
          </label>
        )}
        {busy && (
          <small className="kx-side-note">
            Settings locked while an answer is in progress — changing quarter/live
            mid-request could produce an answer that doesn't match what's shown here.
          </small>
        )}

        <div className="kx-side-foot">
          Decision-support analysis,<br />not investment advice.
        </div>
      </aside>

      {/* Main */}
      <main className="kx-main">
        {/* Lives here rather than in the sidebar so it survives the sidebar
            being hidden below 760px — otherwise the twin is unreachable on a
            narrow window. Navigation stays enabled while a question is in
            flight: the request and its messages live in this component, so
            coming back to Chat finds the answer waiting. */}
        <nav className="kx-tabs">
          <button className={view === "chat" ? "on" : ""}
            onClick={() => go("chat")}>Chat</button>
          <button className={view === "twin" ? "on" : ""}
            onClick={() => go("twin")}>Digital twin</button>
          {busy && view === "twin" && (
            <span className="kx-tabs-note">answering in Chat…</span>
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
              <SignalMark size={40} />
              <h1>What should we analyse?</h1>
              <p>Ask about any EU sector or country — forecasts, crisis risk,
                resilience, competition, valuation. Answers come with their numbers
                and their uncertainty.</p>
              <div className="kx-chips">
                {STARTERS.map((s) => (
                  <button key={s} className="kx-chip" onClick={() => send(s)}>{s}</button>
                ))}
              </div>

              <button className="kx-twincard" onClick={() => go("twin")}>
                <span className="kx-twincard-label">Digital twin</span>
                <span className="kx-twincard-text">
                  The stored state of an EU sector's network — current readings, what
                  changed since last time, and what-if scenarios.
                </span>
                <span className="kx-twincard-go">Open →</span>
              </button>
            </div>
          )}
          {messages.map((m, i) => <Message key={i} m={m} />)}
          {busy && (
            <div className="kx-msgrow bot">
              <div className="kx-msg kx-thinking">
                <span /> <span /> <span />
                {progress && (
                  <span className="kx-progress-text">
                    {progress.step} / {progress.total} · {progress.name}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="kx-composer">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKey}
            rows={1}
            placeholder="Ask about a sector or country — name the sector in your question if you want one…  (English & Greek supported)"
          />
          <button className="kx-send" onClick={() => send()} disabled={busy || !input.trim()}>
            Analyse
          </button>
        </div>
        </>
        )}
      </main>
    </div>
  );
}

const CSS = `
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&family=JetBrains+Mono:wght@400;500&display=swap');
:root { color-scheme: dark; }
* { box-sizing: border-box; }
.kx-root {
  display: grid; grid-template-columns: 270px 1fr; height: 100vh; width: 100%;
  background:
    radial-gradient(1200px 600px at 80% -10%, #15302d 0%, transparent 60%),
    ${PALETTE.ink};
  color: ${PALETTE.text};
  font-family: 'Inter', ui-sans-serif, system-ui, sans-serif;
  --serif: 'Newsreader', 'Iowan Old Style', Georgia, serif;
  --mono: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace;
}

/* Sidebar */
.kx-side {
  border-right: 1px solid ${PALETTE.line};
  padding: 22px 18px; display: flex; flex-direction: column; gap: 18px;
  background: linear-gradient(180deg, #0f201f 0%, transparent 100%);
}
.kx-brand { display: flex; align-items: center; gap: 11px; }
.kx-wordmark { font-family: var(--serif); font-size: 21px; font-weight: 600; letter-spacing: .04em; }
.kx-tagline { font-size: 11px; color: ${PALETTE.soft}; letter-spacing: .02em; margin-top: 1px; }
/* Page tabs — the app's primary navigation, in the main column so it stays
   reachable when the sidebar is hidden on narrow screens. */
.kx-tabs {
  display: flex; align-items: center; gap: 4px;
  padding: 0 8% ; border-bottom: 1px solid ${PALETTE.line}; flex: none;
}
.kx-tabs button {
  background: none; border: none; border-bottom: 2px solid transparent;
  color: ${PALETTE.soft}; padding: 15px 4px 12px; margin-right: 22px;
  font-family: var(--mono); font-size: 10.5px; letter-spacing: .12em;
  text-transform: uppercase; cursor: pointer; transition: .16s;
}
.kx-tabs button:hover { color: ${PALETTE.teal}; }
.kx-tabs button.on { color: ${PALETTE.teal}; border-bottom-color: ${PALETTE.teal}; }
.kx-tabs-note {
  margin-left: auto; font-family: var(--mono); font-size: 10px;
  color: ${PALETTE.soft}; letter-spacing: .04em;
}

/* Welcome-screen entry point into the twin. */
.kx-twincard {
  display: block; width: 100%; text-align: left; margin-top: 26px;
  background: ${PALETTE.surface}; border: 1px solid ${PALETTE.line};
  border-radius: 12px; padding: 16px 18px; cursor: pointer;
  font-family: inherit; color: ${PALETTE.text}; transition: .16s;
}
.kx-twincard:hover { border-color: ${PALETTE.teal}; transform: translateY(-1px); }
.kx-twincard-label {
  display: block; font-family: var(--mono); font-size: 10px; letter-spacing: .12em;
  text-transform: uppercase; color: ${PALETTE.teal}; margin-bottom: 7px;
}
.kx-twincard-text {
  display: block; font-size: 13px; line-height: 1.55; color: ${PALETTE.soft};
}
.kx-twincard-go {
  display: block; margin-top: 10px; font-size: 12.5px; color: ${PALETTE.teal};
}
.kx-field { display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: ${PALETTE.soft}; }
.kx-field span { text-transform: uppercase; letter-spacing: .12em; font-size: 10px; font-family: var(--mono); }
.kx-field select, .kx-field input {
  background: ${PALETTE.surface}; border: 1px solid ${PALETTE.line}; color: ${PALETTE.text};
  border-radius: 8px; padding: 9px 10px; font-size: 13px; font-family: inherit; outline: none;
}
.kx-field select:focus, .kx-field input:focus { border-color: ${PALETTE.teal}; }
.kx-field select:disabled, .kx-field input:disabled { opacity: .5; cursor: not-allowed; }
.kx-field small { color: ${PALETTE.soft}; font-size: 11px; line-height: 1.4; }
.kx-side-note {
  font-size: 11px; color: ${PALETTE.warn}; line-height: 1.4; font-style: italic;
}
.kx-toggle { display: flex; align-items: center; gap: 9px; font-size: 13px; cursor: pointer; color: ${PALETTE.text}; }
.kx-toggle input { accent-color: ${PALETTE.teal}; width: 15px; height: 15px; }
.kx-toggle input:disabled { opacity: .5; cursor: not-allowed; }
.kx-advbtn {
  background: none; border: none; color: ${PALETTE.soft}; text-align: left; cursor: pointer;
  font-family: var(--mono); font-size: 11px; letter-spacing: .08em; text-transform: uppercase; padding: 0;
}
.kx-advbtn:hover { color: ${PALETTE.teal}; }
.kx-side-foot {
  margin-top: auto; font-size: 11px; color: ${PALETTE.soft}; line-height: 1.5;
  border-top: 1px solid ${PALETTE.line}; padding-top: 14px; font-style: italic;
}

/* Main */
.kx-main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.kx-thread { flex: 1; overflow-y: auto; padding: 30px 8% 12px; scroll-behavior: smooth; }
.kx-thread::-webkit-scrollbar { width: 9px; }
.kx-thread::-webkit-scrollbar-thumb { background: ${PALETTE.line}; border-radius: 9px; }

.kx-welcome { max-width: 560px; margin: 9vh auto 0; text-align: center; }
.kx-welcome h1 { font-family: var(--serif); font-weight: 600; font-size: 30px; margin: 18px 0 10px; letter-spacing: -.01em; }
.kx-welcome p { color: ${PALETTE.soft}; line-height: 1.6; font-size: 14px; margin: 0 auto 26px; max-width: 460px; }
.kx-chips { display: flex; flex-wrap: wrap; gap: 9px; justify-content: center; }
.kx-chip {
  background: ${PALETTE.surface}; border: 1px solid ${PALETTE.line}; color: ${PALETTE.text};
  padding: 9px 14px; border-radius: 20px; font-size: 12.5px; cursor: pointer; transition: .16s;
  font-family: inherit;
}
.kx-chip:hover { border-color: ${PALETTE.teal}; color: ${PALETTE.teal}; transform: translateY(-1px); }

.kx-msgrow { display: flex; margin: 16px 0; }
.kx-msgrow.user { justify-content: flex-end; }
.kx-msg { max-width: 76%; }
.kx-msgrow.user .kx-msg {
  background: ${PALETTE.tealDim}; color: #fff; padding: 11px 15px; border-radius: 14px 14px 4px 14px;
  font-size: 14px; line-height: 1.5;
}
.kx-msgrow.bot .kx-msg {
  background: ${PALETTE.surface}; border: 1px solid ${PALETTE.line};
  padding: 14px 16px; border-radius: 14px 14px 14px 4px;
}
.kx-badge {
  font-family: var(--mono); font-size: 10px; letter-spacing: .06em; color: ${PALETTE.teal};
  text-transform: lowercase; margin-bottom: 8px; opacity: .85;
}
.kx-badge-warn { color: ${PALETTE.warn}; text-transform: none; }
.kx-text { font-size: 14px; line-height: 1.62; white-space: pre-wrap; }
.kx-error { color: ${PALETTE.warn}; font-size: 13px; line-height: 1.5; }

.kx-tablewrap { margin-top: 12px; overflow-x: auto; border: 1px solid ${PALETTE.line}; border-radius: 8px; }
.kx-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 11.5px; }
.kx-table th {
  text-align: left; padding: 8px 11px; background: #0c1c1c; color: ${PALETTE.soft};
  text-transform: uppercase; letter-spacing: .06em; font-size: 10px; font-weight: 500;
  border-bottom: 1px solid ${PALETTE.line}; white-space: nowrap;
}
.kx-table td { padding: 7px 11px; border-bottom: 1px solid #142b2b; color: ${PALETTE.text}; white-space: nowrap; }
.kx-table tr:last-child td { border-bottom: none; }
.kx-table tr:hover td { background: #ffffff05; }
.kx-tablenote { padding: 7px 11px; font-size: 11px; color: ${PALETTE.soft}; font-family: var(--mono); }
.kx-chart { margin-top: 12px; }
.kx-chart, .kx-chart * { user-select: none; -webkit-user-select: none; }
.kx-chartcap { font-size: 11px; color: ${PALETTE.soft}; font-family: var(--mono); padding: 2px 0 0 8px; }
.kx-unit { opacity: .7; text-transform: none; letter-spacing: 0; font-weight: 400; }
.kx-verdict { display: inline-block; margin: 0 0 8px; padding: 3px 9px; border-radius: 999px; font-size: 11px;
  font-family: var(--mono); text-transform: uppercase; letter-spacing: .06em;
  border: 1px solid ${PALETTE.line}; color: ${PALETTE.text}; }
.kx-verdict-EXERCISE { border-color: ${PALETTE.teal}; color: ${PALETTE.teal}; }
.kx-verdict-HOLD, .kx-verdict-ABANDON { border-color: ${PALETTE.warn}; color: ${PALETTE.warn}; }

.kx-thinking { display: inline-flex; gap: 5px; align-items: center; }
.kx-thinking span {
  width: 6px; height: 6px; border-radius: 50%; background: ${PALETTE.teal};
  animation: kxb 1.2s infinite ease-in-out;
}
.kx-thinking span:nth-child(2) { animation-delay: .2s; }
.kx-thinking span:nth-child(3) { animation-delay: .4s; }
@keyframes kxb { 0%, 60%, 100% { opacity: .25; transform: translateY(0); } 30% { opacity: 1; transform: translateY(-3px); } }
.kx-progress-text {
  margin-left: 10px; font-family: var(--mono); font-size: 11px; color: ${PALETTE.soft};
  letter-spacing: .02em;
}

.kx-composer {
  display: flex; gap: 10px; align-items: flex-end; padding: 14px 8% 22px;
  border-top: 1px solid ${PALETTE.line}; background: linear-gradient(0deg, ${PALETTE.ink}, transparent);
}
.kx-composer textarea {
  flex: 1; resize: none; background: ${PALETTE.surface}; border: 1px solid ${PALETTE.line};
  color: ${PALETTE.text}; border-radius: 12px; padding: 13px 15px; font-size: 14px; font-family: inherit;
  line-height: 1.5; max-height: 160px; outline: none;
}
.kx-composer textarea:focus { border-color: ${PALETTE.teal}; }
.kx-send {
  background: ${PALETTE.teal}; color: #06201c; border: none; border-radius: 12px;
  padding: 13px 22px; font-size: 14px; font-weight: 600; cursor: pointer; font-family: inherit;
  transition: .16s; white-space: nowrap;
}
.kx-send:hover:not(:disabled) { background: #3ed0b6; }
.kx-send:disabled { opacity: .4; cursor: not-allowed; }

@media (max-width: 760px) {
  .kx-root { grid-template-columns: 1fr; }
  .kx-side { display: none; }
  .kx-thread { padding: 22px 18px 12px; }
  .kx-tabs { padding: 0 18px; }
  .kx-composer { padding: 12px 18px 18px; }
  .kx-msg { max-width: 90%; }
}
`;
