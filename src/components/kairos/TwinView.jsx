import { Button } from "@/components/ui/button";
import React, { useState, useEffect, useCallback } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
} from "recharts";
import { API, AUTH_HEADERS, PALETTE } from "./config";

/**
 * KAIROS — digital-twin view.
 *
 * Reads the twin endpoints in kairos/api.py:
 *   GET  {API}/twin?sector&quarter        -> stored state (404 if never synced)
 *   POST {API}/twin/sync                  -> new vintage
 *   GET  {API}/twin/history?sector        -> vintage log
 *   GET  {API}/twin/diff?sector&from&to   -> what moved between two vintages
 *   POST {API}/twin/simulate              -> counterfactual (never mutates)
 *   POST {API}/twin/simulate/batch        -> Monte Carlo batch of counterfactuals
 *   GET  {API}/twin/alerts?sector         -> persisted newly-entered-alert log
 *   GET  {API}/twin/portfolio?sectors     -> read-only cross-sector risk view
 *   GET  {API}/twin/calibration?sector    -> backtest vs. realized annual VA_Q
 *
 * Deliberately not built on /ask: the twin is state, not a question. Every
 * panel here shows the same stored object addressed by (sector, quarter), so
 * what a user reads is exactly what was persisted — snapshot_id included.
 */

const JSON_HEADERS = { "Content-Type": "application/json", ...AUTH_HEADERS };

function pct(v) {
  return typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—";
}
function num(v, d = 3) {
  return typeof v === "number" ? v.toFixed(d) : "—";
}
function signed(v, d = 3) {
  return typeof v === "number" ? `${v >= 0 ? "+" : ""}${v.toFixed(d)}` : "—";
}

/** Big single-number readout. */
function Stat({ label, value, note, tone }) {
  return (
    <div className={`tw-stat${tone === PALETTE.warn ? " warn" : tone === PALETTE.teal ? " ok" : ""}`}>
      <div className="tw-stat-label">{label}</div>
      <div className="tw-stat-value" style={tone ? { color: tone } : undefined}>{value}</div>
      {note && <div className="tw-stat-note">{note}</div>}
    </div>
  );
}

function Section({ title, subtitle, right, children }) {
  return (
    <section className="tw-section">
      <div className="tw-section-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}

/** Cell table + bar chart of the current state. */
function CellPanel({ cells, yearsAhead }) {
  const rows = Object.entries(cells || {})
    .map(([country, v]) => ({ country, ...v }))
    .sort((a, b) => (b.crisis_prob ?? 0) - (a.crisis_prob ?? 0));
  if (!rows.length) return null;
  const chartData = rows.map((r) => ({ country: r.country, crisis_prob: r.crisis_prob }));
  return (
    <>
      <div className="tw-chart">
        <ResponsiveContainer width="100%" height={Math.min(40 + rows.length * 20, 460)}>
          <BarChart data={chartData} layout="vertical"
            margin={{ top: 4, right: 18, bottom: 4, left: 8 }}>
            <CartesianGrid horizontal={false} stroke={PALETTE.line} />
            <XAxis type="number" domain={[0, 1]} tick={{ fill: PALETTE.soft, fontSize: 12 }}
              stroke={PALETTE.line} />
            <YAxis type="category" dataKey="country" width={54}
              tick={{ fill: PALETTE.soft, fontSize: 12 }} stroke={PALETTE.line} />
            <Tooltip cursor={{ fill: PALETTE.wash }}
              contentStyle={{ background: PALETTE.surface, border: `1px solid ${PALETTE.line}`,
                borderRadius: 8, color: PALETTE.text, fontSize: 13 }}
              labelStyle={{ color: PALETTE.soft }} itemStyle={{ color: PALETTE.text }} />
            <Bar dataKey="crisis_prob" radius={[0, 3, 3, 0]}>
              {chartData.map((d, i) => (
                <Cell key={i} fill={d.crisis_prob > 0.55 ? PALETTE.warn : PALETTE.teal} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div tabIndex={0} className="kx-tablewrap">
        <table className="kx-table">
          <thead>
            <tr>
              <th>Country</th><th>VoC</th><th>Crisis prob</th><th>Growth</th>
              <th>Supply risk</th><th>Binding tier</th>
              <th title="Revealed Comparative Advantage for this sector — >1 means genuine sector specialization, not just economic size">RCA</th>
              <th title="Net FDI inflow for this sector, OECD BMD4 (USD million)">FDI ($M)</th>
              <th title="Top export destination for this sector group, Eurostat bilateral trade">Top export mkt</th>
              <th title="Real LSTM growth forecast for the vintage's reference quarter — only present when that quarter is in the future">
                Growth forecast{yearsAhead ? ` (+${yearsAhead}y)` : ""}
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.country}>
                <td>{r.country}</td>
                <td>{r.voc ?? "—"}</td>
                <td style={r.crisis_prob > 0.55 ? { color: PALETTE.warn } : undefined}>
                  {num(r.crisis_prob)}
                </td>
                <td>{num(r.nowcast_growth, 4)}</td>
                <td>{num(r.supply_risk, 1)}</td>
                <td>{r.binding_tier ?? "—"}</td>
                <td style={r.rca > 1 ? { color: PALETTE.teal } : undefined}>
                  {r.rca != null ? num(r.rca, 2) : "—"}
                </td>
                <td>{r.fdi_net_inflow_usd_m != null ? num(r.fdi_net_inflow_usd_m, 0) : "—"}</td>
                <td>{r.top_export_partner ?? "—"}</td>
                <td>{r.growth_forecast != null ? num(r.growth_forecast, 4) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

/** Vintage log + a two-vintage comparison. */
function HistoryPanel({ sector, vintages, onError }) {
  const quarters = [...new Set(vintages.map((v) => v.quarter))].sort();
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [diff, setDiff] = useState(null);
  const [busy, setBusy] = useState(false);
  const [showAllMovers, setShowAllMovers] = useState(false);

  // Default the comparison to the widest span we hold, so the control is
  // useful on first open rather than requiring two picks before it does
  // anything.
  useEffect(() => {
    if (quarters.length >= 2) {
      setFrom((f) => (quarters.includes(f) ? f : quarters[0]));
      setTo((t) => (quarters.includes(t) ? t : quarters[quarters.length - 1]));
    }
    setDiff(null);
  }, [sector, quarters.join(",")]);

  const runDiff = async () => {
    if (!from || !to || from === to) return;
    setBusy(true); setDiff(null); setShowAllMovers(false);
    try {
      const res = await fetch(
        `${API}/twin/diff?sector=${sector}&from_quarter=${from}&to_quarter=${to}`,
        { headers: { ...AUTH_HEADERS } });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      setDiff(body);
    } catch (e) {
      onError(String(e.message || e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div tabIndex={0} className="kx-tablewrap">
        <table className="kx-table">
          <thead>
            <tr>
              <th>Synced (UTC)</th><th>Quarter</th><th>Snapshot</th><th>Changed</th>
              <th>Macro CP</th><th>Alerts</th><th>Live</th><th>Code</th>
            </tr>
          </thead>
          <tbody>
            {[...vintages].reverse().map((v, i) => (
              <tr key={i}>
                <td>{(v.vintage || "").replace("T", " ").replace("+00:00", "")}</td>
                <td>{v.quarter}</td>
                <td>{v.snapshot_id}</td>
                <td style={v.changed ? { color: PALETTE.teal } : { color: PALETTE.soft }}>
                  {v.changed ? "changed" : "identical"}
                </td>
                <td>{num(v.macro_crisis_prob)}</td>
                <td>{v.n_alerts}</td>
                <td>{v.live ? "live" : "offline"}</td>
                <td>{v.code_version}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {quarters.length >= 2 && (
        <div className="tw-controls">
          <label className="tw-ctl">
            <span>Compare</span>
            <select value={from} onChange={(e) => setFrom(e.target.value)}>
              {quarters.map((q) => <option key={q} value={q}>{q}</option>)}
            </select>
          </label>
          <label className="tw-ctl">
            <span>with</span>
            <select value={to} onChange={(e) => setTo(e.target.value)}>
              {quarters.map((q) => <option key={q} value={q}>{q}</option>)}
            </select>
          </label>
          <Button variant="kairos" className="tw-btn" onClick={runDiff} disabled={busy || from === to}>
            {busy ? "Comparing…" : "Compare"}
          </Button>
        </div>
      )}

      {diff && (
        <div className="tw-diff">
          <p className="tw-interp">{diff.interpretation}</p>
          {diff.top_movers?.length > 0 && (() => {
            const allPresent = (diff.cells || [])
              .filter((c) => c.status === "present")
              .sort((a, b) => Math.abs(b.d_crisis_prob ?? 0) - Math.abs(a.d_crisis_prob ?? 0));
            const addedRemoved = (diff.cells || []).filter((c) => c.status !== "present");
            const shown = showAllMovers ? allPresent : diff.top_movers;
            const hiddenCount = allPresent.length - diff.top_movers.length;
            return (
              <>
                <div tabIndex={0} className="kx-tablewrap">
                  <table className="kx-table">
                    <thead>
                      <tr>
                        <th>Country</th><th>Δ crisis prob</th><th>Δ growth</th>
                        <th>Δ supply risk</th><th>Δ RCA</th><th>Δ FDI ($M)</th>
                        <th>Δ growth forecast</th>
                      </tr>
                    </thead>
                    <tbody>
                      {shown.map((m) => (
                        <tr key={m.country}>
                          <td>{m.country}</td>
                          <td style={{ color: m.d_crisis_prob > 0 ? PALETTE.warn : PALETTE.teal }}>
                            {signed(m.d_crisis_prob)}
                          </td>
                          <td>{signed(m.d_nowcast_growth, 4)}</td>
                          <td>{signed(m.d_supply_risk, 1)}</td>
                          <td>{m.d_rca != null ? signed(m.d_rca, 2) : "—"}</td>
                          <td>{m.d_fdi_net_inflow_usd_m != null ? signed(m.d_fdi_net_inflow_usd_m, 0) : "—"}</td>
                          <td>{m.d_growth_forecast != null ? signed(m.d_growth_forecast, 4) : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {hiddenCount > 0 && (
                  <Button variant="kairos" className="tw-purpose-reopen" style={{ marginTop: 8 }}
                    onClick={() => setShowAllMovers((v) => !v)}>
                    {showAllMovers
                      ? "Show top 5 only ↑"
                      : `Show all ${allPresent.length} countries ↓ (${hiddenCount} more)`}
                  </Button>
                )}
                {addedRemoved.length > 0 && (
                  <p className="tw-fine">
                    {addedRemoved.map((c) => `${c.country} (${c.status})`).join(", ")}
                  </p>
                )}
              </>
            );
          })()}
          {diff.export_market_shifts?.length > 0 && (
            <p className="tw-interp">
              Export market shifted for {diff.export_market_shifts.map((m, i) => (
                <span key={m.country}>
                  {i > 0 && ", "}<b>{m.country}</b> ({m.from}→{m.to})
                </span>
              ))}.
            </p>
          )}
          {diff.news_context?.length > 0 && (
            <div className="tw-news">
              <p className="tw-news-label">Recent headlines (unverified news, not a computed fact)</p>
              <ul className="tw-news-list">
                {diff.news_context.map((a, i) => (
                  <li key={i}>
                    <strong>{a.title}</strong>{a.source ? ` — ${a.source}` : ""}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </>
  );
}

/** Counterfactual controls + result. */
function SimulatePanel({ sector, quarter, countryList, onError }) {
  const [crisis, setCrisis] = useState(0.2);
  const [conc, setConc] = useState(0);
  const [cpi, setCpi] = useState(0);
  const [scope, setScope] = useState([]);
  const [idioCountry, setIdioCountry] = useState("");
  const [idioSize, setIdioSize] = useState(0.3);
  const [diffusion, setDiffusion] = useState(true);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setResult(null); setScope([]); setIdioCountry("");
  }, [sector, quarter]);

  const run = async () => {
    setBusy(true); setResult(null);
    try {
      const res = await fetch(`${API}/twin/simulate`, {
        method: "POST", headers: JSON_HEADERS,
        body: JSON.stringify({
          sector, quarter,
          crisis_prob_delta: crisis,
          concentration_delta: conc,
          cpi_delta: cpi,
          countries: scope.length ? scope : null,
          idio_crisis_prob_delta: idioCountry ? { [idioCountry]: idioSize } : null,
          network_diffusion: diffusion,
        }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      setResult(body);
    } catch (e) {
      onError(String(e.message || e));
    } finally {
      setBusy(false);
    }
  };

  const toggleCountry = (c) =>
    setScope((s) => (s.includes(c) ? s.filter((x) => x !== c) : [...s, c]));

  return (
    <>
      <div className="tw-sliders">
        <label className="tw-slider">
          <span>Macro crisis probability <b>{signed(crisis, 2)}</b></span>
          <input type="range" min="-0.5" max="0.5" step="0.05" value={crisis}
            onChange={(e) => setCrisis(parseFloat(e.target.value))} />
          <small>Moves the common factor every cell loads on — system-wide by
            definition, so the country scope below does not restrict it.</small>
        </label>
        <label className="tw-slider">
          <span>Supplier concentration <b>{signed(conc, 2)}</b></span>
          <input type="range" min="-0.3" max="0.3" step="0.05" value={conc}
            onChange={(e) => setConc(parseFloat(e.target.value))} />
          <small>Tier-1 concentration: higher means fewer, larger suppliers.</small>
        </label>
        <label className="tw-slider">
          <span>Institutional quality (CPI) <b>{signed(cpi, 1)}</b></span>
          <input type="range" min="-20" max="20" step="1" value={cpi}
            onChange={(e) => setCpi(parseFloat(e.target.value))} />
          <small>Corruption Perceptions Index points.</small>
        </label>
      </div>

      <div className="tw-scope">
        <div className="tw-scope-label">
          Idiosyncratic shock — one country, e.g. a political crisis
        </div>
        <div className="tw-idio-row">
          <select value={idioCountry} onChange={(e) => setIdioCountry(e.target.value)}>
            <option value="">none</option>
            {countryList.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
          {idioCountry && (
            <>
              <label className="tw-slider tw-idio-size">
                <span>Size <b>{signed(idioSize, 2)}</b></span>
                <input type="range" min="-0.5" max="0.5" step="0.05" value={idioSize}
                  onChange={(e) => setIdioSize(parseFloat(e.target.value))} />
              </label>
              <label className="tw-idio-diffuse">
                <input type="checkbox" checked={diffusion}
                  onChange={(e) => setDiffusion(e.target.checked)} />
                <span>Spread along Granger links (network diffusion)</span>
              </label>
            </>
          )}
        </div>
        {idioCountry && (
          <small className="tw-fine" style={{ margin: "8px 0 0" }}>
            With diffusion on, {idioCountry}'s shock also nudges any country it
            significantly (Granger-)leads in this sector, damped so a
            neighbour never absorbs more than 35% of the direct shock.
          </small>
        )}
      </div>

      <div className="tw-scope">
        <div className="tw-scope-label">
          Structural shocks apply to {scope.length ? `${scope.length} selected` : "all"} cells
        </div>
        <div className="tw-chips">
          {countryList.map((c) => (
            <Button variant="kairos" key={c}
              aria-pressed={scope.includes(c)}
              className={`tw-chip ${scope.includes(c) ? "on" : ""}`}
              onClick={() => toggleCountry(c)}>{c}</Button>
          ))}
          {scope.length > 0 && (
            <Button variant="kairos" className="tw-chip clear" onClick={() => setScope([])}>clear</Button>
          )}
        </div>
      </div>

      <Button variant="kairos" className="tw-btn primary" onClick={run} disabled={busy}>
        {busy ? "Running…" : "Run counterfactual"}
      </Button>

      {result && (
        <div className="tw-diff">
          <p className="tw-interp">{result.interpretation}</p>
          {result.network_diffusion?.edges_fired?.length > 0 && (
            <p className="tw-fine">
              Network diffusion: {result.network_diffusion.edges_fired.map((e, i) => (
                <span key={i}>
                  {i > 0 && ", "}<b>{e.cause}</b> → <b>{e.effect}</b>
                  {" "}({signed(e.propagated_delta, 3)})
                </span>
              ))}.
            </p>
          )}
          <div tabIndex={0} className="kx-tablewrap">
            <table className="kx-table">
              <thead>
                <tr>
                  <th>Country</th><th>Crisis prob</th><th>Shocked</th><th>Δ</th>
                  <th>Growth</th><th>Shocked</th><th>Δ supply risk</th>
                </tr>
              </thead>
              <tbody>
                {result.cells.map((r) => (
                  <tr key={r.country}>
                    <td>{r.country}</td>
                    <td>{num(r.crisis_prob)}</td>
                    <td style={result.newly_on_alert.includes(r.country)
                      ? { color: PALETTE.warn } : undefined}>
                      {num(r.crisis_prob_shocked)}
                    </td>
                    <td style={{ color: r.d_crisis_prob > 0 ? PALETTE.warn : PALETTE.soft }}>
                      {signed(r.d_crisis_prob)}
                    </td>
                    <td>{num(r.growth, 4)}</td>
                    <td>{num(r.growth_shocked, 4)}</td>
                    <td>{signed(r.d_supply_risk, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}

/** Batch Monte Carlo: many sampled shocks against the twin, summarized as a
 * 95% band per country (POST {API}/twin/simulate/batch) — same local-state
 * shape as SimulatePanel (busy/result/run), rendered as distributional
 * output instead of a single-row table since each scenario samples its own
 * shock rather than applying one fixed shift. */
function BatchSimulatePanel({ sector, quarter, onError }) {
  const [crisisMean, setCrisisMean] = useState(0.2);
  const [crisisSd, setCrisisSd] = useState(0.1);
  const [nScenarios, setNScenarios] = useState(300);
  const [idioProb, setIdioProb] = useState(0);
  const [idioMean, setIdioMean] = useState(0.3);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { setResult(null); }, [sector, quarter]);

  const run = async () => {
    setBusy(true); setResult(null);
    try {
      const res = await fetch(`${API}/twin/simulate/batch`, {
        method: "POST", headers: JSON_HEADERS,
        body: JSON.stringify({
          sector, quarter,
          n_scenarios: nScenarios,
          crisis_prob_delta: crisisMean,
          crisis_prob_delta_sd: crisisSd,
          idio_prob: idioProb,
          idio_crisis_prob_delta_mean: idioMean,
        }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      setResult(body);
    } catch (e) {
      onError(String(e.message || e));
    } finally {
      setBusy(false);
    }
  };

  const chartData = result
    ? Object.entries(result.cells)
        .map(([country, v]) => ({
          country,
          range: [v.crisis_prob_shocked.ci_low, v.crisis_prob_shocked.ci_high],
          point: v.crisis_prob_shocked.point,
          p_newly_on_alert: v.p_newly_on_alert,
          p_idio_shock_realized: v.p_idio_shock_realized,
        }))
        .sort((a, b) => b.point - a.point)
    : [];
  const hasIdio = chartData.some((d) => d.p_idio_shock_realized !== undefined);

  return (
    <>
      <div className="tw-sliders">
        <label className="tw-slider">
          <span>Crisis-prob shock mean <b>{signed(crisisMean, 2)}</b></span>
          <input type="range" min="-0.5" max="0.5" step="0.05" value={crisisMean}
            onChange={(e) => setCrisisMean(parseFloat(e.target.value))} />
        </label>
        <label className="tw-slider">
          <span>Crisis-prob shock spread (sd) <b>{num(crisisSd, 2)}</b></span>
          <input type="range" min="0" max="0.4" step="0.02" value={crisisSd}
            onChange={(e) => setCrisisSd(parseFloat(e.target.value))} />
          <small>Each of the N scenarios samples its own shock from
            Normal(mean, sd) plus its own structural noise draw — a genuine
            Monte Carlo batch, not N repeats of one fixed shock.</small>
        </label>
        <label className="tw-slider">
          <span>Scenarios <b>{nScenarios}</b></span>
          <input type="range" min="10" max="2000" step="10" value={nScenarios}
            onChange={(e) => setNScenarios(parseInt(e.target.value, 10))} />
        </label>
        <label className="tw-slider">
          <span>Idiosyncratic shock probability <b>{pct(idioProb)}</b></span>
          <input type="range" min="0" max="0.5" step="0.05" value={idioProb}
            onChange={(e) => setIdioProb(parseFloat(e.target.value))} />
          <small>Per scenario, EACH country independently has this chance of
            its own extra shock (e.g. a single country's political crisis) —
            on top of the shared EU-wide shock above. 0 = off (every country
            moves only with the common shock, as before).</small>
        </label>
        {idioProb > 0 && (
          <label className="tw-slider">
            <span>Idiosyncratic shock size <b>{signed(idioMean, 2)}</b></span>
            <input type="range" min="-0.5" max="0.5" step="0.05" value={idioMean}
              onChange={(e) => setIdioMean(parseFloat(e.target.value))} />
          </label>
        )}
      </div>

      <Button variant="kairos" className="tw-btn primary" onClick={run} disabled={busy}>
        {busy ? "Running…" : "Run Monte Carlo"}
      </Button>

      {result && (
        <div className="tw-diff">
          <p className="tw-interp">{result.interpretation}</p>
          <div className="tw-chart">
            <ResponsiveContainer width="100%"
              height={Math.min(40 + chartData.length * 20, 460)}>
              <BarChart data={chartData} layout="vertical"
                margin={{ top: 4, right: 18, bottom: 4, left: 8 }}>
                <CartesianGrid horizontal={false} stroke={PALETTE.line} />
                <XAxis type="number" domain={[0, 1]}
                  tick={{ fill: PALETTE.soft, fontSize: 12 }} stroke={PALETTE.line} />
                <YAxis type="category" dataKey="country" width={54}
                  tick={{ fill: PALETTE.soft, fontSize: 12 }} stroke={PALETTE.line} />
                <Tooltip cursor={{ fill: PALETTE.wash }}
                  contentStyle={{ background: PALETTE.surface,
                    border: `1px solid ${PALETTE.line}`, borderRadius: 8,
                    color: PALETTE.text, fontSize: 13 }}
                  labelStyle={{ color: PALETTE.soft }} itemStyle={{ color: PALETTE.text }}
                  formatter={(v, k, p) => [`${num(p.payload.point)} (95% band shown)`,
                    "crisis prob (shocked)"]} />
                <Bar dataKey="range" radius={[3, 3, 3, 3]}>
                  {chartData.map((d, i) => (
                    <Cell key={i}
                      fill={d.p_newly_on_alert > 0.3 ? PALETTE.warn : PALETTE.teal} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div tabIndex={0} className="kx-tablewrap">
            <table className="kx-table">
              <thead>
                <tr>
                  <th>Country</th><th>Point</th><th>95% band</th>
                  <th>P(newly on alert)</th>
                  {hasIdio && <th>P(idio shock)</th>}
                </tr>
              </thead>
              <tbody>
                {chartData.map((r) => (
                  <tr key={r.country}>
                    <td>{r.country}</td>
                    <td>{num(r.point)}</td>
                    <td>[{num(r.range[0])}, {num(r.range[1])}]</td>
                    <td style={r.p_newly_on_alert > 0.3 ? { color: PALETTE.warn } : undefined}>
                      {pct(r.p_newly_on_alert)}
                    </td>
                    {hasIdio && <td>{pct(r.p_idio_shock_realized)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}

/** Persisted log of newly-crossed alert lines (GET {API}/twin/alerts) — each
 * entry is one watch_once() tick (the --loop CLI / watch_twin.command) that
 * found a country newly entering alert since the previous sync. */
function AlertsPanel({ sector, onError }) {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let live = true;
    setLoading(true);
    fetch(`${API}/twin/alerts?sector=${sector}`, { headers: { ...AUTH_HEADERS } })
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
        return body;
      })
      .then((body) => { if (live) setRows((body.alerts || []).slice().reverse()); })
      .catch((e) => onError(String(e.message || e)))
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [sector]);

  if (loading) return <div className="tw-note">Reading alert log…</div>;
  if (!rows.length) {
    return (
      <p className="tw-fine">
        No alerts logged yet for sector {sector}. Run{" "}
        <code>python -m kairos.core.twin --sector {sector} --loop 3600</code>{" "}
        (or double-click <code>watch_twin.command</code>) to start watching for
        countries newly crossing the alert line between syncs.
      </p>
    );
  }
  return (
    <div tabIndex={0} className="kx-tablewrap">
      <table className="kx-table">
        <thead>
          <tr><th>When (UTC)</th><th>Quarter</th><th>Entered alert</th>
            <th>Left alert</th><th>Macro CP</th></tr>
        </thead>
        <tbody>
          {rows.map((a, i) => (
            <tr key={i}>
              <td>{(a.ts || "").replace("T", " ").replace("+00:00", "")}</td>
              <td>{a.quarter}</td>
              <td style={{ color: PALETTE.warn }}>{(a.entered_alert || []).join(", ")}</td>
              <td>{(a.left_alert || []).join(", ") || "—"}</td>
              <td>{a.macro_crisis_prob?.from} → {a.macro_crisis_prob?.to}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Read-only cross-sector view (GET {API}/twin/portfolio) — which sector
 * currently carries the most systemic risk, and which countries are on
 * alert in more than one sector at once. Never syncs. */
function PortfolioPanel({ quarter, onError }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let live = true;
    setLoading(true);
    const qs = quarter ? `?quarter=${quarter}` : "";
    fetch(`${API}/twin/portfolio${qs}`, { headers: { ...AUTH_HEADERS } })
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
        return body;
      })
      .then((body) => { if (live) setData(body); })
      .catch((e) => onError(String(e.message || e)))
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [quarter]);

  if (loading) return <div className="tw-note">Reading stored twins across sectors…</div>;
  if (!data) return null;

  const chartData = (data.per_sector || []).map((r) => ({
    sector: r.sector, crisis_prob: r.macro_crisis_prob ?? 0, n_alert_cells: r.n_alert_cells,
  }));

  return (
    <>
      <p className="tw-interp">{data.interpretation}</p>
      {chartData.length > 0 && (
        <div className="tw-chart">
          <ResponsiveContainer width="100%" height={Math.min(40 + chartData.length * 22, 340)}>
            <BarChart data={chartData} layout="vertical"
              margin={{ top: 4, right: 18, bottom: 4, left: 8 }}>
              <CartesianGrid horizontal={false} stroke={PALETTE.line} />
              <XAxis type="number" domain={[0, 1]} tick={{ fill: PALETTE.soft, fontSize: 12 }}
                stroke={PALETTE.line} />
              <YAxis type="category" dataKey="sector" width={40}
                tick={{ fill: PALETTE.soft, fontSize: 12 }} stroke={PALETTE.line} />
              <Tooltip cursor={{ fill: PALETTE.wash }}
                contentStyle={{ background: PALETTE.surface, border: `1px solid ${PALETTE.line}`,
                  borderRadius: 8, color: PALETTE.text, fontSize: 13 }}
                labelStyle={{ color: PALETTE.soft }} itemStyle={{ color: PALETTE.text }} />
              <Bar dataKey="crisis_prob" radius={[0, 3, 3, 0]}>
                {chartData.map((d, i) => (
                  <Cell key={i} fill={d.crisis_prob > 0.55 ? PALETTE.warn : PALETTE.teal} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      {data.cross_sector_alert_countries?.length > 0 && (
        <div tabIndex={0} className="kx-tablewrap">
          <table className="kx-table">
            <thead><tr><th>Country</th><th># sectors on alert</th><th>Sectors</th></tr></thead>
            <tbody>
              {data.cross_sector_alert_countries.map((r) => (
                <tr key={r.country}>
                  <td style={{ color: PALETTE.warn }}>{r.country}</td>
                  <td>{r.n_sectors_on_alert}</td>
                  <td>{r.sectors.join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data.sectors_missing?.length > 0 && (
        <p className="tw-fine">
          Not yet synced: {data.sectors_missing.join(", ")}.
        </p>
      )}
    </>
  );
}

/** Backtest of this sector's stored vintages against realized annual VA_Q
 * (GET {API}/twin/calibration) — honestly shows "not enough data yet" until
 * a stored vintage has a matching realized figure. */
function CalibrationPanel({ sector, onError }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let live = true;
    setLoading(true);
    fetch(`${API}/twin/calibration?sector=${sector}`, { headers: { ...AUTH_HEADERS } })
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
        return body;
      })
      .then((body) => { if (live) setData(body); })
      .catch((e) => onError(String(e.message || e)))
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [sector]);

  if (loading) return <div className="tw-note">Backtesting stored vintages…</div>;
  if (!data) return null;
  const g = data.growth, cp = data.crisis_prob;

  if (!g.usable) {
    return <p className="tw-fine">{g.note}</p>;
  }
  return (
    <>
      <div className="tw-stats">
        <Stat label="Growth MAE" value={num(g.mae, 3)} note={`${g.n_observations} observations`} />
        <Stat label="Growth bias" value={signed(g.bias, 3)}
          note={g.bias > 0 ? "over-predicting" : g.bias < 0 ? "under-predicting" : "unbiased"} />
        <Stat label="Sign accuracy" value={pct(g.sign_accuracy)} />
        {cp.usable && <Stat label="Crisis-prob Brier score" value={num(cp.brier_score, 3)}
          note="0 = perfect, 0.25 = coin-flip" />}
      </div>
      {cp.usable && cp.reliability_curve?.length > 0 && (
        <div tabIndex={0} className="kx-tablewrap" style={{ marginTop: 14 }}>
          <table className="kx-table">
            <thead><tr><th>Predicted-prob bucket</th><th>Predicted mean</th>
              <th>Realized rate</th><th>n</th></tr></thead>
            <tbody>
              {cp.reliability_curve.map((r, i) => (
                <tr key={i}>
                  <td>{r.bucket}</td><td>{num(r.predicted_mean)}</td>
                  <td>{pct(r.realized_rate)}</td><td>{r.n}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {g.by_country?.length > 0 && (
        <div tabIndex={0} className="kx-tablewrap" style={{ marginTop: 14 }}>
          <table className="kx-table">
            <thead><tr><th>Country</th><th>MAE</th><th>Bias</th><th>n</th></tr></thead>
            <tbody>
              {g.by_country.map((r) => (
                <tr key={r.country}>
                  <td>{r.country}</td><td>{num(r.mae, 3)}</td>
                  <td>{signed(r.bias, 3)}</td><td>{r.n}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

/** Purpose panel: what the twin IS and how to actually use it, for a reader
 * who has never seen this page before (a CEO/investor evaluating a sector,
 * not a developer) — the header line above it was written for someone who
 * already knows what a "digital twin" is. Dismissible per browser (not per
 * visit): once read, it shouldn't have to be re-dismissed on every reload. */
function PurposePanel() {
  const [open, setOpen] = useState(true);
  useEffect(() => {
    try { setOpen(localStorage.getItem("kairos_twin_purpose_dismissed") !== "1"); } catch { /* optional preference */ }
  }, []);
  const dismiss = () => {
    setOpen(false);
    try { localStorage.setItem("kairos_twin_purpose_dismissed", "1"); } catch { /* ignore */ }
  };
  if (!open) {
    return (
      <Button variant="kairos" className="tw-purpose-reopen" onClick={() => setOpen(true)}>
        What is this? ↓
      </Button>
    );
  }
  return (
    <div className="tw-purpose">
      <div className="tw-purpose-row">
        <strong>What this is for</strong>
        <Button variant="kairos" className="tw-purpose-close" onClick={dismiss} aria-label="Dismiss">×</Button>
      </div>
      <p>
        This answers one question: <em>for a given sector, which EU country is
        actually the better bet right now, and why?</em> Not "Germany is always
        best" — the ranking is weighted by real sector-specific comparative
        advantage (Eurostat structural business statistics), so a dairy
        producer and a car-parts maker can get different answers even in the
        same macro environment.
      </p>
      <p>
        Every number here is <strong>real, live data</strong> — EU KLEMS
        national accounts, Eurostat (business demography, structural
        statistics, bilateral trade), ECB, World Bank, OECD (FDI flows) — not
        a simulation dressed up as one. The twin is a dated snapshot of all of
        it for one sector: press <strong>Sync now</strong> to pull the latest
        state, read the <strong>Cells</strong> table for the per-country
        picture (crisis risk, growth, comparative advantage, FDI, top export
        market), use <strong>What-if</strong> to test one scenario or
        <strong> Batch Monte Carlo</strong> to see a distribution of outcomes
        under uncertainty, and check <strong>Vintages</strong> to see what
        actually changed since the last time you looked — nothing here is
        silently overwritten.
      </p>
    </div>
  );
}

export default function TwinView({ sector, sectors = [], sectorsLive = true, onSectorChange, quarter, live }) {
  const [twin, setTwin] = useState(null);
  const [vintages, setVintages] = useState([]);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [error, setError] = useState(null);
  const [missing, setMissing] = useState(false);

  const loadHistory = useCallback(async (sec) => {
    try {
      const res = await fetch(`${API}/twin/history?sector=${sec}`,
        { headers: { ...AUTH_HEADERS } });
      if (res.ok) setVintages((await res.json()).vintages || []);
    } catch { /* history is a nice-to-have; a failure here must not blank the state */ }
  }, []);

  const loadTwin = useCallback(async (sec) => {
    setLoading(true); setError(null); setMissing(false);
    try {
      const res = await fetch(`${API}/twin?sector=${sec}`, { headers: { ...AUTH_HEADERS } });
      if (res.status === 404) { setTwin(null); setMissing(true); return; }
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      setTwin(body);
    } catch (e) {
      setError(String(e.message || "The Kairos analysis engine is not connected yet."));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadTwin(sector); loadHistory(sector); }, [sector, loadTwin, loadHistory]);

  const sync = async () => {
    setSyncing(true); setError(null);
    try {
      const res = await fetch(`${API}/twin/sync`, {
        method: "POST", headers: JSON_HEADERS,
        body: JSON.stringify({ sector, quarter, live }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      setTwin(body); setMissing(false);
      await loadHistory(sector);
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setSyncing(false);
    }
  };

  const macro = twin?.macro || {};
  const prov = twin?.provenance || {};
  const alerts = Object.entries(twin?.cells || {})
    .filter(([, v]) => (v.crisis_prob ?? 0) > 0.55)
    .map(([c]) => c);
  const countryList = Object.keys(twin?.cells || {}).sort();

  return (
    <div className="tw-root">

      <PurposePanel />

      <header className="tw-head">
        <div>
          <h1>Digital twin</h1>
          <p>
            The system's stored estimate of sector {sector}'s EU network — dated,
            persisted, and addressed by a content hash. Read it, compare vintages,
            or shock it without changing it.
          </p>
        </div>
        <div className="tw-actions">
          <label className="tw-ctl">
            <span>Sector</span>
            <select className="tw-select" value={sector} disabled={syncing}
              aria-label="Sector" onChange={(e) => onSectorChange?.(e.target.value)}>
              {sectors.map((s) => <option key={s.code} value={s.code}>{s.code} — {s.name}</option>)}
            </select>
          </label>
          <Button variant="kairos" className="tw-btn primary" onClick={sync} disabled={syncing}
            aria-busy={syncing}>
            {syncing ? (live ? "Syncing live…" : "Syncing…") : "Sync now"}
          </Button>
          {!sectorsLive && <small className="tw-hint" role="status">API not reached — offline sector list</small>}
        </div>
      </header>

      {syncing && live && (
        <div className="tw-note busy" role="status">
          A live sync fetches every nowcast source (Eurostat, ECB, World Bank,
          GDELT, Google Trends…). This can take up to a minute.
        </div>
      )}
      {error && <div className="tw-error" role="alert">{error}</div>}

      {loading && !twin && <div className="tw-note busy" role="status">Reading stored state…</div>}

      {missing && !loading && (
        <div className="tw-empty">
          <h2>No twin stored for sector {sector} yet</h2>
          <p>
            Nothing has been synced for this sector. Press <b>Sync now</b> to build
            the first vintage — it will be persisted with its sources, the code
            version that produced it, and a snapshot hash.
          </p>
        </div>
      )}

      {twin && (
        <>
          <Section
            title={`State · ${twin.quarter}`}
            subtitle={`snapshot ${twin.snapshot_id} · synced ${
              (twin.vintage || "").replace("T", " ").replace("+00:00", " UTC")}`}
          >
            <div className="tw-stats">
              <Stat label="Macro crisis probability"
                value={pct(macro.crisis_probability)}
                tone={macro.crisis_probability > 0.6 ? PALETTE.warn : PALETTE.teal}
                note={macro.alert ? "above alert threshold" : "below alert threshold"} />
              <Stat label="Activity index" value={num(macro.activity_index)} />
              <Stat label="Cells on alert"
                value={`${alerts.length} / ${countryList.length}`}
                tone={alerts.length ? PALETTE.warn : undefined}
                note={alerts.length ? alerts.join(" · ") : "none above 0.55"} />
              <Stat label="Data through" value={macro.data_through || "—"}
                note={`${macro.n_months ?? "—"} months of signal`} />
            </div>

            <dl className="tw-prov">
              <div>
                <dt>Data</dt>
                <dd className={prov.live ? "on" : "off"}>
                  {prov.live ? "live sources" : "offline / synthetic"}
                </dd>
              </div>
              <div>
                <dt>Sources</dt>
                <dd>{(macro.sources || []).join(" · ") || "—"}</dd>
              </div>
              <div>
                <dt>Code</dt>
                <dd>{prov.code_version}</dd>
              </div>
              <div>
                <dt>Hash</dt>
                <dd>{twin.snapshot_id}</dd>
              </div>
            </dl>
            <p className="tw-fine">
              The hash covers the state only, not the sync time or code version —
              re-syncing an unchanged world reproduces it exactly, so an identical
              hash means nothing moved.
            </p>
            {prov.point_in_time === false && prov.point_in_time_note && (
              <div className="tw-warn" role="note">⚠ {prov.point_in_time_note}</div>
            )}
          </Section>

          <Section title="Cells"
            subtitle="Per-country state: crisis probability, expected growth, supply-chain risk.">
            <CellPanel cells={twin.cells}
                      yearsAhead={twin.provenance?.growth_forecast_years_ahead} />
          </Section>

          <Section title="What-if"
            subtitle="Shock the twin and see where it lands. The stored state is never modified.">
            <SimulatePanel sector={sector} quarter={twin.quarter}
              countryList={countryList} onError={setError} />
          </Section>

          <Section title="Batch Monte Carlo"
            subtitle="Many sampled shocks against the twin at once, summarized as a 95% band per country — never modifies the stored state.">
            <BatchSimulatePanel sector={sector} quarter={twin.quarter} onError={setError} />
          </Section>

          <Section title="Alerts"
            subtitle="Newly-crossed alert lines logged by a scheduled sync (watch_once / --loop), not by this page.">
            <AlertsPanel sector={sector} onError={setError} />
          </Section>

          <Section title="Portfolio"
            subtitle="Read-only view across every sector's already-stored twin — never syncs. Which sector carries the most risk right now, and which countries are on alert in more than one sector at once.">
            <PortfolioPanel quarter={twin.quarter} onError={setError} />
          </Section>

          <Section title="Calibration"
            subtitle="Backtest of this sector's stored vintages against the realized annual VA_Q Eurostat eventually publishes.">
            <CalibrationPanel sector={sector} onError={setError} />
          </Section>
        </>
      )}

      {vintages.length > 0 && (
        <Section title="Vintages"
          subtitle="Every sync, oldest at the bottom. Compare any two to see what moved.">
          <HistoryPanel sector={sector} vintages={vintages} onError={setError} />
        </Section>
      )}
    </div>
  );
}

