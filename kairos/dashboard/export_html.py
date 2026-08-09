"""Standalone HTML dashboard export (no server needed).

Renders the collected pipeline output into a single self-contained .html file
using Plotly from CDN. Open it directly in a browser.
"""
from __future__ import annotations
import json
from pathlib import Path

from ..core.config import CFG
from ..core.state import current_quarter
from .collect import collect


def _fmt(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def export_html(sector: str = "M", quarter: str | None = None,
                path: str | None = None) -> Path:
    # resolved per-call rather than as a function-default expression — see
    # collect.py's identical fix for why.
    quarter = quarter or current_quarter()
    d = collect(sector, quarter)
    rec = d["recommendation"]
    cells = d["cells"]
    diag = d["diagnostics"]
    xai = d["xai"]

    countries = [c["country"] for c in cells]
    crisis = [c["crisis_prob"] for c in cells]
    static_npv = [c["static_npv"] for c in cells]
    exp_npv = [c["expanded_npv"] for c in cells]
    sc_risk = [c["sc_risk"] for c in cells]
    amp = d["transmission"].get("amplification_vs_MME", {})
    attr = xai.get("attribution", {})

    rows = "".join(
        f"<tr><td>{c['country']}</td><td class='voc {c['voc']}'>{c['voc']}</td>"
        f"<td>{_fmt(c['crisis_prob'],3)}</td><td>{_fmt(c['growth'],3)}</td>"
        f"<td>{_fmt(c['sc_risk'],1)}</td><td>{_fmt(c['hhi'],3)}</td>"
        f"<td>{_fmt(c['static_npv'])}</td><td>{_fmt(c['expanded_npv'])}</td>"
        f"<td>{_fmt(c['wacc'],4)}</td></tr>"
        for c in cells
    )

    data_js = json.dumps({
        "countries": countries, "crisis": crisis, "static_npv": static_npv,
        "exp_npv": exp_npv, "sc_risk": sc_risk,
        "amp_labels": list(amp.keys()), "amp_vals": list(amp.values()),
        "attr_labels": list(attr.keys()), "attr_vals": list(attr.values()),
    })

    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KAIROS · {sector} · {quarter}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.32.0/plotly.min.js"></script>
<style>
  :root{{
    --ink:#0b0f14; --panel:#121821; --line:#243042; --muted:#7d8da3;
    --text:#dfe7f1; --amber:#ffb020; --teal:#39c2b8; --bad:#ff5d5d;
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--ink);color:var(--text);
    font-family:ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;}}
  .mono{{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}}
  header{{padding:20px 28px;border-bottom:1px solid var(--line);
    display:flex;align-items:baseline;gap:16px}}
  header h1{{margin:0;font-size:20px;letter-spacing:.14em;font-weight:700}}
  header .sub{{color:var(--muted);font-size:13px;letter-spacing:.05em}}
  .wrap{{padding:24px 28px;max-width:1200px;margin:0 auto}}
  .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:22px}}
  .kpi{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
  .kpi .label{{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.12em}}
  .kpi .val{{font-size:26px;margin-top:6px}}
  .kpi.alert .val{{color:var(--amber)}}
  .narrative{{background:var(--panel);border-left:3px solid var(--amber);
    border-radius:0 10px 10px 0;padding:16px 18px;margin-bottom:24px;line-height:1.55}}
  .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:22px}}
  .card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}}
  .card h2{{margin:0 0 10px;font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}}
  table{{width:100%;border-collapse:collapse;font-size:13px}}
  th,td{{padding:7px 9px;text-align:right;border-bottom:1px solid var(--line)}}
  th:first-child,td:first-child{{text-align:left}}
  th{{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.08em}}
  .voc{{font-size:11px;padding:1px 7px;border-radius:99px}}
  .voc.CME{{color:#7fe3d8}} .voc.MME{{color:#ffd27f}} .voc.DME{{color:#ff9d9d}}
  .chart{{height:300px}}
  .stat{{display:flex;gap:22px;margin-top:6px}}
  .stat div span{{display:block;color:var(--muted);font-size:11px;letter-spacing:.08em}}
  footer{{padding:16px 28px;color:var(--muted);font-size:11px;border-top:1px solid var(--line)}}
</style></head>
<body>
<header>
  <h1>KAIROS</h1>
  <span class="sub mono">sector {sector} · {quarter} · executive capital-allocation cycle</span>
</header>
<div class="wrap">
  <div class="kpis">
    <div class="kpi"><div class="label">Recommended cell</div><div class="val mono">{rec.get('decision_cell','—')}</div></div>
    <div class="kpi"><div class="label">Competitive stance</div><div class="val">{rec.get('competitive_stance','—')}</div></div>
    <div class="kpi"><div class="label">Expanded NPV</div><div class="val mono">{_fmt(rec.get('expanded_npv'))}</div></div>
    <div class="kpi alert"><div class="label">Crisis probability</div><div class="val mono">{_fmt(rec.get('crisis_prob'),3)}</div></div>
  </div>

  <div class="narrative">{rec.get('narrative','—')}</div>

  <div class="grid2">
    <div class="card"><h2>Crisis probability by cell</h2><div id="c_crisis" class="chart"></div></div>
    <div class="card"><h2>Expanded vs static NPV</h2><div id="c_npv" class="chart"></div></div>
  </div>

  <div class="grid2">
    <div class="card"><h2>Crisis transmission by VoC (vs MME)</h2><div id="c_amp" class="chart"></div></div>
    <div class="card"><h2>XAI feature attribution · {xai.get('attribution_method','—')}</h2><div id="c_attr" class="chart"></div></div>
  </div>

  <div class="card" style="margin-bottom:22px">
    <h2>Econometrics · Agent 1</h2>
    <div class="stat mono">
      <div><span>OVERALL R²</span>{_fmt(diag.get('overall_r2'),3)}</div>
      <div><span>CRISIS β</span>{_fmt(diag.get('crisis_beta'),3)}</div>
      <div><span>CRISIS p</span>{_fmt(diag.get('crisis_p'),4)}</div>
      <div><span>XAI SURROGATE R² (CV)</span>{_fmt(xai.get('surrogate_r2_cv'),3)}</div>
    </div>
    <p class="mono" style="color:var(--muted);font-size:12px;margin:12px 0 0">
      counterfactual: {xai.get('counterfactual','—')}</p>
  </div>

  <div class="card">
    <h2>Sector-country cells</h2>
    <table><thead><tr>
      <th>Country</th><th>VoC</th><th>Crisis p</th><th>Growth</th>
      <th>SC risk</th><th>HHI</th><th>Static NPV</th><th>Exp. NPV</th><th>WACC</th>
    </tr></thead><tbody>{rows}</tbody></table>
  </div>
</div>
<footer class="mono">
  KAIROS proof-of-concept · numbers are pseudo-real-time backtest estimates, not live-firm returns.
</footer>

<script>
const D = {data_js};
const base = {{paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
  font:{{color:'#dfe7f1',family:'ui-monospace,Menlo,monospace',size:11}},
  margin:{{l:48,r:14,t:10,b:54}},
  xaxis:{{gridcolor:'#243042',tickangle:-60}},yaxis:{{gridcolor:'#243042'}}}};
Plotly.newPlot('c_crisis',[{{x:D.countries,y:D.crisis,type:'bar',
  marker:{{color:D.crisis,colorscale:[[0,'#39c2b8'],[1,'#ff5d5d']]}}}}],
  base,{{displayModeBar:false,responsive:true}});
Plotly.newPlot('c_npv',[
  {{x:D.countries,y:D.static_npv,name:'static',type:'bar',marker:{{color:'#3a4a61'}}}},
  {{x:D.countries,y:D.exp_npv,name:'expanded',type:'bar',marker:{{color:'#39c2b8'}}}}],
  {{...base,barmode:'group',legend:{{orientation:'h',y:1.12}}}},
  {{displayModeBar:false,responsive:true}});
Plotly.newPlot('c_amp',[{{x:D.amp_labels,y:D.amp_vals,type:'bar',
  marker:{{color:'#ffb020'}}}}],base,{{displayModeBar:false,responsive:true}});
Plotly.newPlot('c_attr',[{{x:D.attr_labels,y:D.attr_vals,type:'bar',
  marker:{{color:'#7fe3d8'}}}}],base,{{displayModeBar:false,responsive:true}});
</script>
</body></html>"""

    out = Path(path) if path else (CFG.out_dir / f"dashboard_{sector}_{quarter}.html")
    out.write_text(html, encoding="utf-8")
    return out
