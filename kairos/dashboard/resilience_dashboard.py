"""Resilience dashboard — a standalone HTML view of the institutional-resilience
edge for one sector. Shows the per-cell resilience ranking coloured by VoC type,
the VoC group means, the in-sample R², and (crucially) the honest walk-forward
out-of-sample result so the page never oversells.
"""
from __future__ import annotations
from pathlib import Path

from ..core.config import CFG
from ..core.resilience import (cell_resilience, voc_explains_resilience,
                               walk_forward_resilience)

VOC_COLORS = {"CME": "#2563eb", "DME": "#16a34a", "MME": "#dc2626"}


def _bar(score, color):
    w = max(2, min(100, float(score)))
    return (f'<div style="background:#eee;border-radius:4px;height:18px;width:160px;'
            f'display:inline-block;vertical-align:middle">'
            f'<div style="background:{color};width:{w}%;height:100%;border-radius:4px"></div></div>')


def export_resilience_html(sector: str = "C", path: str | None = None) -> Path:
    df = cell_resilience(sector)
    voc = voc_explains_resilience(sector)
    wf = walk_forward_resilience(sector)
    try:
        from ..core.bootstrap_mcs import bootstrap_resilience_ci
        boot = bootstrap_resilience_ci(sector, n_boot=400)
    except Exception:  # noqa: BLE001
        boot = {"by_voc": {}}
    d = df.dropna(subset=["resilience_score"]).sort_values(
        "resilience_score", ascending=False)

    rows = []
    for _, r in d.iterrows():
        col = VOC_COLORS.get(r["voc"], "#666")
        dd = r.get("mean_drawdown")
        rows.append(
            f'<tr><td style="font-weight:600">{r["country"]}</td>'
            f'<td><span style="background:{col};color:#fff;padding:2px 8px;'
            f'border-radius:10px;font-size:12px">{r["voc"]}</span></td>'
            f'<td>{_bar(r["resilience_score"], col)} '
            f'<span style="margin-left:8px">{r["resilience_score"]:.0f}</span></td>'
            f'<td style="color:#666">{dd*100:.1f}%</td></tr>')

    voc_means = voc.get("voc_means", {})
    voc_cards = "".join(
        f'<div style="border:1px solid #e5e7eb;border-radius:10px;padding:14px 18px;'
        f'min-width:120px">'
        f'<div style="font-size:13px;color:#666">{vt}</div>'
        f'<div style="font-size:26px;font-weight:700;color:{VOC_COLORS.get(vt,"#111")}">'
        f'{m["mean"]:.0f}</div>'
        f'<div style="font-size:12px;color:#999">{int(m["count"])} cells</div></div>'
        for vt, m in sorted(voc_means.items(), key=lambda kv: -kv[1]["mean"]))

    reg = voc.get("regression", {})
    r2 = reg.get("r2")
    # honest verdict colour
    wf_color = ("#16a34a" if "generalizes" in wf["verdict"] and "not" not in wf["verdict"]
                else "#d97706" if "weak" in wf["verdict"] else "#dc2626")
    wf_rows = "".join(
        f'<tr><td>{f["held_out_crisis"]}</td><td>{f["spearman_rho"]}</td>'
        f'<td>{f["p_value"]}</td><td style="color:#666">{", ".join(f["trained_on"])}</td></tr>'
        for f in wf["folds"])

    # MC-3 bootstrap CI rows (overlap = institutional difference not statistically clear)
    boot_rows = "".join(
        f'<tr><td><b>{vt}</b></td><td>{v["mean"]:.1f}</td>'
        f'<td>[{v["ci_low"]:.1f}, {v["ci_high"]:.1f}]</td><td>{v["n_cells"]}</td></tr>'
        for vt, v in boot.get("by_voc", {}).items())

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>KAIROS — Institutional Resilience: {sector}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
max-width:920px;margin:30px auto;padding:0 20px;color:#111}}
h1{{font-size:24px;margin-bottom:4px}} h2{{font-size:17px;margin-top:30px}}
table{{border-collapse:collapse;width:100%;margin-top:10px}}
td,th{{padding:7px 10px;border-bottom:1px solid #f0f0f0;text-align:left;font-size:14px}}
th{{color:#666;font-weight:600;font-size:12px;text-transform:uppercase}}
.sub{{color:#666;font-size:14px}} .cards{{display:flex;gap:12px;margin-top:12px;flex-wrap:wrap}}
.note{{background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:12px 16px;
font-size:13px;color:#92400e;margin-top:14px}}
.verdict{{display:inline-block;padding:4px 12px;border-radius:14px;color:#fff;
font-size:13px;font-weight:600;background:{wf_color}}}
</style></head><body>
<h1>Institutional Resilience — Sector {sector}</h1>
<div class="sub">How well each country's {sector}-sector withstood the 2008, 2012 and
2020 crises, and whether Varieties-of-Capitalism institutions explain the differences.</div>

<h2>Resilience by VoC type</h2>
<div class="cards">{voc_cards}</div>
<div class="sub" style="margin-top:10px">In-sample regression of resilience on
governance (CPI), complexity (ECI) and VoC dummies:
<b>R² = {r2 if r2 is not None else 'n/a'}</b> (n={reg.get('n','?')}).</div>

<h2>Out-of-sample validation (walk-forward)</h2>
<div class="sub">Learn the VoC→resilience pattern on earlier crises only, then predict
the next, unseen crisis. This is the honest test of whether the signal generalizes.</div>
<table><tr><th>Held-out crisis</th><th>Spearman ρ</th><th>p-value</th><th>Trained on</th></tr>
{wf_rows}</table>
<p style="margin-top:10px">Mean ρ = <b>{wf['mean_spearman_rho']}</b> &nbsp;
<span class="verdict">{wf['verdict']}</span></p>
<div class="note">{wf['caveat']} In-sample R² overstates predictive power; the
walk-forward ρ is the figure to trust for out-of-sample claims.</div>

<h2>Statistical robustness (MC-3 block bootstrap)</h2>
<div class="sub">95% confidence intervals on each VoC group's mean resilience, via
moving-block bootstrap. Overlapping intervals mean the institutional difference is
not statistically clear at this sample size — shown honestly rather than hidden.</div>
<table><tr><th>VoC type</th><th>Mean</th><th>95% CI</th><th>n cells</th></tr>
{boot_rows}</table>

<h2>Cell ranking</h2>
<table><tr><th>Country</th><th>VoC</th><th>Resilience (0–100)</th><th>Mean drawdown</th></tr>
{''.join(rows)}</table>

<p class="sub" style="margin-top:24px">KAIROS · institutional resilience scoring ·
real EU KLEMS data · {len(d)} cells · 3 historical crises</p>
</body></html>"""
    out = Path(path) if path else (CFG.out_dir / f"resilience_dashboard_{sector}.html")
    out.write_text(html, encoding="utf-8")
    return out
