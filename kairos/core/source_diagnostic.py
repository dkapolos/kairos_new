"""Source-contribution diagnostic — does each nowcast source EARN its place?

More sources help only if each adds INDEPENDENT signal. This tool, for a given
sector, assembles the live source panel and reports per source:

  coverage      share of months the source is present
  corr_factor   |correlation| with the common nowcast factor (is it on-topic?)
  redundancy    max |correlation| with ANY other source (high → duplicates another)
  unique_var    1 - R² of regressing this source on all the others
                (how much of it is NOT explained by the rest — its added information)

Verdict per source: KEEP (unique signal), REDUNDANT (duplicates another), or
WEAK (barely correlates with the factor). This is the guard that stops KAIROS
from drowning real signal in correlated noise — the lesson from the WGI overfit.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def source_contribution(sector: str = "C") -> dict:
    from .nowcasting import _assemble
    df, sources = _assemble(live=True, sector=sector)
    if df is None or df.shape[1] < 2:
        return {"error": "need at least 2 live sources; run with KAIROS_NOWCAST_LIVE=1",
                "sources": sources}
    z = (df - df.mean()) / (df.std() + 1e-9)
    z = z.dropna(axis=1, how="all").dropna()
    if z.shape[1] < 2 or len(z) < 12:
        return {"error": "insufficient overlapping history", "sources": sources}
    # common factor = first principal component
    u, sgl, _ = np.linalg.svd(z.to_numpy(), full_matrices=False)
    factor = u[:, 0]
    col_to_source = {"activity": next((s for s in sources
                                       if s.lower().startswith("eurostat")), "Eurostat"),
                     "trends": "GoogleTrends", "tone": "GDELT",
                     "yield_curve": "YieldCurve", "oecd_cli": "OECD_CLI",
                     "unemployment_inv": "Unemployment", "retail": "RetailTrade",
                     "credit_spread_inv": "CreditSpread", "epu_inv": "PolicyUncertainty"}
    cols = list(z.columns)
    rows = []
    for c in cols:
        x = z[c].to_numpy()
        corr_f = abs(float(np.corrcoef(x, factor)[0, 1]))
        others = [o for o in cols if o != c]
        redun = max((abs(float(np.corrcoef(x, z[o].to_numpy())[0, 1])) for o in others),
                    default=0.0)
        # unique variance: 1 - R² of x ~ all others
        if others:
            A = z[others].to_numpy()
            beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(A)), A]), x, rcond=None)
            pred = np.column_stack([np.ones(len(A)), A]) @ beta
            ss_res = float(np.sum((x - pred) ** 2))
            ss_tot = float(np.sum((x - x.mean()) ** 2)) + 1e-9
            unique = max(0.0, 1 - ss_res / ss_tot)
        else:
            unique = 1.0
        verdict = ("KEEP — unique signal" if unique > 0.4 and corr_f > 0.2 else
                   "REDUNDANT — duplicates another source" if redun > 0.85 else
                   "WEAK — low link to common factor" if corr_f < 0.2 else
                   "minor — keeps some unique variance")
        rows.append({"source": col_to_source.get(c, c),
                     "coverage": round(float(df[c].notna().mean()), 2),
                     "corr_with_factor": round(corr_f, 3),
                     "redundancy": round(redun, 3),
                     "unique_variance": round(unique, 3),
                     "verdict": verdict})
    rows.sort(key=lambda r: r["unique_variance"], reverse=True)
    keep = [r["source"] for r in rows if r["verdict"].startswith("KEEP")]
    return {"sector": sector, "n_sources": len(cols),
            "sources_in_panel": [col_to_source.get(c, c) for c in cols],
            "table": rows, "keep": keep,
            "interpretation": (
                f"{len(cols)} live sources fed the nowcast; {len(keep)} carry clearly "
                f"unique signal ({', '.join(keep) or 'none stands out'}). Sources flagged "
                f"REDUNDANT mostly repeat another and add little; this is the check that "
                f"keeps added data honest rather than just noisier.")}
