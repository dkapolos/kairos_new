"""KAIROS REST API — exposes the analysis engine to a web frontend (e.g. a
Lovable/React chat UI).

Run locally:
    uvicorn kairos.api:app --reload --port 8000

Endpoints
---------
GET  /health              → liveness probe + LLM/router status
GET  /sectors             → list of available NACE sectors {code, name}
POST /ask                 → run a question, return text + optional table + chart

The /ask response is plain JSON designed to be rendered directly:
    {
      "skill_id": "full_recommendation",
      "routed_to": "Full executive recommendation",
      "text": "…natural-language answer…",
      "table": {"columns": [...], "rows": [[...], ...]} | null,
      "chart": {"type": "bar", "x": "country", "y": "exp_growth",
                "data": [{"country": "...", "exp_growth": ...}, ...]} | null
    }

CORS is open by default so a separately hosted frontend can call it; lock down
`allow_origins` to your deployed UI domain in production.
"""
from __future__ import annotations
import os
from typing import Any

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .core.router import answer
from .core.answer import summarize, explain
from .data.loader import NACE_SECTORS

app = FastAPI(title="KAIROS API",
              description="Agentic AI framework for EU strategic foresight",
              version="1.0.0")

# Allow a separately hosted frontend (Lovable preview, your domain) to call this.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("KAIROS_CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["Where should I invest in IT services?"])
    sector: str = Field("M", description="NACE sector code, e.g. 'M' or 'C'")
    quarter: str = Field("2022Q1", description="Reference quarter (advanced; nowcast only)")
    explain: bool = Field(True, description="Add an LLM natural-language explanation if available")


def _df_to_json(df: pd.DataFrame | None) -> dict[str, Any] | None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    import math
    rows = []
    for rec in df.astype(object).values.tolist():
        rows.append([None if (isinstance(v, float) and math.isnan(v)) else v
                     for v in rec])
    return {"columns": [str(c) for c in df.columns], "rows": rows}


def _chart_to_json(chart: Any) -> dict[str, Any] | None:
    # summarize() emits chart as (y_label, dataframe[[x, y]]) or similar
    if not chart:
        return None
    try:
        y_label, cdf = chart
        if not isinstance(cdf, pd.DataFrame) or cdf.shape[1] < 2:
            return None
        x_label = [c for c in cdf.columns if c != y_label][0]
        cdf = cdf.where(pd.notnull(cdf), None)
        return {"type": "bar", "x": str(x_label), "y": str(y_label),
                "data": cdf.to_dict("records")}
    except Exception:  # noqa: BLE001
        return None


@app.get("/health")
def health() -> dict[str, Any]:
    from .core.llm import get_llm
    llm = get_llm()
    return {"status": "ok", "llm_available": bool(getattr(llm, "available", False)),
            "model": getattr(llm, "model", None)}


@app.get("/sectors")
def sectors() -> list[dict[str, str]]:
    return [{"code": c, "name": n} for c, n in NACE_SECTORS.items()]


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    if req.sector and req.sector not in NACE_SECTORS:
        return {"error": f"unknown sector '{req.sector}'",
                "valid_sectors": list(NACE_SECTORS.keys())}
    result = answer(req.question, sector=req.sector, quarter=req.quarter)
    summary = summarize(result)
    text = summary.get("text", "") or ""
    # optional LLM explanation, skipped for list-style skills (already self-describing)
    if req.explain and result.get("skill_id") not in (
        "showcase", "data_sources", "source_diagnostic", "rl_evaluation"
    ):
        try:
            extra = explain(req.question, result, summary)
            if extra:
                text = text + "\n\n" + extra if text else extra
        except Exception:  # noqa: BLE001
            pass
    routed = result.get("rationale") or result.get("skill_id", "")
    return {
        "skill_id": result.get("skill_id"),
        "routed_to": routed,
        "sector": req.sector,
        "text": text,
        "table": _df_to_json(summary.get("table")),
        "chart": _chart_to_json(summary.get("chart")),
    }
