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
import math
import os
from typing import Any

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .core.router import answer
from .core.answer import summarize, explain
from .core.live_context import set_live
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
    live: bool = Field(True, description="Use live Eurostat/World Bank/GDELT data where relevant")

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, v: str) -> str:
        # min_length=1 counts raw characters before stripping, so " " (a
        # single space) passed validation and silently fell through to
        # router.py's "no keyword matched" default (full_recommendation)
        # instead of a clear rejection.
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


def _clean_float(v: Any) -> Any:
    """None out NaN/Infinity — Starlette's default JSONResponse serializes
    Infinity as the bare (invalid-JSON) token `Infinity`, which would break
    the frontend's res.json() with a misleading generic connection error."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _df_to_json(df: pd.DataFrame | None) -> dict[str, Any] | None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    rows = [[_clean_float(v) for v in rec] for rec in df.astype(object).values.tolist()]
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
        data = [{k: _clean_float(v) for k, v in rec.items()}
                for rec in cdf.to_dict("records")]
        return {"type": "bar", "x": str(x_label), "y": str(y_label), "data": data}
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
    set_live(req.live)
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
    # Several skills resolve the ACTUAL sector to analyze from the question
    # text (extract_sectors()) rather than using req.sector verbatim — e.g.
    # router.py's "resilience"/"convergence"/"cross_country" branches etc.
    # all set "sectors_used" to whatever they really computed against, which
    # can differ from what was requested. Echo that back instead of blindly
    # echoing req.sector, so a caller can detect a mismatch (this is exactly
    # the field that would have caught the "R&D" -> sector R bug at the API
    # contract level, instead of only being visible by reading the text).
    sectors_used = result.get("sectors_used")
    actual_sector = sectors_used[0] if sectors_used else req.sector
    # The critic/automatic-review verdicts (kairos/agents/critic.py) were only
    # ever surfaced in the Streamlit dashboard/chat — every React/API consumer
    # was blind to them even though it's a core part of what this session
    # added. router_critic reviews the skill choice itself (every question);
    # critic reviews individual agent decisions (model_selection/output
    # narrative), populated only when those agents actually ran.
    return {
        "skill_id": result.get("skill_id"),
        "routed_to": routed,
        "sector": actual_sector,
        "requested_sector": req.sector,
        "text": text,
        "table": _df_to_json(summary.get("table")),
        "chart": _chart_to_json(summary.get("chart")),
        "router_critic": result.get("router_critic"),
        "critic": (result.get("state") or {}).get("critic"),
    }
