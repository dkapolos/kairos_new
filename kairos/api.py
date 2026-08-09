"""KAIROS REST API — exposes the analysis engine to a web frontend (e.g. a
Lovable/React chat UI).

Run locally:
    uvicorn kairos.api:app --reload --port 8000

Endpoints
---------
GET  /health              → liveness probe + LLM/router status
GET  /sectors              → list of available NACE sectors {code, name}
GET  /models                → Ollama models pulled on this machine + the server default
POST /ask                  → run a question synchronously, return text + optional table + chart
POST /ask/async             → same request body, returns {"job_id": ...} immediately (202)
GET  /jobs/{job_id}         → poll a job: {"status", "progress", "result", "error"}

The /ask (and /jobs/{id} result) response is plain JSON designed to be rendered directly:
    {
      "skill_id": "full_recommendation",
      "routed_to": "Full executive recommendation",
      "text": "…natural-language answer…",
      "table": {"columns": [...], "rows": [[...], ...]} | null,
      "chart": {"type": "bar", "x": "country", "y": "exp_growth",
                "data": [{"country": "...", "exp_growth": ...}, ...]} | null
    }

Use /ask/async for anything that might be slow — e.g. the "showcase" skill
chains ~18 sub-analyses and can take 25+ minutes. Its job's "progress" field
reports step-by-step detail: {"step": 7, "total": 18, "name": "resilience_quarterly"}.

CORS is open by default so a separately hosted frontend can call it; lock down
`allow_origins` to your deployed UI domain in production.

Auth: set KAIROS_API_KEY to require a matching `X-API-Key` header on
/ask, /ask/async and /jobs/{id} (unset by default — no auth for local dev).
Rate limiting (slowapi, IP-keyed) is always on: KAIROS_RATE_LIMIT (default
"20/minute") for /ask*, KAIROS_JOBS_RATE_LIMIT (default "120/minute") for
/jobs/{id} polling.
"""
from __future__ import annotations
import math
import os
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .core import jobs
from .core.router import answer
from .core.answer import summarize, explain
from .core.live_context import set_live
from .core.llm import get_llm
from .core.model_context import set_model_override
from .core.state import current_quarter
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

# Rate limiting (IP-keyed — the shared API key below doesn't distinguish callers).
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
_RATE_LIMIT = os.getenv("KAIROS_RATE_LIMIT", "20/minute")
_JOBS_RATE_LIMIT = os.getenv("KAIROS_JOBS_RATE_LIMIT", "120/minute")

# Single shared API key. Unset (default) -> auth is a no-op, matching local/dev
# use and kairos/core/llm.py's "LangSmith only activates if configured" convention.
_API_KEY = os.getenv("KAIROS_API_KEY")


def require_api_key(x_api_key: str | None = Header(None)) -> None:
    if _API_KEY and x_api_key != _API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["Where should I invest in IT services?"])
    sector: str = Field("M", description="NACE sector code, e.g. 'M' or 'C'")
    quarter: str = Field(default_factory=current_quarter,
                        description="Nowcast uses only data available up to this quarter "
                                    "(advanced) — defaults to the current quarter (latest "
                                    "data); set an earlier one for a point-in-time backtest.")
    explain: bool = Field(True, description="Add an LLM natural-language explanation if available")
    live: bool = Field(True, description="Use live Eurostat/World Bank/GDELT data where relevant")
    model: str | None = Field(None, description="Ollama model to use for this request, e.g. "
                                                  "'qwen3.5:35b-a3b' (see GET /models for what's "
                                                  "pulled). Defaults to the server's configured model.")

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
    llm = get_llm()
    return {"status": "ok", "llm_available": bool(getattr(llm, "available", False)),
            "model": getattr(llm, "model", None)}


@app.get("/sectors")
def sectors() -> list[dict[str, str]]:
    return [{"code": c, "name": n} for c, n in NACE_SECTORS.items()]


@app.get("/models")
def models() -> dict[str, Any]:
    """Every Ollama model currently pulled on this machine, for a UI picker,
    plus which one is the server's default (used when a request doesn't
    specify `model`)."""
    llm = get_llm()
    return {"models": llm.list_models(), "default": llm.model,
            "llm_available": bool(getattr(llm, "available", False))}


def _validate_sector(req: AskRequest) -> None:
    if not req.sector or req.sector not in NACE_SECTORS:
        # Was previously returned as a 200 OK with an {"error": ...} body —
        # indistinguishable from a real result to any caller that only checks
        # the HTTP status, letting a client silently proceed on bad input.
        raise HTTPException(
            status_code=422,
            detail=f"unknown sector '{req.sector}'. Valid sectors: "
                   f"{list(NACE_SECTORS.keys())}")


def _validate_model(req: AskRequest) -> None:
    if req.model is None:
        return  # server default — always valid
    available = get_llm().list_models()
    if req.model not in available:
        raise HTTPException(
            status_code=422,
            detail=f"unknown model '{req.model}'. Pulled models: {available}")


def _run_ask(req: AskRequest, on_progress=None) -> dict[str, Any]:
    set_live(req.live)
    set_model_override(req.model)
    result = answer(req.question, sector=req.sector, quarter=req.quarter,
                     on_progress=on_progress)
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
        "model": req.model or get_llm().model,
        "text": text,
        "table": _df_to_json(summary.get("table")),
        "chart": _chart_to_json(summary.get("chart")),
        "router_critic": result.get("router_critic"),
        "critic": (result.get("state") or {}).get("critic"),
    }


@app.post("/ask")
@limiter.limit(_RATE_LIMIT)
def ask(request: Request, req: AskRequest, _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    _validate_sector(req)
    _validate_model(req)
    return _run_ask(req)


@app.post("/ask/async", status_code=202)
@limiter.limit(_RATE_LIMIT)
def ask_async(request: Request, req: AskRequest, _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    """Kick off a question in the background and return a job id to poll via
    GET /jobs/{job_id} — use this instead of /ask for anything that might be
    slow (e.g. the 'showcase' skill can take 25+ minutes)."""
    _validate_sector(req)  # fail fast, before creating a job for input that can never succeed
    _validate_model(req)
    job_id = jobs.create_job()

    def _task() -> dict[str, Any]:
        def on_progress(step: int, total: int, name: str) -> None:
            jobs.update_progress(job_id, step, total, name)
        return _run_ask(req, on_progress=on_progress)

    jobs.submit(job_id, _task)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
@limiter.limit(_JOBS_RATE_LIMIT)
def job_status(request: Request, job_id: str, _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown or expired job id")
    return job
