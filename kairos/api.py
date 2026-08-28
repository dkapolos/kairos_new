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
GET  /twin                  → the stored digital-twin state for a sector/quarter
POST /twin/sync             → bring the twin up to date and persist a new vintage
GET  /twin/history          → the sector's vintage log (append-only)
GET  /twin/diff             → what moved between two stored vintages
POST /twin/simulate         → counterfactual against the stored twin (non-mutating)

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
# Twin reads are cheap (a JSON file off disk); a live /twin/sync is not, but it
# is the same order of cost as one /ask, so it shares that budget's spirit.
_TWIN_RATE_LIMIT = os.getenv("KAIROS_TWIN_RATE_LIMIT", "60/minute")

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


def _validate_sector_code(code: str | None) -> None:
    """Shared by /ask and the /twin endpoints — see _validate_sector below for
    why this is a 422 rather than a 200 with an error body."""
    if not code or code not in NACE_SECTORS:
        raise HTTPException(
            status_code=422,
            detail=f"unknown sector '{code}'. Valid sectors: "
                   f"{list(NACE_SECTORS.keys())}")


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


# --------------------------------------------------------------------------
# Digital twin (kairos/core/twin.py)
#
# These are deliberately NOT routed through /ask: the twin is state, not a
# question. A UI reading it wants the same object every time, addressed by
# (sector, quarter), with its snapshot_id intact — not a natural-language
# answer regenerated per call.
# --------------------------------------------------------------------------
class TwinSyncRequest(BaseModel):
    sector: str = Field("M", description="NACE sector code")
    quarter: str | None = Field(None, description="as-of quarter; default current")
    live: bool = Field(True, description="sync against live sources")


class TwinSimulateRequest(BaseModel):
    sector: str = Field("M", description="NACE sector code")
    quarter: str | None = Field(None, description="which stored vintage; default latest")
    crisis_prob_delta: float = Field(0.0, ge=-1.0, le=1.0,
                                     description="shift macro crisis probability")
    concentration_delta: float = Field(0.0, ge=-1.0, le=1.0,
                                       description="shift tier-1 supplier concentration")
    cpi_delta: float = Field(0.0, ge=-100.0, le=100.0,
                             description="shift institutional quality (CPI points)")
    countries: list[str] | None = Field(
        None, description="restrict structural shocks to these ISO3 codes")


def _load_twin_or_404(sector: str, quarter: str | None):
    from .core import twin as TW
    t = TW.load(sector, quarter)
    if t is None:
        raise HTTPException(
            status_code=404,
            detail=(f"no stored twin for sector {sector}"
                    + (f" quarter {quarter}" if quarter else "")
                    + " — POST /twin/sync first"))
    return t


@app.get("/twin")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_state(request: Request, sector: str = "M",
               quarter: str | None = None) -> dict[str, Any]:
    """The stored twin state. With no quarter, the latest vintage held."""
    _validate_sector_code(sector)
    return _load_twin_or_404(sector, quarter).to_dict()


@app.post("/twin/sync")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_sync(request: Request, req: TwinSyncRequest,
              _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    """Bring the twin up to date and persist the vintage.

    With live=true this makes the same ~13 external fetches the nowcast does,
    so it can take tens of seconds — the caller should show progress. It stays
    synchronous rather than job-backed because, unlike 'showcase', it is one
    bounded pass, not a chain of analyses.
    """
    from .core import twin as TW
    _validate_sector_code(req.sector)
    set_live(req.live)
    t = TW.sync(req.sector, req.quarter, live=req.live)
    return t.to_dict()


@app.get("/twin/history")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_history(request: Request, sector: str = "M") -> dict[str, Any]:
    """The sector's append-only vintage log, oldest first. Empty (not 404) when
    nothing has been synced yet — 'no history' is a valid state for a twin that
    exists, and the UI shows it as an empty timeline."""
    from .core import twin as TW
    _validate_sector_code(sector)
    return {"sector": sector, "vintages": TW.history(sector)}


@app.get("/twin/diff")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_diff(request: Request, sector: str = "M",
              from_quarter: str = "", to_quarter: str = "") -> dict[str, Any]:
    """What moved between two stored vintages."""
    from .core import twin as TW
    _validate_sector_code(sector)
    if not from_quarter or not to_quarter:
        raise HTTPException(status_code=422,
                            detail="from_quarter and to_quarter are both required")
    a = _load_twin_or_404(sector, from_quarter)
    b = _load_twin_or_404(sector, to_quarter)
    return TW.diff(a, b)


@app.post("/twin/simulate")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_simulate(request: Request, req: TwinSimulateRequest,
                  _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    """Counterfactual against the stored twin. Never mutates it, and never
    syncs implicitly — a shock is meaningless until you have said which state
    it is a shock to."""
    from .core import twin as TW
    _validate_sector_code(req.sector)
    t = _load_twin_or_404(req.sector, req.quarter)
    countries = [c.strip().upper() for c in req.countries] if req.countries else None
    r = TW.simulate(t, crisis_prob_delta=req.crisis_prob_delta,
                    concentration_delta=req.concentration_delta,
                    cpi_delta=req.cpi_delta, countries=countries)
    if "error" in r:
        raise HTTPException(status_code=422, detail=r["error"])
    return r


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
