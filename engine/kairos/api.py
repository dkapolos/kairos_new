"""KAIROS REST API — exposes the analysis engine to a web frontend (e.g. a
Lovable/React chat UI).

Run locally:
    uvicorn kairos.api:app --reload --port 8000

Endpoints
---------
GET  /health              → liveness probe + LLM/router status
GET  /health/details       → operational diagnostics (storage, jobs, cache, uptime); needs the API key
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
POST /twin/simulate/batch   → Monte Carlo batch of counterfactuals against the stored twin
GET  /twin/alerts           → persisted log of newly-crossed alert lines (watch_once/--loop)
GET  /twin/portfolio        → read-only cross-sector view over stored twins
GET  /twin/calibration      → backtest of the twin's nowcast_growth/crisis_prob vs. realized VA_Q
GET  /news/status           → last news-aggregator batch refresh metadata
POST /news/refresh          → trigger a batch news refresh (async job)
POST /news/fetch            → on-demand scoped news fetch (sector/country/query), synchronous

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
import hmac
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .core import jobs
from .core.router import answer
from .core.answer import summarize, explain_validated, translate_deterministic_text
from .core.text_qa import question_language, strip_chart_residue, strip_fences
from .core.live_context import set_live
from .core.llm import get_llm
from .core.model_context import set_model_override
from .core.obs import (fields, get_logger, get_request_id, request_id_is_generated, reset_request_id,
                       set_request_id)
from .core.state import current_quarter
from .data.loader import NACE_SECTORS

_log = get_logger("api")
_STARTED_AT = time.time()


@asynccontextmanager
async def _lifespan(_app):
    """Restore durable Twin/news state onto local disk before serving. With
    KAIROS_STATE_BUCKET unset this does nothing (local runs, tests)."""
    from .core import assets, persist
    assets.restore()
    persist.restore()
    yield

app = FastAPI(title="KAIROS API",
              description="Agentic AI framework for EU strategic foresight",
              version="1.0.0", lifespan=_lifespan)

# Allow a separately hosted frontend (Lovable preview, your domain) to call this.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("KAIROS_CORS_ORIGINS", "*").split(","),
    # Vercel serves every deployment from its own hash URL as well as the stable
    # alias, so an exact-match list breaks on each redeploy; this pattern covers them.
    allow_origin_regex=os.getenv("KAIROS_CORS_ORIGIN_REGEX") or None,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_REQUEST_ID_OK = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestLogMiddleware:
    """One log line per HTTP request (method, path, status, duration) and an
    `X-Request-ID` response header that ties a user's report to that line.

    Plain ASGI rather than BaseHTTPMiddleware so the request still runs in
    its own context: live_context/model_context rely on that isolation.
    Logs the path only, never the query string, headers or body."""

    def __init__(self, app_) -> None:
        self.app = app_

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        rid = supplied if _REQUEST_ID_OK.match(supplied) else uuid.uuid4().hex[:16]
        token = set_request_id(rid, generated=rid != supplied)
        started = time.monotonic()
        status = 500

        async def send_with_id(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []),
                                                  (b"x-request-id", rid.encode("latin-1"))]}
            await send(message)

        started_response = False

        async def tracked_send(message) -> None:
            nonlocal started_response
            started_response = started_response or message["type"] == "http.response.start"
            await send_with_id(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception as exc:  # noqa: BLE001
            # An unexpected failure used to answer with a bare text body, which
            # the frontend's `res.json()` could not read, and left no trace of
            # what broke. Same 500 status; the body is now JSON in the `detail`
            # shape every other error here uses, and the traceback goes to the
            # log, never to the caller.
            _log.error("unhandled error", exc_info=exc,
                       extra=fields(path=scope.get("path"), error_type=type(exc).__name__))
            if started_response:
                raise
            await JSONResponse(status_code=500, content={
                "detail": "internal server error", "request_id": rid})(scope, receive, tracked_send)
        finally:
            # Job polling arrives every 1.5s per open question: keep it out of
            # the INFO stream unless it fails.
            quiet = status == 200 and str(scope.get("path", "")).startswith("/jobs/")
            _log.log(40 if status >= 500 else 30 if status == 429 else 10 if quiet else 20, "request",
                     extra=fields(method=scope.get("method"), path=scope.get("path"),
                                  status=status,
                                  duration_ms=round((time.monotonic() - started) * 1000, 1)))
            reset_request_id(token)


# Added last so it wraps CORS too: preflights and rejected origins are logged as well.
app.add_middleware(RequestLogMiddleware)


# Rate limiting is per caller. Callers arrive through the Lovable proxy, which
# signs a pseudonymous per-visitor id (X-Kairos-Caller + timestamp + HMAC with
# KAIROS_PROXY_SIGNING_KEY). A valid signature is honoured; anything else —
# a missing, stale or forged header — falls back to the connecting address,
# never to an unauthenticated X-Forwarded-For value. A global ceiling on the
# expensive routes (below) bounds total load whatever the callers claim.
_PROXY_SIGNING_KEY = os.getenv("KAIROS_PROXY_SIGNING_KEY", "")
_CALLER_MAX_SKEW_S = 300
_CALLER_ID_OK = re.compile(r"^[0-9a-f]{32}\Z")
# Header values arrive as arbitrary latin-1 text. Accept only plain ASCII digits
# / lowercase hex of bounded length *before* any int() or HMAC comparison, so a
# malformed header (e.g. "²", which str.isdigit() accepts but int() rejects, or a
# non-ASCII signature, which hmac.compare_digest() rejects) falls back to the
# connecting address instead of raising a 500.
_CALLER_TS_OK = re.compile(r"^[0-9]{1,12}\Z")
_CALLER_SIG_OK = re.compile(r"^[0-9a-f]{64}\Z")


def _signed_caller(request: Request) -> str | None:
    if not _PROXY_SIGNING_KEY:
        return None
    cid = request.headers.get("x-kairos-caller", "")
    ts = request.headers.get("x-kairos-caller-ts", "")
    sig = request.headers.get("x-kairos-caller-sig", "")
    if not (_CALLER_ID_OK.match(cid) and _CALLER_TS_OK.match(ts) and _CALLER_SIG_OK.match(sig)):
        return None
    if abs(time.time() - int(ts)) > _CALLER_MAX_SKEW_S:
        return None
    expected = hmac.new(_PROXY_SIGNING_KEY.encode(), f"{cid}.{ts}".encode(), "sha256").hexdigest()
    return cid if hmac.compare_digest(expected, sig) else None


# Non-secret operational counters (per instance, since start), shown in the
# authenticated /health/details so a key rotation or proxy change can be
# verified from outside: which API key generation clients present, and whether
# callers arrive with a valid, forged/stale, or no signed identity.
_ident_lock = threading.Lock()
_ident_stats = {"api_key_current": 0, "api_key_previous": 0,
                "caller_signed": 0, "caller_invalid_signature": 0, "caller_unsigned": 0}


def _count(name: str) -> None:
    with _ident_lock:
        _ident_stats[name] += 1


def _rate_limit_key(request: Request) -> str:
    cid = _signed_caller(request)
    if cid:
        _count("caller_signed")
    elif request.headers.get("x-kairos-caller") or request.headers.get("x-kairos-caller-sig"):
        _count("caller_invalid_signature")
    else:
        _count("caller_unsigned")
    return f"caller:{cid}" if cid else f"addr:{get_remote_address(request)}"


limiter = Limiter(key_func=_rate_limit_key)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
_RATE_LIMIT = os.getenv("KAIROS_RATE_LIMIT", "20/minute")
_JOBS_RATE_LIMIT = os.getenv("KAIROS_JOBS_RATE_LIMIT", "120/minute")
# Twin reads are cheap (a JSON file off disk); a live /twin/sync is not, but it
# is the same order of cost as one /ask, so it shares that budget's spirit.
_TWIN_RATE_LIMIT = os.getenv("KAIROS_TWIN_RATE_LIMIT", "60/minute")

# Global safety ceiling across all callers on the expensive routes, independent
# of identity (so rotating caller ids cannot bypass it). Per-instance counter.
_GLOBAL_LIMIT_PER_MIN = int(os.getenv("KAIROS_GLOBAL_RATE_LIMIT_PER_MIN", "120"))
_global_hits: deque[float] = deque()
_global_lock = threading.Lock()


def global_guard() -> None:
    now = time.monotonic()
    with _global_lock:
        while _global_hits and now - _global_hits[0] > 60:
            _global_hits.popleft()
        if len(_global_hits) >= _GLOBAL_LIMIT_PER_MIN:
            raise HTTPException(status_code=429, detail="the service is at capacity; try again shortly",
                                headers={"Retry-After": "30"})
        _global_hits.append(now)


# Single shared API key. Unset (default) -> auth is a no-op, matching local/dev
# use and kairos/core/llm.py's "LangSmith only activates if configured" convention.
_API_KEY = os.getenv("KAIROS_API_KEY")


# During a key rotation the previous key is accepted alongside the current one
# (KAIROS_API_KEY_PREVIOUS). Unset it as soon as every client has the new key.
_API_KEY_PREVIOUS = os.getenv("KAIROS_API_KEY_PREVIOUS")


def require_api_key(x_api_key: str | None = Header(None)) -> None:
    # compare_digest: constant time, so response timing cannot be used to
    # guess the key one character at a time. Same accept/reject outcome.
    if _API_KEY:
        supplied = (x_api_key or "").encode("utf-8")
        current = hmac.compare_digest(supplied, _API_KEY.encode("utf-8"))
        previous = bool(_API_KEY_PREVIOUS) and hmac.compare_digest(
            supplied, _API_KEY_PREVIOUS.encode("utf-8"))
        if not (current or previous):
            raise HTTPException(status_code=401, detail="invalid or missing API key")
        _count("api_key_current" if current else "api_key_previous")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["Where should I invest in IT services?"])
    sector: str | None = Field(None, description="Optional NACE sector code, e.g. 'M' or 'C'. "
                                                 "When omitted the sector is read from the question; "
                                                 "if it names none, the answer asks for one.")
    quarter: str = Field(default_factory=current_quarter,
                        description="Nowcast uses only data available up to this quarter "
                                    "(advanced) — defaults to the current quarter (latest "
                                    "data); set an earlier one for a point-in-time backtest.")
    explain: bool = Field(True, description="Add an LLM natural-language explanation if available")
    live: bool = Field(True, description="Use live Eurostat/World Bank/GDELT data where relevant")
    home_country: str | None = Field(None, description="ISO3 code or name of the country the user's "
                                                        "business already operates in (e.g. 'GRC'). "
                                                        "Enables the STAY & STRENGTHEN vs EXPAND comparison; "
                                                        "when omitted it is read from the question.")
    session: dict | None = Field(None, description="Conversation state returned by the previous /ask response "
                                                    "(`session`); echo it back unchanged so a clarifying question's "
                                                    "answer is merged into the original question instead of being "
                                                    "routed as a new one. Omit to start a new conversation.")
    model: str | None = Field(None, description="Ollama model to use for this request, e.g. "
                                                  "'qwen3.5:35b-a3b' (see GET /models for what's "
                                                  "pulled). Defaults to the server's configured model.")
    all_sectors: bool = Field(False, description="Run the institutional-resilience analysis once for EVERY "
                                                 "supported sector and return comparable per-sector results "
                                                 "plus a cross-sector synthesis (see `cross_sector` in the "
                                                 "response). Takes precedence over `sector`; never falls back "
                                                 "to a default sector. A resilience question that asks about "
                                                 "all sectors is routed here automatically.")

    sectors: list[str] | None = Field(None, min_length=1, max_length=60,
                                      description="Only with all-sectors mode (implies it): the exact sector codes "
                                                  "to analyse, each as its own analysis. Sections ('M') and EU KLEMS "
                                                  "sub-sector bands ('C10-C12', 'R-S') are both accepted; a code that "
                                                  "is not supported is reported as failed, never substituted.")
    sector_scope: Literal["sections", "bands", "all"] = Field(
        "sections", description="Only with all-sectors mode: which codes `all_sectors` runs when `sectors` is "
                                "not given. 'sections' (default) = the 19 top-level NACE sections, 'bands' = every "
                                "supported sub-sector band, 'all' = both.")

    resilience_context: dict | None = Field(
        None, description="Structured resilience results already returned to the caller (the `cross_sector` object "
                          "of an earlier all-sector answer). Used ONLY by a discussion-only request such as “Do not "
                          "rerun the analysis. Using only the structured results above, discuss ...”, which never "
                          "runs an analysis. When omitted, the results kept in `session` are used; when neither "
                          "exists the answer asks for them.")

    @model_validator(mode="after")
    def _scope_needs_all_sectors(self):
        if self.sector_scope != "sections" and not (self.all_sectors or self.sectors):
            raise ValueError("sector_scope only applies together with all_sectors")
        return self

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


def _json_safe(v: Any) -> Any:
    """Recursively make a structured result JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except Exception:  # noqa: BLE001
            pass
    return _clean_float(v)


def _df_to_json(df: pd.DataFrame | None) -> dict[str, Any] | None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    rows = [[_clean_float(v) for v in rec] for rec in df.astype(object).values.tolist()]
    return {"columns": [str(c) for c in df.columns], "rows": rows}


def _verdict_json(v: dict | None) -> dict[str, Any] | None:
    """compose_verdict() minus nothing sensitive — all values are plain scalars/strings."""
    if not v:
        return None
    return {k: _clean_float(x) for k, x in v.items()}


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


def _service_base_url(request: Request) -> str:
    """The trusted service URL for this request: the target and OIDC audience of
    queued tasks and of incoming invoker tokens. Never derived from the Host header
    itself — it may only *select* among the operator-configured URLs
    (KAIROS_SERVICE_URL plus KAIROS_ALLOWED_SERVICE_URLS), so a tagged candidate
    revision on an allowlisted URL runs its own jobs and any other host resolves
    to the canonical URL. Empty when nothing is configured (callers fail closed)."""
    from .core import trust
    return trust.resolve_base_url(request.headers.get("host")) or ""


def _create_job_or_429(kind: str, payload: dict[str, Any], request: Request) -> str:
    from .core.jobs_durable import QueueFull
    from .core.trust import NoTrustedTarget
    try:
        return jobs.create_job(kind, payload, base_url=_service_base_url(request))
    except NoTrustedTarget as e:
        # fail closed: no task is created and no job is left behind
        raise HTTPException(status_code=503, detail="job service URL is not configured") from e
    except QueueFull as e:
        raise HTTPException(status_code=429, detail=str(e) + "; try again shortly",
                            headers={"Retry-After": "60"}) from e


def _verify_google_oidc(token: str, audience: str) -> dict[str, Any]:
    from google.auth.transport import requests as g_requests
    from google.oauth2 import id_token
    return id_token.verify_oauth2_token(token, g_requests.Request(), audience=audience)


def require_invoker(request: Request, authorization: str | None = Header(None)) -> None:
    """Authenticate Cloud Tasks / Cloud Scheduler: a Google-signed OIDC token,
    minted for this service's own URL, by the dedicated invoker service
    account. No shared secret is involved; API keys do not work here."""
    sa = os.getenv("KAIROS_INVOKER_SA", "")
    scheme, _, token = (authorization or "").partition(" ")
    if not sa or scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="invoker credentials required")
    audience = _service_base_url(request)
    if not audience:
        raise HTTPException(status_code=503, detail="service URL is not configured")
    try:
        claims = _verify_google_oidc(token, audience)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=401, detail="invalid invoker token") from None
    if claims.get("email") != sa or not claims.get("email_verified"):
        raise HTTPException(status_code=403, detail="caller is not the invoker service account")


@app.get("/health")
def health() -> dict[str, Any]:
    llm = get_llm()
    return {"status": "ok", "llm_available": bool(getattr(llm, "available", False)),
            "model": getattr(llm, "model", None)}


@app.get("/health/details")
def health_details(_auth: None = Depends(require_api_key)) -> dict[str, Any]:
    """Operational diagnostics for whoever runs the service: is storage
    there and writable, how many jobs are held, how big the live-data cache
    is. Reads only; never syncs, fetches or calls the model. Behind the API
    key because it describes the deployment. /health is unchanged."""
    from .core import assets, live_cache, persist
    from .core.config import CFG
    out_dir = CFG.out_dir
    twin_files = news_store = None
    try:
        twin_files = sum(1 for _ in (out_dir / "twin").glob("twin_*.json"))
        news_store = (out_dir / "news" / "articles.jsonl").exists()
    except OSError:
        pass
    llm = get_llm()
    return {
        "status": "ok",
        "uptime_s": round(time.time() - _STARTED_AT, 1),
        "python": sys.version.split()[0],
        "llm": {"available": bool(getattr(llm, "available", False)),
                "model": getattr(llm, "model", None), "cloud_only": CFG.cloud_only},
        "storage": {"out_dir_exists": out_dir.exists(),
                    "out_dir_writable": os.access(out_dir, os.W_OK),
                    "data_dir_exists": CFG.data_dir.exists(),
                    "twin_files": twin_files, "news_store_present": news_store},
        "persistence": persist.status(),
        "assets": assets.status(),
        "jobs": jobs.stats(),
        "live_cache_entries": live_cache.size(),
        "auth_required": bool(_API_KEY),
        "previous_key_accepted": bool(_API_KEY_PREVIOUS),
        "identity": dict(_ident_stats),
        "rate_limits": {"ask": _RATE_LIMIT, "jobs": _JOBS_RATE_LIMIT, "twin": _TWIN_RATE_LIMIT},
    }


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
    if req.sector is not None and req.sector not in NACE_SECTORS:
        # Was previously returned as a 200 OK with an {"error": ...} body —
        # indistinguishable from a real result to any caller that only checks
        # the HTTP status, letting a client silently proceed on bad input.
        raise HTTPException(
            status_code=422,
            detail=f"unknown sector '{req.sector}'. Valid sectors: "
                   f"{list(NACE_SECTORS.keys())}")


def _validate_home_country(req: AskRequest) -> None:
    from .core.home_base import valid_country
    if req.home_country is not None and valid_country(req.home_country) is None:
        raise HTTPException(status_code=422,
                            detail=f"unknown home_country '{req.home_country}'. Use an ISO3 code "
                                   f"(e.g. GRC) or a country name from the 23-country panel.")


def _option_evaluation_json(ev: dict | None) -> dict[str, Any] | None:
    """home_base.evaluate() minus the DataFrame (the table is already in `table`)."""
    if not ev:
        return None
    return {"home_country": ev["home_country"], "mode": ev["mode"], "bottom_line": ev["bottom_line"],
            "head_to_head": ev["head_to_head"], "rca_weight": ev["rca_weight"],
            "rca_sensitivity": ev["sensitivity"],
            "missing_rca_scenarios": ev["missing_rca_scenarios"]}


def _validate_model(req: AskRequest) -> None:
    if req.model is None:
        return  # server default — always valid
    available = get_llm().list_models()
    if req.model not in available:
        raise HTTPException(
            status_code=422,
            detail=f"unknown model '{req.model}'. Pulled models: {available}")


def _run_ask(req: AskRequest, on_progress=None) -> dict[str, Any]:
    """One turn, with the two records every answer carries: `coverage` (what ran, what did not and why) and
    `provenance` (job and request id, deployed revision and commit, and what a forecast rested on)."""
    from .core import provenance
    with provenance.request_scope() as scope:
        out = _turn(req, on_progress)
        out["provenance"] = _json_safe(provenance.run_record(req.quarter, scope["forecasts"]))
    return out


def _turn(req: AskRequest, on_progress=None) -> dict[str, Any]:
    """One conversational turn: slot filling + router continuity live in core/conversation.py."""
    from .core.conversation import converse, is_non_answer, rescue
    set_live(req.live)
    set_model_override(req.model)
    from .core.resilience_discussion import digest as _digest, is_discussion_request
    prior_results = (req.session or {}).get("resilience_results") if isinstance(req.session, dict) else None
    discussion = is_discussion_request(req.question)       # wins over all_sectors/sectors: "do not rerun" is explicit
    if (req.all_sectors or req.sectors) and not discussion:
        from .core.capital_labour import is_capital_labour_request
        result, sess = _all_sectors_turn(req, on_progress,
                                         "capital_labour" if is_capital_labour_request(req.question) else "resilience_all")
    else:
        result, sess = converse(req.question, req.session, quarter=req.quarter, on_progress=on_progress,
                                sector=req.sector, home_country=req.home_country,
                                context=(req.resilience_context or prior_results) if discussion else None)
    # keep a compact copy of the latest structured resilience result in the session, so a later
    # discussion-only request can use it without the client resending it
    fresh = next((_digest(p["resilience_all"]) for p in result.get("components") or [result]
                  if p.get("skill_id") == "resilience_all" and p.get("resilience_all")), None)
    keep = fresh or (_digest(req.resilience_context) if req.resilience_context else None) or prior_results
    if keep:
        sess["resilience_results"] = keep
    notes = result.get("conversation_notes") or []
    if result.get("needs_clarification"):
        text = "\n\n".join([*notes, result["clarification"]])
        from .core.coverage import build as build_coverage
        asked = sess.get("original_question") or req.question
        cov = result.get("coverage") or build_coverage(asked, {**result, "intended_skill": result.get("intended_skill") or sess.get("skill_id")},
                                                       question_language(asked) == "el")
        from .core.greek_text import routed as routed_el
        return {"skill_id": "clarify", "routed_to": routed_el(result) if question_language(asked) == "el" else result["rationale"],
                "sector": None, "requested_sector": None,
                "needs_clarification": True, "slot": result.get("slot"),
                "model": req.model or get_llm().model,
                "text": text, "table": None, "chart": None, "session": sess, "slots": sess.get("slot_log"),
                "coverage": _json_safe(cov),
                "router_critic": result.get("router_critic"),
                "rerouted_from": result.get("rerouted_from"), "critic": None}
    out = _compose_answer(req, result, sess["original_question"] or req.question)
    # No non-answers for business users: a turn that ends in variable codes / "insufficient data" after the
    # user already answered clarification questions is replaced by an apology + the best available answer.
    if is_non_answer(out["text"]) and sess.get("answered_clarifications", 0) >= 1:
        alt = rescue(sess, req.quarter, on_progress=on_progress)
        if alt is not None:
            out = _compose_answer(req, alt, sess["original_question"] or req.question)
            notes = alt.get("conversation_notes") or []
    if notes:
        out["text"] = "\n\n".join([*notes, out["text"]])
    out["session"] = sess
    out["slots"] = (result.get("conversation") or {}).get("slot_log") or sess.get("slot_log")   # decision log per slot
    return out


def _all_sectors_turn(req: AskRequest, on_progress=None, skill_id: str = "resilience_all") -> tuple[dict, dict]:
    """Explicit all-sectors mode: straight to the all-sectors workflow, no sector slot, no default."""
    from .core.router import answer as router_answer
    from .core.session import Session
    sess = Session(original_question=req.question, turns=1)
    result = router_answer(req.question, sector=None, quarter=req.quarter, on_progress=on_progress,
                           home_country=req.home_country, skill_id=skill_id, sector_locked=True,
                           multi_sector={"sectors": req.sectors, "scope": req.sector_scope})
    return result, sess.to_dict()


# These skip the explain() narrative pass: their text is a deterministic summary that already says what it
# rests on. Where a Greek template exists it is written in Greek (core/greek_text.py); the rest is translated
# with every number and code masked (answer.translate_deterministic_text).
_NO_EXPLAIN_SKILLS = ("showcase", "data_sources", "source_diagnostic",
                      "rl_evaluation", "news", "leading_diagnostic",
                      "resilience_all",      # deterministic synthesis; validated below, never rewritten by an LLM
                      "resilience_discussion", "capital_labour", "user_game")


def _checked_text(req: AskRequest, result: dict, summary: dict, question: str) -> tuple[str, dict[str, Any] | None]:
    """The text of ONE workflow's answer after its checks, and the record of those checks."""
    sid = result.get("skill_id")
    text = summary.get("text", "") or ""
    qa: dict[str, Any] | None = None
    written = summary.get("language") == question_language(question)       # already in the user's language
    unapplied = (result.get("coverage") or {}).get("unapplied_scenario_inputs")
    from .core.investment import result_of
    fixed = sid in _NO_EXPLAIN_SKILLS or bool(result_of(result))      # its text is written from the results and is not explained by a model
    if req.explain and not fixed and (unapplied or result.get("brief")):
        # The question asks about a shock that no workflow applied: a model asked to explain these results would read them
        # as its effect. Or this is one part of a general request, whose parts are reported and not interpreted one by one.
        # In both cases the deterministic text stands alone, in the language of the question.
        qa = {"kind": "narrative", "passed": True, "violations": [], "withheld": False,
              "skipped": "scenario_not_applied" if unapplied else "part_of_a_general_request"}
        if not written:
            try:
                text = translate_deterministic_text(question, text)
            except Exception:  # noqa: BLE001
                _log.warning("answer translation failed", exc_info=True, extra=fields(skill_id=sid))
    elif req.explain and not fixed:
        try:
            # explain + post-generation QA (verdict/RCA/number consistency, claims, script, truncation);
            # regenerates on violations and withholds the narrative if it still fails.
            extra, qa = explain_validated(question, result, summary)
            if extra:
                text = text + "\n\n" + extra if text else extra
            elif qa.get("withheld"):
                text += ("\n\nΤο επεξηγηματικό κείμενο παραλείφθηκε, γιατί δεν πέρασε τους αυτόματους ελέγχους συνέπειας. Τα δομημένα "
                         "αποτελέσματα δεν επηρεάζονται." if written and question_language(question) == "el" else
                         "\n\nNarrative explanation withheld: it failed the automatic consistency "
                         "checks (verdict, RCA, numbers, text). The structured analysis above is "
                         "unaffected.")
        except Exception:  # noqa: BLE001
            # Still non-fatal (the structured answer is returned as before),
            # but no longer invisible.
            _log.warning("narrative explanation failed", exc_info=True, extra=fields(skill_id=sid))
    elif req.explain and not written:
        try:
            text = translate_deterministic_text(question, text)
        except Exception:  # noqa: BLE001
            _log.warning("answer translation failed", exc_info=True, extra=fields(skill_id=sid))
    if sid == "resilience_all":
        # every sector's numbers and labels in the final text must match the structured results;
        # otherwise fall back to the English text generated from them
        from .core.resilience_all import check_consistency
        ra = summary.get("cross_sector") or {}
        violations = check_consistency(text, ra) if text else []
        if violations:
            text = (ra.get("synthesis") or {}).get("text", "")
            violations = check_consistency(text, ra) if text else violations
        qa = {"kind": "cross_sector", "passed": not violations, "violations": violations,
              "withheld": bool(violations)}
        if violations:
            text = ("The cross-sector narrative was withheld: it failed the automatic consistency checks. "
                    "The structured results in `cross_sector` are unaffected.")
    if sid == "resilience_discussion":
        # numbers, sample-size wording and hypothesis labels must match the structured results they came from
        from .core.resilience_discussion import check_discussion
        disc = result.get("resilience_discussion") or {}
        ctx = result.get("discussion_context")
        violations = check_discussion(text, ctx) if text and ctx else []
        if violations and disc.get("text"):
            text = disc["text"]
            violations = check_discussion(text, ctx)
        qa = {"kind": "discussion", "passed": not violations, "violations": violations, "withheld": bool(violations)}
        if violations:
            text = ("The discussion was withheld: it failed the automatic consistency checks against the structured "
                    "results. Nothing was recomputed.")
    if sid == "capital_labour":
        # every sector figure and every claim must match the structured result; otherwise fall back to the
        # English text generated from it
        from .core import capital_labour as CL
        cl = result.get("capital_labour") or {}
        rq = cl.get("request") or {}
        det = CL.synthesize(cl, rq.get("intents"), bool(rq.get("asks_unsupported_proxy")))
        violations = CL.check_consistency(text, cl) if text else []
        if violations:
            text = det
            violations = CL.check_consistency(text, cl)
        qa = {"kind": "capital_labour", "passed": not violations, "violations": violations, "withheld": bool(violations)}
        if violations:
            text = ("The capital–labour narrative was withheld: it failed the automatic consistency checks. "
                    "The structured results in `capital_labour` are unaffected.")
    return strip_fences(text), qa


def _sector_table(parts: list[tuple[dict, dict]]) -> pd.DataFrame | None:
    """One row per sector from the workflows that report by sector, side by side. Values are copied, not computed."""
    frames = []
    for result, summary in parts:
        t = summary.get("table")
        if result.get("skill_id") not in ("resilience_all", "capital_labour") or t is None or len(t) == 0:
            continue
        frames.append(t.rename(columns={"n_countries": "n_countries_" + ("resilience" if result["skill_id"] == "resilience_all" else "capital_labour")}))
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f.drop(columns=["name"], errors="ignore"), on="sector", how="outer", sort=False)
    order = {s: i for i, s in enumerate(dict.fromkeys(s for f in frames for s in f["sector"]))}
    return out.sort_values("sector", key=lambda c: c.map(order)).reset_index(drop=True)


def _forecast_note(result: dict, question: str) -> str:
    """The provenance paragraph of an answer whose subject is a forecast."""
    from .core import greek_text, provenance
    if result.get("skill_id") not in ("forecast_growth", "showcase"):
        return ""
    state = result.get("state") or {}
    if result["skill_id"] == "showcase":
        block = (result.get("showcase") or {}).get("blocks", {}).get("forecast") or {}
        state = block.get("result") if isinstance(block.get("result"), dict) else {}
    rec = (state.get("forecast") or {}).get("provenance")
    if not rec:
        return ""
    el = question_language(question) == "el"
    return provenance.forecast_text(rec, el, greek_text.country if el else str)


# their Greek text already has a line for each country the question names
_GREEK_TEXT_NAMES_COUNTRY = ("supply_chain_risk", "forecast_growth", "crisis_nowcast")


def _country_note(result: dict, summary: dict, question: str) -> str:
    """What the structured result holds for the country the question asks about (values copied, never computed)."""
    from .core.country_request import note
    already = summary.get("language") == "el" and result.get("skill_id") in _GREEK_TEXT_NAMES_COUNTRY
    return note(result, question, question_language(question) == "el", already)


def _greek_table(table: pd.DataFrame | None) -> pd.DataFrame | None:
    """The same rows with the sector names and the direction labels in Greek. Column keys and numbers do not change."""
    from .core import capital_labour as CL, greek_text as G
    if table is None or not len(table):
        return table
    out = table.copy()
    if {"sector", "name"} <= set(out.columns):
        out["name"] = [G.sector_name(str(s)) for s in out["sector"]]
    if "co_movement" in out.columns:
        el = {en: G.CATEGORY_EL[k] for k, en in CL.CATEGORIES.items()}
        out["co_movement"] = [el.get(v, v) for v in out["co_movement"]]
    return out


def _refused_answer(req: AskRequest, result: dict, question: str) -> dict[str, Any]:
    """The answer when no workflow can run the main request: what it would need, and no figure in its place."""
    from .core import coverage as COV
    from .core.greek_text import routed as routed_el
    el, cov = question_language(question) == "el", result["coverage"]
    return {"skill_id": result["skill_id"], "routed_to": routed_el(result) if el else result["rationale"], "router_rationale": result["rationale"],
            "sector": None, "requested_sector": req.sector, "model": req.model or get_llm().model, "text": COV.refusal(cov, el),
            "table": None, "table_units": None, "chart": None, "verdict": None, "rca_status": None, "qa": None,
            "router_critic": result.get("router_critic"), "rerouted_from": None, "critic": None, "coverage": _json_safe(cov)}


def _compose_answer(req: AskRequest, result: dict, question: str) -> dict[str, Any]:
    """The answer, with its words held to its contract. Every output of the request plan is looked up in the text: one that was
    computed and is not there becomes an unmet item, and the answer is written again with it declared. When a model's narrative
    says something else than the structured record (a workflow that did not run, full coverage that is not there), the answer is
    written again without it; if the words still disagree, the automatic review says so."""
    from .core import coverage as COV
    from .core import request_plan as RP
    cov = result.get("coverage")
    if result.get("skill_id") == COV.UNSUPPORTED:
        return _refused_answer(req, result, question)

    def compose(narrative: bool) -> tuple[dict[str, Any], list[str]]:
        nonlocal cov, result
        body = _composed(req, result, question, narrative=narrative)
        if not cov or not cov.get("request_plan"):
            return body, COV.narrative_conflicts(cov, body["text"]) if cov else []
        gaps = RP.disclose(cov, body["text"])
        declared = COV.undisclosed(cov, gaps)
        if declared is not cov:                   # computed and not in the text: the status falls, and the text says which they are
            _log.warning("computed outputs are missing from the text", extra=fields(skill_id=result.get("skill_id"), outputs=", ".join(i["item"] for i in declared["undisclosed"])))
            cov = declared
            result = {**result, "coverage": cov, "router_critic": COV.review(cov, (result.get("router_critic") or {}).get("skill_choice_review"), question_language(question) == "el")}
            body = _composed(req, result, question, narrative=narrative)
            RP.disclose(cov, body["text"])
        body["coverage"] = _json_safe({**cov, "request_plan": RP.public(cov["request_plan"])})
        out = COV.narrative_conflicts(cov, body["text"])
        listed = {i["item"] for i in cov.get("undisclosed") or []}
        return body, out + [f"the text neither shows nor names {r['requested_output']}" for r in cov["request_plan"] if not r["narrative_disclosed"] and r["requested_output"] not in listed]

    body, conflicts = compose(True)
    if conflicts and req.explain:
        _log.warning("narrative disagrees with the coverage contract", extra=fields(skill_id=result.get("skill_id"), conflicts=len(conflicts)))
        found = conflicts
        body, conflicts = compose(False)
        body["qa"] = {**(body["qa"] or {}), "withheld": True, "coverage_conflicts": found}
    if conflicts:
        body["qa"] = {**(body["qa"] or {}), "passed": False, "coverage_conflicts": conflicts}
        el = question_language(question) == "el"
        body["router_critic"] = {**(body["router_critic"] or {}), "verdict": "questionable", "reasoning":
                                 "Το κείμενο της απάντησης δεν συμφωνεί με τα δομημένα στοιχεία κάλυψης. Ισχύουν τα δομημένα στοιχεία." if el
                                 else "The text of the answer disagrees with its structured coverage. The structured record holds."}
    broken = COV.violations(cov, (body["router_critic"] or {}).get("verdict")) if cov else []
    if broken:       # build() and review() never produce one; a record changed after them is worked out again from its items
        _log.error("coverage record breaks its own rules", extra=fields(skill_id=result.get("skill_id"), broken="; ".join(broken)))
        fixed = {**cov, "coverage_status": COV.status_of(cov)}
        if COV.violations(fixed, None):
            fixed["coverage_status"] = "incomplete_execution"
        body["coverage"] = _json_safe({**fixed, "request_plan": RP.public(fixed.get("request_plan"))} if fixed.get("request_plan") else fixed)
        body["router_critic"] = COV.review(fixed, None, question_language(question) == "el")
    return body


def _composed(req: AskRequest, result: dict, question: str, narrative: bool = True) -> dict[str, Any]:
    from .core import coverage as COV
    el = question_language(question) == "el"
    cov = result.get("coverage")
    components = result.get("components")
    pieces: list[tuple[dict, dict]] = []
    sections: list[dict[str, Any]] = []
    if components:
        qas = []
        for part in components:
            if part.get("component_error"):
                continue
            part = {**part, "coverage": cov, "question": question, "brief": part.get("brief") or not narrative}
            sm = {**summarize(part), "analyzed_sectors": COV.analyzed_sectors(part)}
            t, q = _checked_text(req, part, sm, question)
            t = "\n\n".join(x for x in (t, _country_note(part, sm, question), _forecast_note(part, question)) if x)
            pieces.append((part, sm))
            if q:
                qas.append({**q, "workflow": part["skill_id"]})
            sections.append({"workflow": part["skill_id"], "title": COV.label(part["skill_id"], el), "text": strip_chart_residue(t)[0],
                             "table": _df_to_json(sm.get("table")), "chart": _chart_to_json(sm.get("chart"))})
        text = "\n\n".join(f"## {x['title'][:1].upper()}{x['title'][1:]}\n{x['text']}" for x in sections)
        qa = {"kind": "multi_workflow", "passed": all(q["passed"] for q in qas), "violations": [v for q in qas for v in q["violations"]],
              "withheld": any(q["withheld"] for q in qas), "components": qas} if qas else None
        showcase_verdict = next((sm.get("verdict") for _, sm in pieces if sm.get("verdict")), None)
        summary: dict[str, Any] = {"table": _sector_table(pieces), "chart": next((sm["chart"] for p, sm in pieces if p["skill_id"] == "resilience_all" and sm.get("chart")), None),
                                   "verdict": showcase_verdict}
    else:
        summary = {**summarize(result), "analyzed_sectors": (cov or {}).get("analyzed_sectors")}
        text, qa = _checked_text(req, result if narrative else {**result, "brief": True}, summary, question)
        text = "\n\n".join(x for x in (text, _country_note(result, summary, question), _forecast_note(result, question)) if x)
    if cov:
        # an answer with something unmet opens with it, and closes with the lists of what ran and what did not. Between them, the
        # summary by sector and the facts of each workflow, when the question asks for them
        from .core.workflow_facts import sections as asked_for
        text = "\n\n".join(x for x in (COV.opening(cov, el), text, asked_for(question, components, cov), COV.closing(cov, el)) if x)
    text, leaked = strip_chart_residue(text)     # defence in depth: axis ticks never belong in text
    routed = result.get("rationale") or result.get("skill_id", "")
    if el:
        from .core.greek_text import routed as routed_el
        routed = routed_el(result)
        summary["table"] = _greek_table(summary.get("table"))
        for x, (_, sm) in zip(sections, pieces):
            x["table"] = _df_to_json(_greek_table(sm.get("table")))
    # Several skills resolve the ACTUAL sector to analyze from the question
    # text (extract_sectors()) rather than using req.sector verbatim — e.g.
    # router.py's "resilience"/"convergence"/"cross_country" branches etc.
    # all set "sectors_used" to whatever they really computed against, which
    # can differ from what was requested. Echo that back instead of blindly
    # echoing req.sector, so a caller can detect a mismatch (this is exactly
    # the field that would have caught the "R&D" -> sector R bug at the API
    # contract level, instead of only being visible by reading the text).
    sectors_used = result.get("sectors_used")
    all_mode = result.get("skill_id") == "resilience_all"
    from .core import investment as INV
    flow = next((INV.result_of(p) for p in components or [result] if INV.result_of(p)), {})
    # an all-sectors answer has no single sector: never report the first one as "the" sector. The list comes from
    # the run itself; the request's own sector is reported separately (`requested_sector`), never as the analysed one.
    actual_sector = (None if all_mode or components or result.get("skill_id") in ("resilience_discussion", "capital_labour") or (flow and INV.several(flow))
                     else (sectors_used[0] if sectors_used else (req.sector if sectors_used is None else None)))
    # The critic/automatic-review verdicts (kairos/agents/critic.py) were only
    # ever surfaced in the Streamlit dashboard/chat — every React/API consumer
    # was blind to them even though it's a core part of what this session
    # added. router_critic reviews the skill choice itself (every question);
    # critic reviews individual agent decisions (model_selection/output
    # narrative), populated only when those agents actually ran.
    body = {
        "skill_id": result.get("skill_id"),
        "routed_to": routed,
        "router_rationale": result.get("rationale"),       # the router's own words, in English; routed_to is in the answer's language
        "sector": actual_sector,
        "requested_sector": req.sector,
        "model": req.model or get_llm().model,
        "text": text,
        "table": _df_to_json(summary.get("table")),
        "table_units": summary.get("units"),
        "chart": _chart_to_json(summary.get("chart")),
        "verdict": _verdict_json(summary.get("verdict")),
        "rca_status": summary.get("rca_status"),
        "qa": {**(qa or {}), "notes": summary.get("qa_notes") or [], "chart_lines_stripped": leaked}
              if (qa or summary.get("qa_notes") or leaked) else None,
        "router_critic": result.get("router_critic"),
        "rerouted_from": result.get("rerouted_from"),
        "critic": (result.get("state") or {}).get("critic"),
        "home_country": (result.get("home_base") or {}).get("home_country"),
        "option_evaluation": _option_evaluation_json((result.get("state") or {}).get("option_evaluation")),
        "coverage": _json_safe(cov),
    }
    if result.get("skill_id") == "user_game":
        body["user_game"] = summary.get("user_game")
    if components:      # additive: a multi-workflow answer, part by part, with each part's structured result
        own = next((sm["user_game"] for part, sm in pieces if part["skill_id"] == "user_game"), None)
        if own:
            body["user_game"] = own
        body["sectors"] = sectors_used
        body["sections"] = _json_safe(sections)
        for part, sm in pieces:
            if part["skill_id"] == "resilience_all":
                body["cross_sector"] = _json_safe(sm.get("cross_sector"))
            if part["skill_id"] == "capital_labour":
                body["capital_labour"] = _json_safe(sm.get("capital_labour"))
    if flow:      # additive: present only when annual real investment was analysed
        body.setdefault("sectors", sectors_used)
        body["investment_flows"] = _json_safe(INV.public(flow))
    if result.get("skill_id") == "capital_labour":      # additive: present only for capital–labour answers
        body["sectors"] = sectors_used
        body["capital_labour"] = _json_safe(summary.get("capital_labour"))
    if result.get("skill_id") == "resilience_discussion":      # additive: present only for discussion-only answers
        d = result.get("resilience_discussion") or {}
        body["discussion"] = {"sectors": d.get("sectors"), "not_in_results": d.get("missing"),
                              "excluded": d.get("excluded"), "analysis_rerun": False}
    if all_mode:      # additive: present only for all-sectors answers
        body["sectors"] = sectors_used
        body["cross_sector"] = _json_safe(summary.get("cross_sector"))
    return body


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
    idio_crisis_prob_delta: dict[str, float] | None = Field(
        None, description="per-country idiosyncratic crisis-prob shock, e.g. "
                          '{"HUN": 0.3} for a political crisis confined to Hungary')
    network_diffusion: bool = Field(
        True, description="spread idio_crisis_prob_delta along significant Granger "
                          "links between countries (cross_country.py), instead of "
                          "keeping it confined to exactly the countries named")
    diffusion_damping: float = Field(
        0.35, ge=0.0, le=1.0,
        description="max fraction of an idiosyncratic shock a Granger-linked "
                    "neighbour absorbs, even for a p-value -> 0 link")


class TwinSimulateBatchRequest(TwinSimulateRequest):
    """Same shock fields as TwinSimulateRequest, reinterpreted as the MEAN of
    a per-scenario Normal distribution — each of the n_scenarios draws its
    own shock from Normal(mean, sd), clipped to the same valid ranges.

    The inherited `idio_crisis_prob_delta` (a FIXED per-country shock) is
    ignored here — batch scenarios sample their own idiosyncratic hits from
    idio_prob/idio_crisis_prob_delta_mean/_sd below instead. `network_diffusion`
    and `diffusion_damping` DO still apply, to whichever idiosyncratic shock
    each scenario draws."""
    n_scenarios: int = Field(300, ge=10, le=2000,
                             description="number of Monte Carlo scenarios")
    crisis_prob_delta_sd: float = Field(0.1, ge=0.0, le=1.0,
                                        description="std dev of the crisis-prob shock")
    concentration_delta_sd: float = Field(0.0, ge=0.0, le=1.0,
                                          description="std dev of the concentration shock")
    cpi_delta_sd: float = Field(0.0, ge=0.0, le=100.0,
                                description="std dev of the CPI shock")
    idio_prob: float = Field(
        0.0, ge=0.0, le=1.0,
        description="probability that a GIVEN country gets an extra, independent "
                    "idiosyncratic shock in a GIVEN scenario (default 0: off) — "
                    "models an asymmetric event (e.g. one country's political "
                    "crisis) on top of the shared systemic shock every scenario "
                    "already applies to every country alike")
    idio_crisis_prob_delta_mean: float = Field(
        0.25, ge=-1.0, le=1.0, description="mean size of the idiosyncratic shock when it fires")
    idio_crisis_prob_delta_sd: float = Field(
        0.1, ge=0.0, le=1.0, description="std dev of the idiosyncratic shock when it fires")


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
              _auth: None = Depends(require_api_key), _g: None = Depends(global_guard)) -> dict[str, Any]:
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
    idio = ({c.strip().upper(): v for c, v in req.idio_crisis_prob_delta.items()}
            if req.idio_crisis_prob_delta else None)
    r = TW.simulate(t, crisis_prob_delta=req.crisis_prob_delta,
                    concentration_delta=req.concentration_delta,
                    cpi_delta=req.cpi_delta, countries=countries,
                    idio_crisis_prob_delta=idio,
                    network_diffusion=req.network_diffusion,
                    diffusion_damping=req.diffusion_damping)
    if "error" in r:
        raise HTTPException(status_code=422, detail=r["error"])
    return r


@app.post("/twin/simulate/batch")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_simulate_batch(request: Request, req: TwinSimulateBatchRequest,
                        _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    """Monte Carlo batch of counterfactuals against the stored twin: each of
    n_scenarios samples its own shock from Normal(mean, sd) and its own
    structural-noise draw, and the response summarizes the resulting
    distribution per cell (95% band) rather than a single point estimate.
    Synchronous like /twin/simulate — each scenario is one project_cells()
    pass over an already-synced twin (no live fetch), 2-3 orders of
    magnitude cheaper than /twin/sync, so even the 2000-scenario cap
    completes well under a second."""
    from .core import twin as TW
    from .core import twin_mc as TWMC
    _validate_sector_code(req.sector)
    t = _load_twin_or_404(req.sector, req.quarter)
    countries = [c.strip().upper() for c in req.countries] if req.countries else None
    r = TWMC.simulate_batch(
        t, n_scenarios=req.n_scenarios,
        crisis_prob_delta_mean=req.crisis_prob_delta, crisis_prob_delta_sd=req.crisis_prob_delta_sd,
        concentration_delta_mean=req.concentration_delta,
        concentration_delta_sd=req.concentration_delta_sd,
        cpi_delta_mean=req.cpi_delta, cpi_delta_sd=req.cpi_delta_sd,
        idio_prob=req.idio_prob,
        idio_crisis_prob_delta_mean=req.idio_crisis_prob_delta_mean,
        idio_crisis_prob_delta_sd=req.idio_crisis_prob_delta_sd,
        countries=countries,
        network_diffusion=req.network_diffusion, diffusion_damping=req.diffusion_damping)
    if "error" in r:
        raise HTTPException(status_code=422, detail=r["error"])
    return r


@app.get("/twin/alerts")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_alerts(request: Request, sector: str = "M",
                limit: int | None = None) -> dict[str, Any]:
    """Persisted log of newly-crossed alert lines for a sector — each entry
    is one watch_once() tick (see the `--loop`/watch_twin.command CLI in
    twin.py) that found a country newly entering alert since the previous
    vintage. Empty (not 404) when nothing has fired yet."""
    from .core import twin as TW
    _validate_sector_code(sector)
    return {"sector": sector, "alerts": TW.alerts(sector, limit)}


@app.get("/twin/portfolio")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_portfolio(request: Request, sectors: str | None = None,
                   quarter: str | None = None) -> dict[str, Any]:
    """Read-only cross-sector view over whatever twins are already stored:
    which sector currently carries the most systemic risk, and which
    countries are on alert in more than one sector at once. Never syncs —
    POST /twin/sync per sector first for a fresh vintage.
    `sectors`: comma-separated NACE letters, default all known sectors."""
    from .core import twin as TW
    sector_list = None
    if sectors:
        sector_list = [s.strip().upper() for s in sectors.split(",") if s.strip()]
        for s in sector_list:
            _validate_sector_code(s)
    return TW.portfolio(sector_list, quarter)


@app.get("/twin/calibration")
@limiter.limit(_TWIN_RATE_LIMIT)
def twin_calibration(request: Request, sector: str = "M") -> dict[str, Any]:
    """Backtest of this sector's stored twin vintages against realized annual
    VA_Q figures: growth-prediction error (MAE/bias/sign accuracy) and a
    crisis_prob reliability curve. Honestly reports usable=False per section
    until a stored vintage has a matching realized figure — see
    twin_calibration.py."""
    from .core import twin_calibration as TWC
    _validate_sector_code(sector)
    return {"sector": sector,
            "growth": TWC.growth_calibration(sector),
            "crisis_prob": TWC.crisis_prob_calibration(sector)}


# --------------------------------------------------------------------------
# News aggregator (kairos/core/news_aggregator.py) — a persisted store, not a
# per-request live fetch. /news/refresh triggers the batch job (real network
# calls + LLM extraction, can take a while) as a background job, same as
# /ask/async; /news/status reads the last refresh's metadata without
# triggering a new one.
# --------------------------------------------------------------------------
class NewsRefreshRequest(BaseModel):
    sectors: list[str] | None = Field(
        None, description="NACE letters to refresh news for; default a curated subset")


@app.get("/news/status")
def news_status() -> dict[str, Any]:
    from .core.news_aggregator import refresh_state
    return refresh_state() or {"last_refresh": None}


@app.post("/news/refresh", status_code=202)
@limiter.limit(_TWIN_RATE_LIMIT)
def news_refresh(request: Request, req: NewsRefreshRequest,
                 _auth: None = Depends(require_api_key), _g: None = Depends(global_guard)) -> dict[str, Any]:
    """Kick off a batch news refresh in the background — real RSS/GDELT
    fetches plus one LLM extraction call per new article, so this can take
    tens of seconds to a few minutes. Poll GET /jobs/{job_id} or just read
    GET /news/status once it settles."""
    job_id = _create_job_or_429("news_refresh", {"sectors": req.sectors}, request)
    jobs.submit(job_id)
    return {"job_id": job_id}


class NewsFetchRequest(BaseModel):
    sector: str | None = Field(None, description="NACE sector to scope the query to")
    country: str | None = Field(None, description="ISO3 country code to scope the query to")
    query: str | None = Field(None, description="free-text query; overrides sector/country")
    max_records: int = Field(10, ge=1, le=30, description="max articles to fetch")


@app.post("/news/fetch")
@limiter.limit(_TWIN_RATE_LIMIT)
def news_fetch(request: Request, req: NewsFetchRequest,
               _auth: None = Depends(require_api_key), _g: None = Depends(global_guard)) -> dict[str, Any]:
    """On-demand, synchronous news fetch scoped to one sector/country/query —
    unlike /news/refresh (a full batch sweep run as a background job), this is
    ONE Google News RSS call plus LLM extraction of just the new articles, so
    it stays fast enough to call inline (same reasoning /twin/sync gives: one
    bounded pass, not a chain of analyses). Persists into the same store
    /news/refresh uses, so a later read (here, /ask, or the chat 'news' skill)
    sees these articles too. This is what /ask's router calls internally when
    a news question explicitly asks for it 'now'/'live' — see router.py's
    _LIVE_FETCH_WORDS."""
    from .core.news_aggregator import fetch_now
    if req.sector:
        _validate_sector_code(req.sector)
    return fetch_now(sector=req.sector, country=req.country, query=req.query,
                     max_records=req.max_records)


@app.post("/ask")
@limiter.limit(_RATE_LIMIT)
def ask(request: Request, req: AskRequest, _auth: None = Depends(require_api_key), _g: None = Depends(global_guard)) -> dict[str, Any]:
    _validate_sector(req)
    _validate_model(req)
    _validate_home_country(req)
    return _run_ask(req)


@app.post("/ask/async", status_code=202)
@limiter.limit(_RATE_LIMIT)
def ask_async(request: Request, req: AskRequest, _auth: None = Depends(require_api_key), _g: None = Depends(global_guard)) -> dict[str, Any]:
    """Kick off a question in the background and return a job id to poll via
    GET /jobs/{job_id} — use this instead of /ask for anything that might be
    slow (e.g. the 'showcase' skill can take 25+ minutes)."""
    _validate_sector(req)  # fail fast, before creating a job for input that can never succeed
    _validate_model(req)
    _validate_home_country(req)
    from .core.resilience_discussion import is_discussion_request
    if is_discussion_request(req.question):
        # A discussion of results that already exist is deterministic and instant: answer it inline, with NO job,
        # so the interface can use it without any recomputation. `result` is the same body /jobs/{id} would carry;
        # `job_id` is null, so a client that does not know `result` fails visibly instead of polling a job.
        return {"job_id": None, "status": "done", "inline": True, "result": _run_ask(req)}
    # the id of THIS request travels with the job, so the answer can name it (AskRequest ignores the extra key)
    job_id = _create_job_or_429("ask", {**req.model_dump(), "_request_id": get_request_id(),
                                        "_request_id_generated": request_id_is_generated()}, request)
    jobs.submit(job_id)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
@limiter.limit(_JOBS_RATE_LIMIT)
def job_status(request: Request, job_id: str, _auth: None = Depends(require_api_key)) -> dict[str, Any]:
    job = jobs.get_job(job_id, _service_base_url(request) or None)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown or expired job id")
    return job


# ---------------------------------------------------------------- job handlers
def _ask_handler(payload: dict[str, Any], on_progress) -> dict[str, Any]:
    token = set_request_id(payload.get("_request_id"), generated=bool(payload.get("_request_id_generated")))
    try:
        return _run_ask(AskRequest(**{k: v for k, v in payload.items() if not k.startswith("_")}), on_progress=on_progress)
    finally:
        reset_request_id(token)


def _news_refresh_handler(payload: dict[str, Any], on_progress) -> dict[str, Any]:
    from .core.news_aggregator import refresh
    # on_progress raises JobCancelled once this worker loses its lease; refresh()
    # lets it propagate, so a stale worker stops before fetching, extracting or writing.
    return refresh(sectors=payload.get("sectors"), on_progress=on_progress)


def _twin_sync_handler(payload: dict[str, Any], on_progress) -> dict[str, Any]:
    from .core import twin as TW
    sectors = payload.get("sectors") or [s for s in os.getenv("KAIROS_SYNC_SECTORS", "M").split(",") if s]
    live = bool(payload.get("live", True))
    set_live(live)
    done = []
    for i, sec in enumerate(sectors, 1):
        _validate_sector_code(sec)
        on_progress(i, len(sectors), f"sync {sec}")      # JobCancelled if the lease was lost
        # watch_once() is the documented single tick for an external scheduler:
        # it syncs one vintage and records any country newly entering alert.
        res = TW.watch_once(sec, payload.get("quarter"), live=live)
        t = res["twin"]
        done.append({"sector": sec, "quarter": t.quarter, "snapshot_id": t.snapshot_id,
                     "changed": res["changed"], "alert": bool(res["alert_event"])})
        on_progress(i, len(sectors), sec)
    return {"synced": done}


jobs.register("ask", _ask_handler)
jobs.register("news_refresh", _news_refresh_handler)
jobs.register("twin_sync", _twin_sync_handler)


# ------------------------------------------- internal (Cloud Tasks / Scheduler)
@app.post("/internal/jobs/{job_id}/run", include_in_schema=False)
def internal_run_job(job_id: str, _auth: None = Depends(require_invoker)):
    from .core import jobs_durable
    status, body = jobs_durable.run(job_id, jobs._HANDLERS)
    return JSONResponse(status_code=status, content=body)


@app.post("/internal/jobs/sweep", include_in_schema=False)
def internal_sweep_jobs(request: Request, _auth: None = Depends(require_invoker)) -> dict[str, Any]:
    from .core import jobs_durable
    return jobs_durable.sweep(_service_base_url(request) or None) if jobs_durable.enabled() else {"checked": 0, "requeued_or_failed": 0}


class ScheduledRequest(BaseModel):
    sectors: list[str] | None = None
    live: bool = True


def _schedule(kind: str, payload: dict[str, Any], request: Request) -> dict[str, Any]:
    job_id = _create_job_or_429(kind, payload, request)
    jobs.submit(job_id)
    return {"job_id": job_id, "kind": kind}


@app.post("/internal/schedule/twin-sync", status_code=202, include_in_schema=False)
def internal_schedule_twin_sync(request: Request, req: ScheduledRequest | None = None,
                                _auth: None = Depends(require_invoker)) -> dict[str, Any]:
    req = req or ScheduledRequest()
    return _schedule("twin_sync", {"sectors": req.sectors, "live": req.live}, request)


@app.post("/internal/schedule/news-refresh", status_code=202, include_in_schema=False)
def internal_schedule_news_refresh(request: Request, req: ScheduledRequest | None = None,
                                   _auth: None = Depends(require_invoker)) -> dict[str, Any]:
    req = req or ScheduledRequest()
    return _schedule("news_refresh", {"sectors": req.sectors}, request)
