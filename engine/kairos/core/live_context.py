"""Request-scoped "use live data" flag.

KAIROS_NOWCAST_LIVE used to be a plain os.environ value — shared, mutable,
process-global state. Under FastAPI's threadpool-per-request execution model
that meant every /ask request had to serialize behind a global lock just to
safely set-then-consume it (kairos/api.py held a threading.Lock() across an
entire answer()+summarize() call, purely to stop one request's toggle from
leaking into another's mid-flight). Since several skills make ~10 sequential
live network calls with 30s timeouts, one slow request could hang every other
concurrent request for minutes — including unrelated live:false ones.

A contextvars.ContextVar is isolated per request even across a thread pool:
Starlette/anyio run each sync endpoint via contextvars.copy_context(), so a
.set() inside one request's call stack never leaks into a sibling request's
context. No lock needed.
"""
from __future__ import annotations
import contextvars
import os

_LIVE: contextvars.ContextVar[bool | None] = contextvars.ContextVar("kairos_live", default=None)


def get_live() -> bool:
    """The effective live-data flag for the current request/context. Falls
    back to the KAIROS_NOWCAST_LIVE env var (for CLI/script use, where no
    request context ever calls set_live())."""
    v = _LIVE.get()
    if v is not None:
        return v
    return os.getenv("KAIROS_NOWCAST_LIVE", "0") == "1"


def set_live(value: bool) -> None:
    _LIVE.set(bool(value))


def force_live() -> None:
    """Some skills (source_diagnostic, convergence, quarterly_resilience,
    governance, recovery) can't produce a meaningful answer without live
    data at all — override the request's toggle for the rest of this
    request rather than silently degrading to the synthetic fallback."""
    _LIVE.set(True)
