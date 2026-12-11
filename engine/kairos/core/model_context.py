"""Request-scoped "which Ollama model to use" override.

Mirrors live_context.py's design: the LLM wrapper (kairos/core/llm.py) is a
process-wide singleton with one model baked in at construction time, but a
single local machine can have several Ollama models pulled (e.g. a fast one
and a stronger one) and different requests may want to pick between them from
the UI. A contextvars.ContextVar isolates each request's choice even under
FastAPI's threadpool-per-request execution model, so one request's model
selection never leaks into a concurrent sibling request — same reasoning as
_LIVE in live_context.py.
"""
from __future__ import annotations
import contextvars

_MODEL: contextvars.ContextVar[str | None] = contextvars.ContextVar("kairos_model", default=None)


def get_model_override() -> str | None:
    """The effective model override for the current request/context, or None
    to use the server's configured default (CFG.ollama_model)."""
    return _MODEL.get()


def set_model_override(value: str | None) -> None:
    _MODEL.set(value or None)
