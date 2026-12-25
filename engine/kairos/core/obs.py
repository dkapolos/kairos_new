"""Operational logging for the API process.

One `kairos` logger for everything a person on call needs to see: each HTTP
request (method, path, status, duration), background-job failures with their
traceback, and exceptions that the pipeline deliberately swallows to keep an
answer flowing. Nothing here touches analysis: it only records.

Format: one JSON object per line on Cloud Run (detected via K_SERVICE, or
forced with KAIROS_LOG_FORMAT=json) so Cloud Logging picks up `severity` and
makes the other fields filterable; plain text everywhere else. Level comes
from KAIROS_LOG_LEVEL (default INFO).

Never log request bodies, headers or query strings here: they can carry the
API key or a user's question.
"""
from __future__ import annotations
import contextvars
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

_REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "kairos_request_id", default=None)
_REQUEST_ID_GENERATED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "kairos_request_id_generated", default=False)
_JOB_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("kairos_job_id", default=None)
_CONFIGURED = False


def get_request_id() -> str | None:
    return _REQUEST_ID.get()


def set_request_id(value: str | None, generated: bool = False) -> contextvars.Token:
    """`generated`: this server made the id up. A client may supply its own (X-Request-ID) for correlation;
    the two are never presented as the same thing."""
    _REQUEST_ID_GENERATED.set(bool(value) and generated)
    return _REQUEST_ID.set(value)


def request_id_is_generated() -> bool:
    return _REQUEST_ID_GENERATED.get()


def reset_request_id(token: contextvars.Token) -> None:
    _REQUEST_ID.reset(token)


def get_job_id() -> str | None:
    """The background job this code runs in, set by the worker (core/jobs.py, core/jobs_durable.py)."""
    return _JOB_ID.get()


def set_job_id(value: str | None) -> contextvars.Token:
    return _JOB_ID.set(value)


def reset_job_id(token: contextvars.Token) -> None:
    _JOB_ID.reset(token)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
        }
        rid = _REQUEST_ID.get()
        if rid:
            out["request_id"] = rid
        fields = getattr(record, "kairos", None)
        if isinstance(fields, dict):
            out.update(fields)
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        fields = getattr(record, "kairos", None)
        if isinstance(fields, dict) and fields:
            base += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        return base


def configure() -> logging.Logger:
    """Idempotent: safe to call from every module that logs."""
    global _CONFIGURED
    logger = logging.getLogger("kairos")
    if _CONFIGURED:
        return logger
    fmt = os.getenv("KAIROS_LOG_FORMAT", "json" if os.getenv("K_SERVICE") else "text").lower()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter() if fmt == "json"
                         else _TextFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.handlers[:] = [handler]
    level = getattr(logging, os.getenv("KAIROS_LOG_LEVEL", "INFO").upper(), logging.INFO)
    logger.setLevel(level if isinstance(level, int) else logging.INFO)
    logger.propagate = False
    _CONFIGURED = True
    return logger


def get_logger(name: str = "") -> logging.Logger:
    configure()
    return logging.getLogger(f"kairos.{name}" if name else "kairos")


def fields(**kw: Any) -> dict[str, dict[str, Any]]:
    """`log.info("...", extra=fields(job_id=...))` -> structured fields."""
    return {"kairos": kw}
