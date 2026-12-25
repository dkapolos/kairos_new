"""In-memory async job store for slow requests (e.g. the showcase skill,
which can take 25+ minutes). Single-process only — matches the current
`python3 run_api.py` deployment model, no cross-worker/persistent state.

Usage:
    job_id = create_job()
    submit(job_id, lambda: some_slow_call(on_progress=lambda i, n, name:
                                           update_progress(job_id, i, n, name)))
    ...
    get_job(job_id)  # -> {"status": ..., "progress": ..., "result": ..., "error": ...}
"""
from __future__ import annotations
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from . import jobs_durable
from .obs import fields, get_logger, reset_job_id, set_job_id

_log = get_logger("jobs")

_JOB_TTL_SECONDS = 3600

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="kairos-job")
_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


# kind -> handler(payload, on_progress) -> result. Durable jobs are re-run from
# (kind, payload) in another process, so the work cannot be a closure.
_HANDLERS: dict[str, Callable[[dict, Callable[[int, int, str], None]], dict]] = {}


def register(kind: str, handler: Callable[[dict, Callable[[int, int, str], None]], dict]) -> None:
    _HANDLERS[kind] = handler


def handler_for(kind: str):
    return _HANDLERS[kind]


def durable() -> bool:
    return jobs_durable.enabled()


def _prune_expired() -> None:
    cutoff = time.time() - _JOB_TTL_SECONDS
    for job_id in [j for j, v in _jobs.items() if v["created_at"] < cutoff]:
        del _jobs[job_id]


def create_job(kind: str | None = None, payload: dict | None = None,
               base_url: str | None = None) -> str:
    if kind is not None and durable():
        return jobs_durable.create(kind, payload or {}, base_url or "")
    job_id = uuid.uuid4().hex
    with _lock:
        _prune_expired()
        _jobs[job_id] = {
            "status": "pending", "progress": None, "result": None,
            "error": None, "created_at": time.time(),
            "kind": kind, "payload": payload,
        }
    return job_id


def update_progress(job_id: str, step: int, total: int, name: str) -> None:
    if durable():
        return        # durable workers report progress through their own callback
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["status"] = "running"
            job["progress"] = {"step": step, "total": total, "name": name}


def submit(job_id: str, fn: Callable[[], dict] | None = None) -> None:
    if durable():
        return        # create_job() already queued the task
    if fn is None:
        with _lock:
            job = _jobs[job_id]
            kind, payload = job["kind"], job["payload"]
        fn = lambda: _HANDLERS[kind](payload or {}, lambda i, n, name: update_progress(job_id, i, n, name))  # noqa: E731

    def _run() -> None:
        with _lock:
            job = _jobs.get(job_id)
            if job is not None:
                job["status"] = "running"
        started = time.monotonic()
        token = set_job_id(job_id)
        try:
            result = fn()
            with _lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["status"] = "done"
                    job["result"] = result
            _log.info("job done", extra=fields(
                job_id=job_id, duration_s=round(time.monotonic() - started, 2)))
        except Exception as e:  # noqa: BLE001
            # The caller only ever sees the first 500 characters of the message;
            # the traceback used to be lost entirely, so a failing skill could
            # not be diagnosed after the fact.
            _log.exception("job failed", extra=fields(
                job_id=job_id, duration_s=round(time.monotonic() - started, 2),
                error_type=type(e).__name__))
            with _lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["status"] = "error"
                    job["error"] = str(e)[:500]
        finally:
            reset_job_id(token)
    _executor.submit(_run)


def get_job(job_id: str, base_url: str | None = None) -> dict[str, Any] | None:
    if durable():
        return jobs_durable.get(job_id, base_url)
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        return {k: v for k, v in job.items() if k not in ("kind", "payload")}


def stats() -> dict[str, int]:
    """Counts by status, for operational diagnostics. Also drops expired
    jobs, so an idle instance does not keep an hour-old result (a full answer
    with its table) in memory until the next job happens to be created."""
    if durable():
        return jobs_durable.stats()
    with _lock:
        _prune_expired()
        out = {"total": len(_jobs), "pending": 0, "running": 0, "done": 0, "error": 0}
        for job in _jobs.values():
            out[job["status"]] = out.get(job["status"], 0) + 1
        return out
