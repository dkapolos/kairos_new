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
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .obs import fields, get_logger

_log = get_logger("jobs")

_JOB_TTL_SECONDS = 3600

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="kairos-job")
_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


def _prune_expired() -> None:
    cutoff = time.time() - _JOB_TTL_SECONDS
    for job_id in [j for j, v in _jobs.items() if v["created_at"] < cutoff]:
        del _jobs[job_id]


def create_job() -> str:
    job_id = uuid.uuid4().hex
    with _lock:
        _prune_expired()
        _jobs[job_id] = {
            "status": "pending", "progress": None, "result": None,
            "error": None, "created_at": time.time(),
        }
    return job_id


def update_progress(job_id: str, step: int, total: int, name: str) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["status"] = "running"
            job["progress"] = {"step": step, "total": total, "name": name}


def submit(job_id: str, fn: Callable[[], dict]) -> None:
    def _run() -> None:
        with _lock:
            job = _jobs.get(job_id)
            if job is not None:
                job["status"] = "running"
        started = time.monotonic()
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
    _executor.submit(_run)


def get_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None


def stats() -> dict[str, int]:
    """Counts by status, for operational diagnostics. Also drops expired
    jobs, so an idle instance does not keep an hour-old result (a full answer
    with its table) in memory until the next job happens to be created."""
    with _lock:
        _prune_expired()
        out = {"total": len(_jobs), "pending": 0, "running": 0, "done": 0, "error": 0}
        for job in _jobs.values():
            out[job["status"]] = out.get(job["status"], 0) + 1
        return out
