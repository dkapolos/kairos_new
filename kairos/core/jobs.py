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
        try:
            result = fn()
            with _lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["status"] = "done"
                    job["result"] = result
        except Exception as e:  # noqa: BLE001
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
