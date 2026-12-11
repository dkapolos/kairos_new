"""Durable asynchronous jobs: Cloud Storage for state, Cloud Tasks for execution.

Why: the in-memory store (jobs.py) loses every job when the instance restarts,
scales to zero or is replaced by a new revision, and a poll then gets an
unexplained 404. Here a job is an object ``jobs/<id>.json`` in the private
runtime-state bucket and its execution is a Cloud Tasks task that POSTs to this
service's authenticated ``/internal/jobs/<id>/run`` endpoint.

Lifecycle (``status``): pending -> running -> done | error.

* **Lease.** A worker claims a job with a generation-checked write that sets
  ``lease_owner``/``lease_until`` and renews it by heartbeat. Only the holder
  of a live lease runs the analysis, so two tasks never run one job twice.
* **Interruption.** If the instance dies mid-run the lease expires. The next
  Cloud Tasks retry (or a poll, or the sweeper) finds an expired lease and
  re-runs the job from the start, up to ``MAX_RUN_ATTEMPTS`` runs; after that
  the job becomes ``error`` with an explicit "interrupted" message. A job never
  just disappears: ``GET /jobs/<id>`` answers 404 only for ids that were never
  created or have been deleted by the retention rule (7 days).
* **Long analyses.** One Cloud Tasks HTTP attempt may last at most 30 minutes,
  so a long job is covered by consecutive attempts: while another worker holds
  a live lease, the handler *watches* for up to ``WATCH_SECONDS`` and answers
  503 if the job is still running, which makes Cloud Tasks dispatch the next
  attempt. This also keeps a request open on the instance that runs the job.
* **Queue limit.** At most ``KAIROS_JOBS_MAX_ACTIVE`` (default 20) jobs may be
  pending or running; further ``/ask/async`` calls get 429 with Retry-After.

Everything is a no-op unless ``KAIROS_TASKS_QUEUE`` and a state bucket are set.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from typing import Any, Callable

from . import persist
from .obs import fields, get_logger

_log = get_logger("jobs.durable")

LEASE_SECONDS = 90
HEARTBEAT_SECONDS = 20
MAX_RUN_ATTEMPTS = 3
WATCH_SECONDS = 28 * 60          # < the 30 min Cloud Tasks HTTP deadline
PROGRESS_MIN_INTERVAL = 1.0
DEFAULT_MAX_ACTIVE = 20
_PREFIX = "jobs/"
_ACTIVE = "jobs-active/"
TERMINAL = ("done", "error")


class QueueFull(RuntimeError):
    pass


class LeaseLost(RuntimeError):
    """This worker no longer owns the job; stop working on it."""


class TaskQueue:
    """Cloud Tasks over REST (google-auth only, no extra client library)."""

    def __init__(self) -> None:
        self.queue = os.environ["KAIROS_TASKS_QUEUE"]          # projects/P/locations/L/queues/Q
        self.invoker = os.environ["KAIROS_INVOKER_SA"]
        self._session = None

    def _http(self):
        if self._session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            self._session = AuthorizedSession(creds)
        return self._session

    def enqueue(self, job_id: str, base_url: str, attempt_tag: str) -> None:
        url = f"{base_url.rstrip('/')}/internal/jobs/{job_id}/run"
        body = {"task": {
            # A deterministic name makes re-enqueueing the same attempt idempotent.
            "name": f"{self.queue}/tasks/{job_id}-{attempt_tag}",
            "dispatchDeadline": "1800s",
            "httpRequest": {
                "httpMethod": "POST", "url": url,
                "headers": {"Content-Type": "application/json"},
                "body": base64.b64encode(b"{}").decode(),
                "oidcToken": {"serviceAccountEmail": self.invoker, "audience": base_url.rstrip("/")},
            }}}
        r = self._http().post(f"https://cloudtasks.googleapis.com/v2/{self.queue}/tasks", json=body, timeout=30)
        if r.status_code == 409:      # same task name already queued/finished recently
            return
        if r.status_code >= 300:
            raise RuntimeError(f"cloud tasks enqueue failed: HTTP {r.status_code}")


_queue: Any = None
_queue_lock = threading.Lock()


def set_queue(q: Any) -> None:
    """Install a queue object (tests) — must provide enqueue(job_id, base_url, tag)."""
    global _queue
    _queue = q


def enabled() -> bool:
    return persist.enabled() and (bool(os.getenv("KAIROS_TASKS_QUEUE")) or _queue is not None)


def _get_queue():
    global _queue
    with _queue_lock:
        if _queue is None:
            _queue = TaskQueue()
        return _queue


def _store():
    return persist._get_store()


def _now() -> float:
    return time.time()


def _read(job_id: str) -> tuple[dict | None, int]:
    data, gen = _store().get(f"{_PREFIX}{job_id}.json")
    return (json.loads(data) if data else None), gen


def _write(job_id: str, rec: dict, gen: int) -> int:
    rec["updated_at"] = _now()
    return _store().put(f"{_PREFIX}{job_id}.json",
                        json.dumps(rec, default=str).encode(), if_generation_match=gen)


def _active_count() -> int:
    return sum(1 for _ in _store().keys(_ACTIVE))


def _mark_active(job_id: str, on: bool) -> None:
    key = f"{_ACTIVE}{job_id}"
    store = _store()
    if on:
        try:
            store.put(key, b"1", if_generation_match=0)
        except persist.PreconditionFailed:
            pass
    else:
        delete = getattr(store, "delete", None)
        if delete:
            delete(key)


# ---------------------------------------------------------------- public API
def create(kind: str, payload: dict, base_url: str) -> str:
    max_active = int(os.getenv("KAIROS_JOBS_MAX_ACTIVE", DEFAULT_MAX_ACTIVE))
    if _active_count() >= max_active:
        raise QueueFull(f"{max_active} analyses are already queued or running")
    job_id = uuid.uuid4().hex
    rec = {"job_id": job_id, "kind": kind, "payload": payload, "base_url": base_url,
           "status": "pending", "progress": None, "result": None, "error": None,
           "created_at": _now(), "attempts": 0, "lease_owner": None, "lease_until": 0,
           "enqueue_seq": 0}
    _write(job_id, rec, 0)
    _mark_active(job_id, True)
    _enqueue(job_id, rec)
    return job_id


def _enqueue(job_id: str, rec: dict) -> None:
    seq = rec.get("enqueue_seq", 0)
    _get_queue().enqueue(job_id, rec["base_url"], f"s{seq}")


def public_view(rec: dict) -> dict[str, Any]:
    """Exactly the fields the in-memory store exposed, so the frontend sees no change."""
    return {"status": rec["status"], "progress": rec.get("progress"),
            "result": rec.get("result"), "error": rec.get("error"),
            "created_at": rec.get("created_at")}


def get(job_id: str, base_url: str | None = None) -> dict[str, Any] | None:
    rec, _ = _read(job_id)
    if rec is None:
        return None
    if rec["status"] not in TERMINAL:
        rec = _recover_if_stalled(job_id, base_url) or rec
    return public_view(rec)


def _recover_if_stalled(job_id: str, base_url: str | None = None) -> dict | None:
    """Poll-time safety net: a non-terminal job whose lease has expired is
    re-queued (or failed after too many interruptions) without waiting for a
    Cloud Tasks retry or the sweeper. The task is sent to the URL of the
    process doing the recovery, not the one that created the job, so a job
    created on a revision that has since been removed is still resumed."""
    rec, gen = _read(job_id)
    if rec is None or rec["status"] in TERMINAL or rec.get("lease_until", 0) > _now():
        return rec
    if rec["status"] == "running" and rec["attempts"] >= MAX_RUN_ATTEMPTS:
        return _fail(job_id, rec, gen, f"interrupted {rec['attempts']} times; giving up")
    # No live lease. Give a freshly created job a short grace period before
    # re-queueing, since its first task may still be waiting for dispatch.
    if _now() - rec.get("updated_at", rec["created_at"]) < LEASE_SECONDS * 2:
        return rec
    rec["enqueue_seq"] = rec.get("enqueue_seq", 0) + 1
    if base_url:
        rec["base_url"] = base_url
    try:
        gen = _write(job_id, rec, gen)
    except persist.PreconditionFailed:
        return _read(job_id)[0]
    _log.warning("job re-queued after stall", extra=fields(job_id=job_id, seq=rec["enqueue_seq"]))
    _enqueue(job_id, rec)
    return rec


def _fail(job_id: str, rec: dict, gen: int, message: str) -> dict:
    rec.update(status="error", error=message[:500], lease_owner=None, lease_until=0)
    try:
        _write(job_id, rec, gen)
    except persist.PreconditionFailed:
        return _read(job_id)[0] or rec
    _mark_active(job_id, False)
    _log.error("job failed", extra=fields(job_id=job_id, error=message[:200]))
    return rec


def sweep(base_url: str | None = None) -> dict[str, int]:
    """Re-queue or fail every stalled non-terminal job. Idempotent."""
    out = {"checked": 0, "requeued_or_failed": 0}
    for key in list(_store().keys(_ACTIVE)):
        job_id = key[len(_ACTIVE):]
        rec, _ = _read(job_id)
        out["checked"] += 1
        if rec is None or rec["status"] in TERMINAL:
            _mark_active(job_id, False)
            continue
        before = (rec["status"], rec.get("enqueue_seq"))
        after = _recover_if_stalled(job_id, base_url)
        if after and (after["status"], after.get("enqueue_seq")) != before:
            out["requeued_or_failed"] += 1
    return out


def stats() -> dict[str, int]:
    return {"active": _active_count(), "durable": 1}


# ------------------------------------------------------------------- worker
def run(job_id: str, handlers: dict[str, Callable[[dict, Callable[[int, int, str], None]], dict]],
        watch_seconds: float = WATCH_SECONDS) -> tuple[int, dict[str, Any]]:
    """Execute (or watch) one job. Returns (http_status, body).

    200 -> this task is finished (job done/failed, or the id is unknown);
    503 -> job still running elsewhere/here after the watch window: retry me.
    """
    owner = uuid.uuid4().hex
    deadline = time.monotonic() + watch_seconds
    while True:
        rec, gen = _read(job_id)
        if rec is None:
            return 200, {"job_id": job_id, "outcome": "unknown job"}
        if rec["status"] in TERMINAL:
            return 200, {"job_id": job_id, "outcome": rec["status"]}
        if rec.get("lease_until", 0) > _now():
            # someone else is running it: watch, keeping this request open
            if time.monotonic() >= deadline:
                return 503, {"job_id": job_id, "outcome": "still running"}
            time.sleep(min(5.0, max(0.05, watch_seconds / 10)))
            continue
        if rec["status"] == "running" and rec["attempts"] >= MAX_RUN_ATTEMPTS:
            _fail(job_id, rec, gen, f"interrupted {rec['attempts']} times; giving up")
            return 200, {"job_id": job_id, "outcome": "error"}
        # claim the lease (generation-checked: exactly one claimant wins)
        rec.update(status="running", lease_owner=owner, lease_until=_now() + LEASE_SECONDS,
                   attempts=rec["attempts"] + 1)
        try:
            gen = _write(job_id, rec, gen)
        except persist.PreconditionFailed:
            continue
        break
    handler = handlers.get(rec["kind"])
    if handler is None:
        _fail(job_id, rec, gen, f"no handler for job kind {rec['kind']!r}")
        return 200, {"job_id": job_id, "outcome": "error"}
    return _execute(job_id, rec, gen, owner, handler)


def _execute(job_id, rec, gen, owner, handler):
    state = {"gen": gen, "rec": rec, "lost": False, "last_progress": 0.0}
    lock = threading.Lock()
    stop = threading.Event()

    def _update(mutator) -> None:
        with lock:
            for _ in range(5):
                cur, g = _read(job_id)
                if cur is None or cur.get("lease_owner") != owner:
                    state["lost"] = True
                    raise LeaseLost(job_id)
                mutator(cur)
                try:
                    state["gen"] = _write(job_id, cur, g)
                    state["rec"] = cur
                    return
                except persist.PreconditionFailed:
                    continue
            raise LeaseLost(job_id)

    def heartbeat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                _update(lambda r: r.update(lease_until=_now() + LEASE_SECONDS))
            except Exception:  # noqa: BLE001
                state["lost"] = True
                return

    def on_progress(step: int, total: int, name: str) -> None:
        if state["lost"]:
            raise LeaseLost(job_id)
        now = time.monotonic()
        if step != total and now - state["last_progress"] < PROGRESS_MIN_INTERVAL:
            return
        state["last_progress"] = now
        _update(lambda r: r.update(progress={"step": step, "total": total, "name": name},
                                   lease_until=_now() + LEASE_SECONDS))

    hb = threading.Thread(target=heartbeat, daemon=True, name="kairos-job-heartbeat")
    hb.start()
    started = time.monotonic()
    try:
        result = handler(rec["payload"], on_progress)
        stop.set()
        _update(lambda r: r.update(status="done", result=result, error=None,
                                   lease_owner=None, lease_until=0))
        _mark_active(job_id, False)
        _log.info("job done", extra=fields(job_id=job_id, duration_s=round(time.monotonic() - started, 2)))
        return 200, {"job_id": job_id, "outcome": "done"}
    except LeaseLost:
        stop.set()
        _log.warning("job lease lost", extra=fields(job_id=job_id))
        return 503, {"job_id": job_id, "outcome": "lease lost"}
    except Exception as e:  # noqa: BLE001
        stop.set()
        _log.exception("job failed", extra=fields(job_id=job_id, error_type=type(e).__name__))
        try:
            _update(lambda r: r.update(status="error", error=str(e)[:500],
                                       lease_owner=None, lease_until=0))
            _mark_active(job_id, False)
        except LeaseLost:
            pass
        return 200, {"job_id": job_id, "outcome": "error"}
    finally:
        stop.set()
