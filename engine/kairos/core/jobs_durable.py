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

from . import persist, trust
from .cancel import JobCancelled
from .obs import fields, get_logger, reset_job_id, set_job_id

_log = get_logger("jobs.durable")

LEASE_SECONDS = 90
HEARTBEAT_SECONDS = 20
MAX_RUN_ATTEMPTS = 3
WATCH_SECONDS = 28 * 60          # < the 30 min Cloud Tasks HTTP deadline
PROGRESS_MIN_INTERVAL = 1.0
DEFAULT_MAX_ACTIVE = 20
_PREFIX = "jobs/"
_ACTIVE = "jobs-active/"
_SLOT = "slot-"
MAX_DISPATCH_FAILURES = 5
RESERVATION_GRACE_S = 120         # an unrecorded reservation is orphaned only after this long
TERMINAL = ("done", "error")


class QueueFull(RuntimeError):
    pass


class LeaseLost(JobCancelled):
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
        # Last line of defence: never create a task (which carries an invoker-account
        # OIDC token) for a URL that is not in the server-controlled trusted set.
        if not trust.is_trusted(base_url):
            raise trust.NoTrustedTarget("refusing to dispatch to an untrusted service URL")
        base_url = trust.normalize(base_url)
        url = f"{base_url}/internal/jobs/{job_id}/run"
        body = {"task": {
            # A deterministic name makes re-enqueueing the same attempt idempotent.
            "name": f"{self.queue}/tasks/{job_id}-{attempt_tag}",
            "dispatchDeadline": "1800s",
            "httpRequest": {
                "httpMethod": "POST", "url": url,
                "headers": {"Content-Type": "application/json"},
                "body": base64.b64encode(b"{}").decode(),
                "oidcToken": {"serviceAccountEmail": self.invoker, "audience": base_url},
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


def _slot_payload(job_id: str, finalized: bool = False) -> bytes:
    return json.dumps({"job_id": job_id, "reserved_at": _now(), "finalized": finalized}).encode()


def _slot_info(data: bytes | None) -> tuple[str | None, float]:
    """(job_id, reserved_at) of a slot object; tolerates the plain-id format."""
    if not data:
        return None, 0.0
    try:
        d = json.loads(data)
        return d["job_id"], float(d.get("reserved_at", 0))
    except Exception:  # noqa: BLE001
        return data.decode(errors="replace"), 0.0


def _reserve_slot(job_id: str, max_active: int) -> str:
    """Atomically claim one of ``max_active`` shared slots.

    Each slot is an object created with ``if_generation_match=0``, which Cloud
    Storage grants to exactly one writer. Counting active jobs and then adding one
    (the previous approach) let concurrent requests — threads of one instance or
    several instances — all see "19 active" and all proceed. Here the limit is the
    number of slot objects, so it cannot be exceeded whatever the interleaving.
    """
    store = _store()
    taken = set(store.keys(_ACTIVE))
    if len(taken) >= max_active:
        raise QueueFull(f"{max_active} analyses are already queued or running")
    for i in range(max_active):
        key = f"{_ACTIVE}{_SLOT}{i:03d}"
        if key in taken:
            continue
        try:
            store.put(key, _slot_payload(job_id), if_generation_match=0)
            return key
        except persist.PreconditionFailed:
            continue            # another request took this slot first
    raise QueueFull(f"{max_active} analyses are already queued or running")


def _finalize_slot(key: str, job_id: str) -> bool:
    """Compare-and-swap the slot to its finalized form; True while it is still ours."""
    store = _store()
    for _ in range(3):
        data, gen = store.get(key)
        if data is None or _slot_info(data)[0] != job_id:
            return False
        try:
            store.put(key, _slot_payload(job_id, finalized=True), if_generation_match=gen)
            return True
        except persist.PreconditionFailed:
            continue                     # slot changed under us: re-read and re-check ownership
    return False


def _release_key(key: str, job_id: str) -> None:
    """Free a slot, but only if it still belongs to this job (idempotent)."""
    store = _store()
    data, gen = store.get(key)
    if data is None or _slot_info(data)[0] != job_id:
        return
    try:
        store.delete(key, if_generation_match=gen)
    except persist.PreconditionFailed:
        pass


def _release(job_id: str, rec: dict | None = None) -> None:
    if rec is None:
        rec, _ = _read(job_id)
    if rec and rec.get("slot"):
        _release_key(rec["slot"], job_id)
    legacy = f"{_ACTIVE}{job_id}"           # markers written before slots existed
    if legacy in set(_store().keys(legacy)):
        _store().delete(legacy)


# ---------------------------------------------------------------- public API
def _trusted_target(base_url: str | None) -> str:
    """``base_url`` if it is a trusted service URL, else the canonical one; raises
    ``NoTrustedTarget`` (fail closed) when nothing is configured."""
    if base_url and trust.is_trusted(base_url):
        return trust.normalize(base_url)
    canonical = trust.resolve_base_url(None)
    if not canonical:
        raise trust.NoTrustedTarget("no trusted service URL is configured (KAIROS_SERVICE_URL)")
    return canonical


def create(kind: str, payload: dict, base_url: str) -> str:
    max_active = int(os.getenv("KAIROS_JOBS_MAX_ACTIVE", DEFAULT_MAX_ACTIVE))
    base_url = _trusted_target(base_url)               # before any slot is reserved
    job_id = uuid.uuid4().hex
    slot = _reserve_slot(job_id, max_active)          # raises QueueFull; atomic
    rec = {"job_id": job_id, "kind": kind, "payload": payload, "base_url": base_url,
           "status": "pending", "progress": None, "result": None, "error": None,
           "created_at": _now(), "attempts": 0, "lease_owner": None, "lease_until": 0,
           "enqueue_seq": 0, "slot": slot, "dispatch_failed": False, "dispatch_failures": 0}
    try:
        _write(job_id, rec, 0)
    except Exception:
        _release_key(slot, job_id)
        raise
    # Between reserving and recording, a sweep may (after RESERVATION_GRACE_S) have
    # judged the slot orphaned. Finalize the reservation with a generation-checked
    # write: that bumps the slot's generation, so a sweeper that inspected the slot
    # before the job record existed can no longer delete it (its delete carries the
    # old generation and fails). If the slot is already gone or taken, the job never
    # ran: remove only this job's own record and refuse.
    try:
        owned = _finalize_slot(slot, job_id)
    except Exception:
        _store().delete(f"{_PREFIX}{job_id}.json")      # our own record, never anyone else's
        _release_key(slot, job_id)                       # and only if the slot is still ours
        raise
    if not owned:
        _store().delete(f"{_PREFIX}{job_id}.json")
        raise QueueFull("the job queue is busy; please retry")
    _dispatch(job_id, rec)
    return job_id


def _enqueue(job_id: str, rec: dict) -> None:
    seq = rec.get("enqueue_seq", 0)
    # A stored URL that is no longer trusted (e.g. a candidate revision removed from
    # the allowlist) is replaced by the canonical service URL, so recovery still works.
    _get_queue().enqueue(job_id, _trusted_target(rec.get("base_url")), f"s{seq}")


def _dispatch(job_id: str, rec: dict) -> bool:
    """Hand the job to Cloud Tasks. A failure is recorded on the job, not raised:
    the job exists and holds its slot, so the caller gets its id and a poll or the
    sweeper re-dispatches (same job, never a second one). Task names are
    deterministic and the worker lease admits one runner, so a retry cannot run
    the analysis twice."""
    try:
        _enqueue(job_id, rec)
        return True
    except Exception as e:  # noqa: BLE001
        _log.error("job dispatch failed", extra=fields(job_id=job_id, error_type=type(e).__name__))
        _note_dispatch_failure(job_id)
        return False


def _note_dispatch_failure(job_id: str) -> None:
    for _ in range(5):
        rec, gen = _read(job_id)
        if rec is None or rec["status"] in TERMINAL:
            return
        rec["dispatch_failures"] = rec.get("dispatch_failures", 0) + 1
        if rec["dispatch_failures"] >= MAX_DISPATCH_FAILURES:
            _fail(job_id, rec, gen, "the analysis could not be queued; please try again later")
            return
        rec["dispatch_failed"] = True
        try:
            _write(job_id, rec, gen)
            return
        except persist.PreconditionFailed:
            continue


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
    # A job whose dispatch already failed has no task at all: no grace needed.
    if (not rec.get("dispatch_failed")
            and _now() - rec.get("updated_at", rec["created_at"]) < LEASE_SECONDS * 2):
        return rec
    rec["enqueue_seq"] = rec.get("enqueue_seq", 0) + 1
    rec["dispatch_failed"] = False
    if base_url:
        rec["base_url"] = base_url
    try:
        gen = _write(job_id, rec, gen)
    except persist.PreconditionFailed:
        return _read(job_id)[0]        # someone else re-queued first: exactly one task per bump
    _log.warning("job re-queued after stall", extra=fields(job_id=job_id, seq=rec["enqueue_seq"]))
    _dispatch(job_id, rec)
    return rec


def _fail(job_id: str, rec: dict, gen: int, message: str) -> dict:
    rec.update(status="error", error=message[:500], lease_owner=None, lease_until=0)
    try:
        _write(job_id, rec, gen)
    except persist.PreconditionFailed:
        return _read(job_id)[0] or rec
    _release(job_id, rec)
    _log.error("job failed", extra=fields(job_id=job_id, error=message[:200]))
    return rec


def sweep(base_url: str | None = None) -> dict[str, int]:
    """Re-queue or fail every stalled non-terminal job. Idempotent."""
    out = {"checked": 0, "requeued_or_failed": 0}
    store = _store()
    for key in list(store.keys(_ACTIVE)):
        name = key[len(_ACTIVE):]
        gen = 0
        reserved_at = 0.0
        if name.startswith(_SLOT):
            data, gen = store.get(key)
            if data is None:
                continue
            job_id, reserved_at = _slot_info(data)
        else:
            job_id = name                      # legacy marker
        rec, _ = _read(job_id)
        out["checked"] += 1
        if rec is None:
            # No job record yet. create() reserves the slot *before* writing the
            # record, so this is normally a request that is still in flight:
            # leave it alone unless the reservation is old enough to be orphaned.
            if _now() - reserved_at < RESERVATION_GRACE_S:
                continue
        elif rec["status"] not in TERMINAL:
            before = (rec["status"], rec.get("enqueue_seq"))
            after = _recover_if_stalled(job_id, base_url)
            if after and (after["status"], after.get("enqueue_seq")) != before:
                out["requeued_or_failed"] += 1
            continue
        # terminal job, or an orphaned reservation: free the slot, but only if it is
        # still the same object we inspected (generation check), never a newer one.
        if name.startswith(_SLOT):
            try:
                store.delete(key, if_generation_match=gen)
            except persist.PreconditionFailed:
                pass
        else:
            store.delete(key)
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
            # No write this time, but never skip the ownership check: a stale
            # worker must stop at the next stage boundary, not up to a heartbeat later.
            cur, _ = _read(job_id)
            if cur is None or cur.get("lease_owner") != owner:
                state["lost"] = True
                raise LeaseLost(job_id)
            return
        state["last_progress"] = now
        _update(lambda r: r.update(progress={"step": step, "total": total, "name": name},
                                   lease_until=_now() + LEASE_SECONDS))

    hb = threading.Thread(target=heartbeat, daemon=True, name="kairos-job-heartbeat")
    hb.start()
    started = time.monotonic()
    try:
        token = set_job_id(job_id)
        try:
            result = handler(rec["payload"], on_progress)
        finally:
            reset_job_id(token)
        stop.set()
        _update(lambda r: r.update(status="done", result=result, error=None,
                                   lease_owner=None, lease_until=0))
        _release(job_id)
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
            _release(job_id)
        except LeaseLost:
            pass
        return 200, {"job_id": job_id, "outcome": "error"}
    finally:
        stop.set()
