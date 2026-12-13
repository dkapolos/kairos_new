"""Durable async jobs: state survives restarts, interrupted work is resumed or
explicitly failed, one job never runs twice at once, the queue is bounded."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

from kairos import api
from kairos.core import jobs, jobs_durable as jd, persist
from kairos.core.config import CFG

SA = "kairos-invoker@example.iam.gserviceaccount.com"


class FakeQueue:
    def __init__(self):
        self.tasks = []

    def enqueue(self, job_id, base_url, tag):
        self.tasks.append((job_id, base_url, tag))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    store = persist.MemoryStore()
    persist.set_store(store)
    q = FakeQueue()
    jd.set_queue(q)
    monkeypatch.setenv("KAIROS_INVOKER_SA", SA)
    monkeypatch.setenv("KAIROS_SERVICE_URL", "https://svc.run.app")
    yield store, q
    jd.set_queue(None)
    persist.reset()


def _handlers(fn):
    return {"t": fn}


def _make(q=None, kind="t", payload=None):
    return jd.create(kind, payload or {"x": 1}, "https://svc.run.app")


def test_create_persists_and_enqueues(env):
    store, q = env
    jid = _make()
    assert q.tasks == [(jid, "https://svc.run.app", "s0")]
    view = jd.get(jid)
    assert view == {"status": "pending", "progress": None, "result": None, "error": None,
                    "created_at": view["created_at"]}


def test_unknown_job_is_none(env):
    assert jd.get("nope") is None


def test_run_to_completion_with_progress(env):
    store, q = env
    jid = _make()
    seen = []

    def work(payload, on_progress):
        on_progress(1, 2, "first")
        seen.append(jd.get(jid)["progress"])
        on_progress(2, 2, "second")
        return {"answer": payload["x"] + 1}

    status, body = jd.run(jid, _handlers(work), watch_seconds=0.2)
    assert (status, body["outcome"]) == (200, "done")
    assert seen[0] == {"step": 1, "total": 2, "name": "first"}
    v = jd.get(jid)
    assert v["status"] == "done" and v["result"] == {"answer": 2} and v["error"] is None
    assert jd.stats()["active"] == 0


def test_job_survives_instance_restart(env):
    """State is in the bucket, so a brand-new process still answers the poll."""
    store, q = env
    jid = _make()
    jd.run(jid, _handlers(lambda p, cb: {"ok": True}), watch_seconds=0.2)
    persist.set_store(store)          # "new instance": same bucket, nothing in memory
    assert jd.get(jid)["result"] == {"ok": True}


def test_handler_error_is_reported_not_lost(env):
    jid = _make()

    def boom(p, cb):
        raise ValueError("model exploded")

    status, body = jd.run(jid, _handlers(boom), watch_seconds=0.2)
    assert (status, body["outcome"]) == (200, "error")
    v = jd.get(jid)
    assert v["status"] == "error" and "model exploded" in v["error"]


def test_interrupted_worker_is_resumed_by_next_attempt(env):
    store, q = env
    jid = _make()
    # a worker claims the lease and then its instance dies (lease never renewed)
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_owner="dead", lease_until=time.time() - 1, attempts=1)
    jd._write(jid, rec, gen)
    status, body = jd.run(jid, _handlers(lambda p, cb: {"resumed": True}), watch_seconds=0.2)
    assert (status, body["outcome"]) == (200, "done")
    assert jd._read(jid)[0]["attempts"] == 2
    assert jd.get(jid)["result"] == {"resumed": True}


def test_repeated_interruption_ends_in_explicit_error(env):
    jid = _make()
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_owner="dead", lease_until=time.time() - 1,
               attempts=jd.MAX_RUN_ATTEMPTS)
    jd._write(jid, rec, gen)
    status, body = jd.run(jid, _handlers(lambda p, cb: {}), watch_seconds=0.2)
    assert body["outcome"] == "error"
    v = jd.get(jid)
    assert v["status"] == "error" and "interrupted" in v["error"]


def test_poll_requeues_a_stalled_job(env, monkeypatch):
    store, q = env
    jid = _make()
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_owner="dead", lease_until=time.time() - 1, attempts=1,
               updated_at=time.time() - 1000)
    store.put(f"jobs/{jid}.json", __import__("json").dumps(rec).encode(), if_generation_match=gen)
    n = len(q.tasks)
    assert jd.get(jid)["status"] == "running"
    assert len(q.tasks) == n + 1 and q.tasks[-1][2] == "s1"     # re-queued, distinct task name
    jd.get(jid)                                                 # poll again right away
    assert len(q.tasks) == n + 1                                # not re-queued twice


def test_sweeper_fails_exhausted_jobs_and_requeues_others(env):
    store, q = env
    stuck, exhausted = _make(), _make()
    for jid, attempts in ((stuck, 1), (exhausted, jd.MAX_RUN_ATTEMPTS)):
        rec, gen = jd._read(jid)
        rec.update(status="running", lease_until=time.time() - 1, attempts=attempts)
        store.put(f"jobs/{jid}.json", __import__("json").dumps({**rec, "updated_at": 1}).encode(),
                  if_generation_match=gen)
    out = jd.sweep()
    assert out["requeued_or_failed"] == 2
    assert jd.get(exhausted)["status"] == "error"
    assert jd.get(stuck)["status"] == "running"


def test_two_tasks_never_run_one_job_twice(env):
    jid = _make()
    ran, gate = [], threading.Event()

    def slow(p, cb):
        ran.append(1)
        gate.wait(5)
        return {"done": 1}

    results = []
    t1 = threading.Thread(target=lambda: results.append(jd.run(jid, _handlers(slow), watch_seconds=5)))
    t1.start()
    time.sleep(0.3)
    # a second task arrives while the first holds a live lease: it only watches
    t2_result = jd.run(jid, _handlers(slow), watch_seconds=0.3)
    assert t2_result[0] == 503 and t2_result[1]["outcome"] == "still running"
    gate.set()
    t1.join()
    assert len(ran) == 1 and results[0][0] == 200


def test_queue_limit(env, monkeypatch):
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "2")
    _make(); _make()
    with pytest.raises(jd.QueueFull):
        _make()


def test_lost_lease_stops_the_worker(env):
    store, q = env
    jid = _make()

    def work(p, cb):
        rec, gen = jd._read(jid)                 # another worker steals the job
        rec["lease_owner"] = "thief"
        jd._write(jid, rec, gen)
        cb(1, 3, "step")                         # progress callback must now abort the work
        return {"never": True}

    status, body = jd.run(jid, _handlers(work), watch_seconds=0.2)
    assert status == 503 and body["outcome"] == "lease lost"
    assert jd.get(jid)["result"] is None


# ------------------------------------------------------------------ HTTP layer
@pytest.fixture
def client(env, monkeypatch):
    api.limiter.reset()
    monkeypatch.setattr(api, "_global_hits", api.deque())
    monkeypatch.setattr(api, "_API_KEY", None)
    monkeypatch.setattr(api, "_verify_google_oidc",
                        lambda tok, aud: {"email": SA if tok == "good" else "evil@x", "email_verified": True,
                                          "aud": aud})
    monkeypatch.setattr(api, "_run_ask", lambda req, on_progress=None: (on_progress(1, 1, "s") if on_progress else None,
                                                                          {"text": "answer for " + req.question})[1])
    return TestClient(api.app)


def test_http_async_flow_matches_existing_contract(client, env, monkeypatch):
    store, q = env
    # a candidate revision URL is used only because the operator allowlisted it
    monkeypatch.setenv("KAIROS_ALLOWED_SERVICE_URLS", "https://kairos-x.europe-west1.run.app")
    r = client.post("/ask/async", json={"question": "hello there", "sector": "M"},
                    headers={"host": "kairos-x.europe-west1.run.app"})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    assert q.tasks[-1][1] == "https://kairos-x.europe-west1.run.app"      # target = the URL it came in on
    assert client.get(f"/jobs/{jid}").json()["status"] == "pending"
    run = client.post(f"/internal/jobs/{jid}/run", headers={"authorization": "Bearer good",
                                                           "host": "kairos-x.europe-west1.run.app"})
    assert run.status_code == 200 and run.json()["outcome"] == "done"
    body = client.get(f"/jobs/{jid}").json()
    assert body["status"] == "done" and body["result"]["text"] == "answer for hello there"
    assert set(body) == {"status", "progress", "result", "error", "created_at"}


def test_http_unknown_job_is_404_with_message(client):
    r = client.get("/jobs/deadbeef")
    assert r.status_code == 404


def test_internal_endpoints_require_the_invoker(client):
    for hdr in ({}, {"authorization": "Bearer evil"}, {"x-api-key": "anything"}):
        r = client.post("/internal/jobs/abc/run", headers=hdr)
        assert r.status_code in (401, 403)
    assert client.post("/internal/jobs/sweep").status_code == 401
    assert client.post("/internal/schedule/twin-sync").status_code == 401
    assert client.post("/internal/schedule/news-refresh",
                       headers={"authorization": "Bearer good"}).status_code == 202


def test_http_queue_full_is_429_with_retry_after(client, monkeypatch):
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "1")
    assert client.post("/ask/async", json={"question": "one two", "sector": "M"}).status_code == 202
    r = client.post("/ask/async", json={"question": "three four", "sector": "M"})
    assert r.status_code == 429 and r.headers["retry-after"] == "60"


def test_untrusted_host_header_cannot_redirect_tasks(client, env):
    store, q = env
    client.post("/ask/async", json={"question": "hello there", "sector": "M"},
                headers={"host": "attacker.example.com"})
    assert q.tasks[-1][1] == "https://svc.run.app"


def test_scheduled_twin_sync_uses_watch_once_and_reports(monkeypatch):
    from kairos.core import twin as TW
    calls = []

    class _T:
        quarter, snapshot_id = "2026Q4", "abc"

    monkeypatch.setattr(TW, "watch_once", lambda sec, q, live=None: calls.append((sec, q, live)) or
                        {"twin": _T(), "changed": True, "alert_event": None})
    progress = []
    out = api._twin_sync_handler({"sectors": ["M", "C"], "live": False}, lambda *a: progress.append(a))
    assert [c[0] for c in calls] == ["M", "C"] and all(c[2] is False for c in calls)
    assert out["synced"][0] == {"sector": "M", "quarter": "2026Q4", "snapshot_id": "abc",
                                "changed": True, "alert": False}
    assert progress[-1] == (2, 2, "C")


def test_stalled_job_is_resumed_on_the_url_that_notices_it(env, monkeypatch):
    """A job created on a revision that was later removed is re-queued to the
    live URL of whoever polls it (an allowlisted one), not to the dead one."""
    store, q = env
    monkeypatch.setenv("KAIROS_ALLOWED_SERVICE_URLS", "https://live.run.app")
    jid = jd.create("t", {}, "https://dead-revision.run.app")
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_until=time.time() - 1, attempts=1, updated_at=1)
    store.put(f"jobs/{jid}.json", __import__("json").dumps(rec).encode(), if_generation_match=gen)
    jd.get(jid, base_url="https://live.run.app")
    assert q.tasks[-1] == (jid, "https://live.run.app", "s1")
    assert jd._read(jid)[0]["base_url"] == "https://live.run.app"


# ------------------------------------------------ review findings: leases, slots, dispatch
def test_lease_loss_stops_a_multi_stage_showcase(env, monkeypatch):
    """A stale worker must not run further analysis stages or publish a result."""
    from kairos.core import router, showcase
    store, q = env
    jid = _make()
    ran = []

    def fake_run_skill(skill, sector, quarter):
        ran.append(skill)
        if len(ran) == 2:                             # after the 2nd stage another worker takes the lease
            rec, gen = jd._read(jid)
            rec["lease_owner"] = "replacement-worker"
            rec["lease_until"] = time.time() + 600
            jd._write(jid, rec, gen)
        return {}
    monkeypatch.setattr(router, "run_skill", fake_run_skill)

    def handler(payload, on_progress):
        return showcase.run_showcase("M", "2025Q1", live=False, on_progress=on_progress)

    status, body = jd.run(jid, {"t": handler}, watch_seconds=0.2)
    assert status == 503 and body["outcome"] == "lease lost"
    assert ran == ["forecast_growth", "crisis_nowcast"]          # stage 3 (supply_chain) never started
    rec, _ = jd._read(jid)
    assert rec["status"] == "running" and rec["lease_owner"] == "replacement-worker"
    assert rec["result"] is None                                  # nothing published by the stale worker


def test_showcase_propagates_cancellation_but_not_other_progress_errors(monkeypatch):
    from kairos.core import router, showcase
    from kairos.core.cancel import JobCancelled
    monkeypatch.setattr(router, "run_skill", lambda *a, **k: {})
    seen = []

    def cancelling(i, n, name):
        seen.append(name)
        if i == 2:
            raise JobCancelled()
    with pytest.raises(JobCancelled):
        showcase.run_showcase("M", "2025Q1", live=False, on_progress=cancelling)
    assert len(seen) == 2

    calls = []

    def stop_after(i, n, name):
        calls.append(i)
        if i >= 3:
            raise JobCancelled()
        raise ValueError("x")
    with pytest.raises(JobCancelled):
        showcase.run_showcase("M", "2025Q1", live=False, on_progress=stop_after)
    assert calls[:3] == [1, 2, 3]


def test_progress_checks_the_lease_even_when_it_skips_the_write(env):
    store, q = env
    jid = _make()

    def work(p, cb):
        cb(1, 5, "first")                              # writes progress
        rec, gen = jd._read(jid); rec["lease_owner"] = "thief"; jd._write(jid, rec, gen)
        cb(2, 5, "second")                             # inside the 1 s throttle window: no write, but must still stop
        return {"never": True}
    status, body = jd.run(jid, _handlers(work), watch_seconds=0.2)
    assert status == 503 and body["outcome"] == "lease lost"


def test_burst_of_concurrent_creates_never_exceeds_the_limit(env, monkeypatch):
    store, q = env
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "5")
    ok, full, errs = [], [], []
    barrier = threading.Barrier(40)

    def go():
        barrier.wait()
        try:
            ok.append(jd.create("t", {}, "https://svc.run.app"))
        except jd.QueueFull:
            full.append(1)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go) for _ in range(40)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and len(ok) == 5 and len(full) == 35
    assert jd._active_count() == 5 and len(q.tasks) == 5


def test_slot_is_freed_when_the_job_finishes_and_never_freed_twice(env, monkeypatch):
    store, q = env
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "1")
    a = _make()
    with pytest.raises(jd.QueueFull):
        _make()
    jd.run(a, _handlers(lambda p, cb: {"ok": 1}), watch_seconds=0.2)
    b = _make()                                         # slot reused by a new job
    jd._release(a)                                      # stale second release of job a ...
    assert jd._active_count() == 1                      # ... must not free job b's slot
    with pytest.raises(jd.QueueFull):
        _make()
    assert b


class FailingQueue(FakeQueue):
    def __init__(self, fail_times):
        super().__init__(); self.fail_times = fail_times

    def enqueue(self, job_id, base_url, tag):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("cloud tasks enqueue failed: HTTP 503")
        super().enqueue(job_id, base_url, tag)


def test_failed_dispatch_returns_the_job_and_a_poll_redispatches_it(env):
    store, _ = env
    q = FailingQueue(1)
    jd.set_queue(q)
    jid = _make()                                       # no exception, id returned
    assert jd._active_count() == 1 and q.tasks == []
    rec, _g = jd._read(jid)
    assert rec["status"] == "pending" and rec["dispatch_failed"] and rec["dispatch_failures"] == 1
    view = jd.get(jid, "https://svc.run.app")           # a poll re-dispatches without the 180 s grace
    assert view["status"] == "pending" and len(q.tasks) == 1 and q.tasks[0][2] == "s1"
    assert not jd._read(jid)[0]["dispatch_failed"]
    runs = []
    for _ in range(2):                                  # the task and a duplicate delivery
        jd.run(jid, _handlers(lambda p, cb: runs.append(1) or {"ok": 1}), watch_seconds=0.2)
    assert runs == [1] and jd.get(jid)["status"] == "done"


def test_repeated_dispatch_failure_ends_in_an_error_and_frees_the_slot(env):
    store, _ = env
    jd.set_queue(FailingQueue(99))
    jid = _make()
    for _ in range(jd.MAX_DISPATCH_FAILURES + 2):
        jd.get(jid, "https://svc.run.app")
    view = jd.get(jid)
    assert view["status"] == "error" and "could not be queued" in view["error"]
    assert jd._active_count() == 0


def test_sweeper_redispatches_a_job_whose_dispatch_failed(env):
    store, _ = env
    q = FailingQueue(1)
    jd.set_queue(q)
    jid = _make()
    out = jd.sweep("https://svc.run.app")
    assert out["requeued_or_failed"] == 1 and len(q.tasks) == 1 and q.tasks[0][0] == jid


def test_http_async_survives_a_dispatch_failure(client, env):
    store, _ = env
    jd.set_queue(FailingQueue(1))
    r = client.post("/ask/async", json={"question": "hello"})
    assert r.status_code == 202 and r.json()["job_id"]


# ------------------------------------- sweeper vs a reservation still being created
def test_sweep_does_not_release_a_reservation_that_create_is_still_recording(env, monkeypatch):
    """create() reserves the slot, then writes the job record, then dispatches.
    A sweep in that window sees a slot without a record; it must leave it alone."""
    store, q = env
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "1")
    in_window, release = threading.Event(), threading.Event()
    real_write = jd._write

    def slow_write(job_id, rec, gen):
        in_window.set()
        assert release.wait(5)
        return real_write(job_id, rec, gen)
    monkeypatch.setattr(jd, "_write", slow_write)
    out = {}
    t = threading.Thread(target=lambda: out.update(jid=jd.create("t", {}, "https://svc.run.app")))
    t.start()
    assert in_window.wait(5)
    assert jd._active_count() == 1                         # slot reserved, record not yet written
    assert jd.sweep("https://svc.run.app")["checked"] == 1
    assert jd._active_count() == 1                         # sweep left the reservation alone
    with pytest.raises(jd.QueueFull):                      # and nobody could steal the capacity
        jd._reserve_slot("intruder", 1)
    release.set(); t.join(5)
    assert jd._active_count() == 1 and jd.get(out["jid"])["status"] == "pending"
    assert q.tasks and q.tasks[0][0] == out["jid"]


def test_sweep_reclaims_a_reservation_orphaned_by_a_crashed_create(env, monkeypatch):
    store, q = env
    slot = jd._reserve_slot("ghost-job", 3)                # reserved, then the process died: no record
    assert jd.sweep()["checked"] == 1 and jd._active_count() == 1       # still within the grace period
    monkeypatch.setattr(jd, "_now", lambda: time.time() + jd.RESERVATION_GRACE_S + 5)
    jd.sweep()
    assert jd._active_count() == 0 and slot not in store.objects


def test_sweep_never_releases_a_slot_that_changed_hands(env, monkeypatch):
    store, _ = env
    slot = jd._reserve_slot("old-job", 1)
    monkeypatch.setattr(jd, "_now", lambda: time.time() + jd.RESERVATION_GRACE_S + 5)
    real_get = store.get

    def racing_get(key):
        data, gen = real_get(key)
        if key == slot:                                    # between inspection and delete, the slot is reused
            store.delete(slot)
            store.put(slot, jd._slot_payload("new-job"), if_generation_match=0)
        return data, gen
    store.get = racing_get
    jd.sweep()
    store.get = real_get
    assert jd._slot_info(store.get(slot)[0])[0] == "new-job"           # the newer reservation survived


def test_create_refuses_to_run_a_job_whose_slot_was_reclaimed(env, monkeypatch):
    store, q = env
    real_write = jd._write

    def write_then_lose_slot(job_id, rec, gen):
        r = real_write(job_id, rec, gen)
        store.delete(rec["slot"])                          # a sweep after the grace period reclaimed it
        return r
    monkeypatch.setattr(jd, "_write", write_then_lose_slot)
    with pytest.raises(jd.QueueFull):
        _make()
    assert q.tasks == [] and not [k for k in store.objects if k.startswith("jobs/")]


# ------------------- review: stale sweeper delete after create() dispatched the job
def test_stale_sweeper_delete_cannot_remove_a_finalized_dispatched_slot(env, monkeypatch):
    """Exact interleaving, driven by barriers (no sleeps):
       1 create() reserves the slot            2 the sweeper reads the slot, sees NO job record
       3 create() writes the record, finalizes 4 the job is dispatched
       5 only now does the sweeper make its delayed delete (carrying the generation it saw in 2)."""
    store, q = env
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "1")
    monkeypatch.setattr(jd, "RESERVATION_GRACE_S", 0)               # the reservation counts as old

    reserved, write_now = threading.Event(), threading.Event()
    observed, resume_sweeper = threading.Event(), threading.Event()
    real_write, real_read = jd._write, jd._read
    sweeper = {}

    def gated_write(job_id, rec, gen):
        reserved.set()                                              # (1) slot reserved, record not written
        assert write_now.wait(10)
        return real_write(job_id, rec, gen)

    def gated_read(job_id):
        out = real_read(job_id)
        if threading.current_thread() is sweeper.get("t") and out[0] is None:
            observed.set()                                          # (2) sweeper saw the missing record ...
            assert resume_sweeper.wait(10)                          # ... and is held before it deletes
        return out
    monkeypatch.setattr(jd, "_write", gated_write)
    monkeypatch.setattr(jd, "_read", gated_read)

    owned_at_dispatch = []
    real_enqueue = q.enqueue

    def checked_enqueue(job_id, base_url, tag):
        slot = [k for k in store.objects if k.startswith("jobs-active/")]
        owned_at_dispatch.append(bool(slot) and jd._slot_info(store.objects[slot[0]][0])[0] == job_id)
        return real_enqueue(job_id, base_url, tag)
    q.enqueue = checked_enqueue

    out = {}
    creator = threading.Thread(target=lambda: out.update(jid=jd.create("t", {}, "https://svc.run.app")))
    creator.start()
    assert reserved.wait(10)
    sweeper["t"] = threading.Thread(target=lambda: jd.sweep("https://svc.run.app"))
    sweeper["t"].start()
    assert observed.wait(10)
    write_now.set(); creator.join(10)                               # (3)+(4) record written, finalized, dispatched
    assert not creator.is_alive() and q.tasks and q.tasks[0][0] == out["jid"]
    resume_sweeper.set(); sweeper["t"].join(10)                     # (5) the stale delete is attempted now
    monkeypatch.setattr(jd, "_read", real_read)

    assert owned_at_dispatch == [True]                              # dispatched while holding a valid slot
    assert jd._active_count() == 1                                  # the dispatched job kept its slot
    assert jd._slot_info(store.get(next(k for k in store.objects if k.startswith("jobs-active/")))[0])[0] == out["jid"]
    with pytest.raises(jd.QueueFull):                               # capacity is not exceeded
        jd._reserve_slot("another-job", 1)
    with pytest.raises(jd.QueueFull):
        _make()
    assert len(q.tasks) == 1


def test_finalize_failure_cleans_up_only_this_jobs_resources(env, monkeypatch):
    store, q = env
    monkeypatch.setenv("KAIROS_JOBS_MAX_ACTIVE", "2")
    other = _make()                                                  # an unrelated job with its own slot and record
    def boom(slot, job_id):
        raise RuntimeError("storage unavailable")
    monkeypatch.setattr(jd, "_finalize_slot", boom)
    with pytest.raises(RuntimeError):
        _make()
    assert jd._read(other)[0] is not None and jd._active_count() == 1       # the other job is untouched
    assert len([k for k in store.objects if k.startswith("jobs/")]) == 1    # our record was removed
    assert len(q.tasks) == 1                                                # nothing dispatched for the failed one


# ------------- review: the Host header must never choose a task target or OIDC audience
EVIL_HOSTS = [
    "attacker.example.com",
    "attacker.run.app",                     # looks like Cloud Run, belongs to someone else
    "evil-svc-abc123-ew.a.run.app",
    "svc.run.app.attacker.com",             # trusted name as a prefix
    "attacker.com/svc.run.app",
    "svc.run.app@attacker.run.app",
    "attacker.run.app:443",
    "",                                     # missing/blank
    "localhost",
]


@pytest.fixture
def audiences(client, monkeypatch):
    """Capture every OIDC audience the engine is asked to verify against."""
    seen = []
    base = api._verify_google_oidc

    def spy(tok, aud):
        seen.append(aud)
        return base(tok, aud)
    monkeypatch.setattr(api, "_verify_google_oidc", spy)
    return seen


@pytest.mark.parametrize("host", EVIL_HOSTS)
def test_untrusted_host_cannot_choose_task_target_or_oidc_audience(client, env, audiences, host):
    store, q = env
    r = client.post("/ask/async", json={"question": "hello there", "sector": "M"}, headers={"host": host})
    assert r.status_code == 202
    assert q.tasks[-1][1] == "https://svc.run.app"                       # canonical, whatever the Host said
    jid = r.json()["job_id"]
    client.post(f"/internal/jobs/{jid}/run", headers={"authorization": "Bearer good", "host": host})
    assert audiences and set(audiences) == {"https://svc.run.app"}       # audience never taken from the Host
    assert all("attacker" not in t[1] for t in q.tasks)


def test_recovery_poll_with_an_evil_host_requeues_to_the_canonical_service(env, monkeypatch):
    store, q = env
    jid = _make()
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_until=time.time() - 1, attempts=1, updated_at=1)
    store.put(f"jobs/{jid}.json", __import__("json").dumps(rec).encode(), if_generation_match=gen)
    from starlette.requests import Request
    req = Request({"type": "http", "headers": [(b"host", b"attacker.run.app")], "method": "GET",
                   "path": "/", "query_string": b"", "client": ("1.2.3.4", 1)})
    jd.get(jid, api._service_base_url(req))
    assert q.tasks[-1][1] == "https://svc.run.app" and jd._read(jid)[0]["base_url"] == "https://svc.run.app"


def test_configured_canonical_url_is_used_even_when_host_is_a_different_trusted_alias(client, env, audiences):
    store, q = env
    r = client.post("/ask/async", json={"question": "hello there", "sector": "M"}, headers={"host": "svc.run.app"})
    assert r.status_code == 202 and q.tasks[-1][1] == "https://svc.run.app"
    from kairos.core import trust
    assert trust.resolve_base_url("SVC.RUN.APP:443") == "https://svc.run.app"      # case and port do not matter


def test_allowlisted_candidate_revision_runs_its_own_jobs(client, env, audiences, monkeypatch):
    store, q = env
    cand = "cand---svc-abc-ew.a.run.app"
    monkeypatch.setenv("KAIROS_ALLOWED_SERVICE_URLS", f"https://{cand}, https://other---svc-abc-ew.a.run.app")
    r = client.post("/ask/async", json={"question": "hello there", "sector": "M"}, headers={"host": cand})
    assert q.tasks[-1][1] == f"https://{cand}"
    jid = r.json()["job_id"]
    client.post(f"/internal/jobs/{jid}/run", headers={"authorization": "Bearer good", "host": cand})
    assert audiences[-1] == f"https://{cand}"
    # an allowlisted URL is chosen only by an exact Host match; a look-alike is not
    r2 = client.post("/ask/async", json={"question": "hello again", "sector": "M"},
                     headers={"host": "cand---svc-abc-ew.a.run.app.attacker.com"})
    assert q.tasks[-1][1] == "https://svc.run.app"


def test_invalid_allowlist_entries_are_ignored(monkeypatch):
    from kairos.core import trust
    monkeypatch.setenv("KAIROS_SERVICE_URL", "https://svc.run.app")
    monkeypatch.setenv("KAIROS_ALLOWED_SERVICE_URLS",
                       "http://plain.run.app, https://*.run.app, https://u:p@x.run.app, https://x.run.app/path, "
                       "https://x.run.app:8443, not a url, https://ok---svc.run.app")
    assert trust.trusted_base_urls() == ["https://svc.run.app", "https://ok---svc.run.app"]
    assert not trust.is_trusted("https://attacker.run.app") and trust.is_trusted("https://ok---svc.run.app/")


def test_no_configured_url_fails_closed(client, env, monkeypatch):
    store, q = env
    monkeypatch.delenv("KAIROS_SERVICE_URL", raising=False)
    monkeypatch.delenv("KAIROS_ALLOWED_SERVICE_URLS", raising=False)
    n_tasks = len(q.tasks)
    r = client.post("/ask/async", json={"question": "hello there", "sector": "M"}, headers={"host": "attacker.run.app"})
    assert r.status_code == 503 and len(q.tasks) == n_tasks              # no task, nothing dispatched
    assert not [k for k in store.objects if k.startswith(("jobs/", "jobs-active/"))]   # no job or slot left behind
    called = []
    monkeypatch.setattr(api, "_verify_google_oidc", lambda tok, aud: called.append(aud) or {})
    r2 = client.post("/internal/jobs/abc/run", headers={"authorization": "Bearer good", "host": "attacker.run.app"})
    assert r2.status_code == 503 and called == []                        # no token verified against a Host-derived audience


class _Session:
    def __init__(self):
        self.posts = []

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return type("R", (), {"status_code": 200})()


def test_cloud_tasks_client_refuses_untrusted_targets_and_uses_trusted_audience(monkeypatch):
    monkeypatch.setenv("KAIROS_SERVICE_URL", "https://svc.run.app")
    monkeypatch.delenv("KAIROS_ALLOWED_SERVICE_URLS", raising=False)
    monkeypatch.setenv("KAIROS_TASKS_QUEUE", "projects/p/locations/l/queues/q")
    monkeypatch.setenv("KAIROS_INVOKER_SA", SA)
    sess = _Session()
    tq = jd.TaskQueue()
    monkeypatch.setattr(tq, "_http", lambda: sess)
    for evil in ("https://attacker.run.app", "http://svc.run.app", "https://svc.run.app.attacker.com", ""):
        with pytest.raises(Exception, match="untrusted"):
            tq.enqueue("job1", evil, "s0")
    assert sess.posts == []                                              # no task, hence no OIDC token, for any of them
    tq.enqueue("job1", "https://SVC.run.app/", "s0")
    (url, body), = sess.posts
    req = body["task"]["httpRequest"]
    assert req["url"] == "https://svc.run.app/internal/jobs/job1/run"
    assert req["oidcToken"] == {"serviceAccountEmail": SA, "audience": "https://svc.run.app"}


def test_job_created_on_a_since_removed_candidate_is_redispatched_to_the_canonical_service(env, monkeypatch):
    store, q = env
    monkeypatch.setenv("KAIROS_ALLOWED_SERVICE_URLS", "https://cand---svc.run.app")
    jid = jd.create("t", {}, "https://cand---svc.run.app")
    assert q.tasks[-1][1] == "https://cand---svc.run.app"
    monkeypatch.delenv("KAIROS_ALLOWED_SERVICE_URLS")                    # candidate removed from the allowlist
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_until=time.time() - 1, attempts=1, updated_at=1)
    store.put(f"jobs/{jid}.json", __import__("json").dumps(rec).encode(), if_generation_match=gen)
    jd.get(jid)
    assert q.tasks[-1][1] == "https://svc.run.app"
