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


def test_http_async_flow_matches_existing_contract(client, env):
    store, q = env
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


def test_stalled_job_is_resumed_on_the_url_that_notices_it(env):
    """A job created on a revision that was later removed is re-queued to the
    live URL of whoever polls it, not to the dead one."""
    store, q = env
    jid = jd.create("t", {}, "https://dead-revision.run.app")
    rec, gen = jd._read(jid)
    rec.update(status="running", lease_until=time.time() - 1, attempts=1, updated_at=1)
    store.put(f"jobs/{jid}.json", __import__("json").dumps(rec).encode(), if_generation_match=gen)
    jd.get(jid, base_url="https://live.run.app")
    assert q.tasks[-1] == (jid, "https://live.run.app", "s1")
    assert jd._read(jid)[0]["base_url"] == "https://live.run.app"
