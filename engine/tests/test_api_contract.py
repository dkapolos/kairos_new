"""API contract and operational-behaviour regression tests.

These pin what the frontend relies on (paths, status codes, response keys,
the async job lifecycle, the API-key check) and each operational change made
in the backend review: constant-time key check, request ids and logging,
JSON 500s, job failure logging, bounded live cache, bounded-time feed
downloads and the atomic news-store prune. No network and no model calls.
"""
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from kairos import api
from kairos.core import jobs, live_cache, news_aggregator as news, twin as TW
from kairos.core.config import CFG


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    monkeypatch.setattr(api, "_API_KEY", "test-key")
    api.limiter.reset()
    return TestClient(api.app, raise_server_exceptions=False)


AUTH = {"X-API-Key": "test-key"}


def _wait(client, job_id):
    for _ in range(200):
        body = client.get(f"/jobs/{job_id}", headers=AUTH).json()
        if body["status"] in ("done", "error"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _stored_twin(sector="M", quarter="2026Q4"):
    t = TW.TwinState(sector=sector, quarter=quarter, vintage="2026-12-10T08:00:00+00:00",
                     macro={"crisis_probability": 0.4, "activity_index": 0.88},
                     cells={"DEU": {"crisis_prob": 0.2}, "IRL": {"crisis_prob": 0.7}},
                     provenance={"live": False, "code_version": "test"}, snapshot_id="abc123")
    TW.save(t)
    return t


# ---- public read contract -------------------------------------------------
def test_health_keeps_its_three_keys(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert set(r.json()) == {"status", "llm_available", "model"}
    assert r.json()["status"] == "ok"


def test_sectors_and_models_shape(client):
    sectors = client.get("/sectors").json()
    assert len(sectors) == 19 and set(sectors[0]) == {"code", "name"}
    models = client.get("/models").json()
    assert {"models", "default", "llm_available"} <= set(models)
    assert isinstance(models["models"], list)


# ---- authentication -------------------------------------------------------
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": "test-ke"},
                                     {"X-API-Key": "test-key "}])
def test_protected_routes_reject_missing_or_wrong_key(client, headers):
    assert client.post("/ask/async", json={"question": "hi"}, headers=headers).status_code == 401
    assert client.get("/jobs/nope", headers=headers).status_code == 401
    assert client.post("/twin/sync", json={"sector": "M"}, headers=headers).status_code == 401
    assert client.get("/health/details", headers=headers).status_code == 401
    assert client.post("/ask/async", json={"question": "hi"},
                       headers=headers).json() == {"detail": "invalid or missing API key"}


def test_no_key_configured_means_open_as_before(client, monkeypatch):
    monkeypatch.setattr(api, "_API_KEY", None)
    assert client.get("/jobs/nope").status_code == 404


# ---- async /ask workflow --------------------------------------------------
def test_ask_async_job_lifecycle_and_progress(client, monkeypatch):
    seen = {}

    def fake_run(req, on_progress=None):
        seen["question"], seen["model"] = req.question, req.model
        on_progress(1, 2, "step-one")
        return {"text": "answer", "table": None, "chart": None, "session": {"k": 1}}

    monkeypatch.setattr(api, "_run_ask", fake_run)
    r = client.post("/ask/async", json={"question": "  Is there a signal?  ", "live": False},
                    headers=AUTH)
    assert r.status_code == 202 and set(r.json()) == {"job_id"}
    body = _wait(client, r.json()["job_id"])
    assert set(body) == {"status", "progress", "result", "error", "created_at"}
    assert body["status"] == "done" and body["error"] is None
    assert body["result"]["text"] == "answer" and body["result"]["session"] == {"k": 1}
    assert body["progress"] == {"step": 1, "total": 2, "name": "step-one"}
    assert seen == {"question": "Is there a signal?", "model": None}


def test_ask_validation_errors_stay_422(client):
    assert client.post("/ask/async", json={"question": "   "}, headers=AUTH).status_code == 422
    r = client.post("/ask/async", json={"question": "x", "sector": "ZZ"}, headers=AUTH)
    assert r.status_code == 422 and "unknown sector" in r.json()["detail"]
    r = client.post("/ask/async", json={"question": "x", "model": "no-such-model"}, headers=AUTH)
    assert r.status_code == 422 and "unknown model" in r.json()["detail"]


def test_unknown_job_is_404(client):
    r = client.get("/jobs/does-not-exist", headers=AUTH)
    assert r.status_code == 404 and r.json() == {"detail": "unknown or expired job id"}


def test_failed_job_reports_error_and_logs_traceback(client, monkeypatch, caplog):
    def boom(req, on_progress=None):
        raise RuntimeError("source exploded")

    monkeypatch.setattr(api, "_run_ask", boom)
    monkeypatch.setattr(logging.getLogger("kairos"), "propagate", True)
    with caplog.at_level(logging.ERROR, logger="kairos"):
        job_id = client.post("/ask/async", json={"question": "x"}, headers=AUTH).json()["job_id"]
        body = _wait(client, job_id)
    assert body["status"] == "error" and body["error"] == "source exploded"
    assert body["result"] is None
    rec = next(r for r in caplog.records if r.getMessage() == "job failed")
    assert rec.exc_info and rec.kairos["job_id"] == job_id
    assert rec.kairos["error_type"] == "RuntimeError"


def test_job_stats_counts_and_drops_expired(monkeypatch):
    monkeypatch.setattr(jobs, "_jobs", {})
    fresh = jobs.create_job()
    old = jobs.create_job()
    jobs._jobs[old]["created_at"] = time.time() - jobs._JOB_TTL_SECONDS - 5
    assert jobs.stats() == {"total": 1, "pending": 1, "running": 0, "done": 0, "error": 0}
    assert jobs.get_job(old) is None and jobs.get_job(fresh) is not None


# ---- digital twin ---------------------------------------------------------
def test_twin_read_endpoints_serve_the_stored_state(client):
    assert client.get("/twin?sector=M").status_code == 404
    assert client.get("/twin/history?sector=M").json() == {"sector": "M", "vintages": []}
    assert client.get("/twin/alerts?sector=M").json() == {"sector": "M", "alerts": []}
    t = _stored_twin()
    body = client.get("/twin?sector=M").json()
    assert body == json.loads(json.dumps(t.to_dict(), default=str))
    assert {"sector", "quarter", "vintage", "macro", "cells", "provenance", "snapshot_id"} <= set(body)
    hist = client.get("/twin/history?sector=M").json()["vintages"]
    assert len(hist) == 1 and hist[0]["snapshot_id"] == "abc123" and hist[0]["changed"] is True
    assert hist[0]["n_alerts"] == 1 and hist[0]["quarter"] == "2026Q4"
    assert client.get("/twin?sector=ZZ").status_code == 422
    assert client.get("/twin/diff?sector=M").status_code == 422


def test_twin_sync_passes_request_through_and_returns_state(client, monkeypatch):
    calls = []

    def fake_sync(sector, quarter, live=None):
        calls.append((sector, quarter, live))
        return _stored_twin(sector, quarter or "2026Q4")

    monkeypatch.setattr(TW, "sync", fake_sync)
    r = client.post("/twin/sync", json={"sector": "C", "quarter": "2026Q3", "live": False},
                    headers=AUTH)
    assert r.status_code == 200 and r.json()["snapshot_id"] == "abc123"
    assert calls == [("C", "2026Q3", False)]


# ---- operational behaviour ------------------------------------------------
def test_every_response_carries_a_request_id(client):
    generated = client.get("/health").headers["x-request-id"]
    assert len(generated) == 16
    assert client.get("/health", headers={"X-Request-ID": "trace-42"}).headers["x-request-id"] == "trace-42"
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert unsafe.headers["x-request-id"] != "bad id\twith spaces"


def test_request_log_has_path_and_status_but_no_query_or_key(client, monkeypatch, caplog):
    monkeypatch.setattr(logging.getLogger("kairos"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="kairos"):
        client.get("/twin?sector=M&quarter=2026Q4", headers=AUTH)
    rec = next(r for r in caplog.records if r.getMessage() == "request")
    assert rec.kairos["path"] == "/twin" and rec.kairos["status"] == 404
    assert rec.kairos["method"] == "GET" and rec.kairos["duration_ms"] >= 0
    assert "test-key" not in json.dumps(rec.kairos) and "2026Q4" not in json.dumps(rec.kairos)


def test_unexpected_error_is_json_500_without_internals(client, monkeypatch, caplog):
    def boom(sector, quarter, live=None):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(TW, "sync", boom)
    monkeypatch.setattr(logging.getLogger("kairos"), "propagate", True)
    with caplog.at_level(logging.ERROR, logger="kairos"):
        r = client.post("/twin/sync", json={"sector": "M"}, headers=AUTH)
    assert r.status_code == 500
    assert r.json() == {"detail": "internal server error", "request_id": r.headers["x-request-id"]}
    assert "secret internal detail" not in r.text
    assert any(rec.getMessage() == "unhandled error" and rec.exc_info for rec in caplog.records)


def test_health_details_reports_storage_and_jobs(client):
    _stored_twin()
    body = client.get("/health/details", headers=AUTH).json()
    assert body["status"] == "ok" and body["auth_required"] is True
    assert body["storage"]["out_dir_writable"] is True and body["storage"]["twin_files"] == 1
    assert set(body["jobs"]) == {"total", "pending", "running", "done", "error"}
    assert "test-key" not in json.dumps(body)


def test_cors_still_allows_any_origin_by_default(client):
    r = client.options("/ask/async", headers={
        "Origin": "https://example.org", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-api-key"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"


def test_rate_limit_still_applies(client, monkeypatch):
    monkeypatch.setattr(api, "_run_ask", lambda req, on_progress=None: {"text": "ok"})
    codes = [client.post("/ask/async", json={"question": "x"}, headers=AUTH).status_code
             for _ in range(21)]
    assert codes[:20] == [202] * 20 and codes[20] == 429


# ---- live cache -----------------------------------------------------------
def test_live_cache_is_bounded_and_keeps_newest(monkeypatch):
    monkeypatch.setattr(live_cache, "_CACHE", {})
    monkeypatch.setattr(live_cache, "MAX_ENTRIES", 3)
    calls = []

    @live_cache.cached_fetch()
    def fetch(n):
        calls.append(n)
        return n * 10

    for n in range(5):
        assert fetch(n) == n * 10
    assert live_cache.size() == 3
    assert fetch(4) == 40 and calls.count(4) == 1          # newest still served from cache
    assert fetch(0) == 0 and calls.count(0) == 2           # evicted: fetched again, same value


def test_live_cache_still_never_caches_a_failure(monkeypatch):
    monkeypatch.setattr(live_cache, "_CACHE", {})
    results = iter([None, 7])

    @live_cache.cached_fetch()
    def fetch():
        return next(results)

    assert fetch() is None and fetch() == 7 and fetch() == 7


# ---- news store -----------------------------------------------------------
RSS = (b'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>'
       b"<item><title>Headline - Outlet</title><link>https://ex.org/a</link>"
       b"<description>&lt;p&gt;Body&lt;/p&gt;</description></item></channel></rss>")


class _Resp:
    content = RSS

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=65536):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_feed_download_is_time_bounded_and_parsed_as_before(monkeypatch):
    import requests
    seen = {}

    def fake_get(url, timeout=None, headers=None, stream=False):
        seen["url"], seen["timeout"], seen["stream"] = url, timeout, stream
        return _Resp()

    monkeypatch.setattr(requests, "get", fake_get)
    arts = news.fetch_rss("https://ex.org/feed", "Outlet")
    # streamed (so a total deadline can be enforced), with bounded connect/read slices
    assert seen["url"] == "https://ex.org/feed" and seen["stream"] is True
    assert seen["timeout"][0] <= 5 and seen["timeout"][1] <= 5
    assert arts == [{"url": "https://ex.org/a", "title": "Headline - Outlet", "source": "Outlet",
                     "published": "", "snippet": "Body"}]
    g = news.fetch_google_news("eu economy", max_records=5)
    assert g[0]["title"] == "Headline" and g[0]["source"] == "Outlet"
    assert seen["url"].startswith("https://news.google.com/rss/search?q=eu%20economy")


def test_feed_failure_still_means_no_articles(monkeypatch):
    import requests

    def down(url, timeout=None, headers=None, stream=False):
        raise requests.Timeout("slow publisher")

    monkeypatch.setattr(requests, "get", down)
    assert news.fetch_rss("https://ex.org/feed", "Outlet") == []
    assert news.fetch_google_news("eu economy") == []


def test_news_prune_keeps_recent_records_and_leaves_no_temp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    now = time.time()
    news._append_records([{"id": "old", "title": "Παλιό", "fetched_at_epoch": now - 200 * 86400},
                          {"id": "new", "title": "Νέο", "fetched_at_epoch": now}])
    news._prune()
    assert [r["id"] for r in news._load_all()] == ["new"]
    assert news._load_all()[0]["title"] == "Νέο"
    assert sorted(p.name for p in (tmp_path / "news").iterdir()) == ["articles.jsonl"]
