"""News refresh under durable workers: cooperative cancellation, id-based dedupe
across concurrent refreshes, and a bounded total download time."""
import http.server
import json
import threading
import time

import pytest

from kairos.core import jobs_durable as jd, news_aggregator as NA, persist
from kairos.core.cancel import JobCancelled
from kairos.core.config import CFG


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    store = persist.MemoryStore()
    persist.set_store(store)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    yield store, tmp_path
    persist.reset()


def _patch_sources(monkeypatch, n=4):
    """Every source returns the same n articles; extraction is counted, not run."""
    arts = lambda: [{"url": f"https://example.org/a{i}", "title": f"t{i}", "source": "s", "published": "",
                     "snippet": ""} for i in range(n)]
    monkeypatch.setattr(NA, "fetch_rss", lambda url, name: arts())
    monkeypatch.setattr(NA, "fetch_google_news", lambda q, m=20: arts())
    monkeypatch.setattr(NA, "fetch_gdelt_articles", lambda q, max_records=20, timespan="3d": arts())
    calls = []
    monkeypatch.setattr(NA, "_extract_with_llm",
                        lambda a: calls.append(a["id"]) or dict(NA._EXTRACT_DEFAULTS, summary=a["title"]))
    return calls


def _files(d):
    return {p.name for p in (d / "news").glob("*")} if (d / "news").exists() else set()


@pytest.mark.parametrize("cancel_at", ["extract", "store articles", "prune", "save state"])
def test_cancellation_stops_refresh_before_the_next_stage(env, monkeypatch, cancel_at):
    store, d = env
    extracted = _patch_sources(monkeypatch)
    seen = []

    def on_progress(step, total, name):
        seen.append(name)
        if name == cancel_at and (cancel_at != "extract" or seen.count("extract") == 2):
            raise JobCancelled()
    with pytest.raises(JobCancelled):
        NA.refresh(sectors=["M"], gdelt_queries=1, on_progress=on_progress)
    if cancel_at == "extract":
        assert len(extracted) == 1                      # cancelled before the 2nd LLM extraction
    if cancel_at in ("extract", "store articles"):
        assert "articles.jsonl" not in _files(d) and not any(k.startswith("news/") for k in store.objects)
    if cancel_at in ("extract", "store articles", "prune", "save state"):
        assert "state.json" not in _files(d) and "news/state.json" not in store.objects
    assert seen[-1] == cancel_at                        # nothing ran after the cancelling checkpoint


def test_refresh_without_a_callback_is_unchanged(env, monkeypatch):
    _patch_sources(monkeypatch)
    state = NA.refresh(sectors=["M"], gdelt_queries=1)
    assert state["n_new"] == 4 and state["n_total_stored"] == 4


def test_stale_worker_stops_news_refresh_and_publishes_nothing(env, monkeypatch):
    """End to end through the durable worker: lease stolen during the fetch stage."""
    from kairos import api
    store, d = env
    jd.set_queue(type("Q", (), {"enqueue": lambda self, *a: None})())
    monkeypatch.setenv("KAIROS_SERVICE_URL", "https://svc.run.app")
    extracted = _patch_sources(monkeypatch)
    jid = jd.create("news_refresh", {"sectors": ["M"]}, "https://svc.run.app")
    real = NA.fetch_google_news
    state = {"n": 0}

    def stealing(q, m=20):
        state["n"] += 1
        if state["n"] == 2:
            rec, gen = jd._read(jid); rec["lease_owner"] = "replacement"; rec["lease_until"] = time.time() + 600
            jd._write(jid, rec, gen)
        return real(q, m)
    monkeypatch.setattr(NA, "fetch_google_news", stealing)
    status, body = jd.run(jid, {"news_refresh": api._news_refresh_handler}, watch_seconds=0.2)
    assert status == 503 and body["outcome"] == "lease lost"
    assert extracted == [] and "articles.jsonl" not in _files(d) and "state.json" not in _files(d)
    assert not any(k.startswith("news/") for k in store.objects)
    jd.set_queue(None)


# ------------------------------------------------------------ id-based dedupe
def _rec(i, epoch):
    return {"id": f"id{i}", "title": "t", "fetched_at_epoch": epoch}


def test_same_article_id_is_not_appended_twice():
    persist.reset()
    # (no bucket: local path)
    import tempfile, pathlib
    CFG_dir = pathlib.Path(tempfile.mkdtemp())
    old = CFG.out_dir
    CFG.out_dir = CFG_dir
    try:
        assert NA._append_records([_rec(1, 100.0)]) == 1
        assert NA._append_records([_rec(1, 200.0), _rec(2, 200.0)]) == 1      # id1 already stored
        ids = [r["id"] for r in NA._load_all()]
        assert ids == ["id1", "id2"] and NA._load_all()[0]["fetched_at_epoch"] == 100.0
    finally:
        CFG.out_dir = old


def test_concurrent_refreshes_store_each_article_once(env, monkeypatch):
    store, d = env
    _patch_sources(monkeypatch, n=6)
    barrier = threading.Barrier(2)
    real = NA.fetch_rss
    monkeypatch.setattr(NA, "fetch_rss", lambda u, n: (barrier.wait(5), real(u, n))[1])   # both snapshot ids first
    results, errs = [], []

    def go():
        try:
            results.append(NA.refresh(sectors=["M"], gdelt_queries=1))
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs
    remote_ids = [json.loads(l)["id"] for l in store.objects["news/articles.jsonl"][0].decode().splitlines()]
    local_ids = [r["id"] for r in NA._load_all()]
    assert sorted(remote_ids) == sorted(set(remote_ids)) and len(remote_ids) == 6
    assert sorted(local_ids) == sorted(remote_ids)
    assert sum(r["n_new"] for r in results) == 6        # reported counts match what was really stored


def test_cross_instance_duplicate_id_is_dropped_on_retry(env):
    store, d = env

    hook_store = persist.MemoryStore()
    persist.set_store(hook_store)
    real_put, fired = hook_store.put, []

    def put(key, data, if_generation_match):
        if not fired:
            fired.append(1)                              # instance B stores the same article first
            _, gen = hook_store.objects.get(key, (b"", 0))
            real_put(key, (json.dumps(_rec(1, 111.0)) + "\n").encode(), gen)
        return real_put(key, data, if_generation_match)
    hook_store.put = put
    assert NA._append_records([_rec(1, 222.0), _rec(2, 222.0)]) == 1
    lines = [json.loads(l) for l in hook_store.objects["news/articles.jsonl"][0].decode().splitlines()]
    assert [(r["id"], r["fetched_at_epoch"]) for r in lines] == [("id1", 111.0), ("id2", 222.0)]


# ----------------------------------------------------- bounded total download
class _Trickle(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/xml"); self.end_headers()
        try:
            for _ in range(30):                          # one byte every 0.2 s for ~6 s
                self.wfile.write(b" "); self.wfile.flush(); time.sleep(0.2)
        except OSError:
            pass

    def log_message(self, *a):
        pass


class _Big(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
        try:
            for _ in range(40):
                self.wfile.write(b"x" * 65536)
        except OSError:
            pass

    def log_message(self, *a):
        pass


class _Fast(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title><item><title>A</title><link>https://x/1</link></item></channel></rss>'
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


class _Endless(http.server.BaseHTTPRequestHandler):
    """Trickles one byte every 0.1 s for up to two minutes; it never stops on its own
    within the test. ``disconnected`` is set when the client side goes away."""
    disconnected = threading.Event()
    stop = threading.Event()
    sent = [0]

    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/xml"); self.end_headers()
        end = time.monotonic() + 120
        try:
            while time.monotonic() < end and not self.stop.is_set():
                self.wfile.write(b" "); self.wfile.flush(); self.sent[0] += 1
                time.sleep(0.1)
        except OSError:
            self.disconnected.set()

    def log_message(self, *a):
        pass


def _download_threads():
    return [t for t in threading.enumerate() if t.name == "kairos-news-download" and t.is_alive()]


def test_trickling_download_returns_on_time_and_leaves_no_thread_or_connection(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    _Endless.disconnected.clear(); _Endless.stop.clear(); _Endless.sent[0] = 0
    srv, url = _serve(_Endless)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            NA._download(url, total_s=1.5)          # bytes keep arriving faster than any socket timeout
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5 + 1.0                  # the caller returned at the deadline
        # the helper was interrupted, not left blocked in a 4 KiB read that would take ~7 minutes to fill
        deadline = time.monotonic() + getattr(NA, "_CLEANUP_S", 3)
        while _download_threads() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _download_threads() == []
        # the connection was really closed: the server saw the client vanish although it
        # was prepared to keep sending for two minutes (it did not stop on its own)
        assert _Endless.disconnected.wait(3)
        assert not _Endless.stop.is_set() and _Endless.sent[0] < 1000
    finally:
        _Endless.stop.set(); srv.shutdown()


def test_trickling_feed_parse_is_bounded_end_to_end(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(NA, "_FEED_TIMEOUT_S", 1.2)
    _Endless.disconnected.clear(); _Endless.stop.clear()
    srv, url = _serve(_Endless)
    try:
        t0 = time.monotonic()
        assert NA.fetch_rss(url, "n") == []         # a stalled publisher just yields no articles
        assert time.monotonic() - t0 < 3
        assert _Endless.disconnected.wait(3)
    finally:
        _Endless.stop.set(); srv.shutdown()


def test_fetchers_turn_a_stalled_source_into_no_articles(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(NA, "_FEED_TIMEOUT_S", 1.0)
    monkeypatch.setattr(NA, "_download", lambda url, headers=None, total_s=1.0, max_bytes=1: (_ for _ in ()).throw(TimeoutError()))
    assert NA.fetch_rss("http://x", "n") == [] and NA.fetch_google_news("q") == [] and NA.fetch_gdelt_articles("q") == []


def test_download_enforces_a_size_cap(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    srv, url = _serve(_Big)
    try:
        with pytest.raises(ValueError):
            NA._download(url, total_s=5, max_bytes=1024 * 1024)
    finally:
        srv.shutdown()


def test_normal_feed_still_parses(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    srv, url = _serve(_Fast)
    try:
        arts = NA.fetch_rss(url, "n")
        assert [a["title"] for a in arts] == ["A"]
    finally:
        srv.shutdown()
