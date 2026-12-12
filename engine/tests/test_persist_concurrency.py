"""Concurrent state writes: appends are never lost and pruned lines never come
back, across threads of one process and across instances sharing the bucket."""
import json
import threading
import time

import pytest

from kairos.core import news_aggregator as NA, persist
from kairos.core.config import CFG


class HookStore(persist.MemoryStore):
    """Runs ``hook()`` once, just before the first put: another instance writing
    in the window between this instance's read and its upload."""

    def __init__(self):
        super().__init__()
        self.hook = None

    def put(self, key, data, if_generation_match):
        h, self.hook = self.hook, None
        if h:
            h()
        return super().put(key, data, if_generation_match)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    store = HookStore()
    persist.set_store(store)
    yield store, tmp_path
    persist.reset()


def _remote(store, key):
    return store.objects[key][0].decode().splitlines()


def _remote_put(store, key, text):
    _, gen = store.objects.get(key, (b"", 0))
    persist.MemoryStore.put(store, key, text.encode(), gen)


def test_append_keeps_a_line_another_instance_wrote_in_the_window(env):
    store, d = env
    p = d / "twin" / "history_M.jsonl"
    persist.append_lines(p, ["a"])
    store.hook = lambda: _remote_put(store, "twin/history_M.jsonl", "a\nc\n")   # instance B appends "c"
    persist.append_lines(p, ["b"])
    assert _remote(store, "twin/history_M.jsonl") == ["a", "c", "b"]
    assert p.read_text().splitlines() == ["a", "c", "b"]                         # local follows the store


def test_threads_appending_to_one_log_lose_nothing(env):
    store, d = env
    p = d / "twin" / "alerts_M.jsonl"
    n_threads, per = 8, 15

    def work(t):
        for i in range(per):
            persist.append_lines(p, [json.dumps({"t": t, "i": i})])
    ts = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    [t.start() for t in ts]; [t.join() for t in ts]
    want = {json.dumps({"t": t, "i": i}) for t in range(n_threads) for i in range(per)}
    assert set(_remote(store, "twin/alerts_M.jsonl")) == want
    assert set(p.read_text().splitlines()) == want


def test_stale_instance_append_does_not_resurrect_a_pruned_line(env):
    store, d = env
    p = d / "news" / "articles.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("old\nnew1\n")                      # this instance's stale local copy
    _remote_put(store, "news/articles.jsonl", "new1\n")  # another instance already pruned "old"
    persist.append_lines(p, ["new2"])
    assert _remote(store, "news/articles.jsonl") == ["new1", "new2"]
    assert "old" not in p.read_text()


def test_prune_rewrite_keeps_an_append_that_lands_mid_rewrite(env):
    store, d = env
    p = d / "news" / "articles.jsonl"
    persist.append_lines(p, ["old", "new1"])
    drop_old = lambda b: b"".join(l + b"\n" for l in b.splitlines() if l != b"old")
    store.hook = lambda: _remote_put(store, "news/articles.jsonl", "old\nnew1\nnew2\n")   # B appends
    assert persist.rewrite_lines(p, drop_old)
    assert _remote(store, "news/articles.jsonl") == ["new1", "new2"]
    assert p.read_text().splitlines() == ["new1", "new2"]


def _rec(i, age_days):
    return {"id": f"r{i}", "title": "t", "fetched_at_epoch": time.time() - age_days * 86400}


def test_news_prune_racing_appends_in_threads(env):
    store, d = env
    NA._append_records([_rec(i, 400) for i in range(10)])       # stale: must disappear
    NA._append_records([_rec(100, 1)])
    stop = threading.Event()
    added = []

    def appender():
        for i in range(200, 240):
            NA._append_records([_rec(i, 1)]); added.append(f"r{i}")
    def pruner():
        while not stop.is_set():
            NA._prune(180)
    a = threading.Thread(target=appender); p = threading.Thread(target=pruner)
    a.start(); p.start(); a.join(); stop.set(); p.join()
    NA._prune(180)
    ids_remote = {json.loads(l)["id"] for l in _remote(store, "news/articles.jsonl")}
    ids_local = {r["id"] for r in NA._load_all()}
    want = {"r100", *added}
    assert ids_remote == want and ids_local == want              # nothing lost, nothing resurrected


def test_prune_without_a_bucket_still_works_locally(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    persist.reset()
    NA._append_records([_rec(1, 400), _rec(2, 1)])
    NA._prune(180)
    assert [r["id"] for r in NA._load_all()] == ["r2"]


def test_identical_lines_without_a_key_are_both_kept(env):
    store, d = env
    p = d / "twin" / "alerts_M.jsonl"
    persist.append_lines(p, ['{"ts": "T", "x": 1}'])
    persist.append_lines(p, ['{"ts": "T", "x": 1}'])        # a legitimately repeated event
    assert _remote(store, "twin/alerts_M.jsonl") == ['{"ts": "T", "x": 1}'] * 2
