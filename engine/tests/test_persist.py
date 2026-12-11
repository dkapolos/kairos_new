"""Durable runtime state: write-through to an object store, restore on a new
instance, merge of concurrent appends, and no-op when unconfigured."""
import json
import threading

import pytest

from kairos.core import persist, twin as TW, news_aggregator as NA
from kairos.core.config import CFG


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "out_dir", tmp_path / "instance1")
    (tmp_path / "instance1").mkdir()
    s = persist.MemoryStore()
    persist.set_store(s)
    yield s
    persist.reset()


def _new_instance(tmp_path, monkeypatch, name):
    d = tmp_path / name
    d.mkdir()
    monkeypatch.setattr(CFG, "out_dir", d)
    return d


def test_noop_without_store(tmp_path, monkeypatch):
    persist.reset()
    monkeypatch.delenv("KAIROS_STATE_BUCKET", raising=False)
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    p = tmp_path / "twin" / "history_M.jsonl"
    p.parent.mkdir()
    p.write_text("{}\n")
    assert persist.sync_file(p) is False
    assert persist.restore() == 0 and not persist.enabled()
    persist.reset()


def test_sync_and_restore_survive_new_instance(store, tmp_path, monkeypatch):
    p = CFG.out_dir / "twin" / "twin_M_2025Q4.json"
    p.parent.mkdir()
    p.write_text('{"a": 1}')
    assert persist.sync_file(p)
    # a brand-new instance: empty disk, same bucket
    d2 = _new_instance(tmp_path, monkeypatch, "instance2")
    assert not (d2 / "twin").exists()
    assert persist.restore() == 1
    assert json.loads((d2 / "twin" / "twin_M_2025Q4.json").read_text()) == {"a": 1}


def test_restore_does_not_overwrite_local_files(store, tmp_path, monkeypatch):
    p = CFG.out_dir / "news" / "state.json"
    p.parent.mkdir()
    p.write_text('{"v": "remote"}')
    persist.sync_file(p)
    d2 = _new_instance(tmp_path, monkeypatch, "i2")
    (d2 / "news").mkdir()
    (d2 / "news" / "state.json").write_text('{"v": "local"}')
    assert persist.restore() == 0
    assert json.loads((d2 / "news" / "state.json").read_text())["v"] == "local"


def test_only_state_dirs_are_persisted(store):
    p = CFG.out_dir / "maddpg_policy.pt"
    p.write_bytes(b"x")
    assert persist.sync_file(p) is False
    assert not store.objects


def test_concurrent_appends_from_two_instances_lose_nothing(store, tmp_path, monkeypatch):
    key = "twin/history_M.jsonl"
    a = CFG.out_dir / key
    a.parent.mkdir()
    a.write_text('{"n": 1}\n')
    persist.sync_file(a)
    # instance B restored, appends its own line and syncs first
    d2 = _new_instance(tmp_path, monkeypatch, "b")
    persist.restore()
    with (d2 / key).open("a") as f:
        f.write('{"n": 2}\n')
    persist.sync_file(d2 / key)
    # instance A (stale) appends a different line and syncs afterwards
    monkeypatch.setattr(CFG, "out_dir", tmp_path / "instance1")
    with a.open("a") as f:
        f.write('{"n": 3}\n')
    persist.sync_file(a)
    remote, _ = store.get(key)
    assert [json.loads(x)["n"] for x in remote.splitlines()] == [1, 2, 3]
    assert [json.loads(x)["n"] for x in a.read_text().splitlines()] == [1, 2, 3]


def test_precondition_conflict_is_retried(store):
    key = "twin/history_M.jsonl"
    p = CFG.out_dir / key
    p.parent.mkdir()
    p.write_text('{"n": 1}\n')
    real_put, calls = store.put, {"n": 0}

    def flaky(k, data, if_generation_match):
        calls["n"] += 1
        if calls["n"] == 1:   # someone else wrote between our get and put
            real_put(k, b'{"n": 0}\n', if_generation_match)
        return real_put(k, data, if_generation_match)

    store.put = flaky
    assert persist.sync_file(p)
    remote, _ = store.get(key)
    assert [json.loads(x)["n"] for x in remote.splitlines()] == [0, 1]


def test_threads_syncing_same_file_do_not_corrupt(store):
    key = "twin/history_M.jsonl"
    p = CFG.out_dir / key
    p.parent.mkdir()
    p.write_text("")
    errs = []

    def worker(i):
        try:
            with p.open("a") as f:
                f.write(json.dumps({"n": i}) + "\n")
            persist.sync_file(p)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    remote, _ = store.get(key)
    assert sorted(json.loads(x)["n"] for x in remote.splitlines()) == list(range(8))


def test_prune_replace_does_not_resurrect_dropped_articles(store, monkeypatch):
    p = CFG.out_dir / "news" / "articles.jsonl"
    p.parent.mkdir()
    p.write_text('{"id": "old"}\n{"id": "new"}\n')
    persist.sync_file(p)
    p.write_text('{"id": "new"}\n')
    persist.sync_file(p, mode="replace")
    remote, _ = store.get("news/articles.jsonl")
    assert remote == b'{"id": "new"}\n'


def test_upload_failure_is_loud(store):
    p = CFG.out_dir / "twin" / "x.json"
    p.parent.mkdir()
    p.write_text("{}")

    def boom(*a, **k):
        raise OSError("bucket unreachable")

    store.put = boom
    with pytest.raises(persist.PersistError):
        persist.sync_file(p)


def test_twin_save_writes_through_and_survives_restart(store, tmp_path, monkeypatch):
    p = TW.history_path("M")
    p.write_text('{"vintage": "v1"}\n')
    persist.sync_file(p)
    _new_instance(tmp_path, monkeypatch, "after_restart")
    persist.restore()
    assert TW.history_path("M").read_text() == '{"vintage": "v1"}\n'


def test_news_append_writes_through(store):
    NA._append_records([{"id": "a", "title": "t"}])
    remote, _ = store.get("news/articles.jsonl")
    assert json.loads(remote.splitlines()[0])["id"] == "a"
