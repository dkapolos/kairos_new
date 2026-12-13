"""Durable runtime state for Cloud Run.

The engine keeps Twin vintages, history/alert logs and the news store as plain
files under ``CFG.out_dir``. A Cloud Run container's disk is discarded on every
scale-to-zero, restart or new revision, so this module mirrors those files to a
private Cloud Storage bucket:

* ``restore()`` runs once at start-up and copies the bucket's objects onto the
  local disk (never overwriting a file that already exists locally);
* ``sync_file(path)`` runs after every write and uploads the file before the
  request returns, so a confirmed write is a durable write.

Concurrency: uploads use Cloud Storage generation preconditions
(``if_generation_match``). Append-only logs (``*.jsonl``) are merged line by line
when another instance wrote first, so no line is lost; snapshots and state
files are replaced, which is their existing "latest write wins" meaning.
Files that are rewritten on purpose (the news store's age pruning) are uploaded
with ``mode="replace"`` so a pruned article is not resurrected by the merge.

Runtime state lives in its own bucket and key prefix, separate from the licensed
source datasets. With ``KAIROS_STATE_BUCKET`` unset (local use, tests) every
function is a no-op and behaviour is exactly the previous file-only behaviour.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterable, Protocol

from .config import CFG
from .obs import fields, get_logger

_log = get_logger("persist")

# Only these top-level folders of out_dir are runtime state worth keeping.
STATE_DIRS = ("twin", "news")
_MAX_ATTEMPTS = 6


class PersistError(RuntimeError):
    """A durable write could not be confirmed."""


class PreconditionFailed(Exception):
    """Another writer changed the object since it was read."""


class ObjectStore(Protocol):
    def get(self, key: str) -> tuple[bytes | None, int]: ...
    def put(self, key: str, data: bytes, if_generation_match: int) -> int: ...
    def keys(self, prefix: str) -> Iterable[str]: ...
    def delete(self, key: str, if_generation_match: int | None = None) -> None: ...


class GcsStore:
    """Cloud Storage backend (google-cloud-storage, imported lazily)."""

    def __init__(self, bucket: str, prefix: str = "state/") -> None:
        from google.cloud import storage  # type: ignore
        self._client = storage.Client()
        self._bucket = self._client.bucket(bucket)
        self._prefix = prefix

    def _blob(self, key: str):
        return self._bucket.blob(self._prefix + key)

    def get(self, key: str) -> tuple[bytes | None, int]:
        from google.api_core.exceptions import NotFound  # type: ignore
        blob = self._blob(key)
        try:
            data = blob.download_as_bytes()
        except NotFound:
            return None, 0
        return data, int(blob.generation or 0)

    def put(self, key: str, data: bytes, if_generation_match: int) -> int:
        from google.api_core.exceptions import PreconditionFailed as _PF  # type: ignore
        blob = self._blob(key)
        try:
            blob.upload_from_string(data, content_type="application/octet-stream",
                                    if_generation_match=if_generation_match)
        except _PF as e:
            raise PreconditionFailed(key) from e
        return int(blob.generation or 0)

    def keys(self, prefix: str) -> Iterable[str]:
        for blob in self._client.list_blobs(self._bucket, prefix=self._prefix + prefix):
            yield blob.name[len(self._prefix):]

    def delete(self, key: str, if_generation_match: int | None = None) -> None:
        from google.api_core.exceptions import NotFound, PreconditionFailed as _PF  # type: ignore
        try:
            self._blob(key).delete(if_generation_match=if_generation_match)
        except NotFound:
            pass
        except _PF as e:
            raise PreconditionFailed(key) from e


class MemoryStore:
    """In-process store with real generation semantics, for tests."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, int]] = {}
        self._gen = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[bytes | None, int]:
        with self._lock:
            data, gen = self.objects.get(key, (None, 0))
            return data, gen

    def put(self, key: str, data: bytes, if_generation_match: int) -> int:
        with self._lock:
            _, cur = self.objects.get(key, (None, 0))
            if cur != if_generation_match:
                raise PreconditionFailed(key)
            self._gen += 1
            self.objects[key] = (data, self._gen)
            return self._gen

    def keys(self, prefix: str) -> Iterable[str]:
        with self._lock:
            return [k for k in self.objects if k.startswith(prefix)]

    def delete(self, key: str, if_generation_match: int | None = None) -> None:
        with self._lock:
            if if_generation_match is not None:
                _, cur = self.objects.get(key, (None, 0))
                if cur != if_generation_match:
                    raise PreconditionFailed(key)
            self.objects.pop(key, None)


_store: ObjectStore | None = None
_configured = False
_status: dict[str, object] = {"enabled": False, "restored_files": 0, "restore_error": None}
_cfg_lock = threading.Lock()


def set_store(store: ObjectStore | None) -> None:
    """Install a store explicitly (tests) or clear it."""
    global _store, _configured
    _store, _configured = store, True
    _status["enabled"] = store is not None


def reset() -> None:
    global _store, _configured
    _store, _configured = None, False
    _status.update(enabled=False, restored_files=0, restore_error=None)


def _get_store() -> ObjectStore | None:
    global _store, _configured
    if _configured:
        return _store
    with _cfg_lock:
        if _configured:
            return _store
        bucket = os.getenv("KAIROS_STATE_BUCKET", "").strip()
        if bucket:
            _store = GcsStore(bucket, prefix=os.getenv("KAIROS_STATE_PREFIX", "state/"))
            _status["enabled"] = True
        _configured = True
        return _store


def enabled() -> bool:
    return _get_store() is not None


def status() -> dict[str, object]:
    _get_store()
    return dict(_status)


def _key(path: Path) -> str | None:
    """Object key for a file under out_dir, or None when it is not state."""
    try:
        rel = Path(path).resolve().relative_to(CFG.out_dir.resolve())
    except ValueError:
        return None
    if not rel.parts or rel.parts[0] not in STATE_DIRS:
        return None
    if ".tmp" in rel.name:  # in-flight atomic-write temp files
        return None
    return rel.as_posix()


def merge_jsonl(remote: bytes, local: bytes) -> bytes:
    """Union of two append-only logs: remote order first, then local-only lines."""
    seen: set[bytes] = set()
    out: list[bytes] = []
    for chunk in (remote, local):
        for line in chunk.splitlines():
            if line.strip() and line not in seen:
                seen.add(line)
                out.append(line)
    return b"".join(line + b"\n" for line in out)


def restore() -> int:
    """Copy durable state onto local disk. Existing local files are kept."""
    store = _get_store()
    if store is None:
        return 0
    n = 0
    err = None
    try:
        for key in store.keys(""):
            top = key.split("/", 1)[0]
            if top not in STATE_DIRS:
                continue
            dest = CFG.out_dir / key
            if dest.exists():
                continue
            data, _ = store.get(key)
            if data is None:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            n += 1
    except Exception as e:  # noqa: BLE001
        err = type(e).__name__
    if err:
        # Outside the except block: no exception chain, so a credential-bearing
        # original error is not formatted into the start-up traceback.
        _status["restore_error"] = err
        _log.error("state restore failed", extra=fields(error_type=err))
        raise PersistError(f"state restore failed: {err}")
    _status["restored_files"] = n
    _log.info("state restored", extra=fields(files=n))
    return n


_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def file_lock(path: Path) -> threading.RLock:
    """One process-local lock per state file. It serialises the *local* half of a
    write (append / rewrite / read-merge-replace) between threads. It does not
    replace the generation checks below, which are what protect against other
    Cloud Run instances."""
    k = str(Path(path).resolve())
    with _locks_guard:
        return _locks.setdefault(k, threading.RLock())


def _cas_put(key: str, store: ObjectStore, produce) -> bytes:
    """Read-modify-write against the newest remote object, retried on conflict.

    ``produce(remote_bytes_or_None)`` returns the bytes to store, or None when no
    write is needed. A conflicting writer makes the precondition fail; we then
    re-read the newest content and apply ``produce`` again, so no concurrent
    update is overwritten."""
    for _ in range(_MAX_ATTEMPTS):
        remote, gen = store.get(key)
        payload = produce(remote)
        if payload is None or payload == remote:
            return remote if remote is not None else b""
        try:
            store.put(key, payload, if_generation_match=gen)
            return payload
        except PreconditionFailed:
            continue
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
        # Raised outside the except block: no exception chain, so the original
        # (possibly credential-bearing) error text is never formatted into logs.
        _log.error("state upload failed", extra=fields(key=key, error_type=err))
        raise PersistError(f"state upload failed for {key}: {err}")
    raise PersistError(f"state upload for {key} kept conflicting; not saved")


def append_lines(path: Path, lines: Iterable[str], key=None) -> int:
    """Append lines to an append-only log, locally and durably; return how many
    were actually added.

    Only the *new* lines are merged into the newest stored content, so an append
    from another instance is kept and a line another instance pruned is never
    brought back by this one. ``key(line_bytes) -> str | None`` gives a stable
    identity (e.g. an article id): a line whose identity is already present in the
    newest stored content is dropped, so two concurrent writers cannot both add
    "the same" record. The check runs on the newest content inside the retry loop
    and under the file lock. The local file is replaced by the stored result while
    the lock is held (and is closed before any upload)."""
    path = Path(path)
    new = [l.rstrip("\n").encode("utf-8") for l in lines if l.strip()]
    if not new:
        return 0
    store, k = _get_store(), _key(path)

    def fresh_lines(base: bytes) -> list[bytes]:
        if key is None:
            return list(new)              # no identity: identical lines are legitimate, keep them all
        seen = {key(l) for l in base.splitlines()} - {None}
        out = []
        for l in new:
            ident = key(l)
            if ident is not None and ident in seen:
                continue
            if ident is not None:
                seen.add(ident)
            out.append(l)
        return out

    with file_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        local = path.read_bytes() if path.exists() else b""
        if store is None or k is None:
            add = fresh_lines(local)
            if add:
                with path.open("ab") as fh:
                    fh.write(b"".join(l + b"\n" for l in add))
            return len(add)
        added = {"n": 0}

        def produce(remote: bytes | None) -> bytes | None:
            base = remote if remote is not None else local     # first upload seeds from local
            add = fresh_lines(base)
            added["n"] = len(add)
            payload = base + b"".join(l + b"\n" for l in add)
            if remote is not None and not add:
                return None
            return payload or None

        stored = _cas_put(k, store, produce)
        if stored != local:
            _write_local(path, stored)
        return added["n"]


def rewrite_lines(path: Path, transform) -> bool:
    """Rewrite a log through ``transform(bytes) -> bytes`` (e.g. age pruning).

    The transform is applied to the newest stored content and re-applied if
    another writer got in first, so a concurrent append is neither lost nor is a
    pruned line resurrected. ``transform`` must be a pure function of its input."""
    path = Path(path)
    with file_lock(path):
        store, key = _get_store(), _key(path)
        local = path.read_bytes() if path.exists() else b""
        if store is None or key is None:
            new = transform(local)
            if new == local:
                return False
            _write_local(path, new)
            return True
        changed = {"v": False}

        def produce(remote: bytes | None) -> bytes | None:
            base = remote if remote is not None else local
            new = transform(base)
            changed["v"] = new != base
            if remote is None:
                return new or None               # nothing stored yet: seed from local if non-empty
            return new if new != remote else None

        stored = _cas_put(key, store, produce)
        if stored != local:
            _write_local(path, stored)
        return changed["v"] or stored != local


def sync_file(path: Path, mode: str = "auto") -> bool:
    """Upload one state file; return True when it was uploaded.

    Used for whole-object state (Twin snapshots, news state). ``mode``: "auto"
    merges ``*.jsonl`` logs and replaces everything else; "replace" always
    replaces. Append-only logs should use ``append_lines`` and pruned logs
    ``rewrite_lines`` instead; this stays for callers that have no delta."""
    store = _get_store()
    if store is None:
        return False
    key = _key(path)
    if key is None:
        return False
    with file_lock(path):
        local = Path(path).read_bytes()
        merge = mode == "auto" and key.endswith(".jsonl")

        def produce(remote: bytes | None) -> bytes:
            return merge_jsonl(remote, local) if (merge and remote) else local

        stored = _cas_put(key, store, produce)
        if merge and stored != local:
            _write_local(Path(path), stored)
        return True


def _write_local(path: Path, data: bytes) -> None:
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
