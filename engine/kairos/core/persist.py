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
    def delete(self, key: str) -> None: ...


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

    def delete(self, key: str) -> None:
        from google.api_core.exceptions import NotFound  # type: ignore
        try:
            self._blob(key).delete()
        except NotFound:
            pass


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

    def delete(self, key: str) -> None:
        with self._lock:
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
        _status["restore_error"] = type(e).__name__
        _log.exception("state restore failed")
        raise PersistError(f"state restore failed: {type(e).__name__}") from e
    _status["restored_files"] = n
    _log.info("state restored", extra=fields(files=n))
    return n


def sync_file(path: Path, mode: str = "auto") -> bool:
    """Upload one state file; return True when it was uploaded.

    ``mode``: "auto" merges ``*.jsonl`` logs and replaces everything else;
    "replace" always replaces (deliberate rewrites such as pruning).
    """
    store = _get_store()
    if store is None:
        return False
    key = _key(path)
    if key is None:
        return False
    local = Path(path).read_bytes()
    merge = mode == "auto" and key.endswith(".jsonl")
    payload = local
    for _ in range(_MAX_ATTEMPTS):
        remote, gen = store.get(key)
        if merge and remote:
            payload = merge_jsonl(remote, local)
        else:
            payload = local
        if remote == payload:
            return True
        try:
            store.put(key, payload, if_generation_match=gen)
        except PreconditionFailed:
            continue
        except Exception as e:  # noqa: BLE001
            _log.exception("state upload failed", extra=fields(key=key))
            raise PersistError(f"state upload failed for {key}: {type(e).__name__}") from e
        if merge and payload != local:
            _write_local(Path(path), payload)
        return True
    raise PersistError(f"state upload for {key} kept conflicting; not saved")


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
