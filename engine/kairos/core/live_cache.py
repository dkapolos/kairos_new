"""Lightweight in-process TTL cache for live external-data fetchers.

Every fetcher in nowcasting.py/leading_indicators.py/quarterly_resilience.py/
governance_resilience.py/convergence.py hits a real network API with no
retry/backoff of its own. Skills like "showcase" call many of them back-to-
back with zero delay between requests, which reliably triggers rate-limit/
transient failures from Eurostat and Yahoo Finance in particular (both
verified to work fine standalone, immediately after a burst of calls to the
same endpoint failed with "Dataset not found" / "possibly delisted" — not a
broken data source, just too many requests too fast).

Caching each fetcher's result for a while cuts the number of real HTTP calls
dramatically — this data changes at most monthly (most of it quarterly or
annually), so a cache lifetime of a few minutes is still "live" for any
practical purpose here, and speeds up repeated/heavy skills (showcase,
repeated chat questions) as a side effect.

``cached_fetch(reuse_s=...)`` also keeps a fetcher's last successful answer. When the source does not answer, that
answer is returned if it is younger than ``reuse_s``, instead of dropping the source: which sources answer decides which
series enter the crisis index, so a source that comes and goes within minutes moved the forecast although no data had
changed. A reuse is never silent: ``collect_reuse()`` reports every one of them to the caller, with the time of the
original download.
"""
from __future__ import annotations
import contextlib
import contextvars
import functools
import threading
import time
from datetime import datetime, timezone
from typing import Any, Iterator

_CACHE: dict[tuple, tuple[float, Any]] = {}
DEFAULT_TTL_S = 600.0  # 10 minutes
# The cache never dropped anything: every distinct (fetcher, args) stayed for
# the life of the process, DataFrames included. Entries are only ever served
# while younger than their fetcher's own TTL, so evicting the OLDEST ones once
# the cache is full cannot change a result: at worst a fetch is repeated,
# exactly as it would be after its TTL.
MAX_ENTRIES = 256
_STORE_LOCK = threading.Lock()
_LAST_GOOD: dict[tuple, tuple[float, str, Any]] = {}      # key -> (monotonic time, UTC time of the download, value)
_REUSED: contextvars.ContextVar[list[dict[str, str]] | None] = contextvars.ContextVar("kairos_reused_fetches", default=None)


@contextlib.contextmanager
def collect_reuse() -> Iterator[list[dict[str, str]]]:
    """Collects {"fetcher", "downloaded_at"} for every fetch inside the block that fell back on its last good answer."""
    events: list[dict[str, str]] = []
    token = _REUSED.set(events)
    try:
        yield events
    finally:
        _REUSED.reset(token)


def _keep_good(key: tuple, now: float, value: Any) -> None:
    with _STORE_LOCK:
        _LAST_GOOD[key] = (now, datetime.now(timezone.utc).isoformat(timespec="seconds"), value)
        while len(_LAST_GOOD) > MAX_ENTRIES:
            del _LAST_GOOD[min(_LAST_GOOD, key=lambda k: _LAST_GOOD[k][0])]


def _last_good(key: tuple, now: float, reuse_s: float, name: str) -> Any:
    hit = _LAST_GOOD.get(key)
    if hit is None or now - hit[0] >= reuse_s:
        return None
    events = _REUSED.get()
    if events is not None:
        events.append({"fetcher": name, "downloaded_at": hit[1]})
    return hit[2]


def _store(key: tuple, now: float, value: Any) -> None:
    with _STORE_LOCK:
        _CACHE[key] = (now, value)
        overflow = len(_CACHE) - MAX_ENTRIES
        if overflow > 0:
            for old in sorted(_CACHE, key=lambda k: _CACHE[k][0])[:overflow]:
                del _CACHE[old]


def size() -> int:
    return len(_CACHE)


def _hashable(x):
    """Best-effort conversion so cache-key construction never raises on a
    list argument (e.g. fetch_google_trends(terms=[...]))."""
    if isinstance(x, list):
        return tuple(_hashable(v) for v in x)
    return x


def cached_fetch(ttl_seconds: float = DEFAULT_TTL_S, reuse_s: float = 0.0):
    """Decorator for a live-data fetcher: caches by (function, args, kwargs)
    for `ttl_seconds`. Returns a defensive .copy() of pandas results so a
    caller mutating its own copy (e.g. _assemble()'s alignment loop) can
    never corrupt what's cached. ``reuse_s``: see the module docstring;
    0 (the default) returns a failure as a failure."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                key = (fn.__module__, fn.__qualname__,
                       tuple(_hashable(a) for a in args),
                       tuple(sorted((k, _hashable(v)) for k, v in kwargs.items())))
                now = time.monotonic()
                # building `key` above can't raise even if it CONTAINS an
                # unhashable value (e.g. a dict arg) — tuples hold anything —
                # so the TypeError this is meant to catch only actually
                # surfaces here, on the hash lookup. Keep it in the same try.
                hit = _CACHE.get(key)
            except TypeError:
                return fn(*args, **kwargs)  # unhashable arg — just skip caching
            if hit is not None and now - hit[0] < ttl_seconds:
                cached = hit[1]
            else:
                cached = fn(*args, **kwargs)
                # Don't cache a failure (None): a transient rate-limit/network
                # hiccup would otherwise get "stuck" and replayed to every
                # caller as a fake persistent failure for the full TTL, even
                # once the underlying API has already recovered (verified:
                # convergence.py's World Bank fetch failed once mid-session,
                # then kept reporting "fetch failed — needs internet" for
                # unrelated later calls while the API itself was fine).
                if cached is not None:
                    _store(key, now, cached)
                    if reuse_s:
                        _keep_good(key, now, cached)
                elif reuse_s:
                    cached = _last_good(key, now, reuse_s, fn.__name__)
            return cached.copy() if hasattr(cached, "copy") else cached
        return wrapper
    return deco
