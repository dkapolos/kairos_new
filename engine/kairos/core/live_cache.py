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
"""
from __future__ import annotations
import functools
import threading
import time
from typing import Any

_CACHE: dict[tuple, tuple[float, Any]] = {}
DEFAULT_TTL_S = 600.0  # 10 minutes
# The cache never dropped anything: every distinct (fetcher, args) stayed for
# the life of the process, DataFrames included. Entries are only ever served
# while younger than their fetcher's own TTL, so evicting the OLDEST ones once
# the cache is full cannot change a result: at worst a fetch is repeated,
# exactly as it would be after its TTL.
MAX_ENTRIES = 256
_STORE_LOCK = threading.Lock()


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


def cached_fetch(ttl_seconds: float = DEFAULT_TTL_S):
    """Decorator for a live-data fetcher: caches by (function, args, kwargs)
    for `ttl_seconds`. Returns a defensive .copy() of pandas results so a
    caller mutating its own copy (e.g. _assemble()'s alignment loop) can
    never corrupt what's cached."""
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
            return cached.copy() if hasattr(cached, "copy") else cached
        return wrapper
    return deco
