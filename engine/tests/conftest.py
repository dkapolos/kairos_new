"""Shared test fixtures."""
import socket
import sys

import pytest


@pytest.fixture
def no_network(monkeypatch):
    """Make every outbound HTTP call fail immediately and identically.

    The Twin's comparative context (RCA, business demography, FDI, export
    partners) is *live external data by design*, even for ``live=False``: each
    source that is unreachable or rate-limited simply drops out of the state, and
    the snapshot id covers whatever arrived. A test that asserts "an unchanged
    world re-syncs to the same id" is only meaningful when the world really is
    unchanged, i.e. the same sources are absent both times. Without this fixture
    such a test passed or failed depending on network conditions between its two
    syncs (and took minutes on a cold cache)."""
    import requests

    def refuse(*args, **kwargs):
        raise requests.ConnectionError("network disabled in this test")

    monkeypatch.setattr(requests.sessions.Session, "request", refuse)

    def no_dns(*args, **kwargs):
        raise socket.gaierror("network disabled in this test")
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    from kairos.core import live_cache
    live_cache._CACHE.clear()            # nothing fetched by an earlier test may leak in
    live_cache._LAST_GOOD.clear()
    yield
    live_cache._CACHE.clear()


@pytest.fixture(autouse=True)
def _own_request_budget():
    """The service-wide limit (120 requests in any 60 s) counts the whole process. Each test starts with an empty
    count, otherwise a fast machine makes one test spend the budget of the next and turns its answers into 429s."""
    api = sys.modules.get("kairos.api")
    if api is not None:
        api._global_hits.clear()
    yield
