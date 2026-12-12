"""Per-caller rate limiting behind the Lovable proxy: signed identity honoured,
forged/stale/unsigned identity never trusted, global ceiling independent."""
import hashlib
import hmac
import time

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from kairos import api

KEY = "unit-test-signing-key"


def _req(headers: dict[str, str], client=("10.0.0.1", 1234)) -> Request:
    return Request({"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
                    "client": client, "method": "GET", "path": "/", "query_string": b""})


def _signed(cid="a" * 32, ts=None, key=KEY):
    ts = str(int(time.time()) if ts is None else ts)
    sig = hmac.new(key.encode(), f"{cid}.{ts}".encode(), hashlib.sha256).hexdigest()
    return {"x-kairos-caller": cid, "x-kairos-caller-ts": ts, "x-kairos-caller-sig": sig}


@pytest.fixture(autouse=True)
def signing(monkeypatch):
    monkeypatch.setattr(api, "_PROXY_SIGNING_KEY", KEY)


def test_signed_callers_get_independent_keys():
    a = api._rate_limit_key(_req(_signed("a" * 32)))
    b = api._rate_limit_key(_req(_signed("b" * 32)))
    assert a == "caller:" + "a" * 32 and b == "caller:" + "b" * 32 and a != b


def test_forged_signature_falls_back_to_address():
    h = _signed()
    h["x-kairos-caller-sig"] = "0" * 64
    assert api._rate_limit_key(_req(h)) == "addr:10.0.0.1"


def test_wrong_signing_key_is_rejected():
    assert api._rate_limit_key(_req(_signed(key="someone-elses-key"))) == "addr:10.0.0.1"


def test_stale_timestamp_is_rejected():
    assert api._rate_limit_key(_req(_signed(ts=int(time.time()) - 3600))) == "addr:10.0.0.1"


def test_unsigned_x_forwarded_for_is_never_trusted():
    k1 = api._rate_limit_key(_req({"x-forwarded-for": "1.1.1.1"}))
    k2 = api._rate_limit_key(_req({"x-forwarded-for": "2.2.2.2"}))
    assert k1 == k2 == "addr:10.0.0.1"


def test_unsigned_caller_header_without_key_configured(monkeypatch):
    monkeypatch.setattr(api, "_PROXY_SIGNING_KEY", "")
    assert api._rate_limit_key(_req(_signed())) == "addr:10.0.0.1"


def test_distinct_signed_callers_have_independent_budgets(monkeypatch):
    monkeypatch.setattr(api, "_API_KEY", None)
    monkeypatch.setattr(api, "_global_hits", api.deque())
    monkeypatch.setattr(api, "_GLOBAL_LIMIT_PER_MIN", 10_000)
    api.limiter.reset()
    calls = []
    monkeypatch.setattr(api, "_run_ask", lambda req, on_progress=None: calls.append(1) or {"text": "x"})
    c = TestClient(api.app)
    body = {"question": "hello there", "sector": "M"}
    limit = int(api._RATE_LIMIT.split("/")[0])
    for _ in range(limit):
        assert c.post("/ask", json=body, headers=_signed("a" * 32)).status_code == 200
    assert c.post("/ask", json=body, headers=_signed("a" * 32)).status_code == 429     # caller A exhausted
    assert c.post("/ask", json=body, headers=_signed("b" * 32)).status_code == 200     # caller B unaffected


def test_global_ceiling_holds_whatever_callers_claim(monkeypatch):
    monkeypatch.setattr(api, "_API_KEY", None)
    monkeypatch.setattr(api, "_global_hits", api.deque())
    monkeypatch.setattr(api, "_GLOBAL_LIMIT_PER_MIN", 3)
    api.limiter.reset()
    monkeypatch.setattr(api, "_run_ask", lambda req, on_progress=None: {"text": "x"})
    c = TestClient(api.app)
    body = {"question": "hello there", "sector": "M"}
    codes = [c.post("/ask", json=body, headers=_signed(f"{i:032x}")).status_code for i in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_key_rotation_accepts_current_and_previous_only(monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(api, "_API_KEY", "new-key")
    monkeypatch.setattr(api, "_API_KEY_PREVIOUS", "old-key")
    api.require_api_key("new-key")
    api.require_api_key("old-key")
    for bad in (None, "", "other"):
        with pytest.raises(HTTPException):
            api.require_api_key(bad)
    monkeypatch.setattr(api, "_API_KEY_PREVIOUS", None)       # rotation finished
    api.require_api_key("new-key")
    with pytest.raises(HTTPException):
        api.require_api_key("old-key")


def test_identity_counters_distinguish_signed_forged_unsigned():
    before = dict(api._ident_stats)
    api._rate_limit_key(_req(_signed()))
    forged = _signed(); forged["x-kairos-caller-sig"] = "0" * 64
    api._rate_limit_key(_req(forged))
    api._rate_limit_key(_req({}))
    d = {k: api._ident_stats[k] - before[k] for k in before}
    assert d["caller_signed"] == 1 and d["caller_invalid_signature"] == 1 and d["caller_unsigned"] == 1


def test_api_key_generation_counters(monkeypatch):
    monkeypatch.setattr(api, "_API_KEY", "new-key")
    monkeypatch.setattr(api, "_API_KEY_PREVIOUS", "old-key")
    before = dict(api._ident_stats)
    api.require_api_key("new-key"); api.require_api_key("old-key")
    with pytest.raises(Exception):
        api.require_api_key("wrong")
    assert api._ident_stats["api_key_current"] - before["api_key_current"] == 1
    assert api._ident_stats["api_key_previous"] - before["api_key_previous"] == 1
    monkeypatch.setattr(api, "_API_KEY_PREVIOUS", None)
    with pytest.raises(Exception):
        api.require_api_key("old-key")
