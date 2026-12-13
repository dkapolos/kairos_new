"""Which service URLs this process may send work to, or accept tokens for.

A queued job's task target and the OIDC audience of its token are both derived
from a service URL. Neither may ever be built from caller-controlled input such
as the HTTP ``Host`` header: a hostname that merely ends in ``.run.app`` can
belong to anyone, and a task (carrying an invoker-account OIDC token) sent
there would hand that token to someone else's service.

The trusted set is entirely server-controlled configuration:

* ``KAIROS_SERVICE_URL``          the canonical service URL (first entry);
* ``KAIROS_ALLOWED_SERVICE_URLS`` optional comma-separated extra URLs, e.g. a
  tagged candidate revision that should run its own jobs.

A request's ``Host`` header may only *select among* these (so a candidate
revision reached on its own URL uses it); it can never add one. With nothing
configured there is no trusted target and callers must fail closed.
"""
from __future__ import annotations

import os
from urllib.parse import urlsplit

from .obs import fields, get_logger

_log = get_logger("trust")


class NoTrustedTarget(RuntimeError):
    """No trusted service URL is available (not configured, or the URL is not trusted)."""


def normalize(url: str) -> str | None:
    """``https://host`` (lowercase, no path/port/credentials), or None when the
    value is not a plain https origin."""
    try:
        p = urlsplit((url or "").strip())
        host = (p.hostname or "").lower()
        if (p.scheme != "https" or not host or p.username or p.password or p.query
                or p.fragment or p.path not in ("", "/") or p.port not in (None, 443)):
            return None
        if "*" in host or not all(c.isalnum() or c in ".-" for c in host) or host.startswith((".", "-")):
            return None
        return f"https://{host}"
    except ValueError:
        return None


def trusted_base_urls() -> list[str]:
    """Canonical URL first, then the explicit allowlist; invalid entries are ignored."""
    raw = [os.getenv("KAIROS_SERVICE_URL", "")]
    raw += (os.getenv("KAIROS_ALLOWED_SERVICE_URLS", "") or "").split(",")
    out: list[str] = []
    for item in raw:
        if not item.strip():
            continue
        n = normalize(item)
        if n is None:
            _log.warning("ignoring invalid service URL in configuration", extra=fields(entries=1))
        elif n not in out:
            out.append(n)
    return out


def is_trusted(url: str | None) -> bool:
    n = normalize(url or "")
    return n is not None and n in trusted_base_urls()


def resolve_base_url(host_header: str | None) -> str | None:
    """The trusted URL for a request. A ``Host`` that equals a trusted URL's host
    selects that URL; anything else (including any other ``*.run.app`` name)
    resolves to the canonical URL. None when nothing is configured."""
    trusted = trusted_base_urls()
    if not trusted:
        return None
    host = (host_header or "").strip().lower()
    host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    for t in trusted:
        if t == f"https://{host}":
            return t
    return trusted[0]
