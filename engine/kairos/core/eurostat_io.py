"""Eurostat download with a request timeout, compatible with eurostat 1.x."""
from __future__ import annotations


def get_data_df(eurostat, code: str, timeout: float = 20):
    """eurostat.get_data_df() with a request timeout.

    eurostat 1.x rejects ``timeout=`` on get_data_df() ("Argument not allowed"),
    so the call the sentiment (EI_BSSI_M_R2) and quarterly value-added
    (namq_10_a10) fetchers used to make raised on every attempt, and their
    blanket ``except`` turned that into "no data". The package keeps its timeout
    in a module-level requests setting instead; apply it for this one call and
    restore the previous value, so other fetchers keep their own behaviour.
    """
    previous = dict(eurostat.get_requests_args() or {})
    eurostat.set_requests_args(timeout=timeout)
    try:
        return eurostat.get_data_df(code)
    finally:
        eurostat.set_requests_args(**(previous or {"timeout": 120}))
