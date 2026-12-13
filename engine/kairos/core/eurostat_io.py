"""Eurostat download compatible with eurostat 1.x."""
from __future__ import annotations


def get_data_df(eurostat, code: str):
    """eurostat.get_data_df(code) without per-call settings.

    eurostat 1.x rejects ``timeout=`` on get_data_df() ("Argument not allowed"),
    so the call the sentiment (EI_BSSI_M_R2) and quarterly value-added
    (namq_10_a10) fetchers used to make raised on every attempt, and their
    blanket ``except`` turned that into "no data".

    The package keeps its request timeout in one module-level setting. An earlier
    version of this helper changed that setting around each call and restored it
    afterwards; with concurrent fetches (FastAPI runs requests on threads) the
    save/restore pairs interleave and can leave the process-wide default changed
    for good, and other fetchers observe the temporary value. Nothing here mutates
    shared state any more: every Eurostat fetch in the codebase (nowcasting.py
    included) runs with the package's own default timeout.
    """
    return eurostat.get_data_df(code)
