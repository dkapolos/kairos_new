"""The Eurostat fetchers must work with eurostat 1.x, whose get_data_df()
rejects a timeout argument (it used to make both fetchers return None)."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from kairos.core import eurostat_io, leading_indicators as LI, quarterly_resilience as QR


class FakeEurostat(types.ModuleType):
    """Same contract as eurostat 1.1.1: get_data_df(code, flags=False, **kwargs)
    only accepts filter_pars/verbose/reverse_time; the timeout lives in
    set_requests_args()."""

    def __init__(self, frames):
        super().__init__("eurostat")
        self.frames, self.args, self.seen_timeout = frames, {"timeout": 120.0}, []

    def get_requests_args(self):
        return dict(self.args)

    def set_requests_args(self, **kw):
        self.args.update(kw)

    def get_data_df(self, code, flags=False, **kwargs):
        assert set(kwargs) <= {"filter_pars", "verbose", "reverse_time"}, "Argument not allowed: " + ",".join(kwargs)
        self.seen_timeout.append(self.args["timeout"])
        return self.frames[code.lower()]


def _esi_frame():
    months = [f"{y}-{m:02d}" for y in range(2015, 2024) for m in range(1, 13)]
    row = {"freq": "M", "indic": "BS-ESI-I", "s_adj": "SA", "unit": "I10", "geo\\TIME_PERIOD": "EU27_2020"}
    row.update({m: 100.0 + i % 7 for i, m in enumerate(months)})
    return pd.DataFrame([row])


def _va_frame():
    qs = [f"{y}-Q{q}" for y in range(2010, 2024) for q in range(1, 5)]
    rows = []
    for geo in ("DE", "FR", "IT"):
        r = {"freq": "Q", "unit": "CLV10_MEUR", "s_adj": "SCA", "nace_r2": "C", "na_item": "B1G",
             "geo\\TIME_PERIOD": geo}
        r.update({q: 1000.0 + i for i, q in enumerate(qs)})
        rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture
def fake(monkeypatch):
    f = FakeEurostat({"ei_bssi_m_r2": _esi_frame(), "namq_10_a10": _va_frame()})
    monkeypatch.setitem(sys.modules, "eurostat", f)
    return f


def test_helper_applies_the_timeout_and_restores_the_default(fake):
    eurostat_io.get_data_df(fake, "ei_bssi_m_r2", timeout=20)
    assert fake.seen_timeout == [20] and fake.args == {"timeout": 120.0}


def test_helper_restores_the_timeout_even_when_the_download_fails(fake):
    with pytest.raises(KeyError):
        eurostat_io.get_data_df(fake, "no_such_dataset")
    assert fake.args == {"timeout": 120.0}


def test_sentiment_fetcher_returns_data(fake):
    s = LI.fetch_eurostat_esi.__wrapped__("EU27_2020") if hasattr(LI.fetch_eurostat_esi, "__wrapped__") \
        else LI.fetch_eurostat_esi("EU27_2020")
    assert s is not None and len(s) >= 12 and s.index.is_monotonic_increasing


def test_quarterly_value_added_fetcher_returns_data(fake):
    q = QR.fetch_quarterly_va.__wrapped__("C") if hasattr(QR.fetch_quarterly_va, "__wrapped__") \
        else QR.fetch_quarterly_va("C")
    assert q is not None and not q.empty and q["country"].nunique() == 3
