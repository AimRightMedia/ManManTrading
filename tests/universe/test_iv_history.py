"""ChainIVSource: 30d ATM IV from chains via the in-house Greeks engine, cached per session."""

from __future__ import annotations

from datetime import date

import pytest

from adesk.data import calendar as mcal
from adesk.greeks.rates import ConstantRate, DividendYields
from adesk.universe.iv_history import ChainIVSource, IVHistoryStore
from universe_sim import SimProvider


def test_iv30_recovers_sim_iv_and_caches(market, tmp_path):
    store = IVHistoryStore(tmp_path / "iv.duckdb")
    src = ChainIVSource(SimProvider(market), store, ConstantRate(0.04), DividendYields())
    d = date(2026, 6, 15)
    assert src.iv30("CALM0", d) == pytest.approx(market.iv("CALM0", d), abs=0.004)   # cent-rounded quotes

    calls = {"n": 0}
    orig = src.iv30
    src.iv30 = lambda s, day: (calls.__setitem__("n", calls["n"] + 1), orig(s, day))[1]
    ser = src.iv_series("CALM0", d, lookback_days=10)
    first = calls["n"]
    assert first == len(mcal.trading_days(date(2026, 6, 5), d)) and ser.index.is_monotonic_increasing
    assert all(ts.date() <= d for ts in ser.index)
    src.iv_series("CALM0", d, lookback_days=10)
    assert calls["n"] == first                                                         # served from the store
    store.close()
