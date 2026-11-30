"""Phase 1: cache correctness, especially partial-range fills."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from adesk.data.cache import MarketDataCache, merge_intervals, subtract_intervals
from adesk.data.polygon import PolygonHTTP, PolygonHistorical
from polygon_fake import FakePolygonMarket

D = date


def test_merge_intervals_overlap_and_adjacency():
    assert merge_intervals([(D(2024, 1, 10), D(2024, 1, 20)), (D(2024, 1, 1), D(2024, 1, 9)), (D(2024, 1, 15), D(2024, 1, 25))]) == [(D(2024, 1, 1), D(2024, 1, 25))]
    assert merge_intervals([(D(2024, 1, 1), D(2024, 1, 5)), (D(2024, 1, 7), D(2024, 1, 9))]) == [(D(2024, 1, 1), D(2024, 1, 5)), (D(2024, 1, 7), D(2024, 1, 9))]


@pytest.mark.parametrize("covered,expected", [
    ([], [(D(2024, 1, 1), D(2024, 1, 31))]),
    ([(D(2024, 1, 1), D(2024, 1, 31))], []),
    ([(D(2023, 12, 1), D(2024, 2, 1))], []),
    ([(D(2024, 1, 10), D(2024, 1, 20))], [(D(2024, 1, 1), D(2024, 1, 9)), (D(2024, 1, 21), D(2024, 1, 31))]),
    ([(D(2024, 1, 5), D(2024, 1, 6)), (D(2024, 1, 20), D(2024, 2, 5))], [(D(2024, 1, 1), D(2024, 1, 4)), (D(2024, 1, 7), D(2024, 1, 19))]),
    ([(D(2023, 1, 1), D(2023, 2, 1))], [(D(2024, 1, 1), D(2024, 1, 31))]),
])
def test_subtract_intervals(covered, expected):
    assert subtract_intervals(D(2024, 1, 1), D(2024, 1, 31), covered) == expected


@pytest.fixture
def setup(tmp_path):
    fake = FakePolygonMarket()
    cache = MarketDataCache(tmp_path / "c.duckdb")
    hist = PolygonHistorical(PolygonHTTP("k", session=fake, sleep=lambda s: None), cache, final_through=lambda: D(2026, 11, 25))
    yield fake, cache, hist
    cache.close()


def test_checkpoint1_second_call_zero_requests_and_wider_range_fetches_only_missing(setup):
    fake, cache, hist = setup
    a = hist.get_historical_bars("SPY", D(2024, 3, 1), D(2024, 6, 28))
    n1 = len(fake.calls)
    b = hist.get_historical_bars("SPY", D(2024, 3, 1), D(2024, 6, 28))
    assert len(fake.calls) == n1, "second identical call must not hit the network"
    pd.testing.assert_frame_equal(a, b)

    c = hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 9, 30))   # wider on both sides
    new = fake.calls[n1:]
    ranges = sorted((p.split("/")[8], p.split("/")[9]) for p, _ in new)
    assert ranges == [("2024-01-02", "2024-02-29"), ("2024-06-29", "2024-09-30")]
    assert c.index.is_monotonic_increasing and c.index.is_unique
    assert c.loc[a.index[0]: a.index[-1]].equals(a)
    assert cache.duplicate_count("equity_bars") == 0
    assert cache.covered("equity_bars", "SPY|day|adj=1") == [(D(2024, 1, 2), D(2024, 9, 30))]


def test_range_with_no_rows_is_still_covered(setup):
    fake, cache, hist = setup
    assert hist.get_historical_bars("SPY", D(2024, 12, 25), D(2024, 12, 25)).empty  # holiday
    n = len(fake.calls)
    hist.get_historical_bars("SPY", D(2024, 12, 25), D(2024, 12, 25))
    assert len(fake.calls) == n


def test_unfinalized_days_are_not_marked_covered(setup):
    fake, cache, hist = setup
    hist.get_historical_bars("SPY", D(2026, 11, 20), D(2026, 11, 30))  # final_through = 11-25
    assert cache.covered("equity_bars", "SPY|day|adj=1") == [(D(2026, 11, 20), D(2026, 11, 25))]
    n = len(fake.calls)
    hist.get_historical_bars("SPY", D(2026, 11, 20), D(2026, 11, 30))
    new = fake.calls[n:]
    assert len(new) == 1 and new[0][0].endswith("/2026-11-26/2026-11-30")  # only the non-final tail
    assert cache.duplicate_count("equity_bars") == 0


def test_adjusted_and_unadjusted_cached_separately(setup):
    fake, cache, hist = setup
    adj = hist.get_historical_bars("NVDA", D(2024, 6, 3), D(2024, 6, 14), adjusted=True)
    raw = hist.get_historical_bars("NVDA", D(2024, 6, 3), D(2024, 6, 14), adjusted=False)
    assert raw["close"].iloc[0] / adj["close"].iloc[0] == pytest.approx(10.0)


def test_cache_stats(setup):
    fake, cache, hist = setup
    hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 3, 28))
    hist.get_historical_bars("QQQ", D(2024, 2, 1), D(2024, 2, 29))
    s = cache.cache_stats()
    from adesk.data.calendar import trading_days
    assert s["rows"]["equity_bars"] == len(trading_days(D(2024, 1, 2), D(2024, 3, 28))) + len(trading_days(D(2024, 2, 1), D(2024, 2, 29)))
    cov = s["equity_coverage"].set_index("symbol")
    assert str(cov.loc["SPY", "first"])[:10] == "2024-01-02" and str(cov.loc["QQQ", "last"])[:10] == "2024-02-29"
    assert s["size_bytes"] > 0


def test_cache_persists_across_reopen(tmp_path):
    fake = FakePolygonMarket()
    path = tmp_path / "c.duckdb"
    with MarketDataCache(path) as cache:
        PolygonHistorical(PolygonHTTP("k", session=fake), cache, final_through=lambda: D(2026, 11, 25)).get_historical_bars("SPY", D(2024, 1, 2), D(2024, 1, 31))
    n = len(fake.calls)
    with MarketDataCache(path) as cache:
        df = PolygonHistorical(PolygonHTTP("k", session=fake), cache, final_through=lambda: D(2026, 11, 25)).get_historical_bars("SPY", D(2024, 1, 2), D(2024, 1, 31))
    assert len(fake.calls) == n and len(df) == 21
