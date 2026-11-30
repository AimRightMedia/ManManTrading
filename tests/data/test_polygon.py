"""Phases 2-3: equity bars, chains, survivorship, price series, coverage (offline)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from adesk.data import calendar as mcal
from adesk.data.cache import MarketDataCache
from adesk.data.polygon import (
    CHAIN_HIST_COLUMNS, PolygonAPIError, PolygonError, PolygonHTTP, PolygonHistorical, PolygonRateLimitError,
    parse_osi, to_polygon_ticker,
)
from polygon_fake import FakePolygonMarket

D = date
FINAL = D(2026, 11, 25)


@pytest.fixture
def env(tmp_path):
    fake = FakePolygonMarket()
    sleeps: list[float] = []
    cache = MarketDataCache(tmp_path / "c.duckdb")
    hist = PolygonHistorical(PolygonHTTP("secret-key", session=fake, sleep=sleeps.append), cache, final_through=lambda: FINAL)
    hist.sleeps = sleeps
    yield fake, cache, hist
    cache.close()


# -- transport ---------------------------------------------------------------------
def test_pagination_followed(env):
    fake, cache, hist = env
    fake.agg_page_size = 100
    df = hist.get_historical_bars("SPY", D(2023, 1, 3), D(2023, 12, 29))
    assert len(df) == 250 and fake.count("/v2/aggs") == 3


def test_429_backoff_then_success(env):
    fake, cache, hist = env
    fake.status_queue = [429, 429]
    hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 1, 5))
    assert len(hist.sleeps) == 2 and hist.sleeps[1] > hist.sleeps[0]


def test_429_exhaustion(env):
    fake, cache, hist = env
    fake.status_queue = [429] * 10
    with pytest.raises(PolygonRateLimitError):
        hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 1, 5))


def test_client_side_throttle():
    t = [0.0]
    sleeps = []
    http = PolygonHTTP("k", session=FakePolygonMarket(), max_requests_per_minute=3, sleep=lambda s: (sleeps.append(s), t.__setitem__(0, t[0] + s)), clock=lambda: t[0])
    for _ in range(4):
        http.get("/v2/aggs/ticker/SPY/range/1/day/2024-01-02/2024-01-03")
    assert sleeps == [60.0]


def test_never_follows_foreign_next_url():
    http = PolygonHTTP("k", session=FakePolygonMarket())
    with pytest.raises(PolygonError):
        http.get("https://evil.example/v3/quotes/X")


def test_api_key_not_in_url_or_repr(env):
    fake, cache, hist = env
    hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 1, 5))
    assert all("secret-key" not in p and "secret-key" not in str(q) for p, q in fake.calls)
    assert "secret-key" not in repr(hist.http)


# -- Phase 2: bars -------------------------------------------------------------------
def test_checkpoint2_five_years_no_gaps_no_nans(env):
    fake, cache, hist = env
    start, end = D(2021, 11, 26), D(2026, 11, 25)
    df = hist.get_historical_bars("SPY", start, end)
    assert df.attrs["split_adjusted"] is True and df.attrs["dividend_adjusted"] is False
    assert str(df.index.tz) == "America/New_York" and df.index.is_monotonic_increasing
    assert [ts.date() for ts in df.index] == mcal.trading_days(start, end)       # no gaps vs NYSE calendar
    assert not df.isna().any().any() and all(str(t) == "float64" for t in df.dtypes)
    # timestamps are session CLOSE times, incl. early closes
    by_day = {ts.date(): ts for ts in df.index}
    assert by_day[D(2024, 7, 3)].hour == 13 and by_day[D(2024, 7, 5)].hour == 16


def test_checkpoint2_known_split_nvda_10_for_1_2024_06_10(env):
    fake, cache, hist = env
    adj = hist.get_historical_bars("NVDA", D(2024, 6, 3), D(2024, 6, 14), adjusted=True)
    raw = hist.get_historical_bars("NVDA", D(2024, 6, 3), D(2024, 6, 14), adjusted=False)
    a = adj["close"]
    jump_adj = a[a.index.date == D(2024, 6, 10)].iloc[0] / a[a.index.date == D(2024, 6, 7)].iloc[0]
    r = raw["close"]
    jump_raw = r[r.index.date == D(2024, 6, 10)].iloc[0] / r[r.index.date == D(2024, 6, 7)].iloc[0]
    assert 0.9 < jump_adj < 1.1          # adjusted: continuous through the split
    assert 0.09 < jump_raw < 0.11        # unadjusted: the 10:1 drop is visible


def test_resampled_weekly_costs_no_extra_calls(env):
    fake, cache, hist = env
    hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 3, 28))
    n = len(fake.calls)
    w = hist.get_historical_bars("SPY", D(2024, 1, 2), D(2024, 3, 28), "week")
    assert len(fake.calls) == n and len(w) == 13
    assert w.index[-1].date() == D(2024, 3, 28)   # stamped at last session close (Good Friday holiday)


# -- Phase 3: chains + survivorship ----------------------------------------------------
AS_OF = D(2025, 5, 30)   # ~18 months before the fake "today"


def test_checkpoint3_historical_chain(env):
    fake, cache, hist = env
    exp = mcal.nearest_monthly_expiration(AS_OF)
    assert exp == D(2025, 6, 20)
    chain = hist.get_historical_chain("SPY", AS_OF, include_volume=True)
    assert list(chain.columns) == CHAIN_HIST_COLUMNS
    assert set(chain["expiration"]) == {exp} and set(chain["right"]) == {"call", "put"}
    spot = chain["underlying_price"].iloc[0]
    assert spot == pytest.approx(float(fake.raw_close("SPY")[AS_OF]))
    assert chain["strike"].between(spot * 0.6, spot * 1.4).all()          # period-appropriate strikes
    quoted = chain[chain["bid"].notna()]
    assert len(quoted) / len(chain) > 0.9 and (quoted["ask"] >= quoted["bid"]).all()
    assert (quoted["mid"] == (quoted["bid"] + quoted["ask"]) / 2).all()
    snap = mcal.snapshot_time(AS_OF)
    assert (pd.to_datetime(quoted["quote_ts"], utc=True) <= pd.Timestamp(snap)).all()
    assert chain["tradeable"].any() and chain["open_interest"].isna().all()
    # cached: a second pull is free
    n = len(fake.calls)
    hist.get_historical_chain("SPY", AS_OF, include_volume=True)
    assert len(fake.calls) == n


def test_checkpoint3_survivorship_is_real(env):
    """The as_of chain must exclude contracts listed after as_of, and differ from today's view."""
    fake, cache, hist = env
    exp = mcal.nearest_monthly_expiration(D(2022, 3, 1))           # chain during the 2022 selloff
    as_of = D(2022, 3, 1)
    report = hist.survivorship_check("SPY", as_of, exp)
    assert report["passed"], report
    assert report["listed_after_as_of"] > 0 and report["extra_fraction"] >= 0.02
    # ground truth from the fake: no pinned contract was listed after as_of
    pinned = hist.list_contracts("SPY", as_of, exp, exp)
    listed = {c["ticker"]: c["_listed"] for c in fake.contracts("SPY")}
    assert all(listed[t] <= as_of for t in pinned["ticker"])
    assert any(listed[t] > as_of for t in listed if t.startswith(f"O:SPY{exp:%y%m%d}"))


def test_survivorship_check_detects_a_leak(env):
    """Negative control: an un-pinned listing must FAIL the check."""
    fake, cache, hist = env
    exp, as_of = D(2022, 3, 18), D(2022, 3, 1)
    original = hist._fetch_contracts
    hist._fetch_contracts = lambda u, a, lo, hi, pin_as_of: original(u, a, lo, hi, pin_as_of=False)  # "forget" as_of
    report = hist.survivorship_check("SPY", as_of, exp)
    assert not report["passed"]
    assert report["pinned_listed_later_leaks"] or report["listed_after_as_of"] == 0


def test_contract_listing_partial_expiration_windows(env):
    fake, cache, hist = env
    as_of = D(2025, 5, 30)
    hist.list_contracts("SPY", as_of, D(2025, 6, 20), D(2025, 6, 20))
    n = fake.count("/v3/reference")
    wide = hist.list_contracts("SPY", as_of, D(2025, 6, 1), D(2025, 8, 31))
    new = [q for p, q in fake.calls if p.startswith("/v3/reference")][n:]
    windows = sorted({(q["expiration_date.gte"], q["expiration_date.lte"]) for q in new})
    assert windows == [("2025-06-01", "2025-06-19"), ("2025-06-21", "2025-08-31")]
    assert set(wide["expiration"]) == {D(2025, 6, 20), D(2025, 7, 18), D(2025, 8, 15)}
    assert {q["expired"] for q in new} == {"true", "false"}


def test_price_series(env):
    fake, cache, hist = env
    sym = "SPY   250620C00200000"  # padded OCC form accepted
    s = hist.get_option_price_series(sym, D(2025, 5, 1), D(2025, 7, 31))
    assert s.index[0] == D(2025, 5, 1) and s.index[-1] == D(2025, 6, 20)   # stops at expiration
    assert list(s.index) == mcal.trading_days(D(2025, 5, 1), D(2025, 6, 20))
    assert {"open", "close", "volume", "bid", "ask", "mid"} <= set(s.columns)
    assert s["mid"].notna().mean() > 0.9 and (s["volume"] >= 0).all()
    assert s.attrs["strike"] == 200.0 and s.attrs["right"] == "call"


def test_chain_coverage_reports_holes(env):
    fake, cache, hist = env
    days = mcal.trading_days(D(2025, 3, 3), D(2025, 3, 31))
    for d in days[:5] + days[10:]:           # skip 5 days -> a hole
        hist.get_historical_chain("SPY", d, strikes_around_spot=10, include_volume=False)
    calls = len(fake.calls)
    per_day, summary = hist.chain_coverage("SPY", D(2025, 3, 3), D(2025, 3, 31), min_quoted_contracts=10)
    assert len(fake.calls) == calls          # diagnostic is cache-only
    assert summary["trading_days"] == len(days)
    assert summary["usable_days"] == len(days) - 5
    assert summary["longest_gap_days"] == 5 and summary["largest_gaps"][0][0] == days[5].isoformat()


def test_osi_parsing():
    oid = parse_osi("O:SPY241220C00602500")
    assert (oid.underlying, oid.expiration, oid.right, oid.strike) == ("SPY", D(2024, 12, 20), "call", 602.5)
    assert to_polygon_ticker("SPY   241220P00602500") == "O:SPY241220P00602500"
    with pytest.raises(ValueError):
        parse_osi("SPY 241220C602.5")


def test_non_trading_day_rejected(env):
    with pytest.raises(ValueError):
        env[2].get_historical_chain("SPY", D(2025, 5, 31))
