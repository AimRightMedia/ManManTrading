"""Checkpoint 4 (data): dry-run estimate, interrupted run, resume, no dupes, no holes."""

from __future__ import annotations

from datetime import date

import pytest

from adesk.data import calendar as mcal
from adesk.data.backfill import BackfillOptions, backfill, plan_backfill
from adesk.data.cache import TABLES, MarketDataCache
from adesk.data.polygon import PolygonHTTP, PolygonHistorical
from polygon_fake import FakePolygonMarket

FINAL = date(2026, 11, 25)
OPTS = BackfillOptions(strikes_per_expiration=6, dte_min=14, dte_max=50)


def _hist(tmp_path, name="c"):
    fake = FakePolygonMarket()
    return fake, PolygonHistorical(PolygonHTTP("k", session=fake, sleep=lambda s: None), MarketDataCache(tmp_path / f"{name}.duckdb"), final_through=lambda: FINAL)


def test_dry_run_estimates_without_network(tmp_path):
    fake, hist = _hist(tmp_path)
    syms = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM"]
    start, end = date(2022, 11, 28), date(2025, 11, 26)
    opts = BackfillOptions()  # settings defaults: monthly, 14-75 DTE, 20 strikes x 2
    rep = backfill(hist, syms, start, end, opts, dry_run=True, progress=lambda s: None)
    assert fake.calls == [] and rep.calls_made == 0
    days = mcal.trading_days(start, end)
    p = rep.plans[0]
    assert p.equity_calls == 2 and p.contract_calls == 2 * len(days)
    exps = sum(len(mcal.monthly_expirations(d + __import__("datetime").timedelta(days=14), d + __import__("datetime").timedelta(days=75))) for d in days)
    assert p.quote_calls == exps * 40
    assert rep.estimated_calls == 10 * p.total
    hist.cache.close()


def _snapshot(cache):
    return {t: sorted(map(tuple, cache.query(f"SELECT * EXCLUDE (fetched_at) FROM {t}").astype(str).values.tolist())) for t in TABLES}


def test_interrupt_resume_no_duplicates_no_holes(tmp_path):
    start, end = date(2025, 3, 3), date(2025, 4, 30)
    syms = ["SPY", "QQQ"]

    # reference: uninterrupted
    ref_fake, ref = _hist(tmp_path, "ref")
    backfill(ref, syms, start, end, OPTS, progress=lambda s: None)
    ref_calls = len(ref_fake.calls)

    # interrupted mid-way, then resumed
    fake, hist = _hist(tmp_path, "run")
    fake.fail_after = ref_calls // 2
    r1 = backfill(hist, syms, start, end, OPTS, progress=lambda s: None)
    assert r1.interrupted and r1.completed_symbols in ([], ["SPY"])
    left = sum(p.total for p in plan_backfill(hist, syms, start, end, OPTS))
    assert 0 < left < sum(p.total for p in plan_backfill(ref.__class__(ref.http, MarketDataCache(tmp_path / "empty.duckdb"), final_through=lambda: FINAL), syms, start, end, OPTS))
    fake.fail_after = None
    r2 = backfill(hist, syms, start, end, OPTS, progress=lambda s: None)
    assert not r2.interrupted and r2.completed_symbols == syms

    for t in TABLES:
        assert hist.cache.duplicate_count(t) == 0, t
    assert _snapshot(hist.cache) == _snapshot(ref.cache)                   # identical content, no holes
    assert sum(p.total for p in plan_backfill(hist, syms, start, end, OPTS)) == 0
    assert len(fake.calls) <= ref_calls + 1                                # resume re-did at most the failed call
    for s in syms:
        assert hist.cache.missing("equity_bars", f"{s}|day|adj=1", start, end) == []
    # a third run is free
    n = len(fake.calls)
    backfill(hist, syms, start, end, OPTS, progress=lambda s: None)
    assert len(fake.calls) == n
    hist.cache.close(); ref.cache.close()


def test_coverage_after_backfill(tmp_path):
    fake, hist = _hist(tmp_path)
    start, end = date(2025, 1, 2), date(2025, 2, 28)
    backfill(hist, ["SPY"], start, end, OPTS, progress=lambda s: None)
    per_day, summary = hist.chain_coverage("SPY", start, end, min_quoted_contracts=10)
    assert summary["trading_days"] == len(mcal.trading_days(start, end))
    assert summary["usable_fraction"] > 0.95
    hist.cache.close()
