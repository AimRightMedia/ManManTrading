"""Checkpoints for the Polygon historical layer + cache.

    python scripts/polygon_checkpoints.py all          # live Polygon (needs POLYGON_API_KEY, Options plan)
    python scripts/polygon_checkpoints.py all --fake   # offline against the test fake (no network)

Live mode spends API calls: roughly 1-2k for checkpoint 3's coverage sample
and a few hundred for checkpoint 4's interrupted run.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import pandas as pd  # noqa: E402

from adesk.data import calendar as mcal  # noqa: E402
from adesk.data.backfill import BackfillOptions, backfill, format_plan, plan_backfill  # noqa: E402
from adesk.data.cache import TABLES, MarketDataCache, format_cache_stats  # noqa: E402
from adesk.data.polygon import PolygonHTTP, PolygonHistorical  # noqa: E402

pd.set_option("display.width", 200)


def make(fake: bool, db: Path | None = None) -> PolygonHistorical:
    if fake:
        from polygon_fake import FakePolygonMarket

        db = db or Path(tempfile.mkdtemp()) / "fake_cache.duckdb"
        return PolygonHistorical(PolygonHTTP("fake-key", session=FakePolygonMarket(), sleep=lambda s: None), MarketDataCache(db), final_through=lambda: date(2026, 11, 25))
    from adesk.config import load_config
    from adesk.logging_setup import setup_from_config

    cfg = load_config()
    setup_from_config(cfg)
    return PolygonHistorical.from_config(cfg)


def calls(h: PolygonHistorical) -> int:
    return h.http.request_count


def cp1(h: PolygonHistorical, today: date) -> None:
    print("\n=== Checkpoint 1: cache correctness ===")
    a0, a1 = today - timedelta(days=400), today - timedelta(days=200)
    n = calls(h); h.get_historical_bars("SPY", a0, a1); first = calls(h) - n
    n = calls(h); h.get_historical_bars("SPY", a0, a1); second = calls(h) - n
    print(f"SPY {a0}..{a1}: first call {first} request(s), second call {second} request(s)")
    assert second == 0
    w0, w1 = a0 - timedelta(days=60), a1 + timedelta(days=60)
    before = h.cache.covered("equity_bars", "SPY|day|adj=1")
    n = calls(h); df = h.get_historical_bars("SPY", w0, w1); wider = calls(h) - n
    print(f"wider {w0}..{w1}: {wider} request(s) for missing ranges {[(str(s), str(e)) for s, e in __import__('adesk.data.cache', fromlist=['x']).subtract_intervals(w0, w1, before)]}")
    assert wider == 2 and h.cache.duplicate_count("equity_bars") == 0
    print(f"returned {len(df)} bars, first {df.index[0]}, last {df.index[-1]}")
    print(format_cache_stats(h.cache.cache_stats()))


def cp2(h: PolygonHistorical, today: date) -> None:
    print("\n=== Checkpoint 2: 5 years of SPY, gaps, NaNs, a known split ===")
    end = mcal.previous_trading_day(today)
    start = end - timedelta(days=5 * 365)
    df = h.get_historical_bars("SPY", start, end)
    expected = mcal.trading_days(start, end)
    got = [ts.date() for ts in df.index]
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    print(f"SPY {start}..{end}: {len(df)} bars, expected {len(expected)} sessions; missing {len(missing)} {missing[:5]}; extra {len(extra)}")
    print(f"NaNs: {int(df.isna().sum().sum())}   split_adjusted={df.attrs['split_adjusted']}  dividend_adjusted={df.attrs['dividend_adjusted']}")
    assert not missing and not extra and not df.isna().any().any()
    print("Known split: NVDA 10-for-1, effective 2024-06-10 (last pre-split close 2024-06-07)")
    adj = h.get_historical_bars("NVDA", date(2024, 6, 3), date(2024, 6, 14), adjusted=True)["close"]
    raw = h.get_historical_bars("NVDA", date(2024, 6, 3), date(2024, 6, 14), adjusted=False)["close"]
    pick = lambda s, d: float(s[s.index.date == d].iloc[0])
    ja, jr = pick(adj, date(2024, 6, 10)) / pick(adj, date(2024, 6, 7)), pick(raw, date(2024, 6, 10)) / pick(raw, date(2024, 6, 7))
    print(f"  adjusted   06-07 -> 06-10 ratio {ja:.3f}  (continuous)")
    print(f"  unadjusted 06-07 -> 06-10 ratio {jr:.3f}  (the 10:1 drop)")
    assert 0.85 < ja < 1.15 and 0.085 < jr < 0.115


def cp3(h: PolygonHistorical, today: date, sample_every: int) -> None:
    print("\n=== Checkpoint 3: historical chain + survivorship ===")
    as_of = mcal.previous_trading_day(today - timedelta(days=548))
    exp = mcal.nearest_monthly_expiration(as_of)
    chain = h.get_historical_chain("SPY", as_of, exp, include_volume=True, strike_band_pct=15)
    spot = chain["underlying_price"].iloc[0]
    print(f"SPY chain as of {as_of} (spot {spot:.2f}, unadjusted) for nearest monthly {exp}: {len(chain)} contracts, "
          f"strikes {chain['strike'].min():g}..{chain['strike'].max():g}")
    print(f"bid/ask populated: {chain['bid'].notna().mean():.1%}   tradeable: {chain['tradeable'].mean():.1%}   expirations: {sorted(set(chain['expiration']))}")
    near = chain.assign(d=(chain["strike"] - spot).abs()).sort_values("d").head(10).sort_values(["strike", "right"])
    print(near[["strike", "right", "bid", "ask", "mid", "spread_pct_of_mid", "volume", "tradeable"]].round(3).to_string(index=False))
    assert set(chain["expiration"]) == {exp} and chain["bid"].notna().mean() > 0.5
    rep = h.survivorship_check("SPY", as_of, exp)
    print("survivorship check:")
    for k, v in rep.items():
        print(f"  {k}: {v}")
    assert rep["passed"], "survivorship check failed"
    end = mcal.previous_trading_day(today)
    start = end - timedelta(days=365)
    opts = BackfillOptions(strikes_per_expiration=10, every_n_days=sample_every)
    print(f"warming a coverage sample ({start}..{end}, every {sample_every} day(s)) ...")
    backfill(h, ["SPY"], start, end, opts, progress=lambda s: None)
    _, summary = h.chain_coverage("SPY", start, end)
    print("chain coverage (one year):", summary)


def cp4(h: PolygonHistorical, today: date, fake: bool) -> None:
    print("\n=== Checkpoint 4: backfill dry run, interrupt, resume ===")
    syms10 = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM"]
    end = mcal.previous_trading_day(today)
    start = end - timedelta(days=3 * 365)
    print(format_plan(plan_backfill(h, syms10, start, end, BackfillOptions()), start, end, BackfillOptions()))
    # real run on 2 symbols over a short window, interrupted, then resumed
    s0, s1 = end - timedelta(days=45), end - timedelta(days=15)
    opts = BackfillOptions(strikes_per_expiration=8)
    est = sum(p.total for p in plan_backfill(h, ["SPY", "QQQ"], s0, s1, opts))
    real_get = h.http._session.get
    budget = {"n": max(est // 2, 5)}

    def interrupting_get(*a, **k):
        budget["n"] -= 1
        if budget["n"] < 0:
            raise KeyboardInterrupt
        return real_get(*a, **k)

    h.http._session.get = interrupting_get
    r1 = backfill(h, ["SPY", "QQQ"], s0, s1, opts, progress=print, progress_every=5)
    h.http._session.get = real_get
    print(f"first run interrupted={r1.interrupted} after {r1.calls_made} calls (estimate {est})")
    r2 = backfill(h, ["SPY", "QQQ"], s0, s1, opts, progress=print, progress_every=5)
    left = sum(p.total for p in plan_backfill(h, ["SPY", "QQQ"], s0, s1, opts))
    dups = {t: h.cache.duplicate_count(t) for t in TABLES}
    print(f"resumed: {r2.calls_made} calls; remaining planned calls {left}; duplicate rows {dups}")
    assert r1.interrupted and not r2.interrupted and left == 0 and not any(dups.values())
    print(format_cache_stats(h.cache.cache_stats()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["1", "2", "3", "4", "all"])
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--sample-every", type=int, default=5)
    a = ap.parse_args()
    hist = make(a.fake)
    today = date(2026, 11, 30) if a.fake else date.today()
    steps = {"1": [cp1], "2": [cp2], "3": [cp3], "4": [cp4]}.get(a.which, [cp1, cp2, cp3, cp4])
    for step in steps:
        if step is cp3:
            step(hist, today, a.sample_every)
        elif step is cp4:
            step(hist, today, a.fake)
        else:
            step(hist, today)
    print("\nALL CHECKPOINTS PASSED")
