"""Checkpoints for universe construction + the regime-conditional screener.

    python scripts/screener_checkpoints.py --source synthetic          # offline simulated market (known archetypes)
    python scripts/screener_checkpoints.py --source polygon [--iv]     # real history via Polygon (cache-first)

With --source polygon, "today" is the last completed session and every date is
evaluated with historical (as_of) semantics. IV factors need per-day IV history
built from chains (--iv); that is API-heavy, so run `main.py backfill` first.
For a survivorship-free historical universe set universe.source: membership_file.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adesk.data import calendar as mcal  # noqa: E402
from adesk.universe.factors import FACTORS  # noqa: E402
from adesk.universe.screener import ScreenConfig, Screener, blend, regime_scores, run_window  # noqa: E402

pd.set_option("display.width", 220)
REGIMES = ["crash", "bear", "range", "bull", "euphoria"]


def setup(source: str, with_iv: bool):
    if source == "synthetic":
        from universe_helpers import TODAY, make_screener
        from universe_sim import SimMarket, SimProvider

        m = SimMarket()
        mk = lambda prov: make_screener(prov, m, top_n=10)
        return mk(SimProvider(m)), mk, TODAY
    from adesk.config import load_config
    from adesk.data.polygon import PolygonHistorical
    from adesk.data.provider import PolygonProvider
    from adesk.greeks.rates import dividend_yields_from_settings, rate_source_from_settings
    from adesk.logging_setup import setup_from_config
    from adesk.universe.iv_history import ChainIVSource, IVHistoryStore
    from adesk.universe.universe import UniverseBuilder

    cfg = load_config()
    setup_from_config(cfg)
    hist = PolygonHistorical.from_config(cfg)
    iv = None
    if with_iv:
        p = cfg.section("pricing")
        iv = ChainIVSource(PolygonProvider(hist, strikes_around_spot=12), IVHistoryStore(cfg.root / "cache" / "iv_history.duckdb"),
                           rate_source_from_settings(p), dividend_yields_from_settings(p))

    def mk(prov):
        b = UniverseBuilder.from_config(cfg, prov)
        return Screener(b, ScreenConfig.from_config(cfg), iv)

    return mk(PolygonProvider(hist, strikes_around_spot=12, include_volume=True)), mk, mcal.last_completed_session()


def cp1(s: Screener, today: date) -> None:
    print("=== Checkpoint 1: universe + hard gates ===")
    u = s.builder.build_universe(today)
    print(f"{today}: {u.funnel_str()}")
    gated = u.table[u.table["failed_gate"].notna()][["symbol", "failed_gate", "reason"]]
    print(gated.to_string(index=False) if len(gated) else "(no names gated)")
    then = mcal.previous_trading_day(today - timedelta(days=730))
    u2 = s.builder.build_universe(then)
    print(f"{then}: {u2.funnel_str()}")
    for w in u2.warnings:
        print("WARNING:", w)
    only_then = sorted(set(u2.equity) - set(u.equity))
    print(f"in the {then} universe but not today's: {only_then}")
    print(f"in today's but not {then}: {sorted(set(u.equity) - set(u2.equity))}")
    if u2.point_in_time:
        assert only_then, "no historical-only names: survivorship handling unproven"


def cp2(s: Screener, mk, today: date) -> None:
    print("\n=== Checkpoint 2: factors ===")
    raw, ranks, uni = s.factor_table(today)
    for f in FACTORS:
        col = raw[f].dropna().sort_values()
        if col.empty:
            print(f"{f:<20} (no data)")
            continue
        print(f"{f:<20} top: {', '.join(f'{k}={v:.3g}' for k, v in col.iloc[::-1][:5].items()):<70} bottom: {', '.join(f'{k}={v:.3g}' for k, v in col[:5].items())}")
    D = mcal.previous_trading_day(today - timedelta(days=90))

    class Truncated(type(s.builder.provider)):
        pass

    prov = s.builder.provider
    orig = prov.bars
    full_raw, full_rank, _ = s.factor_table(D)
    prov.bars = lambda sym, start, end, timespan="day": orig(sym, start, min(end, D), timespan)
    try:
        t_raw, t_rank, _ = s.factor_table(D)
    finally:
        prov.bars = orig
    pd.testing.assert_frame_equal(t_raw, full_raw, check_exact=True)
    pd.testing.assert_frame_equal(t_rank, full_rank, check_exact=True)
    print(f"point-in-time: factors at {D} from data truncated at {D} == from full data: identical ({full_raw.size} values)")


def cp3(s: Screener, today: date) -> None:
    print("\n=== Checkpoint 3: regime-conditional screening ===")
    lists = {}
    for r in REGIMES:
        res = s.screen(today, r, {r: 1.0})
        lists[r] = res.symbols
        print(f"{r:<9} {res.symbols}")
    raw, ranks, _ = s.factor_table(today)
    per = regime_scores(ranks, s.config.regime_weights, s.config.min_factor_coverage)
    mix = blend(per, {"bull": 0.6, "range": 0.4})
    both = per[["bull", "range"]].dropna().index
    inside = ((mix[both] >= per.loc[both, ["bull", "range"]].min(axis=1) - 1e-9) & (mix[both] <= per.loc[both, ["bull", "range"]].max(axis=1) + 1e-9))
    print(f"60/40 bull/range: composite between the pure-regime scores for {int(inside.sum())}/{len(both)} names")
    sample = per.loc[both, ["bull", "range"]].assign(blend_60_40=mix[both]).sort_values("blend_60_40", ascending=False).head(8)
    print(sample.round(1).to_string())
    assert inside.all()


def cp4(s: Screener, today: date) -> None:
    print("\n=== Checkpoint 4: candidates + churn ===")
    res = s.screen(today, "bull", {"bull": 0.7, "range": 0.3})
    if res.candidates:
        c = res.candidates[0]
        print(f"top candidate {c.symbol}: score {c.composite_score:.1f} (pct {c.composite_rank:.0f}) price {c.price:.2f} ATR {c.atr:.2f} "
              f"IV rank {c.iv_rank} earnings in {c.days_to_earnings} sector {c.sector} options_eligible {c.options_eligible}")
        print("  factor ranks:", {k: round(v, 1) for k, v in c.factor_ranks.items() if v is not None})
        print("  liquidity:", c.liquidity)
    days = mcal.trading_days(today - timedelta(days=31), today)
    regime = lambda d: ("bull", {"bull": 0.7, "range": 0.3})
    h = run_window(s, days, regime, hysteresis=True)
    n = run_window(s, days, regime, hysteresis=False)
    print(f"mean daily turnover over {len(days)} sessions: with hysteresis {h['turnover'].mean():.3f}, without {n['turnover'].mean():.3f}; "
          f"names added: {int(h['added'].iloc[1:].sum())} vs {int(n['added'].iloc[1:].sum())}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(n["date"], n["turnover"], marker="o", label=f"no hysteresis (mean {n['turnover'].mean():.3f})", color="#ef8a62")
    ax.plot(h["date"], h["turnover"], marker="o", label=f"hysteresis (mean {h['turnover'].mean():.3f})", color="#2166ac")
    ax.set_ylabel("daily turnover"); ax.set_title("Candidate list turnover"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    out = ROOT / "reports" / "screener_turnover.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"chart: {out}")
    assert h["turnover"].mean() < n["turnover"].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "polygon"], default="synthetic")
    ap.add_argument("--iv", action="store_true", help="build IV history from chains (polygon; API-heavy)")
    a = ap.parse_args()
    s, mk, today = setup(a.source, a.iv)
    cp1(s, today)
    cp2(s, mk, today)
    cp3(s, today)
    cp4(s, today)
    print("\nALL CHECKPOINTS PASSED")
