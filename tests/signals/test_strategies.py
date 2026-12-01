"""Checkpoint 1: archetypes, explicit levels, conviction bounds, point-in-time proof."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from adesk.data import calendar as mcal
from adesk.signals.equity import EquityEngine
from adesk.signals.strategies import (
    STRATEGIES, DefensiveStrategy, MeanReversionStrategy, MomentumStrategy, Signal, StrategyContext, TrendStrategy,
)
from signal_helpers import Cand, first_fire

CASES = [
    (TrendStrategy(), ["TRND0", "TRND1", "TRND2", "CALM0"]),
    (MeanReversionStrategy(), ["TRND1", "TRND3", "CHOP2", "DIP1", "FALL1"]),
    (MomentumStrategy(), ["TRND1", "TRND3"]),
]


@pytest.mark.parametrize("strategy,symbols", CASES, ids=[c[0].name for c in CASES])
def test_signal_has_explicit_levels(strategy, symbols, market):
    sym, d, sig = first_fire(strategy, market, symbols)
    assert 0 <= sig.conviction <= 1
    assert sig.stop < sig.entry < sig.target                    # long: stop strictly on the losing side
    assert sig.entry_type in ("market_on_open", "limit", "stop") and sig.target_method and sig.entry_reason
    assert sig.atr > 0 and sig.diagnostics
    print(f"\n{strategy.name:<15} {sym} {d} {sig.entry_type:<14} entry {sig.entry:8.2f} stop {sig.stop:8.2f} target {sig.target:8.2f} "
          f"R:R {sig.reward_to_risk:.2f} conv {sig.conviction:.2f} [{sig.target_method}] {sig.entry_reason}")


def test_conviction_bounded_across_history(market):
    spy = market.adjusted("SPY")
    seen = 0
    for strat in (TrendStrategy(), MeanReversionStrategy(), MomentumStrategy()):
        for sym in ("TRND1", "DIP2", "CHOP3", "CALM2", "FALL0"):
            b = market.adjusted(sym)
            for d in mcal.trading_days(date(2025, 1, 2), date(2026, 11, 30))[::4]:
                s = strat.evaluate(None, b[b.index.date <= d], StrategyContext(d, sym, spy[spy.index.date <= d]))
                if s:
                    seen += 1
                    assert 0 <= s.conviction <= 1 and s.stop < s.entry < s.target
    assert seen > 50


def test_defensive_is_flat_except_for_hedges(market):
    spy = market.adjusted("SPY")
    d = date(2026, 6, 15)
    b = market.adjusted("CALM0")
    assert DefensiveStrategy().evaluate(None, b[b.index.date <= d], StrategyContext(d, "CALM0", spy[spy.index.date <= d])) is None
    sym, day, sig = first_fire(DefensiveStrategy(), market, ["CALM0"], hedge=("CALM0",), step=1)
    m = spy[spy.index.date <= day]
    assert m["close"].iloc[-1] < m["close"].iloc[-50:].mean() and sig.stop < sig.entry < sig.target


def test_signal_refuses_bad_levels():
    base = dict(strategy="t", direction="long", conviction=0.5, entry_type="limit", entry=100.0, stop=95.0, target=110.0,
                target_method="r", entry_reason="x", atr=2.0)
    Signal(**base)
    for bad in ({"stop": 100.0}, {"stop": 101.0}, {"target": 99.0}, {"conviction": 1.2}, {"conviction": -0.1}, {"atr": float("nan")}):
        with pytest.raises(ValueError):
            Signal(**{**base, **bad})
    Signal(**{**base, "direction": "short", "stop": 105.0, "target": 90.0})
    with pytest.raises(ValueError):
        Signal(**{**base, "direction": "short"})          # long-style stop on a short


def _sig_tuple(sig):
    return None if sig is None else (sig.entry_type, sig.entry, sig.stop, sig.target, sig.conviction, sig.atr, sig.horizon, tuple(sorted(sig.diagnostics.items())))


@pytest.mark.parametrize("strategy,symbols", CASES, ids=[c[0].name for c in CASES])
def test_point_in_time_identical(strategy, symbols, market):
    sym, D, _ = first_fire(strategy, market, symbols)
    spy = market.adjusted("SPY")
    full = market.adjusted(sym)
    ctx = StrategyContext(D, sym, spy[spy.index.date <= D])
    only_until = full[full.index.date <= D].copy()                         # (a) data that stops at D
    truncated = full.copy()[full.index.date <= D]                           # (b) full series truncated to D
    short_history = only_until.iloc[-270:]                                  # (c) much less history before D
    garbage = full.copy()                                                   # (d) future replaced with garbage
    after = garbage.index.date > D
    garbage.loc[after, ["open", "high", "low", "close"]] *= np.random.default_rng(0).uniform(0.2, 5, size=(after.sum(), 1))
    a = strategy.evaluate(None, only_until, ctx)
    assert a is not None
    for other in (truncated, short_history, garbage[garbage.index.date <= D]):
        assert _sig_tuple(strategy.evaluate(None, other, ctx)) == _sig_tuple(a)
    # through the engine, which must slice the FULL (garbage-future) series itself
    eng = EquityEngine()
    regime = {"trend": "bull", "momentum": "euphoria", "mean_reversion": "range"}[strategy.name]
    probs = {r: float(r == regime) for r in ("crash", "bear", "range", "bull", "euphoria")}
    sliced = eng.recommend_equity(Cand(sym, D), only_until, regime, probs, market_bars=spy[spy.index.date <= D])
    fed_full = eng.recommend_equity(Cand(sym, D), garbage, regime, probs, market_bars=spy)
    keys = ("entry_type", "entry", "stop", "target", "conviction", "reward_to_risk", "horizon", "strategy")
    if sliced is None:
        assert fed_full is None and eng.rejections[-1].reasons == eng.rejections[-2].reasons
    else:
        assert tuple(getattr(fed_full, k) for k in keys) == tuple(getattr(sliced, k) for k in keys)


def test_registry():
    assert set(STRATEGIES) == {"trend", "mean_reversion", "momentum", "defensive"}
