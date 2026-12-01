"""Shared helpers for signal tests and checkpoint scripts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from adesk.data import calendar as mcal
from adesk.signals.strategies import StrategyContext


@dataclass
class Cand:
    symbol: str
    as_of: date
    price: float | None = None
    days_to_earnings: int | None = None


def first_fire(strategy, market, symbols, start=date(2025, 6, 2), end=date(2026, 11, 30), step=3, hedge=()):
    spy = market.adjusted("SPY")
    for d in mcal.trading_days(start, end)[::step]:
        for sym in symbols:
            b = market.adjusted(sym)
            b = b[b.index.date <= d]
            ctx = StrategyContext(d, sym, spy[spy.index.date <= d], hedge)
            sig = strategy.evaluate(None, b, ctx)
            if sig is not None:
                return sym, d, sig
    raise AssertionError(f"{strategy.name} never fired")
