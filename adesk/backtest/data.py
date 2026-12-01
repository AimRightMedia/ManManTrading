"""Point-in-time market access for the backtester.

The DECISION side (regime, screener, engines, risk) only ever sees a
:class:`GuardedProvider` whose clock is the bar being decided on. Any request
for data dated after the clock raises :class:`LookAheadError` -- a leak is a
crash, not a subtle bias. The EXECUTION side (fills, marks, expirations) reads
the next session's data through :class:`MarketData` directly.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.greeks.chain import enrich_chain


class LookAheadError(RuntimeError):
    """The decision layer asked for data from the future."""


class Clock:
    def __init__(self) -> None:
        self.now: date | None = None


class MarketData:
    """Caching wrapper over a DataProvider (Polygon historical in production)."""

    def __init__(self, provider: Any, start: date, end: date, history_days: int = 900, chain_cache: int = 4000) -> None:
        self.provider = provider
        self.start, self.end = start - timedelta(days=history_days), end
        self._bars: dict[str, pd.DataFrame] = {}
        self._chains: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
        self._exps: dict[tuple, list[date]] = {}
        self.chain_cache = chain_cache
        self.missing_chains: list[dict[str, Any]] = []

    def bars(self, symbol: str) -> pd.DataFrame:
        if symbol not in self._bars:
            self._bars[symbol] = self.provider.bars(symbol, self.start, self.end)
        return self._bars[symbol]

    def bar(self, symbol: str, d: date) -> pd.Series | None:
        b = self.bars(symbol)
        row = b[b.index.date == d]
        return None if row.empty else row.iloc[0]

    def close(self, symbol: str, d: date) -> float:
        b = self.bars(symbol)
        b = b[b.index.date <= d]
        return float(b["close"].iloc[-1]) if len(b) else math.nan

    def expirations(self, underlying: str, d: date, max_dte: int = 120) -> list[date]:
        k = (underlying, d, max_dte)
        if k not in self._exps:
            try:
                self._exps[k] = list(self.provider.expirations(underlying, d, max_dte=max_dte))
            except Exception:
                self._exps[k] = []
        return self._exps[k]

    def chain(self, underlying: str, expiration: date, d: date) -> pd.DataFrame | None:
        """Raw chain (real bid/ask) for one expiration on session d; None if the vendor has none."""
        k = (underlying, expiration, d)
        if k in self._chains:
            self._chains.move_to_end(k)
            return self._chains[k]
        try:
            c = self.provider.chain(underlying, expiration, d)
        except Exception:
            c = None
        if c is not None and len(c) == 0:
            c = None
        if c is not None:
            c = c.copy()
            c["as_of"] = d
        self._chains[k] = c
        if len(self._chains) > self.chain_cache:
            self._chains.popitem(last=False)
        return c

    def leg_quote(self, underlying: str, expiration: date, right: str, strike: float, d: date) -> dict[str, float] | None:
        c = self.chain(underlying, expiration, d)
        if c is None:
            return None
        m = c[(c["right"] == right) & (np.isclose(c["strike"].astype(float), float(strike)))]
        if m.empty:
            return None
        r = m.iloc[0]
        bid, ask = float(r["bid"]), float(r["ask"])
        if not (math.isfinite(bid) and math.isfinite(ask)) or ask <= 0 or ask < bid:
            return None
        return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2, "underlying_price": float(r.get("underlying_price", math.nan))}


class GuardedProvider:
    """DataProvider facade for the decision layer: nothing after ``clock.now``."""

    def __init__(self, market: MarketData, clock: Clock) -> None:
        self.m, self.clock = market, clock
        self.name = getattr(market.provider, "name", "backtest")

    def _check(self, d: date, what: str) -> None:
        if self.clock.now is None or d > self.clock.now:
            raise LookAheadError(f"{what} dated {d} requested while deciding on {self.clock.now}")

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        end = min(end, self.clock.now) if self.clock.now else end   # clamp: callers routinely ask "up to as_of"
        self._check(end, f"bars for {symbol}")
        b = self.m.bars(symbol)
        return b[(b.index.date >= start) & (b.index.date <= end)]

    def spot(self, symbol: str, as_of: date) -> float:
        self._check(as_of, f"spot for {symbol}")
        return self.m.provider.spot(symbol, as_of)

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        self._check(as_of, f"quote for {symbol}")
        return self.m.provider.quote(symbol, as_of)

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]:
        self._check(as_of, f"expirations for {underlying}")
        return self.m.expirations(underlying, as_of, max_dte)

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame:
        self._check(as_of, f"chain for {underlying}")
        c = self.m.chain(underlying, expiration, as_of)
        if c is None:
            raise KeyError(f"no chain for {underlying} {expiration} on {as_of}")
        return c


def enriched_chain(market: MarketData, underlying: str, d: date, spot: float, r: float, q: float,
                   min_dte: int = 0, max_dte: int = 120) -> pd.DataFrame | None:
    """All expirations within [min_dte, max_dte] on session d, with IV/Greeks from the session's quotes."""
    parts = []
    for e in market.expirations(underlying, d, max_dte):
        if (e - d).days < min_dte:
            continue
        c = market.chain(underlying, e, d)
        if c is not None:
            parts.append(c)
    if not parts:
        return None
    chain = pd.concat(parts, ignore_index=True)
    return enrich_chain(chain, spot, r, q, valuation_time=mcal.snapshot_time(d))
