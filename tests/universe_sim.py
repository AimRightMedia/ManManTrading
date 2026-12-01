"""Synthetic multi-symbol market + DataProvider for universe/screener tests (offline only).

Archetypes (known ground truth for the screener):
    TRND*  persistent uptrend               -> should surface in bull
    FALL*  persistent downtrend
    DIP*   uptrend, then a sharp 3-week drop -> oversold, should surface in range
    CALM*  low vol, shallow drawdowns        -> defensive, should surface in bear/crash
    CHOP*  noisy, no trend
Liquidity tiers (known gate failures):
    THIN   low dollar volume                 -> fails liquidity
    PENNY  price < $20                        -> fails price
    WIDE   wide equity spread                 -> fails equity_spread
    NOOPT  thin option open interest          -> fails option_oi
    WIDEO  wide option spreads                -> fails option_spread
Point-in-time:
    GONE   member 2021-2025, delisted 2025-06-30 (bars stop)
    NEWCO  listed 2025-09-02 (no bars before)
    SPLT   10:1 split on 2025-03-03 (adjusted history continuous; unadjusted spot 10x before)
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.data.provider import _quote_dict
from adesk.greeks.black_scholes import bs_price
from adesk.universe.sources import Membership, MembershipFile

START, END = date(2021, 1, 4), date(2026, 11, 30)
SECTORS = {"technology": "XLK", "financials": "XLF", "energy": "XLE", "health": "XLV"}


def _spec():
    specs = []
    secs = list(SECTORS)
    for i in range(6):
        specs.append((f"TRND{i}", "trend", secs[i % 4]))
        specs.append((f"FALL{i}", "fall", secs[(i + 1) % 4]))
        specs.append((f"DIP{i}", "dip", secs[(i + 2) % 4]))
        specs.append((f"CALM{i}", "calm", secs[(i + 3) % 4]))
        specs.append((f"CHOP{i}", "chop", secs[i % 4]))
    for name, kind in (("THIN", "chop"), ("PENNY", "chop"), ("WIDE", "chop"), ("NOOPT", "trend"), ("WIDEO", "trend"),
                       ("GONE", "chop"), ("NEWCO", "trend"), ("SPLT", "trend")):
        specs.append((name, kind, "technology"))
    return specs


class SimMarket:
    def __init__(self, seed: int = 3, historical_oi: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self.days = mcal.trading_days(START, END)
        sched = mcal.schedule(START, END)
        self.index = pd.DatetimeIndex(sched["market_close"]).tz_convert(mcal.MARKET_TZ)
        self.historical_oi = historical_oi
        self.specs = {s: (k, sec) for s, k, sec in _spec()}
        self.sectors = {s: sec for s, (k, sec) in self.specs.items()}
        n = len(self.days)
        mkt = self.rng.normal(0.0004, 0.010, n)
        self.market_ret = mkt
        self._bars: dict[str, pd.DataFrame] = {}
        self._iv: dict[str, pd.Series] = {}
        self._make("SPY", mkt, vol_scale=1.0, base=400.0)
        for sec, etf in SECTORS.items():
            self._make(etf, mkt + self.rng.normal(0, 0.004, n), base=80.0)
        for sym, (kind, sec) in self.specs.items():
            self._make(sym, self._returns(kind, mkt), base=3.0 if sym == "PENNY" else 60.0 + 40 * self.rng.random())

    def _returns(self, kind: str, mkt: np.ndarray) -> np.ndarray:
        n = len(mkt)
        beta = {"calm": 0.5, "chop": 1.0, "trend": 1.1, "fall": 1.1, "dip": 1.0}[kind]
        idio_vol = {"calm": 0.004, "chop": 0.022, "trend": 0.012, "fall": 0.014, "dip": 0.012}[kind]
        drift = {"calm": 0.0002, "chop": 0.0, "trend": 0.0016, "fall": -0.0014, "dip": 0.0012}[kind]
        r = beta * mkt + drift + self.rng.normal(0, idio_vol, n)
        if kind == "dip":
            r[-15:] -= 0.012                      # sharp 3-week pullback at the end
        if kind == "calm":
            r = np.clip(r, -0.012, 0.012)
        return r

    def _make(self, sym: str, r: np.ndarray, vol_scale: float = 1.0, base: float = 100.0) -> None:
        close = base * np.exp(np.cumsum(r))
        span = np.abs(r) + 0.004 + 0.3 * np.abs(self.rng.normal(0, 0.006, len(r)))
        high, low = close * (1 + span / 2), close * (1 - span / 2)
        open_ = close * np.exp(-r * 0.4)
        dv = 2e9 if sym in ("SPY",) else (3e6 if sym == "THIN" else 3e8 * (1 + self.rng.random()))
        volume = dv / close * self.rng.lognormal(0, 0.25, len(r))
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=self.index.rename("timestamp"))
        if sym == "GONE":
            df = df[df.index.date <= date(2025, 6, 30)]
        if sym == "NEWCO":
            df = df[df.index.date >= date(2025, 9, 2)]
        self._bars[sym] = df
        rv = pd.Series(r, index=self.index).rolling(20, min_periods=5).std().bfill() * math.sqrt(252)
        noise = pd.Series(self.rng.normal(0, 0.02, len(r)), index=self.index).rolling(10, min_periods=1).mean()
        prem = 1.25 if sym.startswith(("DIP", "CHOP")) else 1.05
        self._iv[sym] = (rv * prem + 0.02 + noise).clip(lower=0.08)

    # ---- raw accessors -------------------------------------------------------------
    def adjusted(self, sym: str) -> pd.DataFrame:
        return self._bars[sym]

    def unadjusted_close(self, sym: str, d: date) -> float:
        c = float(self._at(sym, d)["close"])
        return c * 10.0 if sym == "SPLT" and d < date(2025, 3, 3) else c

    def _at(self, sym: str, d: date) -> pd.Series:
        b = self._bars[sym]
        row = b[b.index.date == d]
        if row.empty:
            raise KeyError(f"{sym} has no bar on {d}")
        return row.iloc[0]

    def iv(self, sym: str, d: date) -> float:
        s = self._iv[sym]
        return float(s[s.index.date <= d].iloc[-1])

    def membership(self) -> MembershipFile:
        rows = [Membership(s, date(2021, 1, 4), None, sec) for s, sec in self.sectors.items() if s not in ("GONE", "NEWCO")]
        rows.append(Membership("GONE", date(2021, 1, 4), date(2025, 6, 30), "technology"))
        rows.append(Membership("NEWCO", date(2025, 9, 2), None, "technology"))
        return MembershipFile(rows)


class SimProvider:
    """DataProvider over :class:`SimMarket` (historical semantics for any as_of)."""

    name = "sim"

    def __init__(self, market: SimMarket) -> None:
        self.m = market

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        b = self.m.adjusted(symbol)
        return b[(b.index.date >= start) & (b.index.date <= end)]

    def spot(self, symbol: str, as_of: date) -> float:
        return self.m.unadjusted_close(symbol, as_of)

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        px = self.m.unadjusted_close(symbol, as_of)
        half = px * (0.0015 if symbol == "WIDE" else 0.0002)
        return _quote_dict(round(px - half, 2), round(px + half, 2))

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]:
        self.m._at(underlying, as_of)
        return mcal.monthly_expirations(as_of + timedelta(days=1), as_of + timedelta(days=max_dte))

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame:
        S = self.m.unadjusted_close(underlying, as_of)
        sig = self.m.iv(underlying, as_of)
        T = max((expiration - as_of).days, 1) / 365
        step = 5.0 if S > 100 else 1.0
        K = np.unique(np.round(np.arange(S * 0.85, S * 1.15, step) / step) * step)
        K = np.repeat(K, 2)
        right = np.tile(np.array(["call", "put"], dtype=object), len(K) // 2)
        v = bs_price(S, K, T, 0.04, 0.0, sig, right)
        rel_half = 0.12 if underlying == "WIDEO" else 0.02
        half = np.maximum(0.01, rel_half * v)
        bid, ask = np.round(np.maximum(v - half, 0.0), 2), np.round(v + half, 2)
        two = (bid > 0) & (ask >= bid)
        mid = np.where(two, (bid + ask) / 2, np.nan)
        df = pd.DataFrame({
            "underlying": underlying, "expiration": expiration, "dte": (expiration - as_of).days, "strike": K, "right": right,
            "symbol": [f"{underlying} {expiration:%y%m%d}{r[0].upper()}{k:g}" for k, r in zip(K, right)],
            "bid": bid, "ask": ask, "mid": mid, "spread_pct_of_mid": np.where(two, (ask - bid) / np.where(two, mid, 1) * 100, np.nan),
            "volume": 5.0 if underlying == "NOOPT" else 800.0,
            "open_interest": (80.0 if underlying == "NOOPT" else 3000.0) if self.m.historical_oi else math.nan,
            "underlying_price": S, "tradeable": two, "untradeable_reason": "",
        })
        return df


class SimIV:
    """IVSource backed by the simulator's IV path (dated <= end)."""

    def __init__(self, market: SimMarket) -> None:
        self.m = market

    def iv_series(self, symbol: str, end: date, lookback_days: int = 400) -> pd.Series:
        s = self.m._iv[symbol]
        return s[(s.index.date <= end) & (s.index.date >= end - timedelta(days=lookback_days))]
