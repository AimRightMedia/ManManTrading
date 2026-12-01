"""Synthetic multi-year market + historical-semantics provider for backtest tests (offline only).

SPY follows the regime-switching simulator (known regimes); single names load on SPY
plus an archetype drift/idiosyncratic component. Option chains are priced by
Black-Scholes on a known IV path (realized vol x premium, with a put skew) and
quoted with a real bid/ask spread (wider for cheap options). Chains can be made
MISSING on chosen days to test the missing-data policy.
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
from market_sim import simulate

START, END = date(2016, 1, 4), date(2026, 11, 27)
SECTORS = {"technology": "XLK", "financials": "XLF", "energy": "XLE", "health": "XLV"}
ARCH = {"trend": (1.1, 0.0005, 0.011), "calm": (0.5, 0.0001, 0.005), "chop": (1.0, 0.0, 0.018), "fall": (1.1, -0.0004, 0.013)}


class BTMarket:
    def __init__(self, seed: int = 7, n_per_kind: int = 2, start: date = START, end: date = END, rate: float = 0.04) -> None:
        self.rng = np.random.default_rng(seed)
        spy, self.true_regime = simulate(start, end, seed=seed)
        spy = spy / spy["close"].iloc[0] * 300.0
        self.index = spy.index
        self.days = [ts.date() for ts in spy.index]
        self.rate = rate
        mkt = np.log(spy["close"]).diff().fillna(0.0).to_numpy()
        self._bars = {"SPY": spy}
        self.sectors = {"SPY": "etf"}
        secs = list(SECTORS)
        for i, (sec, etf) in enumerate(SECTORS.items()):
            self._make(etf, mkt + self.rng.normal(0, 0.004, len(mkt)), 150.0)
            self.sectors[etf] = "etf"
        k = 0
        for kind, (beta, drift, idio) in ARCH.items():
            for j in range(n_per_kind):
                sym = f"{kind.upper()}{j}"
                self._make(sym, beta * mkt + drift + self.rng.normal(0, idio, len(mkt)), 120 + 180 * self.rng.random())
                self.sectors[sym] = secs[k % 4]
                k += 1
        self._iv = {}
        for s, b in self._bars.items():
            r = np.log(b["close"]).diff()
            rv = r.rolling(20, min_periods=5).std().bfill() * math.sqrt(252)
            noise = pd.Series(self.rng.normal(0, 0.015, len(r)), index=b.index).rolling(10, min_periods=1).mean()
            self._iv[s] = (rv * 1.3 + 0.03 + noise).clip(lower=0.10)          # equity-like variance risk premium
        self.missing: set[tuple[str, date]] = set()          # (underlying, day) with no chain
        self.overrides: dict[str, pd.DataFrame] = {}

    def _make(self, sym: str, r: np.ndarray, base: float) -> None:
        close = base * np.exp(np.cumsum(r))
        span = np.abs(r) + 0.004 + 0.3 * np.abs(self.rng.normal(0, 0.006, len(r)))
        open_ = close * np.exp(-r * 0.4)
        high, low = np.maximum(open_, close) * (1 + span / 2), np.minimum(open_, close) * (1 - span / 2)
        volume = 3e8 * (1 + self.rng.random()) / close * self.rng.lognormal(0, 0.25, len(r))
        self._bars[sym] = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=self.index.rename("timestamp"))

    def set_bars(self, sym: str, bars: pd.DataFrame, iv: float = 0.20, sector: str = "technology") -> None:
        self._bars[sym] = bars
        self._iv[sym] = pd.Series(iv, index=bars.index)
        self.sectors[sym] = sector

    @property
    def symbols(self) -> list[str]:
        return list(self._bars)

    def bars(self, sym: str) -> pd.DataFrame:
        return self._bars[sym]

    def close(self, sym: str, d: date) -> float:
        b = self._bars[sym]
        return float(b["close"][b.index.date <= d].iloc[-1])

    def iv(self, sym: str, d: date) -> float:
        s = self._iv[sym]
        return float(s[s.index.date <= d].iloc[-1])

    def membership(self) -> MembershipFile:
        return MembershipFile([Membership(s, date(2010, 1, 4), None, sec) for s, sec in self.sectors.items()])


class BTProvider:
    name = "btsim"

    def __init__(self, market: BTMarket, half_spread_pct: float = 3.0) -> None:
        self.m = market
        self.half_spread_pct = half_spread_pct

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        b = self.m.bars(symbol)
        return b[(b.index.date >= start) & (b.index.date <= end)]

    def spot(self, symbol: str, as_of: date) -> float:
        return self.m.close(symbol, as_of)

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        px = self.m.close(symbol, as_of)
        return _quote_dict(round(px * 0.9998, 2), round(px * 1.0002, 2))

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]:
        """Weekly (Friday) expirations, like liquid names on the real chain."""
        d0 = as_of + timedelta(days=(4 - as_of.weekday()) % 7 or 7)
        return [d0 + timedelta(weeks=i) for i in range(max_dte // 7 + 1) if (d0 + timedelta(weeks=i) - as_of).days <= max_dte]

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame:
        if (underlying, as_of) in self.m.missing:
            return pd.DataFrame(columns=["underlying", "expiration", "dte", "strike", "right", "symbol", "bid", "ask", "mid"])
        S = self.m.close(underlying, as_of)
        atm = self.m.iv(underlying, as_of)
        T = max(year_frac(as_of, expiration), 1e-6)
        # a STABLE listing: strike increments depend on the strike level, not on today's spot
        grid = np.concatenate([np.arange(1, 60, 1.0), np.arange(60, 150, 2.5), np.arange(150, 2000, 5.0)])
        K = grid[(grid >= S * 0.6) & (grid <= S * 1.4)]
        K = np.repeat(K, 2)
        right = np.tile(np.array(["call", "put"], dtype=object), len(K) // 2)
        k = np.log(K / S)
        sig = np.maximum(atm * (1 - 0.8 * k + 2.0 * k * k), 0.05)
        v = bs_price(S, K, T, self.m.rate, 0.0, sig, right)
        half = np.maximum(0.01, self.half_spread_pct / 100 * v)
        bid, ask = np.round(np.maximum(v - half, 0.0), 2), np.round(v + half, 2)
        two = (bid > 0) & (ask > bid)
        mid = np.where(two, (bid + ask) / 2, np.nan)
        return pd.DataFrame({
            "underlying": underlying, "expiration": expiration, "dte": (expiration - as_of).days, "strike": K, "right": right,
            "symbol": [f"{underlying} {expiration:%y%m%d}{r[0].upper()}{kk:g}" for kk, r in zip(K, right)],
            "bid": bid, "ask": ask, "mid": mid, "spread_pct_of_mid": np.where(two, (ask - bid) / np.where(two, mid, 1) * 100, np.nan),
            "volume": 900.0, "open_interest": 4000.0, "underlying_price": S, "tradeable": two, "untradeable_reason": "",
        })


def year_frac(as_of: date, expiration: date) -> float:
    from adesk.greeks.chain import year_fraction
    return year_fraction(mcal.snapshot_time(as_of), expiration)


class BTIV:
    def __init__(self, market: BTMarket) -> None:
        self.m = market

    def iv_series(self, symbol: str, end: date, lookback_days: int = 400) -> pd.Series:
        s = self.m._iv[symbol]
        return s[(s.index.date <= end) & (s.index.date >= end - timedelta(days=lookback_days))]


def build(market: BTMarket, start: date, end: date, strategy_factory, costs=None, settings=None, initial_equity: float = 100_000.0, **kw):
    """Wire market -> MarketData -> guarded provider -> screener/strategy -> Backtester."""
    from adesk.backtest.costs import CostModel
    from adesk.backtest.data import Clock, GuardedProvider, MarketData
    from adesk.backtest.engine import Backtester, EngineSettings

    md = MarketData(BTProvider(market), start, end, history_days=2600)
    guarded = GuardedProvider(md, Clock())
    strat = strategy_factory(guarded)
    return Backtester(md, strat, costs or CostModel(), initial_equity, settings or EngineSettings(rate=market.rate), guarded=guarded, **kw)


WEIGHTS = {
    "crash": {"low_vol": 1.0, "drawdown_resilience": 1.0, "rs_market": 0.5},
    "bear": {"low_vol": 1.0, "drawdown_resilience": 1.0, "rs_market": 0.6, "iv_rank": 0.5, "iv_rv_spread": 0.4},
    "range": {"oversold_z": 1.0, "oversold_rsi": 0.8, "iv_rank": 0.8, "iv_rv_spread": 0.8, "drawdown_resilience": 0.3},
    "bull": {"ma_alignment": 1.0, "adx_trend": 0.6, "momentum": 1.0, "rs_market": 0.7, "rs_sector": 0.4, "obv_slope": 0.3, "rel_volume": 0.2},
    "euphoria": {"momentum": 1.0, "ma_alignment": 0.7, "rs_market": 0.5, "obv_slope": 0.3, "low_vol": 0.3, "iv_rv_spread": 0.2},
}


def make_screener(guarded, market: BTMarket, top_n: int = 6):
    from adesk.universe.screener import ScreenConfig, Screener
    from adesk.universe.universe import GateConfig, UniverseBuilder

    b = UniverseBuilder(guarded, market.membership(), GateConfig(), sectors=market.sectors, today=END)
    return Screener(b, ScreenConfig(WEIGHTS, top_n=top_n, sector_etfs=SECTORS, max_names_per_sector=3), BTIV(market))
