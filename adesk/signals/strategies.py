"""Equity strategy archetypes (Sleeve 3: swing 5-30 days, position 1-6 months).

Every strategy is small and explicit: it either returns ``None`` (no setup)
or a :class:`Signal` that carries its entry (type + level), its initial
stop, and its target. A Signal cannot be constructed with a stop on the
wrong side of the entry or a conviction outside [0, 1] -- "a recommendation
without a predefined invalidation level is an opinion, not a trade".

All inputs are point-in-time: ``bars`` are split-adjusted daily bars dated
<= the evaluation date, and every indicator uses a fixed trailing window
(adesk.signals.indicators). Levels are in the bars' price terms; the
orchestrator converts them to as-of share terms.

Archetypes:
    TrendStrategy         MA alignment (20 > 50 > 200, 50 rising) + breakout,
                          near-breakout stop-entry, or pullback-to-20 limit
    MeanReversionStrategy z-score below -1.5 inside a long-term uptrend,
                          volatility filter, target = the 20-day mean
    MomentumStrategy      relative-strength leader vs the market + a
                          confirmation trigger (10-day high on volume)
    DefensiveStrategy     flat (None) unless the symbol is a configured hedge
                          instrument and the market is in a downtrend
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from adesk.signals import indicators as ind

Direction = Literal["long", "short"]
EntryType = Literal["market_on_open", "limit", "stop"]
HORIZONS: dict[str, tuple[int, int]] = {"swing": (5, 30), "short_swing": (3, 15), "position": (30, 126)}  # trading days


@dataclass(frozen=True)
class Signal:
    strategy: str
    direction: Direction
    conviction: float                 # [0, 1]
    entry_type: EntryType
    entry: float
    stop: float
    target: float
    target_method: str                # measured_move | resistance | mean_reversion | r_multiple
    entry_reason: str
    atr: float
    horizon: str = "swing"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.conviction <= 1.0) or not math.isfinite(self.conviction):
            raise ValueError(f"conviction {self.conviction} outside [0, 1]")
        for name in ("entry", "stop", "target", "atr"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be a positive finite number, got {v}")
        sign = 1 if self.direction == "long" else -1
        if not sign * (self.entry - self.stop) > 0:
            raise ValueError(f"stop {self.stop} is not on the losing side of entry {self.entry} for a {self.direction}")
        if not sign * (self.target - self.entry) > 0:
            raise ValueError(f"target {self.target} is not on the winning side of entry {self.entry} for a {self.direction}")
        if self.horizon not in HORIZONS:
            raise ValueError(f"unknown horizon {self.horizon}")

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def reward_to_risk(self) -> float:
        return abs(self.target - self.entry) / self.risk


@dataclass
class StrategyContext:
    as_of: date
    symbol: str
    market_bars: pd.DataFrame | None = None   # market proxy, dated <= as_of
    hedge_symbols: tuple[str, ...] = ()


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0)) if math.isfinite(x) else 0.0


class BaseEquityStrategy(ABC):
    name: str = "base"
    DEFAULTS: dict[str, Any] = {"atr_period": 14, "stop_atr": 1.75, "min_bars": 250}

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.p = {**BaseEquityStrategy.DEFAULTS, **self.DEFAULTS, **(params or {})}

    @abstractmethod
    def evaluate(self, candidate: Any, bars: pd.DataFrame, context: StrategyContext) -> Signal | None:
        """Return a fully specified Signal, or None when there is no setup."""

    # shared helpers -----------------------------------------------------------------
    def _ready(self, bars: pd.DataFrame) -> bool:
        return len(bars) >= self.p["min_bars"] and bars["close"].iloc[-1] > 0

    def _atr(self, bars: pd.DataFrame) -> float:
        return ind.atr(bars, self.p["atr_period"])

    def _stop(self, entry: float, a: float, direction: Direction = "long", k: float | None = None) -> float:
        k = self.p["stop_atr"] if k is None else k
        return entry - k * a if direction == "long" else entry + k * a


class TrendStrategy(BaseEquityStrategy):
    name = "trend"
    DEFAULTS = {"breakout_lookback": 20, "near_breakout_atr": 0.5, "pullback_atr": 0.25, "stop_atr": 1.75,
                "position_stop_atr": 2.0, "fallback_target_r": 2.5, "position_spread_atr": 10.0}

    def evaluate(self, candidate, bars, context):
        if not self._ready(bars):
            return None
        p = self.p
        c, low = float(bars["close"].iloc[-1]), float(bars["low"].iloc[-1])
        s20, s50, s200 = ind.sma(bars, 20), ind.sma(bars, 50), ind.sma(bars, 200)
        s50_prev = ind.sma(bars, 50, offset=10)
        if not (c > s20 > s50 > s200 and s50 > s50_prev):
            return None
        a = self._atr(bars)
        hi, lo = ind.prior_high(bars, p["breakout_lookback"]), ind.prior_low(bars, p["breakout_lookback"])
        if c > hi:
            etype, entry, why = "market_on_open", c, f"close {c:.2f} broke the prior {p['breakout_lookback']}d high {hi:.2f}"
        elif hi - c <= p["near_breakout_atr"] * a:
            etype, entry, why = "stop", hi + 0.05 * a, f"stop-entry just above the {p['breakout_lookback']}d high {hi:.2f}"
        elif low <= s20 + p["pullback_atr"] * a and c > s50:
            etype, entry, why = "limit", s20, f"pullback to the 20d MA {s20:.2f}"
        else:
            return None
        spread_atr = (s20 - s200) / a
        slope_atr = (s50 - s50_prev) / a
        horizon = "position" if spread_atr >= p["position_spread_atr"] and slope_atr >= 1.0 else "swing"
        stop = self._stop(entry, a, k=p["position_stop_atr"] if horizon == "position" else p["stop_atr"])
        if etype == "limit":
            target, method = ind.prior_high(bars, 60), "resistance"
        else:
            target, method = entry + (hi - lo), "measured_move"
        if not target > entry:
            target, method = entry + p["fallback_target_r"] * (entry - stop), "r_multiple"
        trigger = {"market_on_open": 1.0, "stop": 0.8, "limit": 0.9}[etype]
        conviction = _clip01(0.45 * math.tanh(spread_atr / 8) + 0.35 * math.tanh(slope_atr / 1.5) + 0.2 * trigger)
        return Signal(self.name, "long", conviction, etype, entry, stop, target, method, why, a, horizon,
                      {"sma20": s20, "sma50": s50, "sma200": s200, "sma50_10d_ago": s50_prev, "prior_high": hi, "prior_low": lo,
                       "spread_atr": spread_atr, "slope_atr": slope_atr})


class MeanReversionStrategy(BaseEquityStrategy):
    name = "mean_reversion"
    DEFAULTS = {"z_entry": -1.5, "ma": 20, "max_atr_percentile": 90.0, "stop_atr": 1.5, "entry_offset_atr": 0.25}

    def evaluate(self, candidate, bars, context):
        if not self._ready(bars):
            return None
        p = self.p
        c = float(bars["close"].iloc[-1])
        z = ind.zscore(bars, p["ma"])
        s200 = ind.sma(bars, 200)
        volp = ind.atr_pct_percentile(bars)
        if not (z <= p["z_entry"] and c > s200 and volp <= p["max_atr_percentile"]):
            return None
        a = self._atr(bars)
        mean = ind.sma(bars, p["ma"])
        entry = c - p["entry_offset_atr"] * a
        stop = self._stop(entry, a)
        if not mean > entry:
            return None
        r = ind.rsi(bars)
        conviction = _clip01(0.5 * math.tanh((abs(z) - abs(p["z_entry"])) / 1.0 + 0.5) + 0.3 * _clip01((50 - r) / 30) + 0.2 * (1 - volp / 100))
        return Signal(self.name, "long", conviction, "limit", entry, stop, mean, "mean_reversion",
                      f"z-score {z:.2f} <= {p['z_entry']} above the 200d MA; limit {p['entry_offset_atr']} ATR under the close", a, "short_swing",
                      {"zscore": z, "sma20": mean, "sma200": s200, "rsi14": r, "atr_pct_percentile": volp})


class MomentumStrategy(BaseEquityStrategy):
    name = "momentum"
    DEFAULTS = {"rs_short": 63, "rs_long": 126, "confirm_lookback": 10, "volume_mult": 1.2, "stop_atr": 1.75, "target_r": 3.0}

    def evaluate(self, candidate, bars, context):
        if not self._ready(bars):
            return None
        p = self.p
        m = context.market_bars
        r_s, r_l = ind.log_return(bars, p["rs_short"]), ind.log_return(bars, p["rs_long"])
        if m is not None and len(m) > p["rs_long"]:
            m = m[m.index <= bars.index[-1]]
            rs_s, rs_l = r_s - ind.log_return(m, p["rs_short"]), r_l - ind.log_return(m, p["rs_long"])
        else:
            rs_s, rs_l = r_s, r_l
        if not (rs_s > 0 and rs_l > 0 and r_s > 0):
            return None
        a = self._atr(bars)
        c, h = float(bars["close"].iloc[-1]), float(bars["high"].iloc[-1])
        hi = ind.prior_high(bars, p["confirm_lookback"])
        vol_ok = float(bars["volume"].iloc[-1]) >= p["volume_mult"] * ind.avg_volume(bars, 20)
        if c > hi and vol_ok:
            etype, entry, why = "market_on_open", c, f"new {p['confirm_lookback']}d closing high on {p['volume_mult']}x volume"
        elif c > hi or h > hi:
            etype, entry, why = "stop", h + 0.05 * a, "awaiting confirmation: stop-entry above today's high"
        else:
            return None
        stop = self._stop(entry, a)
        target, method = entry + p["target_r"] * (entry - stop), "r_multiple"
        res = ind.prior_high(bars, 200)
        if res > target:
            target, method = res, "resistance"
        horizon = "position" if rs_l > 0.25 else "swing"
        conviction = _clip01(0.4 * math.tanh(rs_s * 6) + 0.3 * math.tanh(rs_l * 3) + (0.3 if vol_ok else 0.15))
        return Signal(self.name, "long", conviction, etype, entry, stop, target, method, why, a, horizon,
                      {"rs_short": rs_s, "rs_long": rs_l, "ret_short": r_s, "confirm_high": hi, "volume_confirmed": vol_ok})


class DefensiveStrategy(BaseEquityStrategy):
    """Crash regimes: the correct output is usually nothing.

    Returns None for every symbol except configured hedge instruments
    (e.g. an inverse index ETF, held long), and only while the market proxy
    is below its 50-day mean.
    """

    name = "defensive"
    DEFAULTS = {"stop_atr": 1.5, "target_r": 2.0, "min_bars": 60}

    def evaluate(self, candidate, bars, context):
        if context.symbol not in context.hedge_symbols or not self._ready(bars):
            return None
        m = context.market_bars
        if m is None or len(m) < 50 or not float(m["close"].iloc[-1]) < ind.sma(m, 50):
            return None
        a = self._atr(bars)
        entry = float(bars["close"].iloc[-1])
        stop = self._stop(entry, a)
        return Signal(self.name, "long", 0.5, "market_on_open", entry, stop, entry + self.p["target_r"] * (entry - stop), "r_multiple",
                      "hedge: market proxy below its 50d mean", a, "short_swing", {"market_vs_sma50": float(m["close"].iloc[-1]) / ind.sma(m, 50) - 1})


STRATEGIES: dict[str, type[BaseEquityStrategy]] = {
    s.name: s for s in (TrendStrategy, MeanReversionStrategy, MomentumStrategy, DefensiveStrategy)
}
