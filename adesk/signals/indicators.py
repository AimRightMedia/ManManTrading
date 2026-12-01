"""Past-only indicators on FIXED trailing windows.

Every function takes bars dated <= t and uses only the last ``window`` rows,
so its value at t is identical whether the series stops at t, runs to today,
or starts years earlier. Recursive indicators (Wilder ATR) are seeded at the
start of their fixed window for the same reason.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def true_range(bars: pd.DataFrame) -> pd.Series:
    prev = bars["close"].shift()
    return pd.concat([bars["high"] - bars["low"], (bars["high"] - prev).abs(), (bars["low"] - prev).abs()], axis=1).max(axis=1)


def atr(bars: pd.DataFrame, period: int = 14, window: int = 120) -> float:
    """Wilder ATR at the last bar, seeded with an SMA at the start of a fixed window."""
    b = bars.iloc[-(window + 1):]
    tr = true_range(b).iloc[1:].to_numpy()
    if len(tr) < period:
        return math.nan
    a = tr[:period].mean()
    for x in tr[period:]:
        a += (x - a) / period
    return float(a)


def sma(bars: pd.DataFrame, n: int, col: str = "close", offset: int = 0) -> float:
    """Simple moving average of the n bars ending ``offset`` bars before the last."""
    s = bars[col].iloc[: len(bars) - offset] if offset else bars[col]
    return float(s.iloc[-n:].mean()) if len(s) >= n else math.nan


def prior_high(bars: pd.DataFrame, n: int) -> float:
    # NaN unless n prior bars exist (never a partial window)
    """Highest high of the n bars BEFORE the last bar (excludes today: a trigger level known at the open)."""
    return float(bars["high"].iloc[-(n + 1):-1].max()) if len(bars) > n else math.nan


def prior_low(bars: pd.DataFrame, n: int) -> float:
    return float(bars["low"].iloc[-(n + 1):-1].min()) if len(bars) > n else math.nan


def zscore(bars: pd.DataFrame, n: int = 20) -> float:
    c = bars["close"].iloc[-n:]
    sd = c.std()
    return float((c.iloc[-1] - c.mean()) / sd) if sd > 0 else math.nan


def rsi(bars: pd.DataFrame, n: int = 14, window: int = 100) -> float:
    d = bars["close"].iloc[-window:].diff().dropna().to_numpy()
    if len(d) < n:
        return math.nan
    gain, loss = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    g, l = gain[:n].mean(), loss[:n].mean()
    for i in range(n, len(d)):
        g, l = (g * (n - 1) + gain[i]) / n, (l * (n - 1) + loss[i]) / n
    return 100.0 if l == 0 else float(100 - 100 / (1 + g / l))


def log_return(bars: pd.DataFrame, n: int) -> float:
    c = bars["close"]
    return float(math.log(c.iloc[-1] / c.iloc[-(n + 1)])) if len(c) > n else math.nan


def realized_vol(bars: pd.DataFrame, n: int = 20) -> float:
    return float(np.log(bars["close"].iloc[-(n + 1):]).diff().std() * math.sqrt(252))


def atr_pct_percentile(bars: pd.DataFrame, period: int = 14, lookback: int = 200) -> float:
    """Today's ATR% vs its own trailing ``lookback`` days (0..100); SMA-ATR on a fixed window.

    Requires the FULL window (NaN otherwise) so the value never depends on how
    much history happened to be supplied.
    """
    if len(bars) < lookback + period + 1:
        return math.nan
    b = bars.iloc[-(lookback + period + 1):]
    atrp = (true_range(b).rolling(period).mean() / b["close"]).dropna().iloc[-lookback:]
    return float((atrp.iloc[:-1] < atrp.iloc[-1]).mean() * 100) if len(atrp) > 1 else math.nan


def avg_volume(bars: pd.DataFrame, n: int = 20, offset: int = 1) -> float:
    """Average volume of the n bars before the last ``offset`` bars (default excludes today)."""
    v = bars["volume"].iloc[: len(bars) - offset] if offset else bars["volume"]
    return float(v.iloc[-n:].mean()) if len(v) >= n else math.nan
