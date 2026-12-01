"""Point-in-time factor library.

Rules every factor obeys (tested in tests/universe):

1. A factor is a pure function of the LAST ``lookback`` bars dated <= t (plus,
   where needed, the market/sector proxy and the IV series over the same
   dates). It never sees bar t+1, and because it only uses a fixed trailing
   window, its value does not depend on how much older history was fetched.
2. Every factor is SCALE-INVARIANT (ratios, returns, z-scores, ranks).
   Split adjustment rescales all history before a later split; a
   scale-invariant factor is unaffected, so re-adjustment cannot leak a
   future split into a past value.
3. Orientation: a higher raw value means "more of" what the name says
   (``oversold_z`` higher = more oversold, ``low_vol`` higher = calmer).
4. :func:`rank_factors` turns raw values into cross-sectional percentile
   ranks (0..100) within the universe on that date, so factors are
   comparable and combinable. Missing values stay NaN (handled by the
   screener as neutral, with a coverage requirement).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from adesk.greeks.chain import iv_percentile, iv_rank


@dataclass
class FactorInputs:
    bars: pd.DataFrame                         # split-adjusted daily OHLCV, dated <= t
    market: pd.DataFrame | None = None         # market proxy bars (e.g. SPY), dated <= t
    sector: pd.DataFrame | None = None         # sector ETF bars, dated <= t
    iv: pd.Series | None = None                # 30d constant-maturity ATM IV history, dated <= t


@dataclass(frozen=True)
class Factor:
    name: str
    group: str
    lookback: int                              # bars required
    fn: Callable[[FactorInputs], float]
    description: str


def _lr(c: pd.Series) -> pd.Series:
    return np.log(c).diff()


def _tail(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.iloc[-n:]


# -- trend ---------------------------------------------------------------------------
def ma_alignment(x: FactorInputs) -> float:
    c = _tail(x.bars, 200)["close"]
    s20, s50, s200 = c.iloc[-20:].mean(), c.iloc[-50:].mean(), c.mean()
    vol = _lr(c.iloc[-61:]).std()
    if not vol > 0:
        return math.nan
    return float(np.mean([math.log(c.iloc[-1] / s20), math.log(s20 / s50), math.log(s50 / s200)]) / vol)


def adx_trend(x: FactorInputs, n: int = 14, window: int = 150) -> float:
    b = _tail(x.bars, window)
    h, l, c = b["high"].to_numpy(), b["low"].to_numpy(), b["close"].to_numpy()
    up, dn = h[1:] - h[:-1], l[:-1] - l[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])
    a = 1.0 / n
    def wilder(v):
        out = np.empty_like(v); out[0] = v[0]
        for i in range(1, len(v)):
            out[i] = out[i - 1] + a * (v[i] - out[i - 1])
        return out
    atr, p, m = wilder(tr), wilder(pdm), wilder(mdm)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi, mdi = 100 * p / atr, 100 * m / atr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    adx = wilder(np.nan_to_num(dx))[-1]
    return float(adx if pdi[-1] >= mdi[-1] else -adx)


# -- momentum ------------------------------------------------------------------------
def momentum(x: FactorInputs) -> float:
    """Mean of risk-adjusted returns over 63, 126 and 252-skip-21 days."""
    c = _tail(x.bars, 253)["close"]
    r = _lr(c).dropna()
    out = []
    for start, end in ((-63, None), (-126, None), (-252, -21)):
        seg = r.iloc[start:end]
        sd = seg.std()
        if sd > 0:
            out.append(seg.sum() / (sd * math.sqrt(len(seg))))
    return float(np.mean(out)) if out else math.nan


# -- mean reversion --------------------------------------------------------------------
def oversold_z(x: FactorInputs) -> float:
    c = _tail(x.bars, 20)["close"]
    sd = c.std()
    return float(-(c.iloc[-1] - c.mean()) / sd) if sd > 0 else math.nan


def oversold_rsi(x: FactorInputs, n: int = 14, window: int = 100) -> float:
    d = _tail(x.bars, window)["close"].diff().dropna().to_numpy()
    gain, loss = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    g, l = gain[:n].mean(), loss[:n].mean()
    for i in range(n, len(d)):
        g = (g * (n - 1) + gain[i]) / n
        l = (l * (n - 1) + loss[i]) / n
    rsi = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    return float(100 - rsi)


# -- volatility / quality --------------------------------------------------------------
def realized_vol_20(bars: pd.DataFrame) -> float:
    return float(_lr(_tail(bars, 21)["close"]).std() * math.sqrt(252))


def low_vol(x: FactorInputs) -> float:
    return -realized_vol_20(x.bars)


def atr_percentile(x: FactorInputs) -> float:
    """Where today's 14d ATR% sits within its own trailing 252-day history (0..100)."""
    b = _tail(x.bars, 267)
    tr = pd.concat([b["high"] - b["low"], (b["high"] - b["close"].shift()).abs(), (b["low"] - b["close"].shift()).abs()], axis=1).max(axis=1)
    atrp = (tr.rolling(14).mean() / b["close"]).dropna().iloc[-252:]
    return float((atrp.iloc[:-1] < atrp.iloc[-1]).mean() * 100) if len(atrp) > 1 else math.nan


def drawdown_resilience(x: FactorInputs) -> float:
    c = _tail(x.bars, 252)["close"]
    return float((c / c.cummax() - 1).min())


# -- relative strength -------------------------------------------------------------------
def _rel_return(a: pd.DataFrame, b: pd.DataFrame | None, n: int = 63) -> float:
    if b is None or b.empty:
        return math.nan
    j = a[["close"]].join(b[["close"]], how="inner", lsuffix="_a", rsuffix="_b").iloc[-(n + 1):]
    if len(j) < n + 1:
        return math.nan
    return float(math.log(j["close_a"].iloc[-1] / j["close_a"].iloc[0]) - math.log(j["close_b"].iloc[-1] / j["close_b"].iloc[0]))


def rs_market(x: FactorInputs) -> float:
    return _rel_return(x.bars, x.market)


def rs_sector(x: FactorInputs) -> float:
    return _rel_return(x.bars, x.sector)


# -- volume / flow -------------------------------------------------------------------------
def rel_volume(x: FactorInputs) -> float:
    v = _tail(x.bars, 55)["volume"]
    base = v.iloc[:-5].mean()
    return float(v.iloc[-5:].mean() / base) if base > 0 else math.nan


def obv_slope(x: FactorInputs) -> float:
    b = _tail(x.bars, 21)
    sign = np.sign(b["close"].diff().fillna(0.0).to_numpy())
    obv = np.cumsum(sign * b["volume"].to_numpy())
    slope = np.polyfit(np.arange(len(obv)), obv, 1)[0]
    mv = b["volume"].mean()
    return float(slope / mv) if mv > 0 else math.nan


# -- options -----------------------------------------------------------------------------
IV_WINDOW = 252
IV_MIN_PERIODS = 126


def iv_rank_factor(x: FactorInputs) -> float:
    if x.iv is None or x.iv.dropna().empty:
        return math.nan
    return iv_rank(x.iv.dropna(), IV_WINDOW, IV_MIN_PERIODS)


def iv_percentile_factor(x: FactorInputs) -> float:
    if x.iv is None or x.iv.dropna().empty:
        return math.nan
    return iv_percentile(x.iv.dropna(), IV_WINDOW, IV_MIN_PERIODS)


def iv_rv_spread(x: FactorInputs) -> float:
    """Implied minus realized vol (vol points): the premium-selling edge indicator."""
    if x.iv is None or x.iv.dropna().empty:
        return math.nan
    last_bar = x.bars.index[-1]
    iv = x.iv.dropna()
    iv = iv[iv.index <= last_bar]
    if iv.empty or (last_bar - iv.index[-1]).days > 5:
        return math.nan
    return float(iv.iloc[-1] - realized_vol_20(x.bars))


FACTORS: dict[str, Factor] = {f.name: f for f in (
    Factor("ma_alignment", "trend", 200, ma_alignment, "vol-normalized alignment of price>SMA20>SMA50>SMA200"),
    Factor("adx_trend", "trend", 150, adx_trend, "Wilder ADX(14), signed by +DI vs -DI"),
    Factor("momentum", "momentum", 253, momentum, "risk-adjusted 3m, 6m and 12-1m returns"),
    Factor("oversold_z", "mean_reversion", 20, oversold_z, "minus z-score of price to its 20d mean"),
    Factor("oversold_rsi", "mean_reversion", 100, oversold_rsi, "100 - RSI(14)"),
    Factor("low_vol", "volatility", 21, low_vol, "minus 20d realized vol"),
    Factor("atr_percentile", "volatility", 267, atr_percentile, "ATR% percentile vs own trailing year"),
    Factor("drawdown_resilience", "quality", 252, drawdown_resilience, "minus max drawdown over 1y"),
    Factor("rs_market", "relative_strength", 64, rs_market, "63d log return minus market proxy"),
    Factor("rs_sector", "relative_strength", 64, rs_sector, "63d log return minus sector ETF"),
    Factor("rel_volume", "flow", 55, rel_volume, "5d / prior 50d average volume"),
    Factor("obv_slope", "flow", 21, obv_slope, "20d OBV slope / average volume"),
    Factor("iv_rank", "options", 1, iv_rank_factor, "IV rank of 30d ATM IV over trailing year"),
    Factor("iv_percentile", "options", 1, iv_percentile_factor, "IV percentile over trailing year"),
    Factor("iv_rv_spread", "options", 21, iv_rv_spread, "30d IV minus 20d realized vol"),
)}


def compute_raw(inputs: Mapping[str, FactorInputs], factors: list[str] | None = None) -> pd.DataFrame:
    """Raw factor values: rows = symbols, columns = factors. Insufficient history -> NaN."""
    names = factors or list(FACTORS)
    rows = {}
    for sym, x in inputs.items():
        vals = {}
        for n in names:
            f = FACTORS[n]
            if len(x.bars) < f.lookback:
                vals[n] = math.nan
                continue
            try:
                v = f.fn(x)
            except (ValueError, ZeroDivisionError, IndexError):
                v = math.nan
            vals[n] = v if v is not None and np.isfinite(v) else math.nan
        rows[sym] = vals
    return pd.DataFrame.from_dict(rows, orient="index", columns=names)


def rank_factors(raw: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank in (0, 100): (rank - 0.5) / n * 100, ties averaged.

    A single valid name ranks 50; NaN stays NaN.
    """
    n = raw.notna().sum()
    r = raw.rank(method="average")
    return (r - 0.5).div(n.replace(0, np.nan)) * 100.0


def slice_to(df: pd.DataFrame | None, as_of: date) -> pd.DataFrame | None:
    if df is None:
        return None
    return df[df.index.date <= as_of]
