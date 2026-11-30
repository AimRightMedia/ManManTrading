"""Look-ahead-safe regime features from daily OHLCV.

Every feature at bar t is a function of bars <= t only: trailing rolling
windows with ``min_periods == window`` (no partial-window values), no
centered windows, no backward fills, no full-series statistics. Rows inside
the warm-up are NaN and are dropped by the caller. Standardization is a
separate step (:class:`Standardizer`) fitted on the TRAINING window only.

Features (names are what settings.yaml ``regime.features`` refers to):

    ret_5, ret_21, ret_63   trailing log returns (momentum at 3 horizons)
    rv_21                   21-day realized vol of daily log returns, annualized
    trend_50_200            log(SMA50 / SMA200): trend
    drawdown_252            close / trailing 252-day max close - 1
    range_21                mean (high - low) / close over 21 days
    volume_z_63             log(volume / trailing 63-day mean volume)
    vol_of_vol_63           coefficient of variation of rv_21 over 63 days
    vix_term   (OPTIONAL)   log(VIX / VIX3M); > 0 = inverted term structure.
                            Only computed when VIX and VIX3M series are
                            supplied; the engine runs fine without it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_FEATURES: tuple[str, ...] = (
    "ret_5", "ret_21", "ret_63", "rv_21", "trend_50_200",
    "drawdown_252", "range_21", "volume_z_63", "vol_of_vol_63",
)
OPTIONAL_FEATURES: tuple[str, ...] = ("vix_term",)

#: Bars of history each feature needs before its first valid value.
WARMUP: dict[str, int] = {
    "ret_5": 5, "ret_21": 21, "ret_63": 63, "rv_21": 22, "trend_50_200": 200,
    "drawdown_252": 252, "range_21": 21, "volume_z_63": 63, "vol_of_vol_63": 22 + 63, "vix_term": 1,
}


def warmup_bars(features: tuple[str, ...] | list[str] = DEFAULT_FEATURES) -> int:
    return max(WARMUP[f] for f in features)


def daily_log_returns(bars: pd.DataFrame) -> pd.Series:
    return np.log(bars["close"]).diff().rename("ret_1")


def compute_features(
    bars: pd.DataFrame,
    features: tuple[str, ...] | list[str] = DEFAULT_FEATURES,
    vix: pd.Series | None = None,
    vix3m: pd.Series | None = None,
) -> pd.DataFrame:
    """Raw (unstandardized) feature matrix aligned to ``bars.index``."""
    unknown = set(features) - set(WARMUP)
    if unknown:
        raise ValueError(f"unknown regime features: {sorted(unknown)}")
    c, h, l, v = (bars[k].astype(float) for k in ("close", "high", "low", "volume"))
    r = np.log(c).diff()
    out: dict[str, pd.Series] = {}

    def roll(s: pd.Series, w: int):
        return s.rolling(w, min_periods=w)

    rv21 = roll(r, 21).std() * np.sqrt(252)
    for f in features:
        if f.startswith("ret_"):
            n = int(f.split("_")[1])
            out[f] = np.log(c / c.shift(n))
        elif f == "rv_21":
            out[f] = rv21
        elif f == "trend_50_200":
            out[f] = np.log(roll(c, 50).mean() / roll(c, 200).mean())
        elif f == "drawdown_252":
            out[f] = c / roll(c, 252).max() - 1.0
        elif f == "range_21":
            out[f] = roll((h - l) / c, 21).mean()
        elif f == "volume_z_63":
            out[f] = np.log(v.replace(0, np.nan) / roll(v, 63).mean())
        elif f == "vol_of_vol_63":
            out[f] = roll(rv21, 63).std() / roll(rv21, 63).mean()
        elif f == "vix_term":
            if vix is None or vix3m is None:
                raise ValueError("vix_term requires both vix and vix3m series (it is optional: drop it from regime.features)")
            out[f] = _align_past(np.log(vix / vix3m), bars.index)
    return pd.DataFrame(out, index=bars.index)[list(features)]


def _align_past(series: pd.Series, index: pd.DatetimeIndex, max_stale_days: int = 3) -> pd.Series:
    """Align an external daily series to ``index`` using only values at or before each bar."""
    s = series.copy()
    s.index = pd.DatetimeIndex(s.index)
    if s.index.tz is None and index.tz is not None:
        s.index = s.index.tz_localize(index.tz)
    s = s.sort_index()
    left = pd.DataFrame({"t": index}).sort_values("t")
    right = pd.DataFrame({"t": s.index, "v": s.to_numpy()})
    merged = pd.merge_asof(left, right.rename(columns={"t": "src_t"}).assign(t=right["t"]), on="t", direction="backward")
    stale = (merged["t"] - merged["src_t"]) > pd.Timedelta(days=max_stale_days)
    merged.loc[stale, "v"] = np.nan
    return pd.Series(merged["v"].to_numpy(), index=index)


@dataclass(frozen=True)
class Standardizer:
    """z-score using statistics from the training window ONLY."""

    mean: pd.Series
    std: pd.Series

    @classmethod
    def fit(cls, train: pd.DataFrame) -> Standardizer:
        if train.isna().any().any():
            raise ValueError("training features contain NaN; drop the warm-up first")
        std = train.std(ddof=0).replace(0.0, 1.0)
        return cls(train.mean(), std)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return (frame[self.mean.index] - self.mean) / self.std
