"""Synthetic regime-switching market with KNOWN regimes (offline test data only).

Five persistent regimes with distinct drift/vol, Markov switching, OHLCV
with regime-dependent ranges and volume. Stamped at NYSE session closes.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal

REGIMES = ("crash", "bear", "range", "bull", "euphoria")
#                 daily drift, daily vol, mean duration (bars)
PARAMS = {"crash": (-0.0045, 0.028, 25), "bear": (-0.0012, 0.016, 50), "range": (0.0000, 0.008, 60),
          "bull": (0.0008, 0.009, 90), "euphoria": (0.0022, 0.012, 35)}
# allowed next regimes (crash mostly comes from bear/euphoria; recovery goes to range/bull)
NEXT = {"crash": ["bear", "range"], "bear": ["crash", "range", "bull"], "range": ["bear", "bull"],
        "bull": ["range", "euphoria", "bear"], "euphoria": ["crash", "bear", "bull"]}


def simulate(start: date = date(2017, 1, 3), end: date = date(2026, 11, 25), seed: int = 21) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    days = mcal.trading_days(start, end)
    sched = mcal.schedule(start, end)
    idx = pd.DatetimeIndex(sched["market_close"]).tz_convert(mcal.MARKET_TZ)
    regimes, cur, left = [], "bull", 0
    for _ in days:
        if left <= 0:
            cur = rng.choice(NEXT[cur]) if regimes else "bull"
            left = max(3, int(rng.exponential(PARAMS[cur][2])))
        regimes.append(cur)
        left -= 1
    mu = np.array([PARAMS[r][0] for r in regimes])
    sig = np.array([PARAMS[r][1] for r in regimes])
    r = rng.normal(mu, sig)
    close = 250.0 * np.exp(np.cumsum(r))
    open_ = close * np.exp(-r * rng.uniform(0.2, 0.6, len(r)))
    span = sig * rng.uniform(0.8, 1.6, len(r))
    high = np.maximum(open_, close) * (1 + span / 2)
    low = np.minimum(open_, close) * (1 - span / 2)
    volume = 8e7 * (sig / 0.009) ** 1.2 * rng.lognormal(0, 0.2, len(r))
    bars = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx.rename("timestamp"))
    return bars, pd.Series(regimes, index=bars.index, name="true_regime")
