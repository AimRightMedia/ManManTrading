"""Synthetic SPY-like chain with weeklies, a put skew and realistic liquidity (offline tests only)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.greeks.black_scholes import bs_price
from adesk.greeks.chain import enrich_chain, year_fraction

S0, R, Q = 600.0, 0.043, 0.013
AS_OF = date(2026, 11, 20)
VALUATION = datetime.combine(AS_OF, time(15, 45), mcal.MARKET_TZ)


def surface_iv(K, F, T, level=0.15):
    k = np.log(K / F)
    atm = level + 0.03 * np.sqrt(T)
    return np.maximum(atm * (1 - 1.2 * k + 3.0 * k * k), 0.06)


def fridays(start: date, end: date) -> list[date]:
    d = start + timedelta(days=(4 - start.weekday()) % 7)
    out = []
    while d <= end:
        while not mcal.is_trading_day(d):
            d -= timedelta(days=1)
        out.append(d)
        d = d + timedelta(days=7 + (4 - d.weekday()) % 7 if d.weekday() != 4 else 7)
    return sorted(set(out))


def make_chain(spot: float = S0, as_of: date = AS_OF, level: float = 0.15, underlying: str = "SPY",
               max_dte: int = 125, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    val = datetime.combine(as_of, time(15, 45), mcal.MARKET_TZ)
    exps = fridays(as_of + timedelta(days=1), as_of + timedelta(days=max_dte))
    near = np.arange(round(spot * 0.92), round(spot * 1.08) + 1, 1.0)
    far = np.arange(round(spot * 0.70 / 5) * 5, round(spot * 1.30 / 5) * 5 + 1, 5.0)
    strikes = np.unique(np.concatenate([near, far]))
    rows = []
    for e in exps:
        T = year_fraction(val, e)
        F = spot * np.exp((R - Q) * T)
        sig = surface_iv(strikes, F, T, level)
        for right in ("call", "put"):
            v = bs_price(spot, strikes, T, R, Q, sig, right)
            mny = np.abs(np.log(strikes / spot))
            half = np.maximum(0.01, v * (0.01 + 0.15 * mny)) + 0.005
            bid, ask = np.round(np.maximum(v - half, 0), 2), np.round(v + half, 2)
            oi = np.round(20000 * np.exp(-((mny / 0.08) ** 2)) + rng.integers(0, 300, len(strikes)))
            for K, b, a, o in zip(strikes, bid, ask, oi):
                rows.append({"underlying": underlying, "expiration": e, "dte": (e - as_of).days, "strike": float(K), "right": right,
                             "symbol": f"{underlying} {e:%y%m%d}{right[0].upper()}{K:g}", "bid": b, "ask": a,
                             "open_interest": float(o), "volume": float(o) / 10, "underlying_price": spot})
    df = pd.DataFrame(rows)
    two = (df["bid"] > 0) & (df["ask"] >= df["bid"])
    df["mid"] = ((df["bid"] + df["ask"]) / 2).where(two)
    df["spread_pct_of_mid"] = ((df["ask"] - df["bid"]) / df["mid"] * 100).where(two)
    df["tradeable"] = two & (df["spread_pct_of_mid"] <= 10.0) & (df["open_interest"] >= 500)
    df["untradeable_reason"] = np.where(df["tradeable"], "", "liquidity")
    df["as_of"] = as_of
    return df


def enriched(spot: float = S0, as_of: date = AS_OF, level: float = 0.15, **kw) -> pd.DataFrame:
    val = datetime.combine(as_of, time(15, 45), mcal.MARKET_TZ)
    return enrich_chain(make_chain(spot, as_of, level, **kw), spot, R, Q, valuation_time=val)
