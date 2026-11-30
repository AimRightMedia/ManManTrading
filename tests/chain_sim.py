"""Synthetic SPY-like option chain with a known equity-style skew (offline tests only).

True IV(k, T) = atm(T) * (1 - 1.1 k + 3.5 k^2), k = ln(K/F)  (put skew + smile), floored at 6%.
Quotes are the BSM value at the true IV, +- a half-spread of max(1 cent, 1.5% of value)
rounded to cents, with a few broken quotes mixed in (stale/crossed/zero bid).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.greeks.black_scholes import bs_price
from adesk.greeks.chain import year_fraction

S0, R, Q = 600.0, 0.043, 0.013
AS_OF = date(2026, 11, 20)
VALUATION = datetime.combine(AS_OF, time(15, 45), mcal.MARKET_TZ)


def true_iv(K, F, T):
    k = np.log(K / F)
    atm = 0.14 + 0.03 * np.sqrt(T)
    return np.maximum(atm * (1 - 1.1 * k + 3.5 * k * k), 0.06)


def make_chain(expirations=None, strikes=None, seed: int = 0, broken: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    expirations = expirations or mcal.monthly_expirations(AS_OF + timedelta(days=3), AS_OF + timedelta(days=120)) + [AS_OF + timedelta(days=7)]
    strikes = strikes if strikes is not None else np.arange(420.0, 761.0, 5.0)
    rows = []
    for e in sorted(set(expirations)):
        T = year_fraction(VALUATION, e)
        F = S0 * np.exp((R - Q) * T)
        for K in strikes:
            sig = float(true_iv(K, F, T))
            for right in ("call", "put"):
                v = bs_price(S0, K, T, R, Q, sig, right)
                half = max(0.01, 0.015 * v)
                bid, ask = max(round(v - half, 2), 0.0), round(v + half + 0.004, 2)
                rows.append({"underlying": "SPY", "as_of": AS_OF, "expiration": e, "dte": (e - AS_OF).days, "strike": float(K), "right": right,
                             "symbol": f"SPY {e:%y%m%d}{right[0].upper()}{K:g}", "bid": bid, "ask": ask,
                             "open_interest": float(rng.integers(50, 20000)), "volume": float(rng.integers(0, 5000)),
                             "true_iv": sig, "underlying_price": S0})
    df = pd.DataFrame(rows)
    if broken:
        i = df.index[(df["dte"] > 20) & (df["strike"] == 600.0) & (df["right"] == "call")][0]
        df.loc[i, ["bid", "ask"]] = [0.10, 0.20]                       # stale: below intrinsic? (ATM call worth ~$15)
        j = df.index[(df["strike"] == 700.0) & (df["right"] == "put")][0]
        df.loc[j, ["bid", "ask"]] = [130.0, 129.0]                     # crossed
    two = (df["bid"] > 0) & (df["ask"] >= df["bid"])
    df["mid"] = ((df["bid"] + df["ask"]) / 2).where(two)
    df["spread_pct_of_mid"] = ((df["ask"] - df["bid"]) / df["mid"] * 100).where(two)
    df["tradeable"] = two & (df["spread_pct_of_mid"] <= 10.0) & (df["open_interest"] >= 500)
    df["untradeable_reason"] = np.where(df["tradeable"], "", "liquidity")
    return df
