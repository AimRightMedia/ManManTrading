"""Chain enrichment (T, mid, IV, Greeks, prob ITM), smile, ATM IV and IV rank.

Time convention (used everywhere in adesk)
------------------------------------------
T = calendar ACT/365 from the VALUATION TIMESTAMP to the option's
expiration at 16:00 America/New_York (PM settlement for equity/ETF
options), in seconds / (365 * 86400). Calendar time matches how r and q are
quoted and how the industry quotes IV (e.g. VIX), so weekend decay is part
of theta. Intraday precision matters near expiry: at 15:45 on expiration day
T is 15 minutes, not 0 or 1 day. Valuation time defaults to now (live) or the
quote snapshot time of the chain's ``as_of`` session (historical), so T is
consistent with when the bid/ask was observed. AM-settled index options
(e.g. SPX monthlies) would need a 09:30 expiry; they are not in scope.
"""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.greeks.black_scholes import bs_greeks_array, implied_vol_array
from adesk.greeks.probability import prob_itm
from adesk.greeks.rates import RateSource

MARKET_TZ = mcal.MARKET_TZ
EXPIRY_TIME = time(16, 0)
SECONDS_PER_YEAR = 365.0 * 86400.0
GREEK_COLUMNS = ("delta", "gamma", "theta", "vega", "rho")


def year_fraction(valuation: datetime, expiration: date, expiry_time: time = EXPIRY_TIME) -> float:
    """ACT/365 calendar years from ``valuation`` (tz-aware) to expiration close. Floored at 0."""
    if valuation.tzinfo is None:
        raise ValueError("valuation time must be timezone-aware")
    expiry = datetime.combine(expiration, expiry_time, MARKET_TZ)
    return max((expiry - valuation).total_seconds(), 0.0) / SECONDS_PER_YEAR


def _valuation_time(chain: pd.DataFrame, valuation_time: datetime | None) -> datetime:
    if valuation_time is not None:
        return valuation_time
    if "as_of" in chain.columns and chain["as_of"].notna().any():
        return mcal.snapshot_time(pd.Timestamp(chain["as_of"].dropna().iloc[0]).date())
    return datetime.now(MARKET_TZ)


def enrich_chain(
    chain: pd.DataFrame,
    underlying_price: float,
    r: float | RateSource,
    q: float,
    valuation_time: datetime | None = None,
) -> pd.DataFrame:
    """Add T, mid, iv (+ status), Greeks and prob_itm to every row.

    Rows whose IV cannot be solved keep NaN Greeks, get ``iv_ok = False`` and
    an ``iv_reason``, and are marked NOT tradeable (a strike without a
    trustworthy IV/delta must never be selected downstream).
    """
    df = chain.copy()
    if df.empty:
        return df
    val = _valuation_time(df, valuation_time)
    exp = pd.to_datetime(df["expiration"]).dt.date
    df["T"] = [year_fraction(val, e) for e in exp]
    if "mid" not in df.columns or df["mid"].isna().all():
        two = (df["bid"] > 0) & (df["ask"] >= df["bid"])
        df["mid"] = ((df["bid"] + df["ask"]) / 2).where(two)
    df["r"] = [r.rate(t) for t in df["T"]] if hasattr(r, "rate") else float(r)
    df["q"] = float(q)
    S = float(underlying_price)
    df["underlying_price"] = S

    right = df["right"].astype(str).to_numpy(dtype=object)
    iv, reason, _ = implied_vol_array(df["mid"].to_numpy(float), S, df["strike"].to_numpy(float), df["T"].to_numpy(float), df["r"].to_numpy(float), df["q"].to_numpy(float), right)
    df["iv"] = iv
    df["iv_ok"] = reason == "ok"
    df["iv_reason"] = reason
    ok = df["iv_ok"].to_numpy()
    sig = np.where(ok, iv, 0.2)
    g = bs_greeks_array(S, df["strike"].to_numpy(float), df["T"].to_numpy(float), df["r"].to_numpy(float), df["q"].to_numpy(float), sig, right)
    for k in GREEK_COLUMNS:
        df[k] = np.where(ok, g[k], np.nan)
    pitm = prob_itm(S, df["strike"].to_numpy(float), df["T"].to_numpy(float), df["r"].to_numpy(float), df["q"].to_numpy(float), sig, right)
    df["prob_itm"] = np.where(ok, pitm, np.nan)

    if "tradeable" in df.columns:
        prev_reason = df.get("untradeable_reason", pd.Series("", index=df.index)).fillna("")
        failed = ~df["iv_ok"]
        df["untradeable_reason"] = np.where(failed, np.where(prev_reason == "", "iv_" + df["iv_reason"], prev_reason + ",iv_" + df["iv_reason"]), prev_reason)
        df["tradeable"] = df["tradeable"].astype(bool) & df["iv_ok"]
    else:
        df["tradeable"] = df["iv_ok"]
        df["untradeable_reason"] = np.where(df["iv_ok"], "", "iv_" + df["iv_reason"])
    df.attrs["valuation_time"] = val.isoformat()
    df.attrs["time_convention"] = "ACT/365 calendar, expiry 16:00 ET"
    return df


def otm_smile(enriched: pd.DataFrame) -> pd.DataFrame:
    """One IV per (expiration, strike): puts below the forward, calls at/above it.

    OTM options carry the least early-exercise premium, so their BSM IV is
    the cleanest read of the smile.
    """
    df = enriched[enriched["iv_ok"]].copy()
    if df.empty:
        return pd.DataFrame(columns=["expiration", "strike", "iv", "forward", "moneyness"])
    df["forward"] = df["underlying_price"] * np.exp((df["r"] - df["q"]) * df["T"])
    otm = ((df["right"] == "put") & (df["strike"] < df["forward"])) | ((df["right"] == "call") & (df["strike"] >= df["forward"]))
    out = df[otm][["expiration", "strike", "iv", "forward", "T"]].sort_values(["expiration", "strike"]).reset_index(drop=True)
    out["moneyness"] = np.log(out["strike"] / out["forward"])
    return out


def atm_iv(enriched: pd.DataFrame) -> pd.DataFrame:
    """ATM IV per expiration: OTM smile linearly interpolated at the forward."""
    rows = []
    for exp, g in otm_smile(enriched).groupby("expiration"):
        f = float(g["forward"].iloc[0])
        k, v = g["strike"].to_numpy(), g["iv"].to_numpy()
        if len(k) == 0 or f < k.min() or f > k.max():
            continue
        rows.append({"expiration": exp, "T": float(g["T"].iloc[0]), "forward": f, "atm_iv": float(np.interp(f, k, v))})
    return pd.DataFrame(rows, columns=["expiration", "T", "forward", "atm_iv"])


def constant_maturity_iv(atm: pd.DataFrame, target_days: float = 30.0) -> float:
    """IV at a constant maturity via linear interpolation in TOTAL VARIANCE (VIX-style)."""
    a = atm.dropna().sort_values("T")
    if a.empty:
        return float("nan")
    t = target_days / 365.0
    T, w = a["T"].to_numpy(), (a["atm_iv"] ** 2 * a["T"]).to_numpy()
    if t <= T[0]:
        return float(a["atm_iv"].iloc[0])
    if t >= T[-1]:
        return float(a["atm_iv"].iloc[-1])
    return float(np.sqrt(np.interp(t, T, w) / t))


# --------------------------------------------------------------------------
# IV rank / percentile (strictly trailing)
# --------------------------------------------------------------------------
def iv_rank(series: pd.Series, window: int = 252, min_periods: int | None = None) -> float:
    """IV rank of the LAST observation: (cur - min) / (max - min) * 100 over the
    trailing ``window`` observations INCLUDING the current one. NaN if the window
    is short or flat. Uses nothing after the last row."""
    return float(iv_rank_series(series, window, min_periods).iloc[-1]) if len(series) else float("nan")


def iv_percentile(series: pd.Series, window: int = 252, min_periods: int | None = None) -> float:
    """% of the prior ``window - 1`` observations strictly below the current one."""
    return float(iv_percentile_series(series, window, min_periods).iloc[-1]) if len(series) else float("nan")


def iv_rank_series(series: pd.Series, window: int = 252, min_periods: int | None = None) -> pd.Series:
    """Rolling, strictly trailing IV rank for every date (0..100)."""
    s = series.astype(float)
    mp = window if min_periods is None else min_periods
    lo = s.rolling(window, min_periods=mp).min()
    hi = s.rolling(window, min_periods=mp).max()
    rng = (hi - lo).where(hi > lo)
    return ((s - lo) / rng * 100.0).rename("iv_rank")


def iv_percentile_series(series: pd.Series, window: int = 252, min_periods: int | None = None) -> pd.Series:
    s = series.astype(float)
    mp = window if min_periods is None else min_periods
    def pct(x: np.ndarray) -> float:
        cur, prior = x[-1], x[:-1]
        prior = prior[~np.isnan(prior)]
        return float((prior < cur).mean() * 100.0) if len(prior) else np.nan
    return s.rolling(window, min_periods=mp).apply(pct, raw=True).rename("iv_percentile")
