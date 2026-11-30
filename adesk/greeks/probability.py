"""Risk-neutral probabilities under the Black-Scholes lognormal.

These are RISK-NEUTRAL probabilities (drift r - q), the same measure that
prices the options. They are what "0.18 delta ~ 82% probability of
profit" refers to. Real-world outcomes differ by the equity risk premium
and by the volatility risk premium (implied usually exceeds realized), so
for short premium they are mildly conservative. They are inputs to a human
decision, not forecasts.

    P(S_T > x) = N(d2(x)),   d2(x) = [ln(S/x) + (r - q - sigma^2/2) T] / (sigma sqrt T)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from adesk.greeks.black_scholes import SIG_SQRT_T_EPS, T_EPS, _arrays, _w


def prob_above(S, x, T, r, q, sigma):
    """Risk-neutral P(S_T > x). Handles T -> 0 and sigma -> 0 as step functions."""
    scalar, (S, x, T, r, q, sigma) = _arrays(S, x, T, r, q, sigma)
    vs = sigma * np.sqrt(np.maximum(T, 0.0))
    live = (T > T_EPS) & (vs > SIG_SQRT_T_EPS) & (x > 0)
    fwd = S * np.exp((r - q) * np.maximum(T, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = (np.log(S / np.where(x > 0, x, 1.0)) + (r - q - 0.5 * sigma * sigma) * T) / np.where(live, vs, 1.0)
    p = np.where(live, norm.cdf(d2), np.where(x <= 0, 1.0, (fwd > x).astype(float)))
    return float(p[()]) if scalar else p


def prob_itm(S, K, T, r, q, sigma, right):
    """Risk-neutral probability of finishing in the money: N(d2) calls, 1 - N(d2) puts."""
    scalar = all(np.ndim(v) == 0 for v in (S, K, T, r, q, sigma)) and np.ndim(right) == 0
    w = _w(right)
    above = prob_above(S, K, T, r, q, sigma)
    p = np.where(np.asarray(w) > 0, above, 1.0 - np.asarray(above))
    return float(np.asarray(p).reshape(-1)[0]) if scalar else p


def prob_touch(S, K, T, r, q, sigma, right, method: str = "approx"):
    """Probability the underlying TOUCHES K before expiry.

    ``approx`` (default): the classic 2 x P(ITM), capped at 1 -- exact for a
    driftless log-price, and the trader's rule of thumb.
    ``exact``: reflection principle for GBM with drift mu = r - q - sigma^2/2:
        upper barrier B > S, b = ln(B/S):  N((-b + mu T)/(sigma sqrt T)) + e^{2 mu b / sigma^2} N((-b - mu T)/(sigma sqrt T))
    (mirrored for a lower barrier). A strike already breached returns 1.
    """
    if method == "approx":
        p = np.minimum(2.0 * np.asarray(prob_itm(S, K, T, r, q, sigma, right), dtype=float), 1.0)
        return float(p) if p.ndim == 0 else p
    if method != "exact":
        raise ValueError("method must be 'approx' or 'exact'")
    scalar, (S, K, T, r, q, sigma) = _arrays(S, K, T, r, q, sigma)
    up = K >= S
    b = np.abs(np.log(K / S))
    mu = (r - q - 0.5 * sigma**2) * np.where(up, 1.0, -1.0)  # drift toward the barrier
    vs = sigma * np.sqrt(np.maximum(T, 1e-300))
    with np.errstate(over="ignore"):
        p = norm.cdf((-b + mu * T) / vs) + np.exp(np.minimum(2 * mu * b / sigma**2, 700)) * norm.cdf((-b - mu * T) / vs)
    p = np.where(b == 0, 1.0, np.clip(p, 0.0, 1.0))
    p = np.where(T <= T_EPS, (b == 0).astype(float), p)
    return float(p[()]) if scalar else p


def prob_between(S, lo, hi, T, r, q, sigma) -> float:
    """Risk-neutral P(lo < S_T <= hi); ``lo`` may be 0 and ``hi`` may be inf."""
    p_lo = 1.0 if lo <= 0 else prob_above(S, lo, T, r, q, sigma)
    p_hi = 0.0 if not np.isfinite(hi) else prob_above(S, hi, T, r, q, sigma)
    return float(max(p_lo - p_hi, 0.0))


def prob_profit(legs, S, T, r, q, sigma=None) -> float:
    """Risk-neutral probability a multi-leg position is profitable at expiry
    (see :func:`adesk.greeks.structure_math.prob_profit`)."""
    from adesk.greeks.structure_math import prob_profit as _pp

    return _pp(legs, S, T, r, q, sigma)
