"""Black-Scholes-Merton pricing, Greeks and implied volatility (in-house).

Model: European options on an underlying with continuous dividend yield q
(Merton 1973). Normal CDF/PDF come from ``scipy.stats.norm``; nothing else.

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt T),  d2 = d1 - sigma sqrt T
    call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)
    =>  call - put = S e^{-qT} - K e^{-rT}          (put-call parity, exact)

Units and sign conventions (per ONE option on ONE share; multiply by 100
and by signed contract count for a position):
    delta  dV/dS.             call in [0, e^{-qT}], put in [-e^{-qT}, 0]
    gamma  d2V/dS2, per $1.   always >= 0
    theta  dV/dt per CALENDAR DAY (time passing; = -dV/dT / 365).
           Usually negative for long options (deep ITM puts / high-r cases
           can be positive -- that is correct, not a bug).
    vega   dV/dsigma per 1 VOL POINT (0.01).   always >= 0
    rho    dV/dr per 1 PERCENTAGE POINT (0.01). call > 0, put < 0

Dividends: always pass the underlying's yield q. Setting q = 0 for a
dividend payer overstates the forward, which biases call deltas UP and put
deltas toward ZERO (understates downside hedge ratios and short-put risk),
and shifts solved IVs (calls read low, puts read high).

American exercise: listed equity/ETF options are American. BSM ignores the
early-exercise premium, which is negligible for OTM options and material for
deep ITM puts (and calls just before ex-dividend). Prefer OTM options when
reading the smile (:func:`adesk.greeks.chain.otm_smile`).

Edge cases return limiting values, never NaN or an exception:
    T <= ~0       intrinsic value; delta 1/0 (0.5 at the money); other Greeks 0
    sigma*sqrt(T) ~ 0  discounted forward intrinsic; delta e^{-qT} or 0;
                       gamma = vega = 0; theta/rho from the deterministic carry
    deep ITM/OTM  N() saturates to exactly 0/1 (no overflow, no NaN)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.stats import norm

from adesk.schemas import Greeks

OptionRight = Literal["call", "put"]

T_EPS = 1e-10          # years (~3 ms): treat as expired
SIG_SQRT_T_EPS = 1e-10  # total vol below this is treated as zero vol
DAYS_PER_YEAR = 365.0   # theta per calendar day
IV_LOWER, IV_UPPER = 0.01, 5.0  # 1% .. 500%

IV_REASONS = (
    "ok", "invalid_input", "no_price", "expired", "below_intrinsic", "above_upper_bound",
    "below_min_vol", "above_max_vol", "vol_insensitive", "no_convergence",
)


def _w(right: Any) -> np.ndarray:
    """+1 for calls, -1 for puts. Accepts 'call'/'put'/'c'/'p' (any case), scalar or array."""
    arr = np.atleast_1d(np.asarray(right, dtype=object))
    out = np.empty(arr.shape, dtype=float)
    for i, v in np.ndenumerate(arr):
        if isinstance(v, (int, float, np.integer, np.floating)) and v in (1, -1):
            out[i] = float(v)
            continue
        s = str(v).strip().lower()
        if s in ("call", "c"):
            out[i] = 1.0
        elif s in ("put", "p"):
            out[i] = -1.0
        else:
            raise ValueError(f"right must be 'call' or 'put', got {v!r}")
    return out if np.ndim(right) else out[0]


def _arrays(*xs: Any) -> tuple[bool, list[np.ndarray]]:
    scalar = all(np.ndim(x) == 0 for x in xs)
    arrs = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in xs])
    return scalar, [np.array(a, dtype=float) for a in arrs]


def _validate(S: np.ndarray, K: np.ndarray) -> None:
    if np.any(~np.isfinite(S)) or np.any(S <= 0) or np.any(~np.isfinite(K)) or np.any(K <= 0):
        raise ValueError("S and K must be finite and > 0")


def d1_d2(S, K, T, r, q, sigma):
    """The d1/d2 terms (requires T > 0 and sigma > 0)."""
    scalar, (S, K, T, r, q, sigma) = _arrays(S, K, T, r, q, sigma)
    vs = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vs
    d2 = d1 - vs
    return (float(d1[()]), float(d2[()])) if scalar else (d1, d2)


def _core(S, K, T, r, q, sigma, w):
    """Shared terms with safe masking for the limiting branches."""
    expired = T <= T_EPS
    Tp = np.where(expired, 1.0, T)
    vs = sigma * np.sqrt(Tp)
    zero_vol = (~expired) & (vs <= SIG_SQRT_T_EPS)
    live = ~(expired | zero_vol)
    vs_safe = np.where(live, vs, 1.0)
    d1 = np.where(live, (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * Tp) / vs_safe, 0.0)
    d2 = d1 - np.where(live, vs, 0.0)
    df_q = np.exp(-q * np.where(expired, 0.0, T))
    df_r = np.exp(-r * np.where(expired, 0.0, T))
    return expired, zero_vol, live, Tp, d1, d2, df_q, df_r


def bs_price(S, K, T, r, q, sigma, right):
    """Black-Scholes-Merton price. Scalars in -> float out; arrays broadcast."""
    scalar, (S, K, T, r, q, sigma) = _arrays(S, K, T, r, q, sigma)
    w = np.broadcast_to(_w(right), S.shape) if np.ndim(right) else np.full(S.shape, _w(right))
    _validate(S, K)
    expired, zero_vol, live, Tp, d1, d2, df_q, df_r = _core(S, K, T, r, q, sigma, w)
    price = w * (S * df_q * norm.cdf(w * d1) - K * df_r * norm.cdf(w * d2))
    fwd_intrinsic = np.maximum(w * (S * df_q - K * df_r), 0.0)
    price = np.where(live, np.maximum(price, 0.0), fwd_intrinsic)
    price = np.where(expired, np.maximum(w * (S - K), 0.0), price)
    return float(price[()]) if scalar else price


def bs_greeks_array(S, K, T, r, q, sigma, right) -> dict[str, np.ndarray]:
    """Greeks for arrays (see module docstring for units)."""
    _, (S, K, T, r, q, sigma) = _arrays(S, K, T, r, q, sigma)
    w = np.broadcast_to(_w(right), S.shape) if np.ndim(right) else np.full(S.shape, _w(right))
    _validate(S, K)
    expired, zero_vol, live, Tp, d1, d2, df_q, df_r = _core(S, K, T, r, q, sigma, w)
    sqT = np.sqrt(Tp)
    sig_safe = np.where(live, sigma, 1.0)
    pdf = norm.pdf(d1)
    Nw1, Nw2 = norm.cdf(w * d1), norm.cdf(w * d2)

    delta = w * df_q * Nw1
    gamma = np.where(live, df_q * pdf / (S * sig_safe * sqT), 0.0)
    vega = np.where(live, S * df_q * pdf * sqT / 100.0, 0.0)
    theta_y = -S * df_q * pdf * sig_safe / (2 * sqT) - w * r * K * df_r * Nw2 + w * q * S * df_q * Nw1
    rho = w * K * Tp * df_r * Nw2 / 100.0

    # zero vol: deterministic forward
    itm_fwd = (w * (S * df_q - K * df_r)) > 0
    delta = np.where(zero_vol, np.where(itm_fwd, w * df_q, 0.0), delta)
    theta_y = np.where(zero_vol, np.where(itm_fwd, w * (q * S * df_q - r * K * df_r), 0.0), theta_y)
    rho = np.where(zero_vol, np.where(itm_fwd, w * K * Tp * df_r / 100.0, 0.0), rho)

    # expired: intrinsic step function
    m = w * (S - K)
    delta = np.where(expired, np.where(m > 0, w, np.where(m < 0, 0.0, 0.5 * w)), delta)
    theta_y = np.where(expired, 0.0, theta_y)
    rho = np.where(expired, 0.0, rho)

    return {"delta": delta, "gamma": gamma, "theta": theta_y / DAYS_PER_YEAR, "vega": vega, "rho": rho}


def bs_greeks(S, K, T, r, q, sigma, right) -> Greeks:
    """Greeks for one option as a :class:`~adesk.schemas.Greeks`."""
    g = bs_greeks_array(S, K, T, r, q, sigma, right)
    return Greeks(**{k: float(np.asarray(v).reshape(-1)[0]) for k, v in g.items()})


# --------------------------------------------------------------------------
# implied volatility
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class IVResult:
    iv: float              # NaN unless ok
    ok: bool
    reason: str            # one of IV_REASONS
    iterations: int = 0
    price_error: float = float("nan")


def price_bounds(S, K, T, r, q, right):
    """No-arbitrage (lower, upper) bounds for a European option price."""
    _, (S, K, T, r, q) = _arrays(S, K, T, r, q)
    w = np.broadcast_to(_w(right), S.shape) if np.ndim(right) else np.full(S.shape, _w(right))
    df_q, df_r = np.exp(-q * np.maximum(T, 0)), np.exp(-r * np.maximum(T, 0))
    lower = np.maximum(w * (S * df_q - K * df_r), 0.0)
    upper = np.where(w > 0, S * df_q, K * df_r)
    return lower, upper


def implied_vol_array(
    price, S, K, T, r, q, right,
    lower: float = IV_LOWER, upper: float = IV_UPPER,
    ftol: float = 1e-12, xtol: float = 1e-13, max_iter: int = 200, max_sigma_uncertainty: float = 1e-6,
):
    """Vectorized safeguarded Newton (analytic vega) with bisection fallback.

    Returns ``(iv, reason, iterations)`` arrays. ``iv`` is NaN wherever
    ``reason != "ok"``. Never raises for bad market data.

    Convergence is judged in VOL space (Newton step <= 1e-10, or bracket
    width <= ``xtol``) with |model - market| <= ``ftol`` (relative). A solution
    is only returned if it is identified: the price tolerance must pin sigma
    to within ``max_sigma_uncertainty`` (= ftol / vega). Otherwise the price
    barely depends on vol (deep ITM/OTM, almost expired) and the result is
    ``vol_insensitive`` rather than an arbitrary number.
    """
    _, (P, S, K, T, r, q) = _arrays(price, S, K, T, r, q)
    w = np.broadcast_to(_w(right), S.shape).copy() if np.ndim(right) else np.full(S.shape, _w(right))
    n = P.size
    P, S, K, T, r, q, w = (a.reshape(n) for a in (P, S, K, T, r, q, w))
    reason = np.full(n, "ok", dtype=object)
    iv = np.full(n, np.nan)
    iters = np.zeros(n, dtype=int)

    bad = ~(np.isfinite(S) & np.isfinite(K) & np.isfinite(T) & np.isfinite(r) & np.isfinite(q)) | (S <= 0) | (K <= 0)
    reason[bad] = "invalid_input"
    reason[(reason == "ok") & ~np.isfinite(P)] = "no_price"
    reason[(reason == "ok") & (P < 0)] = "invalid_input"
    reason[(reason == "ok") & (T <= T_EPS)] = "expired"
    act = reason == "ok"
    if not act.any():
        return iv, reason, iters

    Sa = np.where(act, S, 1.0); Ka = np.where(act, K, 1.0); Ta = np.where(act, T, 1.0)
    lb, ub = price_bounds(Sa, Ka, Ta, r, q, w)
    tol_abs = ftol * np.maximum(1.0, P)
    reason[act & (P < lb - tol_abs)] = "below_intrinsic"
    reason[act & (P > ub + tol_abs)] = "above_upper_bound"
    act = reason == "ok"
    p_lo = bs_price(Sa, Ka, Ta, r, q, np.full(n, lower), w)
    p_hi = bs_price(Sa, Ka, Ta, r, q, np.full(n, upper), w)
    reason[act & (p_hi - p_lo <= tol_abs)] = "vol_insensitive"
    act = reason == "ok"
    # at/below the 1%-vol price there is no recoverable time value; at/above the
    # 500%-vol price the quote is meaningless. Either way any answer would be arbitrary.
    reason[act & (P <= p_lo + tol_abs)] = "below_min_vol"
    reason[act & (P >= p_hi - tol_abs)] = "above_max_vol"
    act = reason == "ok"

    lo = np.full(n, lower); hi = np.full(n, upper)
    # initial guess: Brenner-Subrahmanyam on the time value, clipped into the bracket
    tv = np.maximum(P - lb, 1e-8)
    sig = np.clip(np.sqrt(2 * np.pi / Ta) * tv / Sa, lower * 1.5, upper / 1.5)
    done = ~act
    for k in range(max_iter):
        if done.all():
            break
        idx = ~done
        f = bs_price(Sa, Ka, Ta, r, q, sig, w) - P
        vega = bs_greeks_array(Sa, Ka, Ta, r, q, sig, w)["vega"] * 100.0  # per 1.0 vol
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = np.abs(f) / vega
        conv = idx & (((np.abs(f) <= tol_abs) & (step <= 1e-10)) | (hi - lo <= xtol))
        iv[conv] = sig[conv]
        iters[conv] = k
        done |= conv
        idx = ~done
        lo = np.where(idx & (f < 0), sig, lo)
        hi = np.where(idx & (f > 0), sig, hi)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = sig - f / vega
        use_newton = (vega > 1e-14) & (newton > lo) & (newton < hi)
        sig = np.where(idx, np.where(use_newton, newton, 0.5 * (lo + hi)), sig)
    reason[~done] = "no_convergence"
    iters[~done] = max_iter
    solved = reason == "ok"
    if solved.any():
        v_at = bs_greeks_array(Sa, Ka, Ta, r, q, np.where(solved, iv, 0.2), w)["vega"] * 100.0
        with np.errstate(divide="ignore"):
            unc = tol_abs / v_at
        reason[solved & ~(unc <= max_sigma_uncertainty)] = "vol_insensitive"
    iv[reason != "ok"] = np.nan
    return iv, reason, iters


def implied_vol(market_price, S, K, T, r, q, right, lower: float = IV_LOWER, upper: float = IV_UPPER) -> IVResult:
    """Implied volatility for one option. Returns a clean failure with a reason, never raises on market data."""
    try:
        iv, reason, it = implied_vol_array(market_price, S, K, T, r, q, right, lower, upper)
    except ValueError:
        return IVResult(float("nan"), False, "invalid_input")
    v, why = float(iv[0]), str(reason[0])
    err = float(bs_price(S, K, T, r, q, v, right) - market_price) if why == "ok" else float("nan")
    return IVResult(v, why == "ok", why, int(it[0]), err)


# Scaffold-era names
price = bs_price
greeks = bs_greeks
