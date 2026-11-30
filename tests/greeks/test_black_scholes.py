"""Checkpoints 1-2: prices vs textbook references, parity, Greeks, edge cases, IV round-trip."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from adesk.greeks.black_scholes import (
    IV_REASONS, bs_greeks, bs_greeks_array, bs_price, d1_d2, implied_vol, implied_vol_array, price_bounds,
)


# -- Checkpoint 1: textbook references -----------------------------------------------
def test_hull_example_call_and_put():
    # Hull, Options, Futures & Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5 -> c=4.76, p=0.81
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, "call") == pytest.approx(4.7594, abs=5e-5)
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, "put") == pytest.approx(0.8086, abs=5e-5)


def test_haug_references():
    # Haug, Complete Guide to Option Pricing Formulas: BS call S=60 K=65 T=.25 r=8% vol=30% -> 2.1334
    assert bs_price(60, 65, 0.25, 0.08, 0.0, 0.30, "call") == pytest.approx(2.1334, abs=5e-5)
    # Merton with dividend yield: S=100 K=95 T=.5 r=10% q=5% vol=20% put -> 2.4648
    assert bs_price(100, 95, 0.5, 0.10, 0.05, 0.20, "put") == pytest.approx(2.4648, abs=5e-5)


def test_hull_greeks_example():
    # Hull: S=49, K=50, r=5%, sigma=20%, T=20/52 -> delta .522, gamma .066, theta -4.31/yr,
    # vega 12.1 per 1.00 vol, rho 8.91 per 1.00 rate
    g = bs_greeks(49, 50, 20 / 52, 0.05, 0.0, 0.20, "call")
    assert g.delta == pytest.approx(0.522, abs=5e-4)
    assert g.gamma == pytest.approx(0.066, abs=5e-4)
    assert g.theta * 365 == pytest.approx(-4.31, abs=5e-3)      # per day -> per year
    assert g.vega * 100 == pytest.approx(12.1, abs=5e-2)        # per vol point -> per 1.00
    assert g.rho * 100 == pytest.approx(8.91, abs=5e-3)         # per 1% -> per 1.00


def test_near_the_money_call_signs():
    g = bs_greeks(100, 100, 30 / 365, 0.04, 0.013, 0.18, "call")
    assert 0.45 < g.delta < 0.56 and g.gamma > 0 and g.theta < 0 and g.vega > 0 and g.rho > 0
    p = bs_greeks(100, 100, 30 / 365, 0.04, 0.013, 0.18, "put")
    assert -0.55 < p.delta < -0.44 and p.gamma == pytest.approx(g.gamma) and p.vega == pytest.approx(g.vega) and p.rho < 0
    assert g.delta - p.delta == pytest.approx(math.exp(-0.013 * 30 / 365), abs=1e-12)   # delta parity


GRID = list(itertools.product([50.0, 100.0, 500.0], [0.6, 0.9, 1.0, 1.1, 1.5], [1 / 365, 0.1, 1.0, 3.0],
                              [0.0, 0.05], [0.0, 0.03], [0.05, 0.25, 1.2]))


@pytest.mark.parametrize("S,m,T,r,q,sig", GRID[::7])
def test_put_call_parity_exact(S, m, T, r, q, sig):
    K = S * m
    c, p = bs_price(S, K, T, r, q, sig, "call"), bs_price(S, K, T, r, q, sig, "put")
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-10 * S)


def test_parity_vectorized_whole_grid():
    S, m, T, r, q, sig = (np.array(c) for c in zip(*GRID))
    K = S * m
    lhs = bs_price(S, K, T, r, q, sig, "call") - bs_price(S, K, T, r, q, sig, "put")
    np.testing.assert_allclose(lhs, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-10 * 500, rtol=0)


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("S,K,T,r,q,sig", [(100, 95, 0.3, 0.04, 0.01, 0.25), (100, 120, 1.2, 0.02, 0.03, 0.4), (50, 50, 0.05, 0.05, 0.0, 0.15)])
def test_greeks_match_finite_differences(S, K, T, r, q, sig, right):
    g = bs_greeks(S, K, T, r, q, sig, right)
    f = lambda **kw: bs_price(**{**dict(S=S, K=K, T=T, r=r, q=q, sigma=sig, right=right), **kw})
    h = 1e-4
    assert g.delta == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), rel=1e-6, abs=1e-8)
    assert g.gamma == pytest.approx((f(S=S + 1e-3) - 2 * f() + f(S=S - 1e-3)) / 1e-6, rel=1e-4, abs=1e-7)
    assert g.vega == pytest.approx((f(sigma=sig + h) - f(sigma=sig - h)) / (2 * h) / 100, rel=1e-6, abs=1e-9)
    assert g.rho == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h) / 100, rel=1e-6, abs=1e-9)
    assert g.theta == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h) / 365, rel=1e-5, abs=1e-9)


def test_edge_cases_are_finite_limits():
    # expired
    assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, "call") == 5.0
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "call") == 0.0
    g = bs_greeks(105, 100, 0.0, 0.05, 0.0, 0.2, "call")
    assert (g.delta, g.gamma, g.theta, g.vega, g.rho) == (1.0, 0.0, 0.0, 0.0, 0.0)
    assert bs_greeks(100, 100, 0.0, 0.05, 0.0, 0.2, "put").delta == -0.5
    # zero vol: discounted forward intrinsic
    T = 0.5
    assert bs_price(100, 90, T, 0.05, 0.02, 0.0, "call") == pytest.approx(100 * math.exp(-0.02 * T) - 90 * math.exp(-0.05 * T))
    assert bs_price(100, 110, T, 0.05, 0.02, 0.0, "call") == 0.0
    gz = bs_greeks(100, 90, T, 0.05, 0.02, 1e-14, "call")
    assert gz.delta == pytest.approx(math.exp(-0.02 * T)) and gz.gamma == 0 and gz.vega == 0
    # tiny T and deep ITM/OTM: finite, monotone, bounded
    for S, K, Tt, sig in [(100, 10, 1e-9, 0.2), (100, 1000, 2.0, 0.01), (100, 1, 5.0, 3.0), (100, 99.99, 1e-8, 0.3)]:
        for right in ("call", "put"):
            p = bs_price(S, K, Tt, 0.05, 0.01, sig, right)
            g = bs_greeks(S, K, Tt, 0.05, 0.01, sig, right)
            assert math.isfinite(p) and p >= 0
            assert all(math.isfinite(v) for v in (g.delta, g.gamma, g.theta, g.vega, g.rho))
            assert -1 <= g.delta <= 1 and g.gamma >= 0 and g.vega >= 0
    with pytest.raises(ValueError):
        bs_price(-1, 100, 1, 0.05, 0, 0.2, "call")
    with pytest.raises(ValueError):
        bs_price(100, 100, 1, 0.05, 0, 0.2, "straddle")


def test_greeks_continuous_into_limits():
    a = bs_greeks(110, 100, 1e-6, 0.05, 0.0, 0.2, "call").delta
    assert a == pytest.approx(1.0, abs=1e-9)
    b = bs_price(100, 90, 0.5, 0.05, 0.02, 1e-6, "call")
    assert b == pytest.approx(bs_price(100, 90, 0.5, 0.05, 0.02, 0.0, "call"), abs=1e-9)


# -- Checkpoint 2: IV round-trip ----------------------------------------------------
MONEYNESS = [0.5, 0.7, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3, 1.6]
DTES = [1, 7, 30, 90, 365, 730]
SIGMAS = [0.05, 0.12, 0.2, 0.35, 0.6, 1.0, 2.0, 4.5]


def test_iv_round_trip_grid():
    rows = list(itertools.product(MONEYNESS, DTES, SIGMAS, ("call", "put")))
    S = 100.0
    K = np.array([S * m for m, *_ in rows]); T = np.array([d / 365 for _, d, *_ in rows])
    sig = np.array([s for *_, s, _ in rows]); right = np.array([r for *_, r in rows], dtype=object)
    r, q = 0.045, 0.013
    px = bs_price(S, K, T, r, q, sig, right)
    iv, reason, it = implied_vol_array(px, S, K, T, r, q, right)
    vega = bs_greeks_array(S, K, T, r, q, sig, right)["vega"] * 100
    lb, _ = price_bounds(S, K, T, r, q, right)
    # clearly identifiable: price moves with vol and carries real time value
    identifiable = (vega > 1e-4) & (px - lb > 1e-6) & (bs_price(S, K, T, r, q, 0.01, right) < px - 1e-6)
    ok = reason == "ok"
    assert set(np.unique(reason)) <= set(IV_REASONS)
    assert ok[identifiable].mean() == 1.0, list(zip(K[identifiable & ~ok], T[identifiable & ~ok], sig[identifiable & ~ok], reason[identifiable & ~ok]))
    err = np.abs(iv[ok] - sig[ok])
    assert err.max() < 1e-7, (err.max(), K[ok][err.argmax()], T[ok][err.argmax()], sig[ok][err.argmax()])   # never silently wrong
    assert np.median(err) < 1e-12
    # repricing at the solved IV reproduces the market price
    np.testing.assert_allclose(bs_price(S, K[ok], T[ok], r, q, iv[ok], right[ok]), px[ok], atol=1e-10, rtol=0)
    # non-identifiable rows fail cleanly with a reason; none are silently wrong
    assert np.all(np.isnan(iv[~ok]))
    print(f"\nIV round-trip: {ok.sum()}/{len(rows)} solved, max |err| {err.max():.2e}, "
          f"median iters {np.median(it[ok]):.0f}; failures: {dict(zip(*np.unique(reason[~ok], return_counts=True)))}")


def test_iv_scalar_and_clean_failures():
    S, K, T, r, q = 100.0, 100.0, 30 / 365, 0.04, 0.0
    px = bs_price(S, K, T, r, q, 0.22, "call")
    res = implied_vol(px, S, K, T, r, q, "call")
    assert res.ok and res.iv == pytest.approx(0.22, abs=1e-10) and abs(res.price_error) < 1e-10
    lb, ub = price_bounds(S, 80.0, T, r, q, "call")
    below = implied_vol(float(lb) - 0.05, S, 80.0, T, r, q, "call")
    assert not below.ok and below.reason == "below_intrinsic" and math.isnan(below.iv)
    assert implied_vol(float(ub) + 1, S, K, T, r, q, "call").reason == "above_upper_bound"
    assert implied_vol(float(lb), S, 80.0, T, r, q, "call").reason in ("below_min_vol", "vol_insensitive")   # no time value
    assert implied_vol(1e-9, S, 300.0, T, r, q, "call").reason in ("vol_insensitive", "below_min_vol")      # absurdly far OTM
    assert implied_vol(float("nan"), S, K, T, r, q, "put").reason == "no_price"
    assert implied_vol(2.0, S, K, 0.0, r, q, "put").reason == "expired"
    assert implied_vol(2.0, -5, K, T, r, q, "put").reason == "invalid_input"
    assert implied_vol(60.0, S, K, T, r, q, "call").reason in ("above_max_vol", "above_upper_bound")


def test_dividend_bias_documented_direction():
    """Ignoring q overstates call delta and understates |put delta|."""
    args = (100, 100, 0.5, 0.04)
    c_q, c_0 = bs_greeks(*args, 0.02, 0.2, "call").delta, bs_greeks(*args, 0.0, 0.2, "call").delta
    p_q, p_0 = bs_greeks(*args, 0.02, 0.2, "put").delta, bs_greeks(*args, 0.0, 0.2, "put").delta
    assert c_0 > c_q and abs(p_0) < abs(p_q)


def test_d1_d2():
    d1, d2 = d1_d2(100, 100, 1.0, 0.0, 0.0, 0.2)
    assert d1 == pytest.approx(0.1) and d2 == pytest.approx(-0.1)
