"""Checkpoints for the pricing engine (Black-Scholes, IV, enrichment, structures).

    python scripts/greeks_checkpoints.py --source live                  # today's SPY chain via TradeStation
    python scripts/greeks_checkpoints.py --source polygon --as-of 2025-05-30
    python scripts/greeks_checkpoints.py --source synthetic             # offline, known skew
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adesk.data import calendar as mcal  # noqa: E402
from adesk.greeks.black_scholes import bs_greeks, bs_price, implied_vol, implied_vol_array, price_bounds  # noqa: E402
from adesk.greeks.chain import atm_iv, constant_maturity_iv, enrich_chain, iv_rank, iv_rank_series, otm_smile  # noqa: E402
from adesk.greeks.structure_math import Leg, nearest_delta_strike, nearest_dte_expiration, nearest_strike, net_greeks, structure_economics  # noqa: E402

pd.set_option("display.width", 200)


def cp1() -> None:
    print("=== Checkpoint 1: prices, Greeks, parity ===")
    c, p = bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, "call"), bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, "put")
    print(f"Hull S=42 K=40 r=10% vol=20% T=0.5: call {c:.4f} (ref 4.76), put {p:.4f} (ref 0.81)")
    assert abs(c - 4.7594) < 5e-5 and abs(p - 0.8086) < 5e-5
    g = bs_greeks(600, 600, 30 / 365, 0.04, 0.013, 0.16, "call")
    print(f"ATM 30d call: delta {g.delta:.4f} gamma {g.gamma:.5f} theta/day {g.theta:.4f} vega/pt {g.vega:.4f} rho/% {g.rho:.4f}")
    assert 0.45 < g.delta < 0.56 and g.gamma > 0 and g.theta < 0 and g.vega > 0
    worst = 0.0
    for S, m, T, r, q, s in itertools.product([50, 600], [0.7, 1.0, 1.3], [1 / 365, 0.25, 2], [0, 0.05], [0, 0.02], [0.1, 0.5]):
        K = S * m
        lhs = bs_price(S, K, T, r, q, s, "call") - bs_price(S, K, T, r, q, s, "put")
        worst = max(worst, abs(lhs - (S * math.exp(-q * T) - K * math.exp(-r * T))))
    print(f"put-call parity over 288 cases: max |C - P - (S e^-qT - K e^-rT)| = {worst:.2e}")
    assert worst < 1e-10


def cp2() -> None:
    print("\n=== Checkpoint 2: IV round-trip ===")
    rows = list(itertools.product([0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5], [1, 7, 30, 60, 180, 365, 730], [0.08, 0.15, 0.3, 0.6, 1.2, 3.0], ("call", "put")))
    K = np.array([100 * m for m, *_ in rows]); T = np.array([d / 365 for _, d, *_ in rows]); sig = np.array([s for *_, s, _ in rows])
    right = np.array([x for *_, x in rows], dtype=object)
    px = bs_price(100.0, K, T, 0.043, 0.013, sig, right)
    iv, reason, it = implied_vol_array(px, 100.0, K, T, 0.043, 0.013, right)
    ok = reason == "ok"
    err = np.abs(iv[ok] - sig[ok])
    print(f"{ok.sum()}/{len(rows)} solved; max |iv - sigma| = {err.max():.2e}; median iterations {np.median(it[ok]):.0f}")
    print("unsolved (price carries no vol information):", dict(zip(*np.unique(reason[~ok], return_counts=True))))
    assert err.max() < 1e-7
    lb, _ = price_bounds(100.0, 80.0, 30 / 365, 0.043, 0.013, "call")
    res = implied_vol(float(lb) - 0.10, 100.0, 80.0, 30 / 365, 0.043, 0.013, "call")
    print(f"price below intrinsic -> ok={res.ok} reason={res.reason} iv={res.iv}")
    assert not res.ok and res.reason == "below_intrinsic"


def load_chain(source: str, as_of: str | None):
    if source == "synthetic":
        from chain_sim import AS_OF, Q, R, S0, VALUATION, make_chain

        return make_chain(), S0, R, Q, VALUATION, AS_OF
    from adesk.config import load_config
    from adesk.greeks.rates import dividend_yields_from_settings, rate_source_from_settings
    from adesk.logging_setup import setup_from_config

    cfg = load_config()
    setup_from_config(cfg)
    pricing = cfg.section("pricing")
    r, q = rate_source_from_settings(pricing), dividend_yields_from_settings(pricing).q("SPY")
    if source == "live":
        from adesk.auth.tradestation_oauth import TokenManager
        from adesk.data.tradestation import TradeStationClient

        client = TradeStationClient.from_config(cfg, TokenManager.from_config(cfg))
        today = datetime.now(mcal.MARKET_TZ).date()
        exps = client.list_expirations("SPY")
        frames = [client.build_chain("SPY", e, strikes_around_spot=60) for e in exps[(exps["dte"] >= 20) & (exps["dte"] <= 60)]["expiration"]]
        chain = pd.concat(frames, ignore_index=True)
        return chain, float(chain["underlying_price"].iloc[0]), r, q, datetime.now(mcal.MARKET_TZ), today
    from adesk.data.polygon import PolygonHistorical

    hist = PolygonHistorical.from_config(cfg)
    d = date.fromisoformat(as_of)
    listing = hist.list_contracts("SPY", d, d + timedelta(days=20), d + timedelta(days=60))
    exps = sorted({e for e in listing["expiration"] if mcal.is_monthly_expiration(e)})
    chain = pd.concat([hist.get_historical_chain("SPY", d, e, strikes_around_spot=60, include_volume=False) for e in exps], ignore_index=True)
    return chain, float(chain["underlying_price"].iloc[0]), r, q, mcal.snapshot_time(d), d


def cp3(chain, S, r, q, val, as_of) -> pd.DataFrame:
    print("\n=== Checkpoint 3: enrich chain ===")
    e = enrich_chain(chain, S, r, q, valuation_time=val)
    print(f"SPY spot {S:.2f}, valued {val:%Y-%m-%d %H:%M %Z}; {len(e)} rows, IV solved {e['iv_ok'].mean():.1%}; failures: {e.loc[~e['iv_ok'], 'iv_reason'].value_counts().to_dict()}")
    exp = nearest_dte_expiration(sorted(set(pd.to_datetime(e["expiration"]).dt.date)), 35, as_of)
    sl = e[(pd.to_datetime(e["expiration"]).dt.date == exp)].copy()
    sl = sl[(sl["strike"] - S).abs() <= S * 0.04].sort_values(["strike", "right"])
    print(f"slice around the money, expiration {exp} (DTE {(exp - as_of).days}):")
    print(sl[["strike", "right", "mid", "iv", "delta", "gamma", "theta", "vega", "prob_itm", "tradeable"]].round(4).to_string(index=False))
    calls = e[(pd.to_datetime(e["expiration"]).dt.date == exp) & (e["right"] == "call") & e["iv_ok"]].sort_values("strike")
    print(f"call delta range at {exp}: {calls['delta'].iloc[0]:.3f} (K={calls['strike'].iloc[0]:g}) -> {calls['delta'].iloc[-1]:.3f} (K={calls['strike'].iloc[-1]:g}); "
          f"max increase between strikes {np.diff(calls['delta'].to_numpy()).max():+.2e}")
    sm = otm_smile(e)
    sm = sm[pd.to_datetime(sm["expiration"]).dt.date == exp]
    picks = sm.iloc[np.linspace(0, len(sm) - 1, 9).astype(int)]
    print("OTM smile (strike: IV): " + "  ".join(f"{k:g}:{v:.3f}" for k, v in zip(picks["strike"], picks["iv"])))
    puts = e[(pd.to_datetime(e["expiration"]).dt.date == exp) & (e["right"] == "put") & e["iv_ok"]]
    p20 = puts.iloc[(puts["delta"].abs() - 0.20).abs().argmin()]
    print(f"0.20-delta put: K={p20['strike']:g} delta {p20['delta']:.3f} -> prob ITM {p20['prob_itm']:.3f}")
    assert abs(p20["prob_itm"] - 0.20) < 0.04
    cm = constant_maturity_iv(atm_iv(e), 30)
    print(f"30-day constant-maturity ATM IV: {cm:.4f}")
    # IV rank behaviour on a synthetic history ending in this value
    rng = np.random.default_rng(0)
    hist = pd.Series(np.clip(0.18 + np.cumsum(rng.normal(0, 0.004, 400)), 0.08, 0.6), index=pd.bdate_range(end=pd.Timestamp(as_of), periods=400))
    print(f"IV rank checks: max -> {iv_rank(pd.concat([hist, pd.Series([hist.max() + 0.01])]).reset_index(drop=True))}, "
          f"min -> {iv_rank(pd.concat([hist, pd.Series([hist.min() - 0.01])]).reset_index(drop=True))}")
    d = hist.index[300]
    same = iv_rank(hist.loc[:d]) == iv_rank_series(hist).loc[d]
    print(f"IV rank at {d.date()} using only prior data == full-series value: {same}")
    assert same
    return e


def cp4(e, S, r, q, as_of) -> None:
    print("\n=== Checkpoint 4: selection + structure economics ===")
    exp = nearest_dte_expiration(sorted(set(pd.to_datetime(e["expiration"]).dt.date)), 35, as_of)
    short = nearest_delta_strike(e, 0.18, "put", exp)
    print(f"~35 DTE ({exp}, {(exp - as_of).days}d) put near 0.18 delta: K={short['strike']:g} mid {short['mid']:.2f} IV {short['iv']:.3f} "
          f"delta {short['delta']:.3f} gamma {short['gamma']:.4f} theta {short['theta']:.4f} vega {short['vega']:.4f}")
    long = nearest_strike(e, short["strike"] - 5, "put", exp)
    legs = [Leg.from_row(short, -1), Leg.from_row(long, 1)]
    g = net_greeks(legs)
    print(f"short {short['strike']:g}P / long {long['strike']:g}P  net Greeks: delta {g['delta']:+.2f} sh, gamma {g['gamma']:+.3f}, theta ${g['theta']:+.2f}/day, vega ${g['vega']:+.2f}/pt")
    for k in ("delta", "theta", "vega"):
        assert abs(g[k] - 100 * (long[k] - short[k])) < 1e-9
    econ = structure_economics(legs, S, float(short["T"]), float(short["r"]), q)
    credit, width = short["mid"] - long["mid"], short["strike"] - long["strike"]
    print("economics:", econ.summary())
    print(f"max loss check: (width {width:g} - credit {credit:.2f}) x 100 = {(width - credit) * 100:.2f}; 1 - |short delta| = {1 - abs(short['delta']):.3f}")
    assert abs(econ.max_loss - (width - credit) * 100) < 1e-6
    assert 1 - abs(short["delta"]) - 0.03 < econ.prob_profit < 1 - abs(short["delta"]) + 0.06


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["live", "polygon", "synthetic"], default="synthetic")
    ap.add_argument("--as-of", help="YYYY-MM-DD for --source polygon")
    a = ap.parse_args()
    cp1()
    cp2()
    chain, S, r, q, val, as_of = load_chain(a.source, a.as_of)
    e = cp3(chain, S, r, q, val, as_of)
    cp4(e, S, r, q, as_of)
    print("\nALL CHECKPOINTS PASSED")
