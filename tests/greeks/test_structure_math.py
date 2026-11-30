"""Checkpoint 4: selection helpers, net Greeks, structure economics."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from adesk.greeks.chain import enrich_chain
from adesk.greeks.rates import ConstantRate
from adesk.greeks.structure_math import (
    Leg, breakevens, nearest_delta_strike, nearest_dte_expiration, nearest_strike, net_greeks, pnl_at_expiry, prob_profit,
    structure_economics,
)
from chain_sim import AS_OF, Q, R, S0, VALUATION, make_chain


@pytest.fixture(scope="module")
def chain():
    return enrich_chain(make_chain(), S0, ConstantRate(R), Q, valuation_time=VALUATION)


def test_nearest_dte_expiration():
    exps = [AS_OF + timedelta(days=d) for d in (7, 28, 42, 63)]
    assert nearest_dte_expiration(exps, 35, AS_OF) == AS_OF + timedelta(days=42)   # tie 28/42 -> later
    assert nearest_dte_expiration(exps, 30, AS_OF) == AS_OF + timedelta(days=28)
    with pytest.raises(LookupError):
        nearest_dte_expiration(exps, 30, AS_OF, min_dte=100)


def test_checkpoint4_put_credit_spread(chain):
    exp = nearest_dte_expiration(sorted(set(chain["expiration"])), 35, AS_OF)
    short = nearest_delta_strike(chain, 0.18, "put", exp)
    assert short["tradeable"] and short["iv_ok"] and abs(abs(short["delta"]) - 0.18) < 0.02
    long = nearest_strike(chain, short["strike"] - 5.0, "put", exp)
    legs = [Leg.from_row(short, -1), Leg.from_row(long, +1)]

    g = net_greeks(legs)
    for k in ("delta", "gamma", "theta", "vega"):
        assert g[k] == pytest.approx(100 * (long[k] - short[k]))
    assert g["delta"] > 0 and g["theta"] > 0 and g["vega"] < 0 and g["gamma"] < 0   # short put spread profile

    T, credit = short["T"], short["mid"] - long["mid"]
    econ = structure_economics(legs, S0, T, R, Q)
    width = short["strike"] - long["strike"]
    assert econ.kind == "credit" and econ.net_credit == pytest.approx(credit * 100)
    assert econ.max_loss == pytest.approx((width - credit) * 100)
    assert econ.max_profit == pytest.approx(credit * 100)
    assert econ.breakevens == pytest.approx((short["strike"] - credit,))
    assert econ.reward_to_risk == pytest.approx(credit / (width - credit))
    assert econ.defined_risk and econ.sigma_used == pytest.approx(short["iv"])
    # POP is consistent with the short strike's delta: slightly better than 1 - |delta| thanks to the credit
    assert 1 - abs(short["delta"]) - 0.03 < econ.prob_profit < 1 - abs(short["delta"]) + 0.06
    assert econ.prob_profit > 1 - short["prob_itm"]
    print("\n" + econ.summary())


def test_iron_condor_and_unbounded_structures():
    exp = date(2026, 12, 18)
    ic = [Leg("put", 560, 1, 1.0, exp, 0.2), Leg("put", 570, -1, 2.0, exp, 0.2),
          Leg("call", 630, -1, 2.0, exp, 0.2), Leg("call", 640, 1, 1.0, exp, 0.2)]
    e = structure_economics(ic, 600, 30 / 365, 0.04, 0.0)
    assert e.net_credit == pytest.approx(200) and e.max_loss == pytest.approx(800) and e.max_profit == pytest.approx(200)
    assert e.breakevens == pytest.approx((568.0, 632.0))
    assert 0 < e.prob_profit < 1
    naked = [Leg("call", 630, -1, 2.0, exp, 0.2)]
    n = structure_economics(naked, 600, 30 / 365, 0.04, 0.0)
    assert n.max_loss == math.inf and not n.defined_risk
    longc = structure_economics([Leg("call", 600, 1, 10.0, exp, 0.2)], 600, 30 / 365, 0.04, 0.0)
    assert longc.max_profit == math.inf and longc.max_loss == pytest.approx(1000) and longc.breakevens == pytest.approx((610.0,))


def test_call_debit_spread_economics():
    exp = date(2026, 12, 18)
    legs = [Leg("call", 600, 1, 12.0, exp, 0.18), Leg("call", 620, -1, 4.0, exp, 0.17)]
    e = structure_economics(legs, 600, 0.12, 0.04, 0.01)
    assert e.kind == "debit" and e.net_debit == pytest.approx(800)
    assert e.max_profit == pytest.approx(1200) and e.max_loss == pytest.approx(800)
    assert e.reward_to_risk == pytest.approx(1.5) and e.breakevens == pytest.approx((608.0,))


def test_pop_matches_monte_carlo():
    exp = date(2026, 12, 18)
    legs = [Leg("put", 560, 1, 1.0, exp, 0.2), Leg("put", 570, -1, 2.0, exp, 0.2),
            Leg("call", 630, -1, 2.0, exp, 0.2), Leg("call", 640, 1, 1.0, exp, 0.2)]
    S, T, r, q, s = 600.0, 30 / 365, 0.04, 0.0, 0.2
    rng = np.random.default_rng(0)
    ST = S * np.exp((r - q - 0.5 * s * s) * T + s * np.sqrt(T) * rng.standard_normal(400_000))
    mc = (pnl_at_expiry(legs, ST) > 0).mean()
    assert prob_profit(legs, S, T, r, q, s) == pytest.approx(mc, abs=0.005)


def test_selection_never_picks_untradeable(chain):
    c = chain.copy()
    exp = sorted(set(c["expiration"]))[1]
    best = nearest_delta_strike(c, 0.30, "put", exp)
    c.loc[(c["symbol"] == best["symbol"]), "tradeable"] = False
    again = nearest_delta_strike(c, 0.30, "put", exp)
    assert again["symbol"] != best["symbol"] and again["tradeable"]
    with pytest.raises(LookupError):
        nearest_delta_strike(c.assign(tradeable=False), 0.30, "put", exp)


def test_leg_validation_and_breakevens_edge():
    with pytest.raises(ValueError):
        Leg("straddle", 100, 1, 1.0)
    with pytest.raises(ValueError):
        Leg("call", 100, 0, 1.0)
    assert breakevens([Leg("put", 100, 1, 0.0)]) == [100.0]
