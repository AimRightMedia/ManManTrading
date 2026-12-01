"""Checkpoint 1: every structure on an enriched SPY-like chain; economics and defined risk."""

from __future__ import annotations

import math

import pytest

from adesk.structures.library import (
    CashSecuredPut, CallCreditSpread, DebitVertical, Defensive, Diagonal, IronCondor, PutCreditSpread, SelectionError, StructureContext,
)
from options_sim import AS_OF, Q, R, S0, enriched


@pytest.fixture(scope="module")
def chain():
    return enriched()


def ctx(dte=35, lo=30, hi=45, **p):
    return StructureContext(AS_OF, "SPY", S0, R, Q, dte, lo, hi, p)


CASES = [
    (PutCreditSpread(), ctx(target_delta=0.18), "credit"),
    (CallCreditSpread(), ctx(target_delta=0.18), "credit"),
    (IronCondor(), ctx(target_delta=0.18), "credit"),
    (DebitVertical("call"), ctx(60, 45, 90, long_delta=0.40, short_delta=0.15), "debit"),
    (DebitVertical("put"), ctx(60, 45, 90, long_delta=0.40, short_delta=0.15), "debit"),
    (Diagonal("call"), ctx(60, 45, 90), "debit"),
    (Defensive(), ctx(45, 30, 60, long_delta=0.40, short_delta=0.15), "debit"),
]


@pytest.mark.parametrize("structure,c,kind", CASES, ids=[s.name for s, *_ in CASES])
def test_structure_economics(structure, c, kind, chain):
    ps = structure.propose(None, chain, c)
    e = ps.economics
    assert e.kind == kind and e.defined_risk and math.isfinite(e.max_loss) and e.max_loss > 0
    assert all(r["tradeable"] for r in ps.rows)                                   # never an illiquid leg
    if ps.width and kind == "credit":
        units = 1
        assert e.max_loss == pytest.approx((ps.width - e.net_credit / 100) * 100 * units)
    if ps.width and kind == "debit":
        assert e.max_loss == pytest.approx(e.net_debit) and e.max_profit == pytest.approx(ps.width * 100 - e.net_debit)
    g = e.net_greeks
    assert set(g) == {"delta", "gamma", "theta", "vega", "rho"}
    if kind == "credit" and ps.name != "iron_condor":
        assert g["theta"] > 0 and g["vega"] < 0                                    # short premium
    legs = " / ".join(f"{'+' if l.quantity > 0 else '-'}{l.right[0].upper()}{l.strike:g} {l.expiration} (d {r['delta']:+.2f})" for l, r in zip(ps.legs, ps.rows))
    print(f"\n{ps.name:<18} {legs}\n{'':<18} {e.kind} ${abs(e.net_premium):.2f}  max loss ${e.max_loss:.2f}  max profit ${e.max_profit:.2f}  "
          f"BE {[round(b, 2) for b in e.breakevens]}  R:R {e.reward_to_risk:.2f}  POP {e.prob_profit:.1%}  "
          f"net d {g['delta']:+.1f} g {g['gamma']:+.2f} th ${g['theta']:+.2f}/d v ${g['vega']:+.2f}/pt" + (f"  credit/width {ps.credit_to_width:.1%}" if ps.credit_to_width else ""))


def test_wings_are_further_otm_and_within_cap(chain):
    p = PutCreditSpread().propose(None, chain, ctx(target_delta=0.18, wing_width_dollars=5, max_wing_width_dollars=10))
    short, long = p.legs
    assert long.strike < short.strike and short.strike - long.strike <= 10
    c = CallCreditSpread().propose(None, chain, ctx(target_delta=0.18))
    assert c.legs[1].strike > c.legs[0].strike


def test_diagonal_is_defined_risk(chain):
    d = Diagonal("call").propose(None, chain, ctx(60, 45, 90))
    long, short = d.legs
    assert long.expiration > short.expiration and long.strike <= short.strike
    assert d.economics.max_loss == pytest.approx(d.economics.net_debit)
    assert d.diagnostics["estimated"]


def test_cash_secured_put_max_loss_is_full_assignment(chain):
    p = CashSecuredPut().propose(None, chain, ctx(target_delta=0.2))
    e = p.economics
    assert e.max_loss == pytest.approx(p.legs[0].strike * 100 - e.net_credit) and math.isfinite(e.max_loss)


def test_selection_errors(chain):
    with pytest.raises(SelectionError):
        PutCreditSpread().propose(None, chain, ctx(500, 400, 600))                 # no expiration in window
    with pytest.raises(SelectionError):
        PutCreditSpread().propose(None, chain.assign(tradeable=False), ctx())        # nothing tradeable
