"""Checkpoints for the option structure engine (Sleeves 1 and 2).

    python scripts/options_checkpoints.py --source synthetic
    python scripts/options_checkpoints.py --source live --iv-rank 45                 # today's SPY chain via TradeStation
    python scripts/options_checkpoints.py --source polygon --as-of 2025-05-30 --iv-rank 45
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import pandas as pd  # noqa: E402

from adesk.data import calendar as mcal  # noqa: E402
from adesk.greeks.chain import enrich_chain  # noqa: E402
from adesk.structures import rules as R  # noqa: E402
from adesk.structures.engine import OpenStructure, OptionsConfig, OptionsEngine, evaluate_open_structure  # noqa: E402
from adesk.structures.library import (  # noqa: E402
    CallCreditSpread, DebitVertical, Defensive, Diagonal, IronCondor, PutCreditSpread, StructureContext,
)

pd.set_option("display.width", 220)
REGIMES = ("crash", "bear", "range", "bull", "euphoria")
P = lambda **k: {r: float(k.get(r, 0.0)) for r in REGIMES}


def load(source: str, as_of: str | None):
    if source == "synthetic":
        from options_sim import AS_OF, Q, R as RATE, S0, enriched

        return enriched(), AS_OF, S0, RATE, Q, OptionsConfig(r=RATE, dividend_yields={"SPY": Q})
    from adesk.config import load_config
    from adesk.logging_setup import setup_from_config

    cfg = load_config()
    setup_from_config(cfg)
    oc = OptionsConfig.from_config(cfg)
    q = oc.dividend_yields.get("SPY", 0.0)
    if source == "live":
        from adesk.auth.tradestation_oauth import TokenManager
        from adesk.data.tradestation import TradeStationClient

        client = TradeStationClient.from_config(cfg, TokenManager.from_config(cfg))
        exps = client.list_expirations("SPY")
        exps = exps[(exps["dte"] >= 7) & (exps["dte"] <= 95)]["expiration"]
        chain = pd.concat([client.build_chain("SPY", e, strikes_around_spot=80) for e in exps], ignore_index=True)
        spot, d, val = float(chain["underlying_price"].iloc[0]), datetime.now(mcal.MARKET_TZ).date(), datetime.now(mcal.MARKET_TZ)
    else:
        from adesk.data.polygon import PolygonHistorical

        hist = PolygonHistorical.from_config(cfg)
        d = date.fromisoformat(as_of)
        listing = hist.list_contracts("SPY", d, d + timedelta(days=7), d + timedelta(days=95))
        chain = pd.concat([hist.get_historical_chain("SPY", d, e, strikes_around_spot=80, include_volume=True) for e in sorted(set(listing["expiration"]))], ignore_index=True)
        spot, val = float(chain["underlying_price"].iloc[0]), mcal.snapshot_time(d)
    return enrich_chain(chain, spot, oc.r, q, valuation_time=val), d, spot, oc.r, q, oc


def cp1(chain, d, S, r, q):
    print("=== Checkpoint 1: structure library ===")
    ctx = lambda dte, lo, hi, **p: StructureContext(d, "SPY", S, r, q, dte, lo, hi, p)
    for s, c in [(PutCreditSpread(), ctx(35, 30, 45, target_delta=0.18)), (CallCreditSpread(), ctx(35, 30, 45, target_delta=0.18)),
                 (IronCondor(), ctx(35, 30, 45, target_delta=0.18)), (DebitVertical("call"), ctx(60, 45, 90, long_delta=0.40, short_delta=0.15)),
                 (DebitVertical("put"), ctx(60, 45, 90, long_delta=0.40, short_delta=0.15)), (Diagonal("call"), ctx(60, 45, 90)),
                 (Defensive(), ctx(45, 30, 60, long_delta=0.40, short_delta=0.15))]:
        ps = s.propose(None, chain, c)
        e, g = ps.economics, ps.economics.net_greeks
        legs = " / ".join(f"{'+' if l.quantity > 0 else '-'}{l.right[0].upper()}{l.strike:g} {l.expiration} d{rw['delta']:+.2f}" for l, rw in zip(ps.legs, ps.rows))
        print(f"{ps.name:<18} {legs}")
        print(f"{'':<18} {e.kind} ${abs(e.net_premium):.2f}  max loss ${e.max_loss:.2f}  max profit ${e.max_profit:.2f}  BE {[round(b, 2) for b in e.breakevens]}  "
              f"R:R {e.reward_to_risk:.2f}{' (est.)' if ps.diagnostics.get('estimated') else ''}  POP {e.prob_profit:.1%}  "
              f"Greeks d {g['delta']:+.1f} g {g['gamma']:+.3f} th {g['theta']:+.2f} v {g['vega']:+.2f}" + (f"  credit/width {ps.credit_to_width:.1%}" if ps.credit_to_width else ""))
        assert math.isfinite(e.max_loss) and e.defined_risk
        expected_kind = "credit" if ps.name in ("put_credit_spread", "call_credit_spread", "iron_condor") else "debit"
        assert e.kind == expected_kind
        if ps.width and e.kind == "credit":
            assert abs(e.max_loss - (ps.width - e.net_credit / 100) * 100) < 1e-6
    print("\ncredit-to-width of a put credit spread by short delta (bounded by the short strike's prob ITM):")
    for dlt in (0.15, 0.18, 0.20, 0.25, 0.30):
        ps = PutCreditSpread().propose(None, chain, ctx(35, 30, 45, target_delta=dlt))
        print(f"  short delta {dlt:.2f}: credit/width {ps.credit_to_width:.1%}   prob ITM of short {ps.rows[0]['delta']:+.2f} delta ~ {abs(ps.rows[0]['delta']) * 1.05:.0%}")


def cp2(chain, d, oc):
    print("\n=== Checkpoint 2: regime mapping, IV gate, confidence ===")
    eng = OptionsEngine(oc)
    for regime in ("range", "bull", "euphoria", "bear", "crash"):
        recs = eng.propose_structure("SPY", None, chain, regime, P(**{regime: 1.0}), iv_rank=45, as_of=d)
        cfg_names = [e["structure"] for e in oc.regime_structures[regime]]
        rejected = ['; '.join(r.reasons) for r in eng.rejections if r.as_of == d and r.structure in cfg_names][-len(cfg_names):]
        print(f"{regime:<9} configured {cfg_names} -> proposed {[r.structure for r in recs]}" + (f"   rejected: {rejected}" if not recs or len(recs) < len(cfg_names) else ""))
    low = OptionsEngine(oc)
    recs = low.propose_structure("SPY", None, chain, "bear", P(bear=1.0), iv_rank=15, as_of=d)
    print(f"bear with IV rank 15 -> {[r.structure for r in recs]}; logged substitution: {low.substitutions[-1]}")
    assert "call_credit_spread" not in [r.structure for r in recs] and low.substitutions
    recs = low.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=15, as_of=d)
    print(f"bull with IV rank 15 -> {[r.structure for r in recs]}; credit leg suppressed: {low.rejections[-1].reasons[0] if low.rejections else ''}")
    none = eng.propose_structure("SPY", None, chain, "range", P(range=0.3, bull=0.25, bear=0.25, euphoria=0.2), iv_rank=45, as_of=d)
    print(f"low-confidence state (top p 0.30) -> {none}; reason: {eng.rejections[-1].reasons[0]}")
    assert none == []


def cp3(chain, d, oc):
    print("\n=== Checkpoint 3: full selection, range regime ===")
    eng = OptionsEngine(oc)
    recs = eng.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=45, as_of=d)
    for rec in recs:
        e, g = rec.economics, rec.net_greeks
        print(rec.summary())
        print(f"  credit/width {rec.credit_to_width:.1%}, defined max loss ${e['max_loss']:.2f} = (width {rec.diagnostics['width']:g} - credit {e['net_credit'] / 100:.2f}) x 100")
        print(f"  breakevens {[round(b, 2) for b in e['breakevens']]}, POP {rec.prob_profit:.1%}, net Greeks d {g['delta']:+.2f} g {g['gamma']:+.3f} th ${g['theta']:+.2f}/day v ${g['vega']:+.2f}/pt")
        print(f"  exit plan: {rec.exit_plan.description}")
    pcs = [r for r in eng.rejections if r.structure in ("iron_condor", "put_credit_spread")]
    if not recs:
        print("  no proposal; rejections:", [r.reasons for r in pcs[-1:]])
    seven = OptionsEngine(replace(oc, regime_structures={"range": [{"structure": "iron_condor", "sleeve": "income", "target_delta": 0.18, "target_dte": 7, "dte_min": 1, "dte_max": 10}]}))
    assert seven.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=45, as_of=d) == []
    print(f"7-DTE attempt -> rejected {seven.rejections[-1].codes}: {[m for m in seven.rejections[-1].reasons if 'floor' in m][0]}")
    assert R.R_DTE_FLOOR in seven.rejections[-1].codes
    ten = OptionsEngine(replace(oc, regime_structures={"bull": [{"structure": "put_credit_spread", "sleeve": "income", "target_delta": 0.10, "target_dte": 35}]}))
    assert ten.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45, as_of=d) == []
    att = ten.rejections[-1].diagnostics["attempts"][0]
    print(f"~10% credit/width attempt ({att['credit_to_width']:.1%}) -> rejected {ten.rejections[-1].codes}: {ten.rejections[-1].reasons[0]}")
    assert ten.rejections[-1].codes == (R.R_CREDIT_WIDTH,)


def cp4(d, S, oc, source):
    print("\n=== Checkpoint 4: proposals across regime states + management ===")
    if source != "synthetic":
        print("(regime-history sweep uses synthetic chains; run against your Polygon cache with a backtest later)")
    from options_sim import enriched

    eng = OptionsEngine(oc)
    states = [(date(2026, 9, 18), 640.0, "bull", 45), (date(2026, 10, 2), 625.0, "range", 60), (date(2026, 10, 16), 590.0, "bear", 70),
              (date(2026, 10, 30), 540.0, "crash", 45), (date(2026, 11, 13), 575.0, "range", 25), (date(2026, 11, 20), 600.0, "euphoria", 20)]
    for dd, spot, regime, ivr in states:
        recs = eng.propose_structure("SPY", None, enriched(spot=spot, as_of=dd, level=0.15 + 0.1 * (regime == "crash")), regime, P(**{regime: 1.0}), iv_rank=ivr)
        for r in recs:
            assert all(l["dte"] >= R.OPEN_DTE_FLOOR and l["tradeable"] for l in r.legs)
        why = "" if recs else " (" + "; ".join(eng.rejections[-1].reasons)[:140] + ")"
        print(f"{dd} {regime:<9} IVR {ivr:>3} -> {[f'{r.structure} min DTE {min(l['dte'] for l in r.legs)}' for r in recs]}{why}")
    base = enriched()
    rec = eng.propose_structure("SPY", None, base, "range", P(range=1.0), iv_rank=45)[0]
    pos = OpenStructure.from_recommendation(rec)

    def reprice(fn, chain):
        c = chain.copy()
        for l in pos.legs:
            m = (c["right"] == l.right) & (c["strike"] == l.strike) & (pd.to_datetime(c["expiration"]).dt.date == l.expiration)
            c.loc[m, "mid"] = fn(l)
        return c

    m1 = evaluate_open_structure(pos, reprice(lambda l: l.premium * 0.5, base), rec.as_of + timedelta(days=6))
    print(f"{pos.structure} entered for {pos.entry_net:.2f} credit; at 50% of max profit -> {m1.action}: {m1.reason}")
    assert m1.action == "close_profit"
    at20 = pos.legs[0].expiration - timedelta(days=20)
    m2 = evaluate_open_structure(pos, reprice(lambda l: l.premium * (1.15 if l.quantity < 0 else 0.85), base), at20)
    print(f"at 20 DTE (small loss) -> {m2.action}: {m2.reason}")
    assert m2.action == "close_time"
    m3 = evaluate_open_structure(pos, reprice(lambda l: l.premium * 0.8, base), pos.legs[0].expiration - timedelta(days=12))
    print(f"at 12 DTE -> {m3.action} [{m3.severity}]: {m3.reason}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "live", "polygon"], default="synthetic")
    ap.add_argument("--as-of")
    ap.add_argument("--iv-rank", type=float, default=45.0)
    a = ap.parse_args()
    chain, d, S, r, q, oc = load(a.source, a.as_of)
    cp1(chain, d, S, r, q)
    cp2(chain, d, oc)
    cp3(chain, d, oc)
    cp4(d, S, oc, a.source)
    print("\nALL CHECKPOINTS PASSED")
