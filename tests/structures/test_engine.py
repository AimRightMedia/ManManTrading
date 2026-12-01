"""Checkpoints 2-4: regime mapping, IV gate, hard rules, propose_structure, management."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest

from adesk.audit import AuditLog
from adesk.structures import rules as R
from adesk.structures.engine import OpenStructure, OptionsConfig, OptionsEngine, evaluate_open_structure
from options_sim import AS_OF, Q, R as RATE, S0, enriched, make_chain

REGIMES = ("crash", "bear", "range", "bull", "euphoria")


def P(**kw):
    return {r: float(kw.get(r, 0.0)) for r in REGIMES}


@pytest.fixture(scope="module")
def chain():
    return enriched()


@pytest.fixture
def engine():
    return OptionsEngine(OptionsConfig(r=RATE, dividend_yields={"SPY": Q}))


def relaxed_engine(**kw):
    """Same engine with min credit/width lowered so single verticals can pass (what-if, not the default)."""
    cfg = OptionsConfig(r=RATE, dividend_yields={"SPY": Q})
    return OptionsEngine(replace(cfg, income=replace(cfg.income, min_credit_pct_of_width=kw.get("min_cw", 15.0))))


# -- Checkpoint 2 -----------------------------------------------------------------
def test_regime_sequence_selects_configured_structures(engine, chain):
    expected = {"range": ["iron_condor"], "bull": ["call_debit_spread"], "euphoria": ["call_debit_spread"], "bear": [], "crash": ["defensive"]}
    for regime in ("range", "bull", "euphoria", "bear", "crash"):
        recs = engine.propose_structure("SPY", None, chain, regime, P(**{regime: 1.0}), iv_rank=45)
        assert [r.structure for r in recs] == expected[regime], (regime, [x.reasons for x in engine.rejections[-2:]])
    # bull's income put credit spread and bear's call credit spread fail ONLY on credit/width at 0.18 delta (default 25%)
    bull_rej = [r for r in engine.rejections if r.structure == "put_credit_spread"]
    assert bull_rej and set(bull_rej[-1].codes) == {R.R_CREDIT_WIDTH}
    bear_rej = [r for r in engine.rejections if r.structure == "call_credit_spread"]
    assert set(bear_rej[-1].codes) == {R.R_CREDIT_WIDTH}
    # with the relaxed what-if threshold the configured income structures appear
    relaxed = relaxed_engine()
    assert [r.structure for r in relaxed.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45)] == ["put_credit_spread", "call_debit_spread"]
    assert [r.structure for r in relaxed.propose_structure("SPY", None, chain, "bear", P(bear=1.0), iv_rank=45)] == ["call_credit_spread"]


def test_configured_parameters_are_used(engine, chain):
    rec = engine.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=45)[0]
    short_deltas = sorted(abs(l["delta"]) for l in rec.legs if l["quantity"] < 0)
    assert all(abs(d - 0.18) < 0.03 for d in short_deltas)
    assert all(30 <= l["dte"] <= 45 for l in rec.legs) and rec.sleeve == "income"
    eu = engine.propose_structure("SPY", None, chain, "euphoria", P(euphoria=1.0), iv_rank=20)[0]
    assert eu.size_multiplier == pytest.approx(0.5) and all(45 <= l["dte"] <= 90 for l in eu.legs)


def test_low_iv_rank_suppresses_credit_and_logs_substitution(chain, tmp_path):
    eng = relaxed_engine()
    eng.audit = AuditLog(tmp_path / "o.jsonl")
    recs = eng.propose_structure("SPY", None, chain, "bear", P(bear=1.0), iv_rank=15)
    assert [r.structure for r in recs] == ["put_debit_spread"]
    sub = recs[0]
    assert "call_credit_spread -> put_debit_spread" in sub.substitutions[0] and "IV rank 15 < sell threshold 40" in sub.substitutions[0]
    assert any("call_credit_spread -> put_debit_spread" in s for s in eng.substitutions)
    # bull: the debit alternative is already the asymmetric entry -> no duplicate exposure
    bull = eng.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=15)
    assert [r.structure for r in bull] == ["call_debit_spread"] and "no double exposure" in eng.rejections[-1].reasons[0]
    audited = [r["record"] for r in eng.audit.read() if r["record"]["final_status"] == "recommended"]
    assert any(a["extra"]["recommendation"]["substitutions"] for a in audited)
    # unknown IV rank is treated as "not rich": no credit structures
    assert all(r.structure not in ("put_credit_spread", "iron_condor") for r in eng.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=None))
    # expensive premium: debit structures refused
    assert eng.propose_structure("SPY", None, chain, "euphoria", P(euphoria=1.0), iv_rank=80) == []
    assert R.R_IV_GATE in eng.rejections[-1].codes


def test_low_confidence_produces_no_proposal(engine, chain):
    assert engine.propose_structure("SPY", None, chain, "range", P(range=0.3, bull=0.25, bear=0.25, euphoria=0.2), iv_rank=45) == []
    assert engine.rejections[-1].codes == (R.R_REGIME,)
    mid = engine.propose_structure("SPY", None, chain, "range", P(range=0.45, bull=0.35, bear=0.2), iv_rank=45)
    assert mid and mid[0].conviction == pytest.approx(0.45 * 0.45 / 0.5) and any("uncertain" in f for f in mid[0].flags)


def test_blending_drives_conviction_not_strikes(chain):
    eng = relaxed_engine()
    pure = eng.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45)[0]
    mixed = eng.propose_structure("SPY", None, chain, "bull", P(bull=0.6, range=0.4), iv_rank=45)[0]
    assert pure.structure == mixed.structure == "put_credit_spread"
    assert [l["strike"] for l in pure.legs] == [l["strike"] for l in mixed.legs]          # same strikes
    assert pure.conviction == pytest.approx(1.0) and mixed.conviction == pytest.approx(1.0)  # range also lists put_credit_spread
    cds = [r for r in eng.propose_structure("SPY", None, chain, "bull", P(bull=0.6, bear=0.4), iv_rank=45) if r.structure == "call_debit_spread"][0]
    assert cds.conviction == pytest.approx(0.6)


# -- Checkpoint 3 -----------------------------------------------------------------
def test_range_full_path_and_exit_plan(engine, chain):
    rec = engine.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=45)[0]
    e, x = rec.economics, rec.exit_plan
    assert rec.structure == "iron_condor" and e["kind"] == "credit"
    assert rec.credit_to_width >= 0.25
    assert e["max_loss"] == pytest.approx((rec.diagnostics["width"] - e["net_credit"] / 100) * 100) and math.isfinite(e["max_loss"])
    credit = e["net_credit"] / 100
    assert x.kind == "credit" and x.profit_target_value == pytest.approx(credit * 0.5) and x.time_exit_dte == 21
    assert x.stop_value == pytest.approx(min(credit * 3, rec.diagnostics["width"]))
    assert len(e["breakevens"]) == 2 and 0 < rec.prob_profit < 1 and rec.net_greeks["theta"] > 0
    print("\n" + rec.summary() + "\nexit plan: " + x.description)


def test_seven_dte_rejected_by_hardcoded_floor(chain):
    cfg = OptionsConfig(r=RATE, dividend_yields={"SPY": Q}, regime_structures={
        "range": [{"structure": "iron_condor", "sleeve": "income", "target_delta": 0.18, "target_dte": 7, "dte_min": 1, "dte_max": 10}]})
    eng = OptionsEngine(cfg)
    assert eng.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=45) == []
    rej = eng.rejections[-1]
    assert R.R_DTE_FLOOR in rej.codes
    assert any("leg DTE 7 < hardcoded opening floor 14" in m for m in rej.reasons)


def test_ten_percent_credit_to_width_rejected(chain):
    cfg = OptionsConfig(r=RATE, dividend_yields={"SPY": Q}, regime_structures={
        "bull": [{"structure": "put_credit_spread", "sleeve": "income", "target_delta": 0.10, "target_dte": 35}]})
    eng = OptionsEngine(cfg)
    assert eng.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45) == []
    rej = eng.rejections[-1]
    assert rej.codes == (R.R_CREDIT_WIDTH,)
    attempt = rej.diagnostics["attempts"][0]
    assert attempt["credit_to_width"] < 0.12 and "< min 25%" in rej.reasons[0]


def test_illiquid_legs_never_selected_and_rules_double_check(chain):
    eng = relaxed_engine()
    bad = chain.copy()
    bad.loc[bad["right"] == "put", "tradeable"] = False
    recs = eng.propose_structure("SPY", None, bad, "bull", P(bull=1.0), iv_rank=45)
    assert all(l["right"] == "call" for r in recs for l in r.legs)
    # a row marked tradeable by mistake is still caught by the per-leg rules
    sneaky = chain.copy()
    sneaky.loc[sneaky["right"] == "put", "open_interest"] = 50.0
    assert not any(r.structure == "put_credit_spread" for r in eng.propose_structure("SPY", None, sneaky, "bull", P(bull=1.0), iv_rank=45))
    assert R.R_LEG_OI in eng.rejections[-1].codes or any(R.R_LEG_OI in r.codes for r in eng.rejections)


def test_cash_secured_put_gated_by_config_and_allow_list(chain):
    rs = {"bull": [{"structure": "cash_secured_put", "sleeve": "income", "target_delta": 0.25, "target_dte": 35}]}
    off = OptionsEngine(OptionsConfig(r=RATE, regime_structures=rs))
    assert off.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45) == [] and off.rejections[-1].codes == (R.R_NOT_ALLOWED,)
    on = OptionsEngine(OptionsConfig(r=RATE, regime_structures=rs, csp_enabled=True, csp_allow_list=("SPY",)))
    rec = on.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45)[0]
    assert rec.economics["max_loss"] == pytest.approx(rec.legs[0]["strike"] * 100 - rec.economics["net_credit"])


def test_earnings_avoid(chain):
    eng = OptionsEngine(OptionsConfig(r=RATE))
    stock = chain.assign(underlying="XYZ")
    assert eng.propose_structure("XYZ", None, stock, "range", P(range=1.0), iv_rank=45, days_to_earnings=20) == []
    assert R.R_EARNINGS in eng.rejections[-1].codes
    ok = eng.propose_structure("XYZ", None, stock, "range", P(range=1.0), iv_rank=45, days_to_earnings=80)
    assert ok and "spans_earnings_by_design" not in ok[0].flags


# -- Checkpoint 4 -----------------------------------------------------------------
def test_proposals_follow_regime_history_and_respect_floors():
    eng = relaxed_engine()
    seen = {}
    states = [(date(2026, 9, 18), 640.0, "bull", 55), (date(2026, 10, 2), 625.0, "range", 60), (date(2026, 10, 16), 590.0, "bear", 70),
              (date(2026, 10, 30), 540.0, "crash", 45), (date(2026, 11, 13), 575.0, "range", 25), (date(2026, 11, 20), 600.0, "euphoria", 20)]
    for d, spot, regime, ivr in states:
        ch = enriched(spot=spot, as_of=d, level=0.15 + 0.1 * (regime == "crash"))
        recs = eng.propose_structure("SPY", None, ch, regime, P(**{regime: 1.0}), iv_rank=ivr)
        seen[(d, regime)] = [r.structure for r in recs]
        for r in recs:
            assert all(l["dte"] >= R.OPEN_DTE_FLOOR for l in r.legs)
            assert all(l["tradeable"] and l["spread_pct_of_mid"] <= 10 and l["open_interest"] >= 500 for l in r.legs)
            assert math.isfinite(r.economics["max_loss"])
    assert len({tuple(v) for v in seen.values()}) >= 4                             # structure changes with regime
    print("\n" + "\n".join(f"{d} {g:<9} -> {s}" for (d, g), s in seen.items()))


def _open(rec):
    return OpenStructure.from_recommendation(rec)


def _rechain(chain, leg_mids):
    c = chain.copy()
    for (right, strike, exp), mid in leg_mids.items():
        m = (c["right"] == right) & (c["strike"] == strike) & (pd.to_datetime(c["expiration"]).dt.date == exp)
        c.loc[m, ["mid", "bid", "ask"]] = [mid, mid * 0.99, mid * 1.01]
    return c


def test_management_profit_target_and_time_exit(engine, chain):
    rec = engine.propose_structure("SPY", None, chain, "range", P(range=1.0), iv_rank=45)[0]
    pos = _open(rec)
    credit = pos.entry_net
    # every leg decays to half its entry mid -> cost to close = 50% of credit
    half = {(l.right, l.strike, l.expiration): l.premium * 0.5 for l in pos.legs}
    m = evaluate_open_structure(pos, _rechain(chain, half), AS_OF + timedelta(days=5))
    assert m.action == "close_profit" and m.pct_of_max_profit == pytest.approx(0.5) and m.pnl == pytest.approx(credit * 50)
    # 20 DTE with a small profit -> mandatory time exit (roll: profitable, regime unknown)
    exp = pos.legs[0].expiration
    at20 = exp - timedelta(days=20)
    small = {(l.right, l.strike, l.expiration): l.premium * 0.8 for l in pos.legs}
    t = evaluate_open_structure(pos, _rechain(chain, small), at20)
    assert t.min_dte == 20 and t.action in ("close_time", "roll") and "21-DTE time exit" in t.reason
    t2 = evaluate_open_structure(pos, _rechain(chain, {k: v * 1.05 for k, v in small.items()} | {(l.right, l.strike, l.expiration): l.premium * (1.1 if l.quantity < 0 else 0.9) for l in pos.legs}), at20)
    assert t2.action == "close_time"                                                 # losing -> close, not roll
    # stop: cost to close >= 3x credit
    blown = {(l.right, l.strike, l.expiration): (l.premium * 6 if l.quantity < 0 else l.premium) for l in pos.legs}
    assert evaluate_open_structure(pos, _rechain(chain, blown), AS_OF + timedelta(days=3)).action == "close_stop"
    # Sleeve 1 at the manage floor: critical "rule missed"
    f = evaluate_open_structure(pos, _rechain(chain, small), exp - timedelta(days=13))
    assert f.action == "close_dte_floor" and f.severity == "critical" and "RULE MISSED" in f.reason


def test_management_debit_and_diagonal(engine, chain):
    rec = engine.propose_structure("SPY", None, chain, "euphoria", P(euphoria=1.0), iv_rank=20)[0]
    pos = _open(rec)
    exp = pos.legs[0].expiration
    hold = evaluate_open_structure(pos, chain, AS_OF + timedelta(days=1), current_regime="euphoria", engine=engine)
    assert hold.action == "hold"
    thesis = evaluate_open_structure(pos, chain, AS_OF + timedelta(days=1), current_regime="crash", engine=engine)
    assert thesis.action == "close_thesis"
    assert evaluate_open_structure(pos, chain, exp - timedelta(days=20)).action == "close_time"
    floor = evaluate_open_structure(pos, chain, exp - timedelta(days=10))
    assert floor.action == "close_dte_floor" and floor.severity == "warning"           # routine failsafe for Sleeve 2
    missing = evaluate_open_structure(pos, chain[chain["right"] == "put"], AS_OF + timedelta(days=1))
    assert missing.action == "review" and missing.severity == "critical"


def test_every_proposal_and_rejection_audited(chain, tmp_path):
    eng = OptionsEngine(OptionsConfig(r=RATE, dividend_yields={"SPY": Q}), AuditLog(tmp_path / "o.jsonl"))
    eng.propose_structure("SPY", None, chain, "bull", P(bull=1.0), iv_rank=45)
    recs = [r["record"] for r in eng.audit.read()]
    statuses = [r["final_status"] for r in recs]
    assert statuses == ["rejected:credit_to_width", "recommended"]
    assert recs[0]["extra"]["snapshot"]["attempts"][0]["legs"] and recs[1]["structure"]["exit_plan"]["description"]
