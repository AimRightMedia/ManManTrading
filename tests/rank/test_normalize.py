"""Checkpoint 1: normalization of 10 equity + 10 option recommendations, hand-verified rows."""

from __future__ import annotations

import pandas as pd
import pytest

from adesk.rank.normalize import NormalizationConfig, fair_probability_equity, normalize_equity, normalize_option
from rank_fixtures import eq_rec, mixed_set, opt_rec


def test_mixed_table_and_hand_verification():
    eqs, opts = mixed_set()
    cfg = NormalizationConfig()
    rows = [normalize_equity(r, cfg) for r in eqs] + [normalize_option(r, cfg) for r in opts]
    df = pd.DataFrame([{"id": s.recommendation_id[:22], "kind": s.kind, "sleeve": s.sleeve, "conv": s.conviction, "R:R": s.reward_to_risk, "p_win": s.p_win,
                        "score": s.normalized_score, "ev/risk": s.ev_per_risk} for s in rows]).sort_values("ev/risk", ascending=False)
    print("\n" + df.round(4).to_string(index=False))
    assert len(df) == 20 and set(df["kind"]) == {"equity", "option"}
    k = cfg.edge_per_conviction
    # row 1: equity  conviction 0.35, R:R 2.0 -> p = 1/3, score = 0.35 x 2 x 1/3, ev = k x c
    e0 = normalize_equity(eqs[0], cfg)
    assert e0.p_win == pytest.approx(1 / 3) and e0.normalized_score == pytest.approx(0.35 * 2.0 / 3) and e0.ev_per_risk == pytest.approx(k * 0.35)
    # row 2: credit spread  conviction 0.5, MP 160 / ML 340, POP 0.67
    o2 = normalize_option(opts[2], cfg)
    rr = 160 / 340
    assert o2.reward_to_risk == pytest.approx(rr) and o2.normalized_score == pytest.approx(0.5 * rr * 0.67)
    assert o2.ev_per_risk == pytest.approx(k * 0.5 * 0.67 * (1 + rr))
    # row 3: debit spread  conviction 0.49, MP 720 / ML 300, POP 0.285
    o1 = normalize_option(opts[1], cfg)
    assert o1.normalized_score == pytest.approx(0.49 * 2.4 * 0.285) and o1.ev_per_risk == pytest.approx(k * 0.49 * 0.285 * 3.4)
    assert o1.p_win_adjusted == pytest.approx(0.285 * (1 + k * 0.49))


def test_the_specified_score_favours_convexity_ev_per_risk_does_not():
    credit = normalize_option(opt_rec("X", "put_credit_spread", "income", 0.6, 79.0, 421.0, 0.811, (95, 90), 3.9))
    debit = normalize_option(opt_rec("Y", "call_debit_spread", "asymmetric", 0.6, 2214.0, 786.0, 0.294, (100, 110), 25))
    assert debit.normalized_score / credit.normalized_score > 4                 # the bias, made visible
    assert 0.8 < debit.ev_per_risk / credit.ev_per_risk < 1.25                   # same axis
    eq = normalize_equity(eq_rec("Z", 0.6, rr=3.0))
    assert eq.ev_per_risk == pytest.approx(0.1 * 0.6) and fair_probability_equity(3.0) == 0.25


def test_post_analyst_and_quant_conviction_carried():
    class D:
        final_conviction, thesis, key_risks, status, multiplier = 0.3, "t", ("r",), "downgraded", 0.5
    s = normalize_equity(eq_rec("Z", 0.6), decision=D())
    assert s.conviction == 0.3 and s.quant_conviction == 0.6 and s.analyst_status == "downgraded" and s.thesis == "t"


def test_absolute_edge_model_option():
    cfg = NormalizationConfig(edge_model="absolute")
    s = normalize_equity(eq_rec("Z", 0.5, rr=2.0), cfg)
    assert s.ev_per_risk == pytest.approx(0.1 * 0.5 * 3.0) and s.p_win_adjusted == pytest.approx(1 / 3 + 0.05)
