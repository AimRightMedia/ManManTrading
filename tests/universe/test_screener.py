"""Checkpoints 3-4: regime-conditional scoring, blending, crash policy, hysteresis, audit."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.audit import AuditLog
from adesk.data import calendar as mcal
from adesk.universe.screener import ScreenConfig, blend, regime_scores, run_window
from universe_helpers import TODAY, WEIGHTS, make_screener
from universe_sim import SimProvider

REGIMES = ["crash", "bear", "range", "bull", "euphoria"]


def test_lists_differ_by_regime_in_expected_direction(screener, market):
    kind = {s: k for s, (k, _) in market.specs.items()}
    share = lambda syms, k: sum(kind.get(s) == k for s in syms) / max(len(syms), 1)
    lists = {r: screener.screen(TODAY, r, {r: 1.0}).symbols for r in REGIMES}
    print("\n" + "\n".join(f"{r:<9} {lists[r]}" for r in REGIMES))
    assert share(lists["bull"], "trend") >= 0.5 and share(lists["range"], "dip") >= 0.5        # trend names in bull, oversold in range
    assert share(lists["bear"], "calm") >= 0.5 and share(lists["crash"], "calm") >= 0.6
    assert share(lists["bull"], "dip") <= share(lists["range"], "dip") - 0.4
    assert len(lists["crash"]) <= 3                                   # defensive policy
    assert lists["bull"] != lists["range"] != lists["bear"]


def test_crash_policy_empty(market):
    s = make_screener(SimProvider(market), market, crash_policy="empty")
    res = s.screen(TODAY, "crash", {"crash": 0.7, "bear": 0.3})
    assert res.candidates == [] and (res.table["status"] == "crash_policy_empty").any()
    assert s.screen(TODAY, "bear", {"crash": 0.3, "bear": 0.7}).candidates    # below the gate: normal blend


def test_60_40_blend_lands_between_pure_scores(screener):
    raw, ranks, _ = screener.factor_table(TODAY)
    per = regime_scores(ranks, WEIGHTS, 0.7)
    mix = blend(per, {"bull": 0.6, "range": 0.4})
    both = per[["bull", "range"]].dropna().index
    lo, hi = per.loc[both, ["bull", "range"]].min(axis=1), per.loc[both, ["bull", "range"]].max(axis=1)
    assert ((mix[both] >= lo - 1e-9) & (mix[both] <= hi + 1e-9)).all()
    np.testing.assert_allclose(mix[both], 0.6 * per.loc[both, "bull"] + 0.4 * per.loc[both, "range"])
    # the screened composite agrees
    res = screener.screen(TODAY, "bull", {"bull": 0.6, "range": 0.4})
    t = res.table.set_index("symbol")
    np.testing.assert_allclose(t.loc[both, "composite"], mix[both])


def test_missing_regime_score_is_neutral_not_a_free_pass():
    scores = pd.DataFrame({"bull": [90.0, 90.0], "range": [np.nan, 20.0]}, index=["no_options", "has_options"])
    c = blend(scores, {"bull": 0.6, "range": 0.4})
    assert c["no_options"] == pytest.approx(0.6 * 90 + 0.4 * 50)          # neutral, not 90
    assert c["has_options"] == pytest.approx(0.6 * 90 + 0.4 * 20)
    assert np.isnan(blend(pd.DataFrame({"bull": [np.nan]}), {"bull": 1.0}).iloc[0])


def test_negative_weight_and_coverage():
    ranks = pd.DataFrame({"a": [90.0, 10.0, np.nan], "b": [50.0, 50.0, 50.0]}, index=["x", "y", "z"])
    s = regime_scores(ranks, {"r": {"a": -1.0, "b": 1.0}}, 0.7)["r"]
    assert s["x"] == pytest.approx(30.0) and s["y"] == pytest.approx(70.0) and np.isnan(s["z"])   # z has only 50% coverage


def test_candidate_object_is_self_explaining(screener):
    c = screener.screen(TODAY, "bull", {"bull": 0.8, "range": 0.2}).candidates[0]
    assert c.symbol and 0 <= c.composite_score <= 100 and c.composite_rank >= 80
    assert set(c.factor_ranks) == set(c.factor_raw) and c.regime_scores.keys() >= {"bull", "range"}
    assert c.price > 0 and c.atr > 0 and 0 < c.atr_pct < 0.2
    assert {"avg_dollar_volume", "equity_spread_pct", "option_spread_pct"} <= set(c.liquidity)
    assert c.regime == "bull" and c.regime_probs == {"bull": 0.8, "range": 0.2}


def test_hysteresis_keeps_held_names_between_exit_and_enter(screener):
    res = screener.screen(TODAY, "bull", {"bull": 1.0})
    t = res.table.set_index("symbol")
    middling = t[(t["composite_rank"] >= 60) & (t["composite_rank"] < 80)].index
    assert len(middling)
    held = screener.screen(TODAY, "bull", {"bull": 1.0}, held=[middling[0]])
    assert middling[0] in held.symbols and next(c for c in held.candidates if c.symbol == middling[0]).status == "held"
    low = t[t["composite_rank"] < 60].index[0]
    dropped = screener.screen(TODAY, "bull", {"bull": 1.0}, held=[low]).table.set_index("symbol")
    assert dropped.at[low, "status"] == "dropped_below_exit"


def test_checkpoint4_hysteresis_reduces_churn(market):
    s = make_screener(SimProvider(market), market, top_n=10)
    days = mcal.trading_days(date(2026, 10, 30), date(2026, 11, 30))
    regime = lambda d: ("bull", {"bull": 0.7, "range": 0.3})
    with_h = run_window(s, days, regime, hysteresis=True)
    without = run_window(s, days, regime, hysteresis=False)
    t_h, t_n = with_h["turnover"].mean(), without["turnover"].mean()
    print(f"\nmean daily turnover: hysteresis {t_h:.3f} vs none {t_n:.3f} over {len(days)} sessions")
    assert t_h < t_n * 0.8


def test_audit_logs_every_symbol_with_reason(market, tmp_path):
    s = make_screener(SimProvider(market), market)
    s.audit = AuditLog(tmp_path / "screen.jsonl")
    res = s.screen(TODAY, "range", {"range": 1.0})
    rec = list(s.audit.read())[-1]
    assert rec["kind"] == "screen"
    body = rec["record"]
    syms = {r["symbol"]: r for r in body["symbols"]}
    assert set(syms) == set(res.universe.table["symbol"])                   # everyone, including gated names
    assert syms["THIN"]["status"] == "gated_liquidity" and "avg" in syms["THIN"]["reason"]
    assert all(r["status"] for r in body["symbols"])
    assert body["selected"] == res.symbols and len(body["candidates"]) == len(res.candidates)
    assert body["funnel"]["start"] == len(syms)


def test_config_validation():
    with pytest.raises(ValueError):
        ScreenConfig({"bull": {"not_a_factor": 1.0}})
    with pytest.raises(ValueError):
        ScreenConfig(WEIGHTS, enter_rank=50, exit_rank=60)
