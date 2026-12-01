"""Checkpoints 2-4: orchestration, blending, uncertainty, R:R gate, trailing, earnings guard, audit."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.audit import AuditLog
from adesk.data import calendar as mcal
from adesk.regime.engine import ema_update, smooth_probabilities
from adesk.signals import indicators as ind
from adesk.signals.equity import EquityConfig, EquityEngine
from adesk.signals.levels import LevelRules, ManagementRecommendation, OpenPosition, manage_position, validate_levels
from adesk.signals.strategies import BaseEquityStrategy, Signal
from signal_helpers import Cand

REGIMES = ("crash", "bear", "range", "bull", "euphoria")
D = date(2026, 11, 30)


class Fixed(BaseEquityStrategy):
    """Stub strategy returning a fixed signal (isolates orchestration from setups)."""

    def __init__(self, name, conviction, entry=100.0, stop=96.0, target=110.0, horizon="swing"):
        super().__init__({"min_bars": 1})
        self.name = name
        self.sig = None if conviction is None else Signal(name, "long", conviction, "limit", entry, stop, target, "r_multiple", "stub", 2.0, horizon, {"stub": True})

    def evaluate(self, candidate, bars, context):
        return self.sig


def bars_for(market, sym="TRND1", until=D):
    b = market.adjusted(sym)
    return b[b.index.date <= until]


def engine_with(convictions, audit=None, **cfg):
    eng = EquityEngine(EquityConfig(**cfg), audit)
    eng.strategies = {name: Fixed(name, c) for name, c in convictions.items()}
    return eng


def probs(**kw):
    return {r: float(kw.get(r, 0.0)) for r in REGIMES}


# -- Checkpoint 2 ------------------------------------------------------------------
def test_orchestrator_selects_configured_strategy():
    eng = EquityEngine()
    for regime, expected in [("bull", "trend"), ("range", "mean_reversion"), ("euphoria", "momentum"), ("crash", "defensive"), ("bear", "defensive")]:
        assert eng.primary_strategy(regime) == expected
    custom = EquityEngine(EquityConfig(regime_strategies={"crash": "defensive", "bear": "mean_reversion", "range": "mean_reversion", "bull": "momentum", "euphoria": "momentum"}))
    assert custom.primary_strategy("bull") == "momentum" and set(custom.strategies) == {"defensive", "mean_reversion", "momentum"}
    with pytest.raises(ValueError):
        EquityConfig(regime_strategies={"bull": "astrology"})


def test_60_40_blend_lies_between_pure_convictions(market):
    eng = engine_with({"trend": 0.8, "mean_reversion": 0.3, "momentum": None, "defensive": None})
    b = bars_for(market)
    pure_bull = eng.recommend_equity(Cand("TRND1", D), b, "bull", probs(bull=1.0))
    pure_range = eng.recommend_equity(Cand("TRND1", D), b, "range", probs(range=1.0))
    mix = eng.recommend_equity(Cand("TRND1", D), b, "bull", probs(bull=0.6, range=0.4))
    assert pure_bull.conviction == pytest.approx(0.8) and pure_range.conviction == pytest.approx(0.3)
    assert mix.conviction == pytest.approx(0.6 * 0.8 + 0.4 * 0.3)
    assert pure_range.conviction < mix.conviction < pure_bull.conviction
    assert mix.strategy == "trend" and mix.primary_strategy == "trend" and mix.regime_contributions["range"] == pytest.approx(0.12)


def test_low_confidence_scales_then_suppresses(market):
    eng = engine_with({"trend": 0.8, "mean_reversion": 0.8, "momentum": 0.8, "defensive": None})
    b = bars_for(market)
    scaled = eng.recommend_equity(Cand("TRND1", D), b, "bull", probs(bull=0.45, range=0.30, euphoria=0.25))
    assert scaled.conviction_blended == pytest.approx(0.8) and scaled.conviction == pytest.approx(0.8 * 0.45 / 0.5)
    assert any(f.startswith("regime_uncertain") for f in scaled.flags)
    assert eng.recommend_equity(Cand("TRND1", D), b, "bull", probs(bull=0.3, range=0.25, euphoria=0.25, bear=0.2)) is None
    assert eng.rejections[-1].stage == "uncertain_regime"
    weak = engine_with({"trend": 0.15, "mean_reversion": None, "momentum": None, "defensive": None})
    assert weak.recommend_equity(Cand("TRND1", D), b, "bull", probs(bull=1.0)) is None and weak.rejections[-1].stage == "low_conviction"


def test_crash_regime_usually_emits_nothing(market):
    eng = EquityEngine()
    assert eng.recommend_equity(Cand("TRND1", D), bars_for(market), "crash", probs(crash=1.0), market_bars=market.adjusted("SPY")) is None
    assert eng.rejections[-1].stage == "no_setup"


# -- Checkpoint 3 ------------------------------------------------------------------
def test_rr_gate_rejects_with_reason(market):
    eng = engine_with({"trend": 0.9, "mean_reversion": None, "momentum": None, "defensive": None})
    eng.strategies["trend"].sig = replace(eng.strategies["trend"].sig, target=106.0)          # R:R 1.5
    assert eng.recommend_equity(Cand("TRND1", D), bars_for(market), "bull", probs(bull=1.0)) is None
    rej = eng.rejections[-1]
    assert rej.stage == "levels" and any("reward:risk 1.50 < min 2" in r for r in rej.reasons)


def test_level_validation_rules():
    r = LevelRules()
    assert validate_levels(100, 96, 110, 2, "long", r) == []
    assert any("losing side" in x for x in validate_levels(100, 101, 110, 2, "long", r))
    assert any("max 15" in x for x in validate_levels(100, 80, 150, 2, "long", r))
    assert any("noise" in x for x in validate_levels(100, 99.5, 110, 2, "long", r))
    assert validate_levels(100, 104, 90, 2, "short", r) == []


def test_levels_in_as_of_share_terms(market):
    eng = engine_with({"trend": 0.9, "mean_reversion": None, "momentum": None, "defensive": None})
    b = bars_for(market)
    f = 10.0
    rec = eng.recommend_equity(Cand("TRND1", D, price=float(b["close"].iloc[-1]) * f), b, "bull", probs(bull=1.0))
    assert (rec.entry, rec.stop, rec.target) == pytest.approx((1000.0, 960.0, 1100.0))
    assert rec.reward_to_risk == pytest.approx(2.5) and rec.stop_distance_pct == pytest.approx(4.0) and rec.stop_distance_atr == pytest.approx(2.0)
    assert rec.entry_valid_until == mcal.trading_days(date(2026, 12, 1), date(2026, 12, 10))[2]


def _path(prices, start=date(2025, 1, 2), spread=2.0):
    days = mcal.trading_days(start, date(2026, 12, 31))[: len(prices)]
    idx = pd.DatetimeIndex([mcal.session_close(d) for d in days])
    c = np.array(prices, dtype=float)
    return pd.DataFrame({"open": c, "high": c + spread / 2, "low": c - spread / 2, "close": c, "volume": 1e6}, index=idx)


def test_trailing_stop_stages():
    warm = [100.0] * 130                                       # flat history -> ATR = 2
    up = [100 + 0.5 * i for i in range(1, 31)]                 # then a steady advance
    bars = _path(warm + up)
    entry_day = bars.index[129].date()
    pos = OpenPosition("X", "long", entry=100.0, initial_stop=96.0, stop=96.0, target=130.0, entry_date=entry_day)
    stages, stops = [], []
    for i in range(130, 160):
        d = bars.index[i].date()
        rec = manage_position(pos, bars, d)
        if rec.action in ("raise_stop",):
            pos.stop = rec.stop
        stages.append(rec.stage)
        stops.append(pos.stop)
        hi = bars["high"].iloc[129:i + 1].max()
        mfe = (hi - 100) / 4
        if mfe < 1.0:
            assert pos.stop == 96.0
        elif mfe < 1.5:
            assert pos.stop == 100.0 and rec.stage == "breakeven"
        else:
            expected = hi - 2.0 * ind.atr(bars.iloc[: i + 1])
            assert pos.stop == pytest.approx(max(100.0, expected)) and rec.stage == "trailing"
    assert stages[0] == "initial" and "breakeven" in stages and stages[-1] == "trailing"
    assert all(b >= a for a, b in zip(stops, stops[1:]))       # never loosens
    # pull back: stop does not move down, then exit when the close goes through it
    down = bars.copy()
    last = pos.stop
    later = _path(warm + up + [up[-1] - 1, up[-1] - 3, last - 1])
    r1 = manage_position(pos, later, later.index[-3].date())
    assert r1.stop >= last
    r_exit = manage_position(pos, later, later.index[-1].date())
    assert r_exit.action == "exit" and "through stop" in r_exit.reason


def test_time_exit():
    bars = _path([100.0] * 130 + [100.5] * 70)
    pos = OpenPosition("X", "long", 100.0, 96.0, 96.0, 130.0, bars.index[129].date())
    assert manage_position(pos, bars, bars.index[-1].date(), LevelRules(max_holding_days=60)).action == "exit"


# -- Checkpoint 4 ------------------------------------------------------------------
def test_earnings_guard_reject_and_flag(market, tmp_path):
    audit = AuditLog(tmp_path / "a.jsonl")
    eng = engine_with({"trend": 0.9, "mean_reversion": None, "momentum": None, "defensive": None}, audit=audit)
    b = bars_for(market)
    assert eng.recommend_equity(Cand("TRND1", D, days_to_earnings=12), b, "bull", probs(bull=1.0)) is None
    rej = eng.rejections[-1]
    assert rej.stage == "earnings" and "12 days" in rej.reasons[0]
    ok = eng.recommend_equity(Cand("TRND1", D, days_to_earnings=60), b, "bull", probs(bull=1.0))
    unknown = eng.recommend_equity(Cand("TRND1", D), b, "bull", probs(bull=1.0))
    assert ok is not None and "spans_earnings" not in ok.flags and "earnings_date_unknown" in unknown.flags
    flagger = engine_with({"trend": 0.9, "mean_reversion": None, "momentum": None, "defensive": None}, earnings_mode="flag")
    assert "spans_earnings" in flagger.recommend_equity(Cand("TRND1", D, days_to_earnings=12), b, "bull", probs(bull=1.0)).flags
    recs = list(audit.read())
    statuses = [r["record"]["final_status"] for r in recs]
    assert statuses == ["rejected:earnings", "recommended", "recommended"]
    snap = recs[0]["record"]["extra"]["snapshot"]
    assert snap["bars_hash"] and snap["candidate"]["days_to_earnings"] == 12 and snap["signals"]["trend"]["stop"] == 96.0
    full = recs[1]["record"]
    assert full["structure"]["stop"] and full["structure"]["target"] and full["quant_score"] == pytest.approx(0.9)


def test_probability_smoothing_is_causal_and_smooths_switches():
    idx = pd.date_range("2026-01-01", periods=40, freq="B")
    raw = pd.DataFrame({r: 0.0 for r in REGIMES}, index=idx)
    raw.iloc[:20, raw.columns.get_loc("bull")] = 1.0
    raw.iloc[20:, raw.columns.get_loc("range")] = 1.0                 # hard flip
    sm = smooth_probabilities(raw, 2)
    np.testing.assert_allclose(sm.sum(axis=1), 1.0)
    pd.testing.assert_frame_equal(smooth_probabilities(raw.iloc[:25], 2), sm.iloc[:25])   # causal
    prev = None
    for _, row in raw.iterrows():
        prev = ema_update(prev, row.to_dict(), 2)
    assert prev == pytest.approx(sm.iloc[-1].to_dict())
    eng = engine_with({"trend": 0.8, "mean_reversion": 0.3, "momentum": None, "defensive": None})
    sigs = {k: s.sig for k, s in eng.strategies.items()}
    conv = lambda P: [eng.blend(sigs, row.to_dict())[0] for _, row in P.iterrows()]
    hard, smooth = np.array(conv(raw)), np.array(conv(sm))
    assert np.abs(np.diff(hard)).max() == pytest.approx(0.5)               # snaps 0.8 -> 0.3
    assert np.abs(np.diff(smooth)).max() < 0.2                              # moves through the change
    assert hard[0] == smooth[0] == pytest.approx(0.8) and smooth[-1] == pytest.approx(0.3, abs=1e-3)
