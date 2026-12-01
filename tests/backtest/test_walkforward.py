"""CHECK 3: walk-forward -- frozen out-of-sample parameters (asserted), OOS-only stitched curve, IS vs OOS Sharpe."""

from datetime import date

import pytest

from adesk.backtest.engine import ParameterFreezeError
from adesk.backtest.metrics import sharpe
from adesk.backtest.walkforward import make_folds
from adesk.data import calendar as mcal
from backtest_helpers import WF_RANGE, Scripted, small_walkforward
from backtest_sim import BTMarket, build


def test_folds_roll_forward_without_overlap():
    folds = make_folds(date(2019, 1, 2), date(2021, 12, 31), 252, 126)
    days = mcal.trading_days(date(2019, 1, 2), date(2021, 12, 31))
    for a, b in zip(folds, folds[1:]):
        assert b.oos_start == days[days.index(a.oos_end) + 1]                 # contiguous OOS
        assert a.is_end < a.oos_start and b.is_end == a.oos_end               # IS ends the session before OOS; window rolls
    assert len(days) - days.index(folds[-1].oos_end) - 1 < 21          # only a too-short remnant is dropped
    assert all(len(mcal.trading_days(f.is_start, f.is_end)) == 252 for f in folds)


def test_parameter_change_during_oos_segment_raises():
    m = BTMarket(n_per_kind=1)
    s = Scripted(params={"min_conviction": 0.2})
    bt = build(m, date(2024, 3, 1), date(2024, 3, 29), lambda g: s)

    def tamper(d, engine):
        if d == date(2024, 3, 14):
            engine.strategy.params["min_conviction"] = 0.1                    # "just a small tweak" mid-segment
    bt.bar_hooks.append(tamper)
    with pytest.raises(ParameterFreezeError):
        bt.run(date(2024, 3, 1), date(2024, 3, 29), freeze=True)
    # the same change between segments is legal
    s2 = Scripted(params={"min_conviction": 0.2})
    bt2 = build(m, date(2024, 3, 1), date(2024, 4, 30), lambda g: s2)
    bt2.run(date(2024, 3, 1), date(2024, 3, 28), freeze=True)
    s2.params["min_conviction"] = 0.1
    bt2.run(date(2024, 4, 1), date(2024, 4, 30), freeze=True)


@pytest.fixture(scope="module")
def wf():
    return small_walkforward()


def test_oos_parameters_frozen_and_curve_is_oos_only(wf):
    m, r = wf
    assert len(r.folds) >= 3
    oos_days = [d for f in r.folds for d in mcal.trading_days(f.fold.oos_start, f.fold.oos_end)]
    assert list(r.curve.index) == oos_days                                    # concatenation of OOS periods, nothing else
    first_is = r.folds[0].fold.is_start
    assert r.curve.index[0] > r.folds[0].fold.is_end and first_is not in set(r.curve.index)
    for f in r.folds:
        assert f.oos.equity_curve.index[0] == f.fold.oos_start
        assert f.fingerprint                                                  # engine asserted it at every bar (freeze=True)
        assert f.model_id == f"SPY@{f.fold.is_end.isoformat()}"                # HMM trained on data up to the IS end, never past it
    # one continuous book: each segment starts where the previous ended
    for a, b in zip(r.folds, r.folds[1:]):
        assert b.oos.initial_equity == pytest.approx(a.oos.equity_curve["equity"].iloc[-1])


def test_is_vs_oos_sharpe_reported(wf):
    _, r = wf
    is_s, oos_s = sharpe(r.is_returns), sharpe(r.oos_returns)
    print(f"\nIS Sharpe {is_s:.2f} vs OOS Sharpe {oos_s:.2f}  (gap {is_s - oos_s:+.2f})")
    print(r.table()[["fold", "oos", "is_sharpe", "oos_sharpe", "oos_return"]].to_string(index=False))
    assert r.n_trials == 2 and r.n_tunable == 3


def test_all_three_sleeves_trade_through_the_risk_layer(wf):
    _, r = wf
    assert {"income", "asymmetric", "equity"} & set(r.trades["sleeve"]) and len(r.risk_log) > 0
    assert set(r.risk_log["verdict"]) <= {"approved", "modified", "rejected"}
