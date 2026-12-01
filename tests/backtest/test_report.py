"""CHECK 4: full OOS metrics, regime/sleeve/month breakdowns, options stats, SPY benchmark, overfit diagnostic, leak flag."""

from dataclasses import replace

import pandas as pd
import pytest

from adesk.backtest.report import build_report
from adesk.risk.limits import RiskLimits
from backtest_helpers import small_walkforward


@pytest.fixture(scope="module")
def report():
    m, wf = small_walkforward()
    return m, wf, build_report(wf, m.bars("SPY")["close"], RiskLimits())


def test_full_report(report):
    m, wf, r = report
    print("\n" + r.text())
    for k in ("total_return", "cagr", "sharpe", "sortino", "max_drawdown", "max_dd_duration_sessions", "win_rate", "avg_win", "avg_loss",
              "profit_factor", "exposure"):
        assert k in r.performance
    assert r.performance["start"] == wf.curve.index[0] and r.benchmark["sessions"] == r.performance["sessions"]   # identical period
    assert r.regimes["days"].sum() == len(wf.curve)
    assert set(r.sleeves.index) >= {"equity"} and r.months.shape[0] >= 2
    assert "avg_dte_at_entry" in r.options and "assignments" in r.options
    for k in ("tunable_parameters", "configurations_tried", "in_sample_sharpe", "out_of_sample_sharpe", "deflated_sharpe", "verdict"):
        assert k in r.overfit


def test_underperformance_is_reported_not_hidden(report):
    _, _, r = report
    assert any(u.startswith("regime '") for u in r.underperformers), r.underperformers
    assert any(u.startswith("sleeve '") for u in r.underperformers), r.underperformers
    assert "WHERE IT UNDERPERFORMS" in r.text()


def test_implausible_cagr_is_flagged_as_a_suspected_leak(report):
    m, wf, _ = report
    leaky = replace(wf, curve=wf.curve.assign(equity=100_000 * (1.004 ** pd.Series(range(1, len(wf.curve) + 1), index=wf.curve.index))))
    r = build_report(leaky, m.bars("SPY")["close"])
    assert r.performance["cagr"] > 0.60
    assert any("SUSPECTED LEAK" in w for w in r.warnings)
