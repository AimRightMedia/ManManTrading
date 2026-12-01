"""Metric definitions, hand-verified on tiny inputs."""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.backtest import metrics as M


def curve(equity, regimes=None):
    idx = pd.Index([date(2024, 1, 2 + i) for i in range(len(equity))], name="date")
    return pd.DataFrame({"equity": equity, "regime": regimes or ["bull"] * len(equity), "n_equity": 1, "n_options": 0}, index=idx)


def test_drawdown_cagr_sharpe():
    c = curve([110, 99, 121, 108.9])
    p = M.performance(c, pd.DataFrame({"pnl": [10.0, -5.0, 20.0], "costs": [1.0, 1.0, 1.0]}), 100)
    assert p["max_drawdown"] == pytest.approx(0.10)               # 110 -> 99 and 121 -> 108.9
    assert p["max_dd_duration_sessions"] == 1
    assert p["total_return"] == pytest.approx(0.089)
    assert p["cagr"] == pytest.approx(1.089 ** (252 / 4) - 1)
    r = pd.Series([0.10, -0.10, 121 / 99 - 1, -0.10])
    assert p["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert p["win_rate"] == pytest.approx(2 / 3) and p["profit_factor"] == pytest.approx(6.0) and p["costs"] == 3


def test_regime_attribution_uses_the_regime_acted_on():
    c = curve([101, 102.01, 100.99], regimes=["bull", "bear", "bear"])
    t = pd.DataFrame({"pnl": [5.0], "regime": ["bull"]})
    g = M.by_regime(c, t, 100)
    # day 1 return happened under no prior decision; day 2 under 'bull' (decided day 1); day 3 under 'bear'
    assert g.loc["bull", "days"] == 1 and g.loc["bull", "compounded_return"] == pytest.approx(0.01)
    assert g.loc["bear", "compounded_return"] == pytest.approx(100.99 / 102.01 - 1)


def test_deflated_sharpe_penalizes_more_trials():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0008, 0.01, 750))
    trials = list(rng.normal(1.0, 0.5, 50))
    one = M.deflated_sharpe(r, trials[:1], 1)
    many = M.deflated_sharpe(r, trials, 50)
    assert one["sr0_annual"] == 0 and many["sr0_annual"] > 0
    assert many["dsr"] < one["dsr"] and one["dsr"] == pytest.approx(one["psr"])


def test_option_stats():
    t = pd.DataFrame([
        {"kind": "option", "direction": "credit", "premium": 200.0, "gross_pnl": 100.0, "entry_dte": 40, "exit_dte": 21, "assigned_legs": 0,
         "action": "close", "pct_of_max_profit": 0.5, "exit_reason": "time_exit_21dte: x", "costs": 2.6, "pnl": 97.4},
        {"kind": "option", "direction": "credit", "premium": 100.0, "gross_pnl": -400.0, "entry_dte": 35, "exit_dte": 0, "assigned_legs": 1,
         "action": "expire", "pct_of_max_profit": -4.0, "exit_reason": "expiration: assigned", "costs": 2.6, "pnl": -402.6},
        {"kind": "option", "direction": "debit", "premium": 300.0, "gross_pnl": 150.0, "entry_dte": 60, "exit_dte": 30, "assigned_legs": 0,
         "action": "close", "pct_of_max_profit": 0.3, "exit_reason": "profit_target: x", "costs": 2.6, "pnl": 147.4},
    ])
    s = M.option_stats(t)
    assert s["premium_collected"] == 300 and s["premium_capture_pct"] == pytest.approx(-1.0) and s["premium_paid"] == 300
    assert s["assignments"] == 1 and s["avg_days_held_dte"] == pytest.approx((19 + 35 + 30) / 3)
    assert s["avg_pct_of_max_profit"] == pytest.approx((0.5 - 4.0 + 0.3) / 3)


def test_benchmark_buys_at_prior_close():
    idx = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    b = M.benchmark(pd.Series([100.0, 110.0, 99.0], index=idx), [date(2024, 1, 2), date(2024, 1, 3)], 1000)
    assert b["total_return"] == pytest.approx(-0.01) and b["max_drawdown"] == pytest.approx(0.10)
