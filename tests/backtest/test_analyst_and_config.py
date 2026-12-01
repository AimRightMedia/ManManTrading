"""The analyst is cached-fixture-only in backtests; settings wire into the backtester."""

from datetime import date

import pytest

from adesk.backtest.costs import CostModel
from adesk.backtest.strategy import FixedRegime, FixtureAnalyst, StrategyConfig, SystemStrategy
from adesk.config import load_config


class _NoScreen:
    def screen(self, *a, **k):
        raise AssertionError


def test_live_analyst_is_refused():
    class LiveAnalyst:                       # anything that is not the point-in-time fixture
        def decisions(self, recs, d):
            return {}
    with pytest.raises(TypeError, match="leak present-day"):
        SystemStrategy(_NoScreen(), FixedRegime(), StrategyConfig(), analyst=LiveAnalyst())


def test_fixture_is_point_in_time_and_veto_only():
    class Rec:
        def __init__(self, rid, sym, strategy, conviction):
            self.recommendation_id, self.symbol, self.strategy, self.conviction = rid, sym, strategy, conviction
    fx = FixtureAnalyst([
        {"as_of": "2024-03-04", "symbol": "AAA", "strategy": "trend", "status": "vetoed", "veto_reason": "binary event"},
        {"as_of": "2024-03-04", "symbol": "BBB", "status": "kept", "multiplier": 3.0},          # cannot RAISE conviction
        {"as_of": "2024-03-05", "symbol": "CCC", "status": "vetoed"},                            # dated after the decision day
    ])
    out = fx.decisions([Rec("a", "AAA", "trend", 0.6), Rec("b", "BBB", "trend", 0.6), Rec("c", "CCC", "trend", 0.6)], date(2024, 3, 4))
    assert not out["a"].included and out["a"].final_conviction == 0
    assert out["b"].final_conviction == pytest.approx(0.6) and out["b"].multiplier == 1.0
    assert "c" not in out                                                                       # tomorrow's record is never read today


def test_settings_build_the_backtester(tmp_settings, dummy_env_file):
    from adesk.backtest.runner import _components

    c = _components(load_config(tmp_settings, dummy_env_file))
    assert c["costs"] == CostModel()                                                            # settings defaults == documented defaults
    assert len(c["grid"]) == 3 and c["engine"].missing_chain_policy == "skip"
    assert c["analyst"] is None and set(c["strategy"].sleeves) == {"income", "asymmetric", "equity"}
    assert c["wf"]["in_sample_days"] == 504 and c["wf"]["out_of_sample_days"] == 126
