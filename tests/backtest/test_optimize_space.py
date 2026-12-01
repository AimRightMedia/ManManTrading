"""CHECK 1 (unit level): objective, invalid drawdown, capped search space, parameter mapping."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.backtest.optimize import (HARD_MAX_DIMENSIONS, Dimension, Objective, ParamSet, SearchSpace, SearchSpaceError, estimate_runtime)
from adesk.backtest.strategy import StrategyConfig
from adesk.config import load_config


def space(settings_dict):
    return SearchSpace.from_settings(settings_dict["optimize"])


def curve_from(returns):
    eq = 100_000 * np.cumprod(1 + np.asarray(returns))
    idx = pd.Index(pd.bdate_range("2023-01-02", periods=len(eq)).date, name="date")
    return pd.DataFrame({"equity": eq, "n_equity": 1, "n_options": 0, "regime": "bull"}, index=idx)


TR = pd.DataFrame({"pnl": [100.0, -50.0, 80.0, -20.0, 60.0, 30.0], "costs": 1.0})


def test_objective_ranks_and_invalidates():
    i = np.arange(504)
    steady = 0.0006 + 0.003 * np.sign(np.sin(2 * np.pi * i / 10))     # same drift, small swings (drawdown ~1.5%)
    choppy = 0.0006 + 0.008 * np.sign(np.sin(2 * np.pi * i / 20))     # same drift, larger swings (drawdown ~8%)
    crash = steady.copy()
    crash[200:230] = -0.01                                          # a ~26% drawdown: breaches the 18% full stop
    o = Objective()
    a, b, c = (o.score(curve_from(r), TR, 100_000) for r in (steady, choppy, crash))
    assert a["valid"] and b["valid"] and a["score"] > b["score"]
    assert not c["valid"] and c["score"] is None and "full-stop ceiling" in c["reason"]
    few = o.score(curve_from(steady), TR.head(3), 100_000)
    assert not few["valid"] and "not measurable" in few["reason"]


def test_space_from_settings_and_cardinality(settings_dict):
    sp = space(settings_dict)
    assert len(sp.dims) == 7 and sp.cardinality == 3 ** 6 * 2
    print("\n" + sp.describe())
    cands = sp.sample(12, seed=7)
    assert len(set(cands)) == 12 and cands[0] == sp.default() and sp.sample(12, seed=7) == cands


def test_refuses_more_dimensions_than_the_cap():
    dims = tuple(Dimension(f"d{i}", "profit_target_pct", (40, 50), 50) for i in range(4))
    with pytest.raises(SearchSpaceError, match="refusing"):
        SearchSpace(dims, max_dimensions=3)
    with pytest.raises(SearchSpaceError, match="hard cap"):
        SearchSpace(dims[:2], max_dimensions=HARD_MAX_DIMENSIONS + 1)
    with pytest.raises(SearchSpaceError):
        Dimension("x", "profit_target_pct", (40, 50), 45)            # default must be a searched value


def test_config_validation_rejects_oversized_space(tmp_path, settings_dict, dummy_env_file):
    import yaml
    from adesk.config import ConfigError
    s = dict(settings_dict)
    s["optimize"] = dict(s["optimize"], max_dimensions=5)
    p = tmp_path / "settings.yaml"
    p.write_text(yaml.safe_dump(s))
    with pytest.raises(ConfigError, match="refusing"):
        load_config(p, dummy_env_file)


def test_defaults_reproduce_the_live_config_and_values_map(settings_dict, tmp_settings, dummy_env_file):
    from adesk.backtest.runner import _components
    base = _components(load_config(tmp_settings, dummy_env_file))["strategy"]
    sp = space(settings_dict)
    cfg, params = sp.default().configure(base)
    for r, es in base.options.regime_structures.items():
        for e, e2 in zip(es, cfg.options.regime_structures[r]):
            assert e2.get("target_delta") == e.get("target_delta") and e2.get("target_dte") == e.get("target_dte")
    assert cfg.options.income == base.options.income and cfg.risk == base.risk and cfg.equity == base.equity
    assert params.regime_confidence_threshold == 0.5
    p = sp.default().with_value("income_delta_range", 0.24).with_value("profit_target_pct", 65).with_value("atr_stop_scale", 1.2) \
        .with_value("sleeve_allocation", "35/35/30").with_value("income_dte", 45)
    cfg, _ = p.configure(base)
    assert cfg.options.regime_structures["range"][0]["target_delta"] == 0.24
    assert cfg.options.regime_structures["bull"][0]["target_delta"] == 0.18                 # other regimes untouched
    assert all(e["target_dte"] == 45 for es in cfg.options.regime_structures.values() for e in es if e["sleeve"] == "income")
    assert cfg.options.income.profit_target_pct == 65
    assert cfg.equity.strategy_params["trend"]["stop_atr"] == pytest.approx(1.75 * 1.2)
    assert cfg.risk.sleeve_allocations == {"income": 35.0, "asymmetric": 35.0, "equity": 30.0}
    assert base.options.regime_structures["range"][0]["target_delta"] == 0.18             # base never mutated


def test_runtime_estimate(settings_dict):
    e = estimate_runtime(space(settings_dict), 12, 15, 10.0, 90.0, 4)
    assert e["total"] < e["full_grid_nested_instead"]
