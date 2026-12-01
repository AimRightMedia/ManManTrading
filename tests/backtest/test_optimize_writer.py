"""CHECK 4 (unit level): the written settings.yaml carries provenance, loads cleanly, and encodes exactly the evaluated config."""

import shutil
from pathlib import Path

import pytest

from adesk.backtest.opt_report import PROVENANCE_BEGIN, SettingsWriteRefused, monte_carlo, write_settings
from adesk.backtest.optimize import SearchSpace
from adesk.backtest.runner import _components
from adesk.config import load_config
from conftest import SETTINGS_PATH


def test_written_settings_load_and_match(tmp_path, dummy_env_file):
    target = tmp_path / "settings.yaml"
    shutil.copy(SETTINGS_PATH, target)
    cfg0 = load_config(target, dummy_env_file)
    sp = SearchSpace.from_settings(cfg0.section("optimize"))
    base = _components(cfg0)["strategy"]
    p = sp.default().with_value("income_delta_range", 0.24).with_value("income_dte", 30).with_value("profit_target_pct", 65) \
        .with_value("atr_stop_scale", 1.2).with_value("regime_confidence", 0.6).with_value("sleeve_allocation", "55/25/20")
    out = write_settings(target, p, {"window": "2019-07-03..2026-11-27", "oos_cagr": "1.0%", "mc_max_dd_p95": "12.0%"}, base, synthetic=True,
                         live_settings_path=SETTINGS_PATH, env_file=dummy_env_file)
    text = target.read_text()
    assert text.startswith(PROVENANCE_BEGIN) and "mc_max_dd_p95: 12.0%" in text and "optimized_at:" in text
    assert "# Min credit as % of width" in text                                  # comments preserved
    cfg1 = load_config(target, dummy_env_file)                                   # loads cleanly (validation included)
    expect, sparams = p.configure(base)
    got = _components(cfg1)["strategy"]
    assert got.options.regime_structures == expect.options.regime_structures
    assert got.options.income.profit_target_pct == 65
    assert got.equity.strategy_params == expect.equity.strategy_params
    assert got.risk.sleeve_allocations == {"income": 55.0, "asymmetric": 25.0, "equity": 20.0}
    assert cfg1.get("equity.confidence_threshold") == 0.6 and cfg1.get("options.confidence_threshold") == 0.6
    assert not any("NOT FOUND" in c for c in out["changes"])
    # rewriting replaces (not stacks) the provenance block
    write_settings(target, p, {"run": 2}, base, synthetic=True, live_settings_path=SETTINGS_PATH, env_file=dummy_env_file)
    assert target.read_text().count(PROVENANCE_BEGIN) == 1


def test_synthetic_results_never_overwrite_live_settings(dummy_env_file):
    sp = SearchSpace.from_settings(load_config(SETTINGS_PATH, dummy_env_file).section("optimize"))
    with pytest.raises(SettingsWriteRefused):
        write_settings(SETTINGS_PATH, sp.default(), {}, None, synthetic=True, live_settings_path=SETTINGS_PATH)
