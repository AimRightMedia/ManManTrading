from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from adesk.config import ConfigError, load_config

from conftest import DUMMY_ENV


def _write(tmp_path: Path, settings: dict) -> Path:
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return p


def test_environ_overrides_env_file(tmp_settings, dummy_env_file):
    cfg = load_config(tmp_settings, dummy_env_file, environ={"POLYGON_API_KEY": "from-real-env"})
    assert cfg.secrets.polygon_api_key == "from-real-env"


def test_ts_environment_override(tmp_settings, tmp_path):
    cfg = load_config(tmp_settings, tmp_path / "none", environ={**DUMMY_ENV, "TS_ENVIRONMENT": "live"})
    assert cfg.ts_environment == "live"


def test_invalid_ts_environment(tmp_settings, tmp_path):
    with pytest.raises(ConfigError, match="TS environment"):
        load_config(tmp_settings, tmp_path / "none", environ={**DUMMY_ENV, "TS_ENVIRONMENT": "paper"})


def test_placeholder_values_count_as_missing(tmp_settings, tmp_path):
    env = {**DUMMY_ENV, "POLYGON_API_KEY": "your-polygon-api-key"}
    with pytest.raises(ConfigError, match="POLYGON_API_KEY"):
        load_config(tmp_settings, tmp_path / "none", environ=env)


def test_anthropic_key_optional_when_analyst_disabled(tmp_path, settings_dict):
    settings_dict["analyst"]["enabled"] = False
    env = {k: v for k, v in DUMMY_ENV.items() if k != "ANTHROPIC_API_KEY"}
    load_config(_write(tmp_path, settings_dict), tmp_path / "none", environ=env)


def test_missing_setting_is_named(tmp_path, settings_dict):
    del settings_dict["risk"]["sector_cap_pct"]
    del settings_dict["regime"]["min_confidence"]
    with pytest.raises(ConfigError) as exc:
        load_config(_write(tmp_path, settings_dict), tmp_path / "none", environ=DUMMY_ENV)
    assert "risk.sector_cap_pct" in str(exc.value)
    assert "regime.min_confidence" in str(exc.value)
    assert len(exc.value.problems) == 2


def test_sleeves_must_sum_to_100(tmp_path, settings_dict):
    settings_dict["sleeves"]["income"]["allocation_pct"] = 50
    with pytest.raises(ConfigError, match="sum to 100"):
        load_config(_write(tmp_path, settings_dict), tmp_path / "none", environ=DUMMY_ENV)


def test_unknown_regime_label_rejected(tmp_path, settings_dict):
    settings_dict["income"]["allowed_regimes"] = ["moon_phase"]
    with pytest.raises(ConfigError, match="unknown regime label"):
        load_config(_write(tmp_path, settings_dict), tmp_path / "none", environ=DUMMY_ENV)


def test_inverted_range_rejected(tmp_path, settings_dict):
    settings_dict["income"]["dte_min"] = 60
    with pytest.raises(ConfigError, match="income.dte_min"):
        load_config(_write(tmp_path, settings_dict), tmp_path / "none", environ=DUMMY_ENV)


def test_missing_settings_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml", environ=DUMMY_ENV)


def test_documented_defaults(settings_dict):
    s = settings_dict
    assert s["regime"]["n_states"] == 5
    assert [s["sleeves"][k]["allocation_pct"] for k in ("income", "asymmetric", "equity")] == [45, 35, 20]
    assert (s["income"]["short_delta_min"], s["income"]["short_delta_max"]) == (0.15, 0.20)
    assert (s["income"]["dte_min"], s["income"]["dte_max"]) == (30, 45)
    assert s["income"]["profit_target_pct_of_max_credit"] == 50
    assert s["income"]["time_exit_dte"] == 21
    assert (s["asymmetric"]["dte_min"], s["asymmetric"]["dte_max"]) == (45, 90)
    assert s["asymmetric"]["min_reward_to_risk"] == 2.5
    assert s["asymmetric"]["time_exit_dte"] == 21
    assert 1.5 <= s["equity"]["atr_stop_multiple"] <= 2.0
    assert s["account"]["environment"] == "sim"


def test_settings_yaml_contains_no_secrets():
    text = (Path(__file__).resolve().parent.parent / "settings.yaml").read_text()
    for marker in ("sk-ant-", "hooks.slack.com", "discord.com/api/webhooks"):
        assert marker not in text
