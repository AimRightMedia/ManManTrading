"""Shared fixtures. No test in this suite touches the network."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "settings.yaml"

DUMMY_ENV = {
    "TS_CLIENT_ID": "dummy-client-id",
    "TS_CLIENT_SECRET": "dummy-client-secret",
    "TS_REFRESH_TOKEN": "dummy-refresh-token",
    "TS_ACCOUNT_ID": "SIM0000000",
    "TS_ENVIRONMENT": "sim",
    "POLYGON_API_KEY": "dummy-polygon-key",
    "ANTHROPIC_API_KEY": "dummy-anthropic-key",
}


@pytest.fixture
def dummy_env_file(tmp_path: Path) -> Path:
    """A throwaway .env populated with obviously fake values."""
    path = tmp_path / ".env"
    path.write_text("".join(f"{k}={v}\n" for k, v in DUMMY_ENV.items()), encoding="utf-8")
    return path


@pytest.fixture
def settings_dict() -> dict:
    return yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def tmp_settings(tmp_path: Path, settings_dict: dict) -> Path:
    """The real settings.yaml, copied into tmp so runtime paths land in tmp."""
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings_dict), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _reset_adesk_logger():
    """Detach adesk handlers after each test so files are closed."""
    yield
    import logging

    logger = logging.getLogger("adesk")
    for h in [h for h in logger.handlers if getattr(h, "_adesk_managed", False)]:
        logger.removeHandler(h)
        h.close()
