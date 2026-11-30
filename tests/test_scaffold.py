"""Scaffold smoke test: imports, config, logging, and the no-execution guarantee.

No network calls are made anywhere in this file.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

import pytest

import adesk
from adesk.config import ConfigError, load_config
from adesk.logging_setup import get_logger, setup_logging

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = PROJECT_ROOT / "adesk"

# Built by concatenation so this test file does not itself contain the token
# it forbids (keeps a repo-wide grep clean too).
FORBIDDEN_TOKEN = "order" + "execution"


def _all_module_names() -> list[str]:
    names = ["adesk"]
    for info in pkgutil.walk_packages(adesk.__path__, prefix="adesk."):
        names.append(info.name)
    return sorted(names)


ALL_MODULES = _all_module_names()


# -- 1. every module imports ---------------------------------------------------
@pytest.mark.parametrize("module_name", ALL_MODULES)
def test_every_module_imports(module_name: str) -> None:
    importlib.import_module(module_name)


def test_every_declared_subpackage_exists_with_a_stub() -> None:
    for sub in adesk.SUBPACKAGES:
        pkg_dir = PACKAGE_DIR / sub
        assert (pkg_dir / "__init__.py").is_file(), f"{sub} missing __init__.py"
        stubs = [p for p in pkg_dir.glob("*.py") if p.name != "__init__.py"]
        assert stubs, f"{sub} has no stub module"
        for stub in stubs:
            mod = importlib.import_module(f"adesk.{sub}.{stub.stem}")
            assert mod.__doc__ and len(mod.__doc__.strip()) > 40, f"{mod.__name__} needs a responsibility docstring"


def test_data_package_has_required_modules() -> None:
    for name in ("tradestation", "polygon", "cache"):
        assert (PACKAGE_DIR / "data" / f"{name}.py").is_file()


def test_expected_module_count() -> None:
    # 14 subpackages, each with >=1 stub, plus top-level infrastructure.
    assert len(ALL_MODULES) >= 1 + 14 * 2 + 6


# -- 2. settings.yaml loads and validates against a dummy .env -------------------
def test_settings_yaml_loads_and_validates(tmp_settings: Path, dummy_env_file: Path) -> None:
    config = load_config(tmp_settings, dummy_env_file, environ={})
    assert config.ts_environment == "sim"
    assert config.get("regime.n_states") == 5
    assert config.secrets.polygon_api_key == "dummy-polygon-key"
    assert "dummy" not in repr(config.secrets)


def test_real_settings_file_validates(dummy_env_file: Path) -> None:
    load_config(PROJECT_ROOT / "settings.yaml", dummy_env_file, environ={})


def test_validator_fails_loudly_without_secrets(tmp_settings: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as exc:
        load_config(tmp_settings, tmp_path / "does-not-exist.env", environ={})
    msg = str(exc.value)
    for name in ("TS_CLIENT_ID", "TS_CLIENT_SECRET", "TS_REFRESH_TOKEN", "TS_ACCOUNT_ID", "POLYGON_API_KEY", "ANTHROPIC_API_KEY"):
        assert name in msg


# -- 3. logger writes a line -----------------------------------------------------
def test_logger_writes_to_file(tmp_path: Path) -> None:
    setup_logging(log_dir=tmp_path / "logs", level="INFO", console=False)
    get_logger("scaffold").info("scaffold smoke line", extra={"ctx": {"phase": 5}})
    for h in get_logger("adesk").handlers:
        h.flush()
    text = (tmp_path / "logs" / "adesk.log").read_text(encoding="utf-8")
    assert "scaffold smoke line" in text
    assert "INFO" in text and "adesk.scaffold" in text and "phase=5" in text


# -- 4. architectural guarantee: recommendations only, never orders ---------------
def _scanned_files() -> list[Path]:
    files = [p for p in PACKAGE_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [PROJECT_ROOT / n for n in ("main.py", "settings.yaml", "requirements.txt")]
    return files


def test_no_module_contains_forbidden_token() -> None:
    offenders = []
    for path in _scanned_files():
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        if FORBIDDEN_TOKEN in text:
            offenders.append(str(path))
        # also catch the token split by "_", "-", spaces or camel case on one line
        for line in text.splitlines():
            if FORBIDDEN_TOKEN in re.sub(r"[^a-z]", "", line):
                offenders.append(f"{path}: {line.strip()}")
    assert not offenders, f"forbidden token found: {offenders}"


def test_no_execution_module_exists() -> None:
    assert not (PACKAGE_DIR / "execution").exists()
    assert not any("execution" in m.split(".")[-1] for m in ALL_MODULES)
    assert "execution" not in adesk.SUBPACKAGES


def test_no_third_party_tradestation_package() -> None:
    reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    pinned = [ln.split("==")[0].strip() for ln in reqs.splitlines() if ln.strip() and not ln.startswith("#")]
    assert not any("tradestation" in p for p in pinned)


def test_tradestation_client_is_get_only() -> None:
    from adesk.data import tradestation

    assert tradestation.ALLOWED_HTTP_METHODS == frozenset({"GET"})
    assert all(p.startswith(("/v3/marketdata/", "/v3/brokerage/accounts")) for p in tradestation.ALLOWED_PATH_PREFIXES)
