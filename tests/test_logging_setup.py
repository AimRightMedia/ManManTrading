from __future__ import annotations

import logging

from adesk.logging_setup import get_logger, register_secret, setup_logging


def _read(tmp_path):
    for h in logging.getLogger("adesk").handlers:
        h.flush()
    return (tmp_path / "adesk.log").read_text(encoding="utf-8")


def test_child_logger_names():
    assert get_logger("risk.engine").name == "adesk.risk.engine"
    assert get_logger("adesk.audit").name == "adesk.audit"


def test_secret_redaction(tmp_path):
    setup_logging(log_dir=tmp_path, console=False)
    register_secret("super-secret-value-123")
    get_logger("t").info("token is %s", "super-secret-value-123", extra={"ctx": {"k": "super-secret-value-123"}})
    text = _read(tmp_path)
    assert "super-secret-value-123" not in text
    assert "token is ***" in text


def test_setup_is_idempotent(tmp_path):
    setup_logging(log_dir=tmp_path, console=True)
    setup_logging(log_dir=tmp_path, console=True)
    managed = [h for h in logging.getLogger("adesk").handlers if getattr(h, "_adesk_managed", False)]
    assert len(managed) == 2  # one file + one console, not duplicated


def test_level_filtering(tmp_path):
    setup_logging(log_dir=tmp_path, level="WARNING", console=False)
    get_logger("t").info("hidden-info")
    get_logger("t").warning("shown-warning")
    text = _read(tmp_path)
    assert "hidden-info" not in text and "shown-warning" in text
