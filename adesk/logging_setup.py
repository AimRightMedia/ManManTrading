"""Structured logging shared by every adesk module.

* Timestamped (UTC, ISO-8601), leveled lines.
* Console (stderr) and a size-rotating file under ``logs/``.
* Structured context: pass ``extra={"ctx": {...}}`` and the key/values are
  appended as ``key=value`` pairs.
* Secret redaction: values registered via :func:`register_secret` (the
  config loader registers every secret) are masked in every record.

Usage::

    from adesk.logging_setup import get_logger
    log = get_logger(__name__)
    log.info("regime classified", extra={"ctx": {"label": "bull_quiet", "p": 0.82}})
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Any

ROOT_LOGGER_NAME = "adesk"
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s%(ctx_str)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S"
_secrets: set[str] = set()
_MANAGED_ATTR = "_adesk_managed"


def register_secret(value: str | None) -> None:
    """Mask ``value`` wherever it would appear in a log line."""
    if value and len(value) >= 4:
        _secrets.add(value)


class _ContextFilter(logging.Filter):
    """Render ``extra={"ctx": {...}}`` and redact registered secrets."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = getattr(record, "ctx", None)
        record.ctx_str = (" | " + " ".join(f"{k}={v}" for k, v in ctx.items())) if isinstance(ctx, dict) and ctx else ""
        if _secrets:
            msg = record.getMessage()
            ctx_str = record.ctx_str
            for s in _secrets:
                msg = msg.replace(s, "***")
                ctx_str = ctx_str.replace(s, "***")
            record.msg, record.args, record.ctx_str = msg, None, ctx_str
        return True


class _UTCFormatter(logging.Formatter):
    converter = time.gmtime

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        return super().formatTime(record, datefmt) + f".{int(record.msecs):03d}Z"


def setup_logging(
    log_dir: Path | str = "logs",
    level: str | int = "INFO",
    console: bool = True,
    file_name: str = "adesk.log",
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 10,
) -> logging.Logger:
    """Configure the ``adesk`` logger. Idempotent: re-calling replaces handlers."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(level if isinstance(level, int) else level.upper())
    logger.propagate = False

    for h in [h for h in logger.handlers if getattr(h, _MANAGED_ATTR, False)]:
        logger.removeHandler(h)
        h.close()

    formatter = _UTCFormatter(_FORMAT, datefmt=_DATEFMT)
    ctx_filter = _ContextFilter()

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        log_path / file_name, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    handlers: list[logging.Handler] = [file_handler]
    if console:
        handlers.append(logging.StreamHandler(sys.stderr))
    for h in handlers:
        h.setFormatter(formatter)
        h.addFilter(ctx_filter)
        setattr(h, _MANAGED_ATTR, True)
        logger.addHandler(h)
    return logger


def setup_from_config(config: Any) -> logging.Logger:
    """Configure logging from a :class:`adesk.config.Config` and register its secrets."""
    for value in config.secrets.values():
        register_secret(value)
    lc = config.section("logging")
    return setup_logging(
        log_dir=config.path("paths.logs_dir"),
        level=lc.get("level", "INFO"),
        console=lc.get("console", True),
        file_name=lc.get("file_name", "adesk.log"),
        max_bytes=int(lc.get("max_bytes", 10 * 1024 * 1024)),
        backup_count=int(lc.get("backup_count", 10)),
    )


def get_logger(name: str) -> logging.Logger:
    """Child logger under ``adesk`` (e.g. ``adesk.risk.engine``)."""
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
