"""Append-only JSONL audit trail.

Every recommendation ever produced is written here with its full input
snapshot: regime label and probabilities, features, quant score, the LLM
analyst's input and output, and the risk verdict. This is the raw material
for post-hoc analysis ("what did the system know when it said this?").

Guarantees:
    * The file is only ever opened in append mode. There is no API to
      rewrite, truncate or delete records.
    * Each record is one self-contained JSON line, flushed and fsync'd.
    * Every record carries a ``schema_version``, ``audit_id`` and UTC
      ``logged_at`` timestamp.

The analyst keeps its own separate :class:`AuditLog` instance pointed at
``paths.analyst_audit_log``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import uuid
from collections.abc import Iterator
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


@dataclasses.dataclass
class AuditRecord:
    """Full input snapshot for one recommendation decision."""

    recommendation_id: str
    symbol: str
    sleeve: str
    structure: dict[str, Any]
    regime: dict[str, Any]                    # label, confidence, probabilities
    features: dict[str, Any]
    quant_score: float | None
    llm_input: dict[str, Any] | None
    llm_output: dict[str, Any] | None
    risk_verdict: dict[str, Any]
    final_status: str                         # recommended | vetoed | risk_rejected | ...
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    if hasattr(obj, "tolist"):  # numpy arrays
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


class AuditLog:
    """Append-only JSONL writer/reader."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: AuditRecord | dict[str, Any], kind: str = "recommendation") -> str:
        """Append one record; returns its ``audit_id``."""
        body = dataclasses.asdict(record) if isinstance(record, AuditRecord) else dict(record)
        audit_id = uuid.uuid4().hex
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "audit_id": audit_id,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "record": body,
        }
        line = json.dumps(envelope, default=_json_default, sort_keys=True, separators=(",", ":"))
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:  # append mode ONLY
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return audit_id

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self.read()

    def read(self) -> Iterator[dict[str, Any]]:
        """Yield every record in write order."""
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    def count(self) -> int:
        return sum(1 for _ in self.read())
