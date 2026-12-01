"""Persistent system state so the system restarts without losing context.

Two stores:
    * ``state.json`` -- a small JSON snapshot of mutable context: last
      regime, tracked positions, equity peak, daily P&L, breaker flags.
      Written atomically (temp file + ``os.replace``).
    * ``history.duckdb`` -- recommendation history, one row per
      recommendation, queryable with SQL for the dashboard and reviews.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

STATE_SCHEMA_VERSION = 1

HISTORY_DDL = """
CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id VARCHAR PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL,
    run_id            VARCHAR,
    symbol            VARCHAR NOT NULL,
    sleeve            VARCHAR NOT NULL,
    structure_type    VARCHAR NOT NULL,
    rank              INTEGER,
    quant_score       DOUBLE,
    regime_label      VARCHAR,
    regime_confidence DOUBLE,
    max_loss          DOUBLE,
    max_profit        DOUBLE,
    sized_quantity    INTEGER,
    analyst_decision  VARCHAR,
    status            VARCHAR NOT NULL,
    payload           JSON
)
"""

HISTORY_COLUMNS: tuple[str, ...] = (
    "recommendation_id", "created_at", "run_id", "symbol", "sleeve", "structure_type", "rank",
    "quant_score", "regime_label", "regime_confidence", "max_loss", "max_profit", "sized_quantity",
    "analyst_decision", "status", "payload",
)


@dataclass
class SystemState:
    """Everything the system must remember between runs."""

    schema_version: int = STATE_SCHEMA_VERSION
    updated_at: str | None = None
    last_regime: dict[str, Any] | None = None          # label, confidence, probabilities, as_of
    regime_model_trained_at: str | None = None
    tracked_positions: list[dict[str, Any]] = field(default_factory=list)
    equity_peak: float | None = None
    daily_pnl: dict[str, float] = field(default_factory=dict)  # ISO date -> P&L in USD
    recommendations_today: dict[str, int] = field(default_factory=dict)  # ISO date -> count
    drawdown_halt_active: bool = False                  # the 18%-from-peak full stop (manual reset required)
    full_stop_at: str | None = None
    full_stop_reason: str | None = None
    day_start_equity: dict[str, float] = field(default_factory=dict)  # ISO date -> equity at the first observation of the day
    last_equity: float | None = None
    breaker_events: list[dict[str, Any]] = field(default_factory=list)
    last_run_at: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SystemState:
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class StateStore:
    """Load/save the JSON snapshot and the DuckDB recommendation history."""

    def __init__(self, snapshot_path: Path | str, history_db_path: Path | str) -> None:
        self.snapshot_path = Path(snapshot_path)
        self.history_db_path = Path(history_db_path)
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_db_path.parent.mkdir(parents=True, exist_ok=True)

    # -- JSON snapshot -----------------------------------------------------
    def load(self) -> SystemState:
        """Return saved state, or a fresh one on first run."""
        if not self.snapshot_path.exists():
            return SystemState()
        data = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        return SystemState.from_dict(data)

    def save(self, state: SystemState) -> None:
        """Atomically write the snapshot."""
        state.updated_at = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(dataclasses.asdict(state), indent=2, sort_keys=True, default=str)
        fd, tmp = tempfile.mkstemp(dir=self.snapshot_path.parent, prefix=".state-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.snapshot_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # -- DuckDB history ----------------------------------------------------
    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(str(self.history_db_path))
        con.execute(HISTORY_DDL)
        return con

    def init_history(self) -> None:
        """Create the history table if needed."""
        self._connect().close()

    def record_recommendation(self, row: dict[str, Any]) -> None:
        """Insert one recommendation row (unknown keys go into ``payload``)."""
        values = {c: row.get(c) for c in HISTORY_COLUMNS if c != "payload"}
        extra = {k: v for k, v in row.items() if k not in HISTORY_COLUMNS}
        values["payload"] = json.dumps(row.get("payload", extra), default=str)
        if values.get("created_at") is None:
            values["created_at"] = datetime.now(timezone.utc)
        cols = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        con = self._connect()
        try:
            con.execute(f"INSERT INTO recommendations ({cols}) VALUES ({marks})", list(values.values()))
        finally:
            con.close()

    def load_history(self, since: datetime | None = None) -> list[dict[str, Any]]:
        """Return history rows (newest first), optionally since a timestamp."""
        con = self._connect()
        try:
            sql = "SELECT * FROM recommendations"
            params: list[Any] = []
            if since is not None:
                sql += " WHERE created_at >= ?"
                params.append(since)
            sql += " ORDER BY created_at DESC"
            cur = con.execute(sql, params)
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]
        finally:
            con.close()
