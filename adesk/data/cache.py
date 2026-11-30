"""Local DuckDB-backed cache for provider responses.

Future responsibility:
    * Store bars, chains and historical quotes keyed by
      (provider, dataset, symbol, as-of) so repeated runs and backtests
      do not re-download data.
    * Enforce per-dataset TTLs (live quotes short, history effectively
      permanent).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


class DataCache:
    """Read-through cache in front of the data providers."""

    def __init__(self, db_path: Path, default_ttl_seconds: int = 3600) -> None:
        self.db_path = Path(db_path)
        self.default_ttl_seconds = default_ttl_seconds

    @staticmethod
    def make_key(provider: str, dataset: str, symbol: str, as_of: date | None = None) -> str:
        """Deterministic cache key."""
        raise NotImplementedError

    def get(self, key: str) -> pd.DataFrame | None:
        """Return a cached frame, or ``None`` if missing or expired."""
        raise NotImplementedError

    def put(self, key: str, frame: pd.DataFrame, ttl_seconds: int | None = None) -> None:
        """Store a frame under ``key``."""
        raise NotImplementedError

    def purge_expired(self) -> int:
        """Delete expired entries; return the number removed."""
        raise NotImplementedError
