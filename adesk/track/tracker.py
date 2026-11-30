"""Position and recommendation tracker.

Future responsibility:
    * Sync the operator's actual positions from TradeStation (read-only)
      and link them to the recommendations that suggested them.
    * Mark positions to market; maintain equity peak and daily P&L for the
      circuit breakers.
    * Generate *exit alerts* (profit target hit, stop hit, time exit
      reached, regime flipped). These are advisory messages to the human;
      nothing is closed automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

    from adesk.state import SystemState


@dataclass(frozen=True)
class ExitAlert:
    """Advisory exit message for a tracked position."""

    position_id: str
    symbol: str
    reason: str  # e.g. "profit_target", "stop", "time_exit", "regime_change"
    detail: str
    created_at: datetime


class PositionTracker:
    """Keeps tracked positions in :class:`adesk.state.SystemState` current."""

    def __init__(self, state: SystemState, config: Any) -> None:
        self.state = state
        self.config = config

    def sync_from_broker(self, positions: pd.DataFrame) -> None:
        """Reconcile broker positions with tracked recommendations."""
        raise NotImplementedError

    def mark_to_market(self, quotes: pd.DataFrame) -> None:
        """Update marks, unrealized P&L, equity peak and daily P&L."""
        raise NotImplementedError

    def check_exits(self, now: datetime) -> list[ExitAlert]:
        """Evaluate every tracked position against its exit plan."""
        raise NotImplementedError
