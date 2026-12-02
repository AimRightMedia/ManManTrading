"""Position tracking facade: one object that runs a full read-only tracking cycle.

    sync positions + balances  ->  sync fills  ->  match to recommendations  ->  review open positions

Strictly read-only: it only ever calls the GET-only TradeStation client. Exit alerts are advisory messages to the
human; nothing is closed automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

from adesk.track.match import MatchConfig, MatchReport, match_all
from adesk.track.monitor import PositionReview, all_alerts, evaluate_open_positions
from adesk.track.recs import load_history
from adesk.track.store import TrackStore
from adesk.track.sync import FillsResult, SyncResult, sync_fills, sync_positions


@dataclass(frozen=True)
class ExitAlert:
    """Advisory exit message for a tracked position."""

    position_id: str
    symbol: str
    reason: str            # PAST_PROFIT_TARGET | PAST_STOP | INSIDE_MANAGE_DTE_FLOOR | UNPAIRED_SHORT_LEG | UNMATCHED_POSITION | ...
    detail: str
    created_at: datetime


@dataclass
class CycleResult:
    sync: SyncResult
    fills: FillsResult
    matches: MatchReport
    reviews: list[PositionReview]
    alerts: list[ExitAlert] = field(default_factory=list)


class PositionTracker:
    def __init__(self, client: Any, store: TrackStore, account_id: str | None = None, cfg: MatchConfig = MatchConfig(),
                 chain_fn: Any = None, bars_fn: Any = None, spot_fn: Any = None) -> None:
        self.client, self.store, self.account_id, self.cfg = client, store, account_id, cfg
        self.chain_fn, self.bars_fn, self.spot_fn = chain_fn, bars_fn, spot_fn

    def cycle(self, now: datetime | None = None) -> CycleResult:
        now = now or datetime.now(timezone.utc)
        as_of: date = now.date()
        history = load_history(self.store)
        fills = sync_fills(self.client, self.store, account_id=self.account_id, today=as_of)

        def matcher(h: Any) -> str | None:
            from adesk.track.match import match_position_to_recommendation

            m = match_position_to_recommendation(h, history, self.cfg)
            return m.recommendation_id if m else None

        sync = sync_positions(self.client, self.store, self.account_id, now, matcher=matcher)
        report = match_all(sync.snapshot.holdings, history, as_of, self.cfg, self.store)
        held = {k: rid for rid, k in report.taken.items()}
        reviews = evaluate_open_positions(sync.snapshot, history, as_of, self.chain_fn, self.bars_fn, self.spot_fn, matches=held, cfg=self.cfg)
        alerts = [ExitAlert(a.get("symbol", ""), a.get("symbol", ""), a["code"], a["message"], now) for a in all_alerts(reviews)]
        return CycleResult(sync, fills, report, reviews, alerts)
