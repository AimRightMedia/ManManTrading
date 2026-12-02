"""CLI handlers: ``track-sync`` (one read-only tracking cycle) and ``track-report`` (three tracks + degradation)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from adesk.track.analysis import Expectations
from adesk.track.match import MatchConfig
from adesk.track.recs import load_history
from adesk.track.report import changes_text, matches_text, reviews_text, snapshot_text, tracks_text
from adesk.track.store import TrackStore


def _store(config: Any) -> TrackStore:
    return TrackStore(config.path("paths.track_db"))


def _match_cfg(config: Any) -> MatchConfig:
    return MatchConfig.from_settings((config.section("track") or {}).get("match"))


def track_sync(config: Any, emit: Any = print) -> int:
    from adesk.data.tradestation import TradeStationClient
    from adesk.track.tracker import PositionTracker

    client = TradeStationClient.from_config(config)
    with _store(config) as store:
        res = PositionTracker(client, store, config.secrets.ts_account_id, _match_cfg(config),
                              spot_fn=lambda s: float((client.get_quotes([s]).get(s) or {}).get("last", float("nan")))).cycle()
        emit(snapshot_text(res.sync.snapshot))
        emit("\nCHANGES SINCE LAST SYNC\n" + changes_text(res.sync))
        emit(f"\nFILLS: {res.fills.fetched} fetched since {res.fills.since}, {res.fills.new} new" + (f"\n  WARNING: {res.fills.gap_warning}" if res.fills.gap_warning else ""))
        emit("\n" + matches_text(res.matches))
        emit("\nOPEN POSITION REVIEW (advisory -- nothing is closed automatically)\n" + reviews_text(res.reviews))
    return 2 if any(a.reason == "UNPAIRED_SHORT_LEG" for a in res.alerts) else 0


def track_report(config: Any, start: date, end: date, equity: float | None = None, emit: Any = print) -> int:
    from adesk.backtest.runner import _components
    from adesk.data.polygon import PolygonHistorical
    from adesk.data.provider import PolygonProvider
    from adesk.track.tracks import ProviderMarker, build_tracks, plot_tracks

    marker = ProviderMarker(PolygonProvider(PolygonHistorical.from_config(config)))
    costs = _components(config)["costs"]
    with _store(config) as store:
        history = load_history(store)
        if equity is None:
            equity = (config.section("track") or {}).get("start_equity")
        if equity is None:
            r = store.con.execute("SELECT equity FROM balances ORDER BY ts LIMIT 1").fetchone()
            equity = float(r[0]) if r else float(config.get("account.manual_equity"))
        ts = build_tracks(history, store.fills(), marker, start, end, float(equity), costs, cfg=_match_cfg(config), store=store)
        exp = Expectations.latest(config.root / "reports")
        emit(tracks_text(ts, exp))
        out = Path(config.root / "reports") / f"track_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
        out.mkdir(parents=True, exist_ok=True)
        emit(f"\nplot: {plot_tracks(ts, out / 'tracks.png')}")
    return 0
