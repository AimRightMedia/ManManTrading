"""A complete, internally consistent 'running session' on disk, produced by the REAL components (offline):

* regime: the HMM regime engine fitted on the synthetic market proxy (model persisted), filtered probabilities -> regime log
* slate: SlateBuilder on real recommendation objects + analyst decisions (written to the audit log)
* risk: RiskEngine.approve_slate (risk report to the audit log, breaker state to state.json)
* tracking: fake TradeStation account synced (positions, fills), recommendation ledger, matches, three synthetic tracks
* monitor store: heartbeats for every scheduled cycle, feed checks, token refreshes, usage

Used by the dashboard / brief / alert / health tests and by scripts/monitor_checkpoints.py.
"""

from __future__ import annotations

import dataclasses
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from adesk.audit import AuditLog
from adesk.config import load_config
from adesk.monitor.health import HealthConfig, expected_cycles
from adesk.monitor.store import MonitorStore
from adesk.rank.slate import RankerConfig, Slate, SlateBuilder
from adesk.regime.engine import RegimeEngine, RegimeModelStore, prepare
from adesk.regime.hmm_regime import RegimeConfig
from adesk.risk.engine import RiskEngine
from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState
from adesk.state import StateStore
from adesk.track.match import MatchConfig, match_all
from adesk.track.recs import ingest_slate
from adesk.track.store import TrackStore
from adesk.track.sync import parse_fills, sync_fills, sync_positions
from adesk.track.tracks import build_tracks
from backtest_sim import BTMarket
from conftest import DUMMY_ENV
from rank_fixtures import AS_OF, SECTOR_OF, decisions_for, make_bars, mixed_set, open_positions
from track_cases import recommendations as tracked_recs
from track_fakes import FakeBroker
from track_sim import synth_history

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 11, 30, 21, 30, tzinfo=timezone.utc)           # Monday, after the EOD cycle


@dataclasses.dataclass
class Session:
    root: Path
    config: Any
    broker: FakeBroker
    slate: Slate
    report: Any
    market: BTMarket
    now: datetime


def _settings(root: Path) -> Path:
    s = yaml.safe_load((ROOT / "settings.yaml").read_text())
    s["paths"] = {k: v for k, v in s["paths"].items()}
    s["analyst"]["enabled"] = False                  # the session itself needs no API key; brief tests inject a scripted LLM
    p = root / "settings.yaml"
    p.write_text(yaml.safe_dump(s))
    (root / ".env").write_text("".join(f"{k}={v}\n" for k, v in DUMMY_ENV.items()))
    return p


def build_session(root: Path, now: datetime = NOW, heartbeats: bool = True, quick: bool = True) -> Session:
    logging.getLogger("adesk").setLevel(logging.CRITICAL)
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config(_settings(root), root / ".env", environ=DUMMY_ENV)
    audit = AuditLog(cfg.path("paths.audit_log"))
    state_store = StateStore(cfg.path("paths.state_snapshot"), cfg.path("paths.history_db"))
    mon = MonitorStore(cfg.path("paths.monitor_db"))

    # ---- regime: real HMM on the synthetic proxy
    m = BTMarket(seed=7, n_per_kind=2)
    spy = m.bars("SPY")
    spy = spy[spy.index.date <= AS_OF]
    rc = RegimeConfig(n_fit_restarts=2, train_lookback_days=756, min_train_days=378, proxy="SPY")
    eng = RegimeEngine(rc, RegimeModelStore(cfg.path("paths.model_dir") / "regime"))
    rstate, diag = eng.update(spy)
    model = eng.store.load_latest("SPY")
    usable, _ = prepare(spy, rc)
    probs = model.filter(usable.loc[model.train_start:]).iloc[-260:]
    for ts, row in probs.iterrows():
        mon.regime(str(row.idxmax()), float(row.max()), {k: float(v) for k, v in row.items()}, float(spy["close"].loc[ts]), ts.to_pydatetime())

    # ---- slate + risk (real builders), written to the audit log
    bars = make_bars()
    eqs, opts = mixed_set()
    positions, chain = open_positions(bars)
    slate = SlateBuilder(RankerConfig(), lambda s: bars[s], sectors=SECTOR_OF, audit=audit, chain_fn=lambda u, d: chain).build_slate(
        AS_OF, eqs, opts, decisions_for(eqs, opts), positions)
    risk = RiskEngine(RiskLimits(), state_store, audit=audit, clusters={e.symbol: e.cluster for e in slate.entries})
    for i, eq in enumerate((101_000.0, 100_400.0, 99_800.0)):                     # a few equity observations for the breakers
        risk.breakers.update(eq, AS_OF - timedelta(days=3 - i))
    structs = [p for p in positions if hasattr(p, "legs")]
    decisions, report, _ = risk.approve_slate(slate.entries, PortfolioState(), 99_800.0, AS_OF, open_structures=structs)
    st = state_store.load()
    st.last_regime = {"label": rstate.label, "confidence": rstate.confidence, "probabilities": rstate.probabilities, "as_of": rstate.as_of.isoformat()}
    st.last_run_at = now.isoformat()
    state_store.save(st)

    # ---- tracking: ledger, broker sync, matches, three tracks
    ts_ = TrackStore(cfg.path("paths.track_db"))
    ingest_slate(ts_, slate.to_dict(), [d.to_dict() for d in decisions], regime=rstate.label,
                 vetoed=[(e, 3) for e in []])
    ts_.upsert_recommendations([r.to_row() for r in tracked_recs()])
    b = FakeBroker()
    sync_fills(b.client, ts_, today=AS_OF)
    res = sync_positions(b.client, ts_, now=now - timedelta(minutes=20))
    from adesk.track.recs import load_history

    match_all(res.snapshot.holdings, load_history(ts_), AS_OF, MatchConfig(), ts_)
    h = synth_history(start=date(2025, 6, 2) if quick else date(2024, 1, 2), end=date(2026, 11, 27), seed=5, market=m)
    hist_store = TrackStore()
    hist_store.upsert_fills(parse_fills(h.orders, "SYNTH"))
    tracks = build_tracks(h.recs, hist_store.fills(), h.marker, h.start, h.end, h.equity)
    for k in tracks.curves:
        from adesk.track.tracks import trades_frame

        ts_.replace_track(k, tracks.curves[k], trades_frame(tracks.trades[k]))
    ts_.close()

    # ---- monitor store: a healthy loop up to ``now``
    if heartbeats:
        hc = HealthConfig.from_config(cfg)
        for d in (AS_OF - timedelta(days=3), AS_OF):
            for kind, t in expected_cycles(d, hc):
                if t <= now:
                    mon.heartbeat(kind, True, {"slate_entries": len(slate.entries)}, ts=t + timedelta(minutes=2))
        mon.heartbeat("sync", True, ts=now - timedelta(minutes=20))
        mon.feed_check("tradestation", True, 180.0, ts=now - timedelta(minutes=10))
        mon.feed_check("polygon", True, 240.0, ts=now - timedelta(minutes=10))
        mon.token_event(True, expires_at=now + timedelta(minutes=15), ts=now - timedelta(minutes=5))
        mon.usage("polygon_calls", 1250, ts=now - timedelta(hours=2))
        mon.usage("analyst_usd", 1.84, ts=now - timedelta(hours=7))
    mon.close()
    return Session(root, cfg, b, slate, report, m, now)
