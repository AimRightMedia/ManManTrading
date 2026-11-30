from __future__ import annotations

from datetime import datetime, timedelta, timezone

from adesk.state import StateStore, SystemState


def test_fresh_state_when_no_snapshot(tmp_path):
    store = StateStore(tmp_path / "state.json", tmp_path / "h.duckdb")
    assert store.load() == SystemState()


def test_snapshot_round_trip(tmp_path):
    store = StateStore(tmp_path / "s" / "state.json", tmp_path / "s" / "h.duckdb")
    st = SystemState(
        last_regime={"label": "bull_quiet", "confidence": 0.81},
        tracked_positions=[{"id": "p1", "symbol": "SPY"}],
        equity_peak=26000.0,
        daily_pnl={"2026-11-27": -120.5},
    )
    store.save(st)
    # simulate restart
    loaded = StateStore(tmp_path / "s" / "state.json", tmp_path / "s" / "h.duckdb").load()
    assert loaded.last_regime == st.last_regime
    assert loaded.tracked_positions == st.tracked_positions
    assert loaded.equity_peak == 26000.0
    assert loaded.daily_pnl == {"2026-11-27": -120.5}
    assert loaded.updated_at is not None
    assert not list((tmp_path / "s").glob(".state-*"))  # no temp files left


def test_unknown_keys_ignored(tmp_path):
    p = tmp_path / "state.json"
    p.write_text('{"equity_peak": 1.0, "from_the_future": true}')
    assert StateStore(p, tmp_path / "h.duckdb").load().equity_peak == 1.0


def test_history_round_trip(tmp_path):
    store = StateStore(tmp_path / "state.json", tmp_path / "h.duckdb")
    store.init_history()
    now = datetime.now(timezone.utc)
    store.record_recommendation({
        "recommendation_id": "r1", "created_at": now - timedelta(days=2), "symbol": "SPY",
        "sleeve": "income", "structure_type": "put_credit_spread", "status": "recommended",
    })
    store.record_recommendation({
        "recommendation_id": "r2", "created_at": now, "symbol": "QQQ", "sleeve": "asymmetric",
        "structure_type": "call_debit_spread", "status": "vetoed", "note": "kept in payload",
    })
    rows = store.load_history()
    assert [r["recommendation_id"] for r in rows] == ["r2", "r1"]
    assert "kept in payload" in rows[0]["payload"]
    assert [r["recommendation_id"] for r in store.load_history(since=now - timedelta(hours=1))] == ["r2"]
