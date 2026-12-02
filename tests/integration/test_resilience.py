"""Loop Phase 2 / CHECK 2: injected failures, stale-data guards, graceful shutdown and restart."""

from __future__ import annotations

import json
import os
import signal
from datetime import datetime, timedelta, timezone

import pytest

from adesk.data.polygon import PolygonRateLimitError
from adesk.data.tradestation import TradeStationAPIError
from adesk.monitor.store import MonitorStore
from adesk.pipeline import DataGuard, LoopConfig, Pipeline, Scheduler, is_transient, retry
from adesk.state import StateStore
from loop_sim import PREMARKET, build_world


def _by_symbol(rep):
    return {d["symbol"]: d for d in rep.decisions}


@pytest.fixture
def world(tmp_path):
    return build_world(tmp_path)


def test_failed_request_for_one_symbol_is_isolated(world):
    sc = world.pipeline.screener()
    real = sc.screen

    def screen_then_arm(*a, **k):                     # the failure hits the CANDIDATE stage (after screening)
        out = real(*a, **k)
        world.provider.fail_quote["CHOP0"] = RuntimeError("connection reset by peer")
        return out

    sc.screen = screen_then_arm
    r = world.pipeline.run_cycle("premarket")
    d = _by_symbol(r)
    err = next(e for e in r.errors if e["symbol"] == "CHOP0")
    assert r.ok and err["where"] == "option_chain" and "connection reset" in err["error"]           # logged with context
    assert d["CHOP0"]["action"] in ("skipped:error", "recommend", "rejected:risk", "no_signal")       # its equity idea is unaffected
    assert not any(e.symbol == "CHOP0" and e.kind == "option" for e in (r.outputs["slate"].entries if r.outputs.get("slate") else []))
    assert d["XLE"]["action"] in ("recommend", "rejected:risk")                       # the other name still went through
    world.provider.fail_quote.clear()
    sc.screen = real
    assert world.pipeline.run_cycle("premarket").ok                                    # and the loop keeps cycling


def test_transient_500_is_retried_and_recovers(world):
    world.provider.fail_once["XLE"] = TradeStationAPIError(500, "Internal Server Error", "/v3/marketdata/barcharts/XLE")
    r = world.pipeline.run_cycle("premarket")
    assert r.ok and not r.errors and _by_symbol(r)["XLE"]["action"] in ("recommend", "rejected:risk")
    assert is_transient(TradeStationAPIError(503, "x", "/p")) and not is_transient(TradeStationAPIError(404, "x", "/p"))


def test_malformed_chain_suppresses_options_but_keeps_equity_and_alerts(world):
    world.provider.malformed_chain.add("CHOP0")
    r = world.pipeline.run_cycle("premarket")
    assert r.ok and any("CHOP0: malformed chain" in s for s in r.outputs["stale"])
    slate = r.outputs.get("slate")
    assert not any(e.symbol == "CHOP0" and e.kind == "option" for e in (slate.entries if slate else []))
    assert r.outputs["data_alert"].kind == "feed_failure" and "CHOP0" in r.outputs["data_alert"].detail


def test_stale_quote_skips_new_recommendation_for_that_name(world):
    world.provider.stale_quote.add("XLE")
    r = world.pipeline.run_cycle("premarket")
    d = _by_symbol(r)
    assert d["XLE"]["action"] == "skipped:stale_data" and "predates the last session" in d["XLE"]["reason"]
    assert not any(e.symbol == "XLE" for e in (r.outputs["slate"].entries if r.outputs.get("slate") else []))
    assert any(x["action"].startswith("manage:") for x in r.decisions)                    # open positions still managed


def test_polygon_quota_exhaustion_is_not_retried_and_is_reported(world):
    class Poly:
        request_count = 0

        def get(self, path, params=None):
            self.request_count += 1
            raise PolygonRateLimitError("429 quota exhausted")

    world.pipeline.polygon = Poly()
    r = world.pipeline.run_cycle("premarket")
    assert r.ok and r.outputs["feeds"]["polygon"] is False and world.pipeline.polygon.request_count == 1    # no retry storm
    m = MonitorStore(world.config.path("paths.monitor_db"), read_only=True)
    assert not m.last_feed("polygon")["ok"] and "quota" in m.last_feed("polygon")["error"]
    assert r.new_entries_allowed                                                       # Polygon is not a live-recommendation feed


def test_broker_feed_down_suppresses_entries_but_still_manages(world):
    world.pipeline.run_cycle("premarket")                                              # a good cycle persists a snapshot
    world.broker.quote_failures = True
    world.broker.client.max_retries = 0

    def down(*a, **k):
        raise TradeStationAPIError(503, "Service Unavailable", "/v3/brokerage/accounts/x/positions")

    world.broker.client.get_positions = down
    r = world.pipeline.run_cycle("premarket")
    assert r.ok and not r.new_entries_allowed and "TradeStation feed is down" in r.suppressed
    assert r.outputs["positions_stale"] and "fallback" in " ".join(r.steps)
    mg = [d for d in r.decisions if d["action"].startswith("manage:")]
    assert mg and all(d["reason"].startswith("[positions from last sync]") for d in mg)
    assert "slate" not in r.outputs and _by_symbol(r)["SPY"]["action"].startswith("manage")
    m = MonitorStore(world.config.path("paths.monitor_db"), read_only=True)
    assert len(m.frame("SELECT * FROM alerts WHERE kind = 'feed_failure'")) >= 1


def test_cycle_level_exception_never_escapes(world, monkeypatch):
    monkeypatch.setattr(world.pipeline, "_regime", lambda rep: (_ for _ in ()).throw(MemoryError("boom")))
    r = world.pipeline.run_cycle("premarket")
    assert not r.ok and "MemoryError" in r.error
    m = MonitorStore(world.config.path("paths.monitor_db"), read_only=True)
    assert m.last_heartbeat(["premarket"], ok_only=False) and not m.last_heartbeat(["premarket"], ok_only=True)   # failed beat


def test_retry_backoff_schedule():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("read timed out")
        return "ok"

    assert retry(flaky, attempts=3, backoff=1.5, sleep=sleeps.append) == "ok" and sleeps == [1.5, 3.0]
    with pytest.raises(ValueError):
        retry(lambda: (_ for _ in ()).throw(ValueError("bad input")), attempts=3, sleep=sleeps.append)


def test_data_guard_rules():
    now = datetime(2026, 11, 25, 16, 0, tzinfo=timezone.utc)                         # 11:00 ET, market open
    g = DataGuard(LoopConfig(quote_max_age_seconds=900), lambda: now)
    assert g.quote({"bid": 1, "ask": 1.1, "ts": now - timedelta(minutes=5)}, "X") is None
    assert "min old" in g.quote({"bid": 1, "ask": 1.1, "ts": now - timedelta(minutes=30)}, "X")
    assert "two-sided" in g.quote({"bid": 0, "ask": 1.1}, "X")
    import pandas as pd

    bars = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-11-20 16:00", tz="America/New_York")]))
    assert "older than" in g.bars(bars, "X")


def test_graceful_shutdown_and_restart_with_full_context(tmp_path):
    w = build_world(tmp_path, now=datetime(2026, 11, 25, 13, 20, tzinfo=timezone.utc))
    p = w.pipeline
    # trip the 18% full stop so we can prove the breaker survives the restart
    p.risk.breakers.update(150_000.0, datetime(2026, 11, 20).date())
    p.risk.breakers.update(120_000.0, datetime(2026, 11, 24).date())
    assert StateStore(w.config.path("paths.state_snapshot"), w.config.path("paths.history_db")).load().drawdown_halt_active
    sch = Scheduler(p, now=lambda: w.clock["now"], wait=lambda s: (w.set_now(w.clock["now"] + timedelta(seconds=max(s, 0))), False)[1])
    real = p.run_cycle

    def cycle_then_interrupt(mode):
        rep = real(mode)
        os.kill(os.getpid(), signal.SIGINT)                    # SIGINT arrives during the cycle; the cycle has finished cleanly
        return rep

    p.run_cycle = cycle_then_interrupt
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        ran = sch.run(until=datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc), signals=True)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    assert len(ran) == 1 and p.stop_requested                  # exactly the in-flight cycle, then a clean exit
    st = StateStore(w.config.path("paths.state_snapshot"), w.config.path("paths.history_db")).load()
    assert st.last_regime and st.last_run_at and st.drawdown_halt_active and len(st.tracked_positions) == 6
    # ---- restart: same stores, new process-equivalent
    from adesk.report.channels import Channels

    p2 = Pipeline(w.config, w.broker.client, w.provider, screener=p._screener, channels=Channels({"channels": {}}, tmp_path), sectors=w.market.sectors,
                  now=lambda: w.clock["now"], sleep=lambda s: None, regime_engine=p._regime_engine)
    assert p2.state.last_regime == st.last_regime and p2.state.drawdown_halt_active
    r = p2.run_cycle("premarket")
    assert r.ok and any("full_stop" in s for s in r.suppressed)                                # breaker intact: no new entries
    assert r.outputs["sync_changes"] == 0                                                      # nothing re-counted as "new"
    st2 = StateStore(w.config.path("paths.state_snapshot"), w.config.path("paths.history_db")).load()
    assert len(st2.tracked_positions) == 6 and sorted(x["key"] for x in st2.tracked_positions) == sorted(x["key"] for x in st.tracked_positions)
