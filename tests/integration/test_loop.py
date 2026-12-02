"""Loop Phase 1 / CHECK 1: one cycle per mode; one decision line per symbol; management before entries; scheduler
over a holiday week with heartbeats and an independent background token refresh."""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from adesk.data import calendar as mcal
from adesk.monitor.store import MonitorStore
from adesk.pipeline import Scheduler
from loop_sim import PREMARKET, build_world


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("loop"))


@pytest.fixture(scope="module")
def premarket(world):
    return world.pipeline.run_cycle("premarket")


def test_premarket_runs_every_step_in_order(premarket):
    r = premarket
    assert r.ok and not r.errors, r.errors
    order = ["probe", "sync", "regime", "manage", "breakers", "screen", "recommend", "rank", "risk", "ledger", "brief", "alerts"]
    idx = [next(i for i, s in enumerate(r.steps) if s.startswith(name)) for name in order]
    assert idx == sorted(idx), r.steps                                   # management is evaluated before any new entry
    assert r.new_entries_allowed and r.outputs["slate"].entries and r.outputs["brief"]


def test_one_decision_line_per_symbol(premarket, world):
    syms = premarket.symbols()
    assert len(syms) == len(set(syms))
    held = {h.symbol for h in premarket.outputs["snapshot"].holdings}
    screened = {e.symbol for e in premarket.outputs["slate"].entries}
    assert held | screened <= set(syms)
    for d in premarket.decisions:
        assert {"symbol", "regime", "conviction", "sleeve", "action", "reason"} <= set(d) and d["action"] and d["reason"]
    mgmt = [i for i, d in enumerate(premarket.decisions) if d["action"].startswith("manage:")]
    new = [i for i, d in enumerate(premarket.decisions) if not d["action"].startswith("manage:")]
    assert max(mgmt) < min(new)                                           # management lines come first
    lines = [json.loads(l) for l in world.config.path("paths.decision_log").read_text().splitlines()]
    assert [l["record"]["symbol"] for l in lines if l["record"]["cycle_id"] == premarket.cycle_id] == syms


def test_premarket_outputs_ledger_and_brief(premarket, world):
    from adesk.track.recs import load_history
    from adesk.track.store import TrackStore

    ts = TrackStore(world.config.path("paths.track_db"))
    hist = load_history(ts)
    ts.close()
    approved = {d["recommendation_id"] for d in premarket.decisions if d["action"] == "recommend"}
    assert approved and approved <= {h.recommendation_id for h in hist}
    md = open(premarket.outputs["brief"]).read()
    assert md.index("## 3. Management actions") < md.index("## 4. New recommendations")
    assert any(m.kind == "brief" for m in world.sent)


def test_intraday_marks_and_alerts_only(world):
    world.set_now(PREMARKET + timedelta(hours=3))                         # 11:30 ET
    r = world.pipeline.run_cycle("intraday")
    assert r.ok and r.steps == ["probe", "sync", "manage", "alerts"]
    assert "slate" not in r.outputs and all(d["action"].startswith("manage:") for d in r.decisions)
    world.set_now(PREMARKET)


def test_postclose_tracks_and_recap(world, premarket):
    world.set_now(datetime(2026, 11, 25, 21, 20, tzinfo=timezone.utc))
    r = world.pipeline.run_cycle("postclose")
    assert r.ok and not r.errors, r.errors
    assert "tracks" in r.steps and r.outputs["recap"]
    assert "Recommended vs actual" in open(r.outputs["recap"]).read()
    world.set_now(PREMARKET)


def test_scheduler_over_thanksgiving_week(tmp_path):
    w = build_world(tmp_path, now=datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc))   # Wed 07:00 ET
    t_end = datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc)
    tm = w.broker.client.token_manager
    tm.proactive_refresh_after_seconds = 0.02                              # make the background refresh fire during the run
    tm.get_token()
    base = tm.refresh_count

    def wait(seconds):                                                     # virtual time, plus a little real time for the refresh thread
        w.set_now(w.clock["now"] + timedelta(seconds=max(seconds, 0)))
        time.sleep(0.01)
        return False

    sch = Scheduler(w.pipeline, now=lambda: w.clock["now"], wait=wait)
    ran = sch.run(until=t_end, signals=False)
    days = {}
    for mode, t in ran:
        days.setdefault(t.astimezone(mcal.MARKET_TZ).date(), []).append(mode)
    assert date(2026, 11, 26) not in days                                  # Thanksgiving: no cycles
    wed, fri = days[date(2026, 11, 25)], days[date(2026, 11, 27)]
    assert wed[0] == "premarket" and wed[-1] == "postclose" and wed.count("intraday") == 13
    assert fri[0] == "premarket" and fri[-1] == "postclose" and fri.count("intraday") == 7      # early close 13:00: intraday stops
    m = MonitorStore(w.config.path("paths.monitor_db"), read_only=True)
    hb = m.frame("SELECT kind, ok FROM heartbeats WHERE kind IN ('premarket','intraday','eod')")
    assert len(hb) == len(ran) and hb["ok"].all()                          # one heartbeat per cycle, all ok
    assert tm.refresh_count > base and tm._thread is None                   # refreshed in the background, stopped on exit
