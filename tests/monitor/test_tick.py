"""The cron entry point and the loop-side probes."""

from __future__ import annotations

from datetime import datetime, timezone

from adesk.monitor.cli import monitor_tick
from adesk.monitor.probes import record_cycle
from adesk.monitor.store import MonitorStore
from track_fakes import FakeBroker


def test_monitor_tick_runs_silent_alarm_brief_and_alerts(session, capsys):
    now = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)        # loop silent since yesterday's EOD; brief due
    out = []
    assert monitor_tick(session.config, now, emit=out.append) == 0
    assert "cycle bad" in out[0] and any("brief 2026-12-01 published" in x for x in out)
    m = MonitorStore(session.config.path("paths.monitor_db"), read_only=True)
    sent = m.frame("SELECT kind FROM alerts WHERE status = 'sent'")
    assert "system_silent" in set(sent["kind"]) and "unpaired_leg" in set(sent["kind"])
    assert (session.root / "reports" / "briefs" / "2026-12-01_premarket.md").exists()
    out2 = []
    monitor_tick(session.config, now.replace(minute=35), emit=out2.append)
    assert not any("brief" in x for x in out2)                       # archived once, not again
    assert "sent 0" in out2[0]                                       # same conditions: deduplicated


def test_record_cycle_probes_and_heartbeat(tmp_path):
    b = FakeBroker()
    m = MonitorStore(tmp_path / "p.sqlite")
    record_cycle(m, "intraday", client=b.client, details={"n": 1})
    assert m.last_feed("tradestation")["ok"] and m.last_token()["ok"] and m.last_token()["expires_at"] is not None
    assert m.last_heartbeat(["intraday"])[0] == "intraday"
    b.quote_failures = True
    b.client.max_retries = 0
    record_cycle(m, "intraday", client=b.client)
    f = m.last_feed("tradestation")
    assert not f["ok"] and "503" in f["error"]
