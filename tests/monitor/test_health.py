"""Phase 4 / CHECK 4: stale heartbeat + silent-system alarm, token freshness, EOD recap deviations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import pytest

from adesk.monitor.alerts import AlertConfig, Alerter, from_health
from adesk.monitor.health import BAD, OK, HealthConfig, health_report, last_expected_cycle, silent_check
from adesk.monitor.store import MonitorStore
from adesk.report.eod import generate_recap, recap_due
from monitor_session import NOW
from track_fakes import FakeBroker


class Sink:
    def __init__(self):
        self.msgs = []

    def deliver(self, m):
        from adesk.report.channels import DeliveryResult

        self.msgs.append(m)
        return [DeliveryResult("test", True)]


@pytest.fixture(scope="module")
def hc(session):
    return HealthConfig.from_config(session.config)


def _store(session):
    return MonitorStore(session.config.path("paths.monitor_db"), read_only=True)


def test_healthy_session_is_all_green(session, hc):
    rep = health_report(_store(session), NOW, hc, breaker={"level": "normal"})
    assert rep.status == OK, [(c.name, c.value) for c in rep.problems]


def test_stopped_loop_flags_stale_heartbeat_and_fires_silent_alarm(session, hc):
    later = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)      # next day, 10:30 ET: premarket + 1 intraday cycle never ran
    m = _store(session)
    chk = silent_check(m, later, hc)
    assert chk.status == BAD and "SILENT" in chk.value and "intraday" in chk.value and chk.action
    rep = health_report(m, later, hc, breaker={"level": "normal"})
    assert rep.problems[0].name == "cycle" and rep.problems[0].status == BAD     # shown first, in red
    sink = Sink()
    res = Alerter(MonitorStore(session.root / "alerts.sqlite"), sink, AlertConfig()).process(from_health(m, later, AlertConfig(), chk), later)
    assert [a.kind for a in res.sent] == ["system_silent"] and sink.msgs[0].urgency == "urgent"
    assert "restart" in sink.msgs[0].body


def test_no_alarm_outside_the_schedule(session, hc):
    sat = datetime(2026, 12, 5, 17, 0, tzinfo=timezone.utc)
    exp = last_expected_cycle(sat, hc)
    assert exp is not None and exp[0] == "eod" and exp[1].date() == date(2026, 12, 4)    # Friday's EOD is the latest due cycle
    m = MonitorStore(session.root / "weekend.sqlite")
    m.heartbeat("eod", ts=exp[1] + timedelta(minutes=1))
    assert silent_check(m, sat, hc).status == OK


def test_expired_token_is_flagged(session, hc, tmp_path):
    m = MonitorStore(tmp_path / "t.sqlite")
    m.token_event(True, expires_at=NOW - timedelta(minutes=1), ts=NOW - timedelta(minutes=21))
    assert health_report(m, NOW, hc).get("token").status == BAD
    m.token_event(True, expires_at=NOW + timedelta(seconds=60), ts=NOW)
    assert health_report(m, NOW, hc).get("token").status != OK                  # inside the refresh margin
    m.token_event(False, error="invalid_grant", ts=NOW)
    t = health_report(m, NOW, hc).get("token")
    assert t.status == BAD and "login" in t.action

    @dataclass
    class Tok:
        expires_at: float

    live = health_report(m, NOW, hc, token=Tok(NOW.timestamp() - 5)).get("token")
    assert live.status == BAD and live.value == "EXPIRED"


def test_feed_and_budget_checks(tmp_path, hc):
    m = MonitorStore(tmp_path / "f.sqlite")
    m.feed_check("tradestation", False, None, "HTTP 503", ts=NOW)
    m.usage("polygon_calls", hc.polygon_daily_call_budget * 0.9, ts=NOW)
    m.usage("analyst_usd", hc.analyst_daily_budget_usd * 1.1, ts=NOW)
    r = health_report(m, NOW, hc)
    assert r.get("feed:tradestation").status == BAD and r.get("polygon_quota").status != OK and r.get("analyst_cost").status == BAD


def test_eod_recap_deviation_section(session):
    from adesk.monitor.data import DashboardData

    d = DashboardData(session.config, client=FakeBroker().client, account_id="SIM1234567", now=lambda: NOW)
    r = generate_recap(date(2026, 11, 30), session.config, d, live=True)
    dev = {x["recommendation_id"]: x for x in r.sections["deviations"]}
    assert set(dev) == {"REC-EXACT", "REC-LATE"}
    late = dev["REC-LATE"]
    assert late["recommended_qty"] == 50 and late["actual_qty"] == 40 and late["size_diff"] == -10
    assert late["modeled_entry"] == 405.0 and late["actual_entry"] == 410.0 and late["entry_slippage_dollars"] == pytest.approx(200.0)
    assert dev["REC-EXACT"]["strike_diff"] == 0 and dev["REC-EXACT"]["size_diff"] == 0
    md = r.markdown
    assert "## Recommended vs actual (deviations)" in md and "50 -> 40 (-10)" in md and "405.0 -> 410.0" in md
    assert len(r.sections["recommended"]) == 5 and r.sections["pnl_by_sleeve"]["manual"] != 0
    assert any("close_naked" in f for f in r.sections["flags"])


def test_recap_schedule(session, tmp_path):
    m = MonitorStore(tmp_path / "r.sqlite")
    assert recap_due(datetime(2026, 12, 1, 21, 30, tzinfo=timezone.utc), session.config, m) is None    # 16:30 ET
    assert recap_due(datetime(2026, 12, 1, 21, 45, tzinfo=timezone.utc), session.config, m) == date(2026, 12, 1)
