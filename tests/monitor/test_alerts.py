"""Phase 3 / CHECK 3: every alert type fires with an action + link, routed by urgency; dedupe; digest batching."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from adesk.monitor.alerts import KINDS, Alert, AlertConfig, Alerter, from_health, from_regime, from_reviews, from_risk, from_slate
from adesk.monitor.health import Check
from adesk.monitor.store import MonitorStore
from adesk.report.channels import Channels, UnsafeDestination, _check_destination
from adesk.track.monitor import evaluate_open_positions
from track_cases import monitor_cases

NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
CFG = AlertConfig(dashboard_url="https://desk.example.com", digest_interval_minutes=60)


class Sink:
    def __init__(self):
        self.msgs = []

    def deliver(self, msg):
        from adesk.report.channels import DeliveryResult

        self.msgs.append(msg)
        return [DeliveryResult("test", True, "ok")]


def harness(store):
    """One trigger for every alert type."""
    snap, recs = monitor_cases()
    reviews = evaluate_open_positions(snap, recs)
    slate = {"entries": [
        {"rank": 1, "recommendation_id": "R-HI", "symbol": "AAA", "kind": "option", "conviction": 0.91,
         "trade": {"structure": "put_credit_spread", "economics": {"max_loss": 350.0},
                   "legs": [{"right": "put", "strike": 95, "quantity": -1, "expiration": "2027-01-15"}, {"right": "put", "strike": 90, "quantity": 1, "expiration": "2027-01-15"}]}},
        {"rank": 2, "recommendation_id": "R-LO", "symbol": "BBB", "kind": "equity", "conviction": 0.40,
         "trade": {"direction": "long", "entry": 10.0, "stop": 9.0, "target": 13.0}}]}
    report = {"as_of": "2026-12-01", "breaker": {"level": "halt", "daily_drawdown_pct": 5.4, "peak_drawdown_pct": 7.0, "reasons": ["daily loss 5.4% >= 5%"]},
              "utilization": {"delta": {"used": 1800.0, "limit": 1500.0, "pct": 120.0}, "vega": {"used": 10.0, "limit": 100.0, "pct": 10.0}}}
    store.token_event(False, error="invalid_grant: refresh token revoked", ts=NOW - timedelta(minutes=3))
    store.feed_check("polygon", False, None, "HTTP 503", ts=NOW - timedelta(minutes=2))
    rl = pd.DataFrame({"ts": pd.to_datetime(["2026-11-30 21:00", "2026-12-01 14:30"], utc=True), "label": ["range", "bear"], "confidence": [0.8, 0.86],
                       "probs": [{"range": 0.8, "bear": 0.2}, {"bear": 0.86, "range": 0.14}], "proxy_close": [100.0, 97.0]})
    silent = Check("cycle", "bad", "SILENT: intraday cycle due 2026-12-01 14:30 UTC never completed", "last completed cycle: premarket 90 min ago",
                   "the main loop has stopped: restart it")
    return [*from_health(store, NOW, CFG, silent), *from_risk(report, CFG), *from_reviews(reviews, CFG), *from_slate(slate, CFG, {"R-HI": 2}),
            *from_regime(rl, CFG)]


@pytest.fixture
def store(tmp_path):
    return MonitorStore(tmp_path / "m.sqlite")


def test_every_alert_type_fires_with_action_and_link(store):
    alerts = harness(store)
    assert {a.kind for a in alerts} == set(KINDS)
    for a in alerts:
        assert a.action and a.title and a.detail, a
        assert a.link == f"https://desk.example.com/?page={KINDS[a.kind][1]}"
    assert [a.data["recommendation_id"] for a in alerts if a.kind == "new_high_conviction"] == ["R-HI"]   # below threshold: no alert


def test_urgent_bypass_batching_and_digest(store):
    sink = Sink()
    al = Alerter(store, sink, CFG)
    res = al.process(harness(store), NOW)
    urgent = {a.kind for a in res.sent}
    assert urgent == {k for k, (u, _) in KINDS.items() if u}                            # stops, breakers, naked legs... went out now
    assert all(m.urgency == "urgent" and "ACTION:" in m.body and m.link for m in sink.msgs)
    assert {a.kind for a in res.queued} == {k for k, (u, _) in KINDS.items() if not u}   # the rest waits
    n_before = len(sink.msgs)
    dig = al.flush_digest(NOW)
    assert dig is not None and len(sink.msgs) == n_before + 1                             # ONE message for all queued items
    assert dig.meta["count"] == len(res.queued) and all(a.title in dig.body for a in res.queued)
    assert al.flush_digest(NOW + timedelta(minutes=5)) is None                            # nothing queued


def test_same_condition_five_times_alerts_once(store):
    sink = Sink()
    al = Alerter(store, sink, CFG)
    a = Alert("stop_hit", "stop:OP:X", "STOP hit: 1x X", "cost to close 2.30 >= stop 2.00", "close 1x X at the open", state="close_stop", link="l")
    results = [al.process([a], NOW + timedelta(minutes=10 * i)) for i in range(5)]
    assert [len(r.sent) for r in results] == [1, 0, 0, 0, 0] and sum(len(r.deduped) for r in results) == 4
    assert len(sink.msgs) == 1
    assert len(store.frame("SELECT * FROM alerts WHERE status = 'deduped'")) == 4
    later = al.process([a], NOW + timedelta(hours=25))                                     # outside the dedupe window: alerts again
    assert len(later.sent) == 1


def test_state_change_reescalates(store):
    al = Alerter(store, Sink(), CFG)
    halve = Alert("breaker_trip", "breaker:2026-12-01", "Circuit breaker: HALVE", "d", "a", state="halve")
    halt = Alert("breaker_trip", "breaker:2026-12-01", "Circuit breaker: HALT", "d", "a", state="halt")
    assert len(al.process([halve], NOW).sent) == 1 and len(al.process([halve], NOW + timedelta(minutes=5)).deduped) == 1
    assert len(al.process([halt], NOW + timedelta(minutes=10)).sent) == 1                  # worse state: re-alert


def test_digest_interval_and_storm_valve(store):
    sink = Sink()
    al = Alerter(store, sink, AlertConfig(digest_interval_minutes=60, max_urgent_per_hour=2))
    norm = [Alert("profit_target", f"target:{i}", f"t{i}", "d", "a") for i in range(3)]
    al.process(norm[:2], NOW)
    assert al.flush_digest(NOW) is not None
    al.process(norm[2:], NOW + timedelta(minutes=10))
    assert al.flush_digest(NOW + timedelta(minutes=10)) is None                           # interval not elapsed: keep batching
    assert al.flush_digest(NOW + timedelta(minutes=61)) is not None
    storm = [Alert("stop_hit", f"stop:{i}", f"s{i}", "d", "a") for i in range(4)]
    r = al.process(storm, NOW + timedelta(minutes=70))
    assert len(r.sent) == 2 and len(r.queued) == 2                                        # overflow folds into the digest, not lost


def test_channels_never_target_a_broker(tmp_path):
    for bad in ("http://hooks.example.com/x", "https://api.tradestation.com/v3/orderexecution/orders", "https://sim-api.tradestation.com/x"):
        with pytest.raises(UnsafeDestination):
            _check_destination(bad)
    assert _check_destination("https://hooks.slack.com/services/T/B/x")
    ch = Channels({"channels": {"webhook": {"enabled": True, "url_env": "H"}}}, tmp_path, environ={"H": "https://api.tradestation.com/v3/x"}, echo=lambda s: None)
    from adesk.report.channels import Message

    (r,) = ch.deliver(Message("alert", "t", "b"))
    assert not r.ok and "UnsafeDestination" in r.detail


def test_email_channel(tmp_path):
    sent = []

    class FakeSMTP:
        def __init__(self, host, port):
            self.host = host

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def login(self, u, p):
            sent.append(("login", u))

        def send_message(self, m):
            sent.append(("msg", m["Subject"], m["To"]))

    ch = Channels({"channels": {"email": {"enabled": True, "smtp_host_env": "H", "smtp_user_env": "U", "smtp_password_env": "P", "to_env": "T"}}}, tmp_path,
                  smtp_factory=FakeSMTP, environ={"H": "smtp.example.com", "U": "me", "P": "pw", "T": "me@example.com"})
    from adesk.report.channels import Message

    (r,) = ch.deliver(Message("alert", "STOP hit", "b", "urgent"))
    assert r.ok and sent == [("login", "me"), ("msg", "[URGENT] STOP hit", "me@example.com")]
