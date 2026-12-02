"""Phase 4 / CHECK 4: open-position management recommendations and alerts."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.track.monitor import all_alerts, evaluate_open_positions
from track_cases import monitor_cases


@pytest.fixture(scope="module")
def reviews():
    snap, recs = monitor_cases()
    return {r.symbol + ("" if r.kind == "option" or r.symbol not in ("TSLA",) else ""): r for r in evaluate_open_positions(snap, recs)}


def test_past_profit_target_closes(reviews):
    r = reviews["AAA"]
    assert r.action == "close_target" and r.recommendation_id == "M-AAA" and "target" in r.reason
    assert r.unrealized_pnl == pytest.approx(70.0) and any(a["code"] == "PAST_PROFIT_TARGET" for a in r.alerts)


def test_past_stop_closes(reviews):
    r = reviews["BBB"]
    assert r.action == "close_stop" and "stop" in r.reason and any(a["code"] == "PAST_STOP" for a in r.alerts)
    assert r.unrealized_pnl == pytest.approx(-130.0)


def test_inside_dte_floor_closes(reviews):
    r = reviews["CCC"]
    assert r.dte == 10 and r.action == "close_dte_floor" and r.severity == "critical"
    assert any(a["code"] == "INSIDE_MANAGE_DTE_FLOOR" for a in r.alerts)


def test_equity_stop_and_target(reviews):
    assert reviews["EQS"].action == "close_stop" and reviews["EQT"].action == "close_target"


def test_naked_and_unmatched_alerts(reviews):
    assert reviews["TSLA"].action == "close_naked" and reviews["TSLA"].severity == "critical"
    codes = {(a["symbol"], a["code"]) for a in all_alerts(list(reviews.values()))}
    assert ("TSLA", "UNPAIRED_SHORT_LEG") in codes and ("ZZZ", "UNMATCHED_POSITION") in codes and ("TSLA", "UNMATCHED_POSITION") in codes
    assert reviews["ZZZ"].action == "review"
    assert all_alerts(list(reviews.values()))[0]["severity"] == "critical"


def test_plan_reanchored_to_actual_fill():
    snap, recs = monitor_cases()
    import dataclasses

    recs = [dataclasses.replace(r, entry_price=-2.00) if r.recommendation_id == "M-AAA" else r for r in recs]   # modeled 2.00 credit, got 1.00
    r = {x.symbol: x for x in evaluate_open_positions(snap, recs)}["AAA"]
    assert r.plan_source == "plan re-anchored to your fill" and r.action == "hold"          # target scaled to 0.25: 0.30 is not there yet


def test_adjust_stop_with_bars():
    snap, recs = monitor_cases()
    idx = pd.bdate_range("2026-10-01", "2026-11-30", tz="America/New_York")
    close = np.linspace(48, 58, len(idx))
    bars = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6}, index=idx)
    import dataclasses

    from datetime import datetime, timezone

    snap.equities = [dataclasses.replace(e, last=58.0, opened_at=datetime(2026, 11, 16, 15, tzinfo=timezone.utc)) for e in snap.equities if e.symbol == "EQS"]
    snap.structures = []
    held = {snap.equities[0].key: "M-EQS"}                       # a match persisted by an earlier sync
    (r,) = evaluate_open_positions(snap, recs, date(2026, 11, 30), bars_fn=lambda s: bars, matches=held)
    assert r.action == "adjust_stop" and ("breakeven" in r.reason or "trail" in r.reason)
