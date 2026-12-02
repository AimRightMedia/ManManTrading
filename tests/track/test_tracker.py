"""The PositionTracker facade runs a whole read-only cycle against the fake broker."""

from datetime import datetime, timezone

from adesk.track.store import TrackStore
from adesk.track.tracker import PositionTracker
from track_fakes import FakeBroker


def test_cycle_end_to_end_is_get_only():
    b = FakeBroker()
    res = PositionTracker(b.client, TrackStore()).cycle(datetime(2026, 11, 30, 21, tzinfo=timezone.utc))
    assert res.fills.new == 4 and len(res.sync.snapshot.structures) == 5
    assert any(a.reason == "UNPAIRED_SHORT_LEG" for a in res.alerts)
    assert all(r.action for r in res.reviews)
    assert not hasattr(b.api, "post")                       # the fake session has no write method at all...
    assert {c[1].split("/")[-1] for c in b.api.calls} <= {"accounts", "balances", "positions", "historicalorders"}   # ...and only these were read
