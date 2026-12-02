"""Bars are converted from UTC to New York time correctly across both DST transitions."""

from __future__ import annotations

from adesk.data.tradestation import bars_to_frame


def test_close_is_16_00_new_york_on_both_sides_of_dst():
    raw = [{"TimeStamp": t, "Open": 1, "High": 1, "Low": 1, "Close": 1, "TotalVolume": 1} for t in (
        "2026-03-06T21:00:00Z", "2026-03-09T20:00:00Z",      # EST (UTC-5) -> EDT (UTC-4)
        "2026-10-30T20:00:00Z", "2026-11-02T21:00:00Z")]     # EDT -> EST
    df = bars_to_frame(raw)
    assert str(df.index.tz) == "America/New_York"
    assert [(ts.hour, ts.minute) for ts in df.index] == [(16, 0)] * 4
    assert [str(ts.date()) for ts in df.index] == ["2026-03-06", "2026-03-09", "2026-10-30", "2026-11-02"]


def test_duplicates_and_order():
    raw = [{"TimeStamp": "2026-11-03T21:00:00Z", "Close": 2}, {"TimeStamp": "2026-11-02T21:00:00Z", "Close": 1},
           {"TimeStamp": "2026-11-03T21:00:00Z", "Close": 3}]
    df = bars_to_frame(raw)
    assert df["close"].tolist() == [1.0, 3.0] and df.index.is_monotonic_increasing
