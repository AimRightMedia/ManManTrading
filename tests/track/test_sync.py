"""Phase 1: OSI parsing, structure reassembly, position + fill sync, reconciliation."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from adesk.track.osi import OSIParseError, parse_osi
from adesk.track.positions import BrokerLeg, EquityHolding, parse_positions, reassemble
from adesk.track.store import TrackStore
from adesk.track.sync import parse_fills, reconcile, sync_fills, sync_positions
from track_fakes import AS_OF, FakeBroker, opt, stk

NOW = datetime(2026, 11, 30, 21, tzinfo=timezone.utc)


def test_osi_both_forms():
    a, b = parse_osi("SPY 241220P602.5"), parse_osi("SPY   241220P00602500")
    assert a == b and a.underlying == "SPY" and a.expiration == date(2024, 12, 20) and a.right == "put" and a.strike == 602.5
    assert parse_osi("BRK.B 250117C400").underlying == "BRK.B"
    assert parse_osi(a.occ) == a and parse_osi(a.ts) == a
    for bad in ("SPY", "SPY 2412P5", ""):
        with pytest.raises(OSIParseError):
            parse_osi(bad)


def _legs(rows):
    eq, legs, bad = parse_positions(rows)
    assert not bad
    return eq, legs


def test_reassembles_vertical_condor_diagonal_and_flags_naked():
    b = FakeBroker()
    eq, legs = _legs(b.positions)
    st = {s.structure: s for s in reassemble(legs, eq, cash=40_000)}
    assert set(st) == {"put_credit_spread", "iron_condor", "diagonal", "covered_call", "unpaired_short_put"}
    pcs = st["put_credit_spread"]
    assert pcs.quantity == 2 and [l.strike for l in pcs.legs] == [560, 555] and pcs.entry_net == pytest.approx(-1.05)
    assert [l.strike for l in st["iron_condor"].legs] == [440, 450, 540, 550] and st["iron_condor"].quantity == 1
    assert st["diagonal"].legs[0].expiration > st["diagonal"].legs[1].expiration
    naked = st["unpaired_short_put"]
    assert naked.naked and naked.flags[0]["severity"] == "critical" and "NAKED" in naked.flags[0]["message"]


def test_partial_quantities_split_and_cash_secured_put():
    eq, legs = _legs([opt("XYZ 270115P100", -3, 2.0, 1.0, 1.1), opt("XYZ 270115P95", 2, 1.2, 0.6, 0.7)])
    st = reassemble(legs, eq, cash=50_000)
    names = sorted((s.structure, s.quantity) for s in st)
    assert names == [("cash_secured_put", 1), ("put_credit_spread", 2)]           # 2-lot spread + 1 short put covered by cash
    st = reassemble(legs, eq, cash=0)
    assert any(s.naked and s.quantity == 1 for s in st)                         # same leg with no cash: naked


def test_debit_vertical_and_short_call_without_shares_is_naked():
    eq, legs = _legs([opt("ABC 270115C50", 1, 3.0, 3.5, 3.7), opt("ABC 270115C55", -1, 1.2, 1.3, 1.4), opt("DEF 270115C80", -1, 2, 2, 2.2),
                      stk("DEF", 50, 70, 71)])
    st = {s.structure: s for s in reassemble(legs, eq)}
    assert "call_debit_spread" in st and st["call_debit_spread"].entry_net == pytest.approx(1.8)
    assert "unpaired_short_call" in st                                          # 50 shares do not cover 100


def test_sync_positions_persists_and_reconciles_changes():
    b, s = FakeBroker(), TrackStore()
    r1 = sync_positions(b.client, s, now=NOW, matcher=lambda h: "R1" if h.symbol == "SPY" else None)
    assert r1.snapshot.equity == 125_000 and r1.snapshot.buying_power == 80_000
    ev = {(c.event, c.symbol) for c in r1.changes}
    assert ("new", "SPY") in ev and ("manual", "TSLA") in ev and ("manual", "SPY") not in ev
    assert len(s.frame("SELECT * FROM position_snapshots")) == 7
    # next sync: MSFT sold, SPY spread reduced to 1 lot, new equity bought
    b.positions = [p for p in b.positions if p["Symbol"] != "MSFT"]
    for p in b.positions:
        if p["Symbol"].startswith("SPY "):
            p["Quantity"] = "1"
    b.positions.append(stk("AMZN", 10, 200, 201))
    r2 = sync_positions(b.client, s, now=NOW + timedelta(hours=1))
    ev = {(c.event, c.symbol): c for c in r2.changes}
    assert ("closed", "MSFT") in ev and ("new", "AMZN") in ev
    assert ev[("size_change", "SPY")].prev_qty == 2 and ev[("size_change", "SPY")].new_qty == 1
    assert len(s.frame("SELECT * FROM position_events")) == len(r1.changes) + len(r2.changes)


def test_sync_fills_persists_dedupes_and_skips_unfilled():
    b, s = FakeBroker(), TrackStore()
    r = sync_fills(b.client, s, today=AS_OF)
    assert r.new == 4 and r.fetched == 4                     # the cancelled order is ignored
    f = s.fills()
    spread = f[f["order_id"] == "1001"]
    assert list(spread["side"]) == [-1, 1] and list(spread["price"]) == [3.10, 2.05] and spread["commission"].sum() == pytest.approx(2.60)
    assert sync_fills(b.client, s, today=AS_OF).new == 0      # re-sync: nothing duplicated
    assert len(s.fills()) == 4
    hist = [c for c in b.api.calls if c[1].endswith("historicalorders")]
    assert hist[0][2]["since"] == (AS_OF - timedelta(days=90)).strftime("%m-%d-%Y")     # first sync: the broker's whole window
    assert hist[1][2]["since"] != hist[0][2]["since"]                                     # later syncs: from the last sync (3-day overlap)


def test_fills_gap_warning_when_sync_too_old():
    b, s = FakeBroker(), TrackStore()
    s.insert("sync_runs", [{"run_id": "x", "kind": "fills", "ts": datetime(2026, 6, 1, tzinfo=timezone.utc), "account": "SIM", "details": {}}])
    r = sync_fills(b.client, s, today=AS_OF)
    assert r.gap_warning and "can no longer be retrieved" in r.gap_warning


def test_parse_fills_equity_and_option_sides():
    rows = parse_fills([{"OrderID": "9", "Status": "FLL", "ClosedDateTime": "2026-11-05T15:00:00Z", "CommissionFee": "1",
                         "Legs": [{"Symbol": "IBM", "BuyOrSell": "SellShort", "ExecQuantity": "10", "ExecutionPrice": "200"}]}], "A")
    assert rows[0]["side"] == -1 and rows[0]["asset_type"] == "equity" and rows[0]["underlying"] == "IBM"


def test_reconcile_with_no_previous_snapshot_marks_everything_new():
    eq = [EquityHolding("A", 5, 1, 1, 5, 0)]
    from adesk.track.positions import AccountSnapshot

    snap = AccountSnapshot(NOW, "X", 1, 1, 1, eq, [], [])
    import pandas as pd

    assert [c.event for c in reconcile(pd.DataFrame(), snap)] == ["new"]
    assert BrokerLeg  # imported for type coverage
