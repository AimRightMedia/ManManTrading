"""Phase 2 / CHECK 2: fuzzy matching, deviations, manual positions, skipped -> shadow-tracked."""

from __future__ import annotations

from datetime import date

import pytest

from adesk.track.match import MatchConfig, match_all, match_position_to_recommendation, score
from adesk.track.recs import RecRecord, from_slate_entry, ingest_slate, load_history
from adesk.track.store import TrackStore
from adesk.track.tracks import ProviderMarker, recommended_track
from backtest_sim import BTMarket, BTProvider
from track_cases import AS_OF, holdings, recommendations


@pytest.fixture(scope="module")
def report():
    s = TrackStore()
    return match_all(holdings(), recommendations(), AS_OF, MatchConfig(), s), s


def _by_rec(rep):
    return {m.recommendation_id: m for m in rep.matches}


def test_exact_match(report):
    m = _by_rec(report[0])["REC-EXACT"]
    assert m.classification == "exact" and m.confidence > 0.95
    d = m.deviation
    assert d["strike_diff"] == 0 and d["size_diff"] == 0 and d["delay_days"] == 0 and d["entry_price_diff"] == pytest.approx(0)


def test_one_strike_different(report):
    m = _by_rec(report[0])["REC-STRIKE"]
    assert m.classification == "deviated" and m.deviation["strike_diff"] == 5.0 and m.deviation["strike_diffs"] == [5.0, 5.0]
    assert m.deviation["expiration_diff_days"] == 0 and m.deviation["entry_price_diff"] == pytest.approx(-0.10)   # 1.10 credit vs 1.00 modeled
    assert m.deviation["entry_slippage"] < 0                       # MORE credit than modeled = favourable
    assert m.components["strike"] < 1.0


def test_two_days_late_different_size(report):
    m = _by_rec(report[0])["REC-LATE"]
    d = m.deviation
    assert m.classification == "deviated" and d["delay_days"] == 2 and d["size_diff"] == -10 and d["size_ratio"] == 0.8
    assert d["entry_price_diff"] == pytest.approx(5.0) and d["entry_slippage_dollars"] == pytest.approx(200.0)   # paid $5 more on 40 shares


def test_manual_position_unmatched(report):
    rep = report[0]
    assert [h.symbol for h in rep.manual] == ["TSLA"]
    tsla = rep.manual[0]
    assert match_position_to_recommendation(tsla, recommendations()) is None


def test_never_taken_is_skipped_and_status_persisted(report):
    rep, s = report
    assert [r.recommendation_id for r in rep.skipped] == ["REC-SKIP"]          # vetoed candidates are never "skipped"
    st = dict(s.con.execute("SELECT recommendation_id, status FROM rec_status").fetchall())
    assert st == {"REC-EXACT": "taken", "REC-STRIKE": "taken", "REC-LATE": "taken", "REC-SKIP": "skipped"}
    assert len(s.frame("SELECT * FROM matches")) == 3


def test_hard_gates():
    recs = recommendations()
    msft = next(h for h in holdings() if h.symbol == "MSFT")
    late = next(r for r in recs if r.recommendation_id == "REC-LATE")
    assert score(msft, late, opened=date(2026, 11, 30))[0] == 0.0             # 27 days late: not "taking it"
    assert score(msft, late, opened=date(2026, 10, 20))[0] == 0.0             # before the recommendation existed
    import dataclasses
    assert score(msft, dataclasses.replace(late, direction=-1))[0] == 0.0     # opposite direction


def test_matches_are_stable_across_syncs(report):
    rep, s = report
    again = match_all(holdings(), recommendations(), AS_OF, MatchConfig(), s)
    assert {m.recommendation_id: m.holding_key for m in again.matches} == {m.recommendation_id: m.holding_key for m in rep.matches}


def test_skipped_recommendation_is_shadow_tracked():
    m = BTMarket(seed=7, n_per_kind=1)
    mk = ProviderMarker(BTProvider(m))
    d = date(2026, 6, 1)
    px = m.close("XLF", d)
    rec = RecRecord("SHADOW-1", d, "XLF", "equity", "equity", "breakout", "equity_long", 1, sized_quantity=25, quant_sized_quantity=25,
                    entry_price=px, stop=px * 0.9, target=px * 1.2, horizon_days=20, regime="bull")
    t = recommended_track([rec], mk, date(2026, 8, 31), status={"SHADOW-1": "skipped"})
    assert len(t) == 1 and t[0].shadow and t[0].recommendation_id == "SHADOW-1"
    assert len(t[0].marks) > 5 and min(t[0].marks) > d                        # marked every session after the recommendation


def test_ledger_roundtrip_from_slate_entry():
    s = TrackStore()
    entry = {"recommendation_id": "X1", "symbol": "SPY", "kind": "option", "sleeve": "income", "strategy": "put_credit_spread", "direction": 1,
             "conviction": 0.4, "quant_conviction": 0.5, "analyst_status": "reduced", "analyst_multiplier": 0.8,
             "trade": {"structure": "put_credit_spread", "economics": {"max_loss": 380.0},
                       "legs": [{"symbol": "SPY 261231P560", "right": "put", "strike": 560, "expiration": "2026-12-31", "mid": 3.1, "bid": 3.0, "ask": 3.2, "quantity": -1},
                                {"symbol": "SPY 261231P555", "right": "put", "strike": 555, "expiration": "2026-12-31", "mid": 2.0, "bid": 1.9, "ask": 2.1, "quantity": 1}],
                       "exit_plan": {"kind": "credit", "profit_target_value": 0.55, "stop_value": 2.2, "time_exit_dte": 21, "time_exit_leg": "all"}}}
    slate = {"as_of": "2026-11-02", "entries": [entry]}
    ingest_slate(s, slate, [{"recommendation_id": "X1", "units": 4}], regime="range")
    (r,) = load_history(s)
    assert r.sized_quantity == 4 and r.quant_sized_quantity == 5 and r.payload["quant_units_approx"] and r.entry_price == pytest.approx(-1.1)
    assert r.legs[0]["expiration"] == date(2026, 12, 31) and r.half_spread() == pytest.approx(0.2) and r.payload["max_loss"] == 380.0
    assert from_slate_entry(entry, date(2026, 11, 2), 4).credit


def test_horizon_range_from_real_equity_recommendations():
    entry = {"recommendation_id": "E1", "symbol": "AAA", "kind": "equity", "sleeve": "equity", "strategy": "trend", "direction": 1, "conviction": 0.5,
             "quant_conviction": 0.5, "trade": {"direction": "long", "entry": 10.0, "stop": 9.0, "target": 13.0, "horizon_days": [5, 30]}}
    assert from_slate_entry(entry, date(2026, 11, 2), 10).horizon_days == 30
