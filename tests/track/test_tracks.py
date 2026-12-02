"""Phase 3 / CHECK 3: three tracks from one synthetic history, degradation report, attribution."""

from __future__ import annotations

from datetime import date

import pytest

from adesk.track.analysis import Expectations, attribution, conviction_deciles, degradation_report
from adesk.track.store import TrackStore
from adesk.track.sync import parse_fills
from adesk.track.tracks import TRACKS, build_tracks, plot_tracks
from track_sim import synth_history

EXP = Expectations(0.55, 300.0, -350.0, 400, 0.25, 0.50, 5.0, "test")


@pytest.fixture(scope="module")
def world():
    h = synth_history(start=date(2025, 6, 2), end=date(2026, 11, 27), seed=5)
    s = TrackStore()
    s.upsert_fills(parse_fills(h.orders, "SIM"))
    ts = build_tracks(h.recs, s.fills(), h.marker, h.start, h.end, h.equity, store=s)
    return h, s, ts


def test_actual_track_matches_the_right_recommendations(world):
    h, _, ts = world
    truth = {b["open_order"]: rid for rid, b in h.behaviour.items() if b.get("taken")}
    actual = {t.trade_id: t for t in ts.trades["actual"]}
    hits = sum(actual[o].recommendation_id == rid for o, rid in truth.items() if o in actual)
    assert len(truth) > 40 and hits / len(truth) >= 0.95
    manual = [t for t in ts.trades["actual"] if t.manual]
    assert sorted(t.trade_id[0] for t in manual) == ["M"] * 5 and all(t.sleeve == "manual" for t in manual)


def test_recommended_track_is_complete_with_shadow_positions(world):
    h, _, ts = world
    rec = {t.recommendation_id: t for t in ts.trades["recommended"]}
    expected = {r.recommendation_id for r in h.recs if r.status == "recommended" and r.sized_quantity > 0}
    assert set(rec) == expected                                            # every recommendation, taken or not
    skipped = {rid for rid, b in h.behaviour.items() if not b["taken"]}
    assert {rid for rid, t in rec.items() if t.shadow} == skipped & set(rec)
    r0 = next(r for r in h.recs if r.recommendation_id in rec)
    assert rec[r0.recommendation_id].entry_price == pytest.approx(r0.entry_price)     # modeled price


def test_quant_only_reverses_vetoes_at_quant_size(world):
    h, _, ts = world
    q = {t.recommendation_id: t for t in ts.trades["quant_only"]}
    vetoed = [r for r in h.recs if r.status == "vetoed"]
    assert vetoed and all(r.recommendation_id in q for r in vetoed)
    for r in h.recs:
        if r.recommendation_id in q:
            assert q[r.recommendation_id].quantity == r.quant_sized_quantity


def test_curves_persisted_and_consistent(world):
    _, s, ts = world
    assert set(s.frame("SELECT DISTINCT track FROM track_equity")["track"]) == set(TRACKS)
    for k in TRACKS:
        c, tr = ts.curves[k], ts.trades[k]
        closed = sum(t.pnl for t in tr if not t.open)
        assert c["realized"].iloc[-1] == pytest.approx(closed)
    assert len(s.frame("SELECT * FROM track_trades WHERE track = 'actual'")) == len(ts.trades["actual"])


def test_degradation_report_flags_worse_slippage(world, tmp_path):
    _, _, ts = world
    tab, findings = degradation_report(ts, EXP)
    r = tab.loc["actual", "slippage_vs_assumed"]
    assert 1.3 < r < 2.2                         # the simulated human fills at 40% of the half-spread vs the backtest's 25%
    assert any("WORSE than the backtest" in f for f in findings) and any("analyst value" in f for f in findings)
    assert plot_tracks(ts, tmp_path / "t.png").exists()


def test_attribution_and_conviction_deciles(world):
    _, _, ts = world
    a = attribution(ts)
    assert set(a) == {"sleeve", "regime", "strategy", "symbol"} and "manual" in a["sleeve"].index
    assert a["sleeve"]["pnl"].sum() == pytest.approx(sum(t.pnl for t in ts.trades["actual"]))
    tab, info = conviction_deciles(ts)
    assert len(tab) == 10 and tab["trades"].sum() == info["n"] and info["verdict"] and "spearman_rho" in info
