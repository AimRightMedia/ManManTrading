"""A real slate (Prompt 10 output) through the risk gate: every entry gets a verdict; DTE floor pass on open structures."""

from datetime import timedelta

from adesk.rank.slate import RankerConfig, Slate, SlateBuilder
from adesk.risk.engine import RiskEngine
from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState
from adesk.structures.rules import MANAGE_DTE_FLOOR
from rank_fixtures import AS_OF, SECTOR_OF, decisions_for, make_bars, mixed_set, open_positions
from risk_fixtures import store


def test_slate_entries_through_risk(tmp_path):
    bars = make_bars()
    eqs, opts = mixed_set()
    positions, chain = open_positions(bars)
    slate = SlateBuilder(RankerConfig(), lambda s: bars[s], sectors=SECTOR_OF, chain_fn=lambda u, d: chain).build_slate(
        AS_OF, eqs, opts, decisions_for(eqs, opts), positions)
    slate = Slate.from_dict(slate.to_dict())                          # round-trip: risk consumes the serialized slate too
    eng = RiskEngine(RiskLimits(), store(tmp_path), clusters={e.symbol: e.cluster for e in slate.entries})
    structs = [p for p in positions if hasattr(p, "legs")]
    decisions, report, _ = eng.approve_slate(slate.entries, PortfolioState(), 100_000.0, AS_OF, open_structures=structs)
    assert len(decisions) == len(slate.entries) > 0
    assert all(d.reason for d in decisions)
    assert any(d.verdict != "rejected" for d in decisions)
    for d in decisions:
        if d.kind == "option" and d.position is not None:
            assert d.position.unit.risk > 0 and d.units <= 10


def test_dte_floor_pass_flags_open_structures(tmp_path):
    bars = make_bars()
    positions, _ = open_positions(bars)
    s = next(p for p in positions if hasattr(p, "legs"))
    exp = min(l.expiration for l in s.legs)
    eng = RiskEngine(RiskLimits(), store(tmp_path))
    assert eng.dte_floor_pass([s], exp - timedelta(days=60)) == []
    warn = eng.dte_floor_pass([s], exp - timedelta(days=MANAGE_DTE_FLOOR + 2))
    assert warn and "approaching" in warn[0]["action"] and warn[0]["dte"] == MANAGE_DTE_FLOOR + 2
    now = eng.dte_floor_pass([s], exp - timedelta(days=MANAGE_DTE_FLOOR))
    assert "close or roll now" in now[0]["action"]
