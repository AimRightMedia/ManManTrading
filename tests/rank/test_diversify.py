"""Checkpoint 3: sector-dominated input -> caps, penalty reordering, beta-weighted delta."""

from __future__ import annotations

from dataclasses import replace

import pytest

from adesk.rank.diversify import DiversifyConfig, cluster_symbols, correlation_matrix, sleeve_slots
from adesk.rank.slate import RankerConfig, SlateBuilder
from rank_fixtures import AS_OF, SECTOR_OF, eq_rec, make_bars, opt_rec


@pytest.fixture(scope="module")
def bars():
    return make_bars()


def tech_heavy():
    eqs = [eq_rec(f"TEC{i}", round(0.90 - 0.02 * i, 2)) for i in range(6)] + [eq_rec("FIN0", 0.74), eq_rec("HLT0", 0.72), eq_rec("NRG0", 0.70)]
    return eqs


def test_slots_largest_remainder():
    assert sleeve_slots(5, {"income": 45, "asymmetric": 35, "equity": 20}) == {"income": 2, "asymmetric": 2, "equity": 1}
    assert sleeve_slots(10, {"income": 45, "asymmetric": 35, "equity": 20}) == {"income": 5, "asymmetric": 3, "equity": 2}
    assert sum(sleeve_slots(7, {"a": 1, "b": 1, "c": 1}).values()) == 7


def test_clusters_follow_sectors(bars):
    syms = [f"TEC{i}" for i in range(6)] + ["FIN0", "HLT0", "NRG0"]
    cl = cluster_symbols(correlation_matrix({s: bars[s] for s in syms}, AS_OF, 60), 0.7)
    assert len({cl[f"TEC{i}"] for i in range(6)}) == 1
    assert len({cl[s] for s in ("FIN0", "HLT0", "NRG0")}) == 3 and cl["FIN0"] != cl["TEC0"]


def test_sector_dominated_slate(bars):
    cfg = RankerConfig(diversify=DiversifyConfig(slate_size=5, sleeve_allocations={"equity": 100.0}, max_per_sector=2, max_per_cluster=2))
    slate = SlateBuilder(cfg, lambda s: bars[s], sectors=SECTOR_OF).build_slate(AS_OF, tech_heavy())
    secs = [e.sector for e in slate.entries]
    assert secs.count("technology") <= 2 and len(slate.entries) == 5
    before = slate.diagnostics["order_before_diversification"]
    after = slate.diagnostics["order_after_diversification"]
    print("\nbefore:", [x.split("-")[1] for x in before[:5]], "\nafter: ", [x.split("-")[1] for x in after])
    assert before[:5] != after
    assert [x.split("-")[1] for x in before[:5]] == ["TEC0", "TEC1", "TEC2", "TEC3", "TEC4"]
    assert {"FIN0", "HLT0", "NRG0"} <= {e.symbol for e in slate.entries}
    dropped = [d for d in slate.dropped if d["stage"] == "diversification"]
    assert any("sector_cap" in d["reason"] or "cluster_cap" in d["reason"] for d in dropped)
    ex = slate.diagnostics["exposure"]
    assert ex["beta_weighted_delta_net"] > 0 and ex["directional_share"] == pytest.approx(1.0) and ex["one_directional_bet"]
    print("exposure:", ex)


def test_penalty_prefers_diversifier_over_slightly_better_concentrator(bars):
    # no hard caps: only the penalty decides. TEC2 scores slightly above FIN0, but TEC0/TEC1 are already in.
    recs = [eq_rec("TEC0", 0.90), eq_rec("TEC1", 0.88), eq_rec("TEC2", 0.80), eq_rec("FIN0", 0.75)]
    free = RankerConfig(diversify=DiversifyConfig(slate_size=3, sleeve_allocations={"equity": 100.0}, max_per_sector=10, max_per_cluster=10))
    s = SlateBuilder(free, lambda x: bars[x], sectors=SECTOR_OF).build_slate(AS_OF, recs)
    assert [e.symbol for e in s.entries] == ["TEC0", "FIN0", "TEC1"]
    nopen = RankerConfig(diversify=replace(free.diversify, cluster_penalty=0.0, sector_penalty=0.0, direction_penalty=0.0))
    s0 = SlateBuilder(nopen, lambda x: bars[x], sectors=SECTOR_OF).build_slate(AS_OF, recs)
    assert [e.symbol for e in s0.entries] == ["TEC0", "TEC1", "TEC2"]
    tec1 = next(e for e in s.entries if e.symbol == "TEC1")
    assert tec1.penalty_factor < 1 and tec1.adjusted_score < tec1.rank_score


def test_mixed_direction_not_flagged(bars):
    recs = [eq_rec("TEC0", 0.8), eq_rec("FIN0", 0.75)]
    opts = [opt_rec("HLT0", "put_debit_spread", "asymmetric", 0.8, 700, 300, 0.3, (100, 90), -40.0), opt_rec("NRG0", "call_credit_spread", "income", 0.8, 150, 350, 0.7, (105, 110), -8.0)]
    s = SlateBuilder(RankerConfig(), lambda x: bars[x], sectors=SECTOR_OF).build_slate(AS_OF, recs, opts)
    assert not s.diagnostics["exposure"]["one_directional_bet"]
