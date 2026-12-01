"""Checkpoint 2: same-name pairs, contradictions, overlapping structures, correlated duplicates."""

from __future__ import annotations

from dataclasses import replace

import pytest

from adesk.audit import AuditLog
from adesk.rank.conflicts import ConflictConfig, resolve_conflicts
from adesk.rank.diversify import correlation_matrix
from adesk.rank.normalize import NormalizationConfig, normalize_equity, normalize_option
from adesk.rank.slate import RankerConfig, SlateBuilder
from rank_fixtures import AS_OF, SECTOR_OF, eq_rec, make_bars, opt_rec

N = NormalizationConfig()


@pytest.fixture(scope="module")
def bars():
    return make_bars()


def candidate_set():
    return {
        "pair_eq": eq_rec("TEC1", 0.7), "pair_op": opt_rec("TEC1", "put_credit_spread", "income", 0.5, 150, 350, 0.7, (95, 90), 3.0),
        "contra_eq": eq_rec("FIN0", 0.8), "contra_op": opt_rec("FIN0", "call_credit_spread", "income", 0.6, 150, 350, 0.7, (105, 110), -3.0),
        "twin_a": eq_rec("TWIN_A", 0.8), "twin_b": eq_rec("TWIN_B", 0.6),
        "condor": opt_rec("SPY", "iron_condor", "income", 0.7, 160, 340, 0.65, (90, 95, 105, 110), -0.3),
        "overlap": opt_rec("SPY", "put_credit_spread", "income", 0.5, 140, 360, 0.7, (95, 92), 2.5),
        "clean": eq_rec("NRG0", 0.6),
    }


def scored(cs):
    return {k: (normalize_equity(v, N) if k.endswith(("_eq", "_a", "_b")) or k == "clean" else normalize_option(v, N)) for k, v in cs.items()}


def test_each_conflict_detected_and_resolved(bars):
    cs = scored(candidate_set())
    corr = correlation_matrix(bars, AS_OF, 60)
    assert corr.at["TWIN_A", "TWIN_B"] > 0.9
    kept, events = resolve_conflicts(list(cs.values()), ConflictConfig(), N, corr)
    ids = {r.recommendation_id for r in kept}
    by = {e.event: e for e in events}
    # contradiction: both dropped, distinct event type
    assert cs["contra_eq"].recommendation_id not in ids and cs["contra_op"].recommendation_id not in ids
    assert set(by["contradiction"].dropped) == {cs["contra_eq"].recommendation_id, cs["contra_op"].recommendation_id} and not by["contradiction"].kept
    # same-name equity/option: keep the higher score only (default)
    best = max([cs["pair_eq"], cs["pair_op"]], key=lambda r: r.ev_per_risk)
    assert best.recommendation_id in ids and len({cs["pair_eq"].recommendation_id, cs["pair_op"].recommendation_id} & ids) == 1
    # overlapping strikes on SPY: keep the higher score
    assert by["overlapping_structures"].kept == (cs["condor"].recommendation_id,) and cs["overlap"].recommendation_id not in ids
    # correlated duplicate: TWIN_B dropped for TWIN_A
    assert by["correlated_duplicate"].dropped == (cs["twin_b"].recommendation_id,)
    assert cs["clean"].recommendation_id in ids
    for e in events:
        print(f"\n{e.event:<24} kept {e.kept} dropped {e.dropped}: {e.detail}")


def test_same_name_both_kept_when_allowed_and_within_cap():
    cs = scored(candidate_set())
    kept, events = resolve_conflicts([cs["pair_eq"], cs["pair_op"]], ConflictConfig(allow_equity_and_option_same_name=True), N)
    assert len(kept) == 2 and events[0].event == "same_name_equity_option" and not events[0].dropped
    over = ConflictConfig(allow_equity_and_option_same_name=True, per_name_cap_pct=1.0)
    kept, events = resolve_conflicts([cs["pair_eq"], cs["pair_op"]], over, N)
    assert len(kept) == 1 and "per-name cap" in events[0].detail


def test_neutral_structure_never_contradicts():
    cs = scored(candidate_set())
    bear = normalize_option(opt_rec("SPY", "put_debit_spread", "asymmetric", 0.6, 600, 300, 0.3, (100, 90), -25.0), N)
    kept, events = resolve_conflicts([cs["condor"], bear], ConflictConfig(), N)
    assert not any(e.event == "contradiction" for e in events)


def test_contradiction_audited_as_distinct_event(bars, tmp_path):
    audit = AuditLog(tmp_path / "a.jsonl")
    b = SlateBuilder(RankerConfig(), lambda s: bars[s], sectors=SECTOR_OF, audit=audit)
    cs = candidate_set()
    b.build_slate(AS_OF, [v for k, v in cs.items() if k.endswith(("_eq", "_a", "_b")) or k == "clean"], [v for k, v in cs.items() if k in ("pair_op", "contra_op", "condor", "overlap")])
    kinds = [r["kind"] for r in audit.read()]
    assert "slate_contradiction" in kinds and kinds[-1] == "slate"
    rec = next(r["record"] for r in audit.read() if r["kind"] == "slate_contradiction")
    assert rec["event"] == "contradiction" and rec["symbols"] == ["FIN0"]
