"""Checkpoint 4: full slate, management first, sleeve slots, drop reasons, exact reconstruction from audit."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

from adesk.analyst.contract import Decision
from adesk.audit import AuditLog
from adesk.rank.slate import RankerConfig, Slate, SlateBuilder
from adesk.signals.levels import OpenPosition
from adesk.structures.engine import OpenStructure, OptionsConfig, OptionsEngine
from options_sim import Q, R as RATE, enriched
from rank_fixtures import AS_OF, SECTOR_OF, decisions_for, make_bars, mixed_set, open_positions


@pytest.fixture(scope="module")
def bars():
    return make_bars()


def test_full_slate_end_to_end(bars, tmp_path):
    eqs, opts = mixed_set()
    positions, chain = open_positions(bars)
    audit = AuditLog(tmp_path / "slate.jsonl")
    b = SlateBuilder(RankerConfig(), lambda s: bars[s], sectors=SECTOR_OF, audit=audit, chain_fn=lambda u, d: chain)
    slate = b.build_slate(AS_OF, eqs, opts, decisions_for(eqs, opts), positions)
    # management before entries, critical/warning first
    assert len(slate.management_actions) == 2
    sev = [a["severity"] for a in slate.management_actions]
    assert sev == sorted(sev, key=lambda s: {"critical": 0, "warning": 1, "info": 2}[s])
    # sleeve slots respected in the slot phase
    slots = slate.diagnostics["sleeve_slots"]
    for sleeve, n in slots.items():
        assert sum(1 for e in slate.entries if e.sleeve == sleeve and e.selection == "slot") <= n
    assert {e.sleeve for e in slate.entries} == {"income", "asymmetric", "equity"}
    assert [e.rank for e in slate.entries] == list(range(1, len(slate.entries) + 1)) and len(slate.entries) == 5
    for e in slate.entries:
        assert e.trade and e.thesis and e.conviction <= e.quant_conviction + 1e-12 and e.sector
    stages = slate.diagnostics["dropped_by_stage"]
    assert stages.get("analyst") == 1 and stages.get("conflicts", 0) >= 1 and stages.get("diversification", 0) >= 1
    assert sum(stages.values()) == len(slate.dropped) == 20 - 5
    pd.set_option("display.width", 220)
    print("\nMANAGEMENT:", *[f"  {a['severity']:<8} {a['action']:<12} {a['symbol']}: {a['reason']}" for a in slate.management_actions], sep="\n")
    print("SLATE:\n" + slate.table().round(4).to_string(index=False))
    print("DROPPED BY STAGE:", stages, "\nBY REASON:", slate.diagnostics["dropped_by_reason"])
    print("SLOTS:", slots, "FILL:", slate.diagnostics["sleeve_fill"], "\nEXPOSURE:", slate.diagnostics["exposure"])
    # exact reconstruction from the persisted audit record
    rec = [r for r in audit.read() if r["kind"] == "slate"][-1]["record"]
    assert Slate.from_dict(rec) == slate
    assert len(rec["dropped"]) == len(slate.dropped) and rec["management_actions"] == slate.management_actions


def test_no_positions_gives_empty_management_with_note(bars):
    eqs, opts = mixed_set()
    s = SlateBuilder(RankerConfig(), lambda x: bars[x], sectors=SECTOR_OF).build_slate(AS_OF, eqs, opts)
    assert s.management_actions == [] and "track-sync" in s.diagnostics["management_note"]


def test_overflow_when_a_sleeve_is_empty(bars):
    eqs, _ = mixed_set()
    s = SlateBuilder(RankerConfig(), lambda x: bars[x], sectors=SECTOR_OF).build_slate(AS_OF, eqs, [])
    assert len(s.entries) == 5 and sum(e.selection == "slot" for e in s.entries) == 1 and sum(e.selection == "overflow" for e in s.entries) == 4
