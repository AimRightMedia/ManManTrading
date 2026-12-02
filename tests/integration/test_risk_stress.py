"""Trust anchor #2 under stress: extreme signals are capped, a burst is throttled, breakers fire and stick."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from adesk.risk.engine import RiskEngine
from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState
from risk_fixtures import equity_entry, option_entry, store

AS_OF = date(2026, 11, 30)
EQ = 100_000.0


def burst(n=40):
    out = []
    for i in range(n):
        if i % 2:
            out.append(option_entry(f"O{i:02d}", max_loss=900.0, conviction=10.0, sector=f"s{i % 7}", delta=-80.0, vega=-40.0, gamma=-9.0))
        else:
            out.append(equity_entry(f"E{i:02d}", entry=50.0, stop=49.5, conviction=10.0, sector=f"s{i % 7}", beta=3.0))
    return out


def test_extreme_burst_is_capped_and_throttled(tmp_path):
    L = RiskLimits()
    eng = RiskEngine(L, store(tmp_path))
    decisions, report, P = eng.approve_slate(burst(), PortfolioState(), EQ, AS_OF)
    ok = [d for d in decisions if d.verdict != "rejected"]
    assert len(ok) <= L.max_recommendations_per_day                                       # burst throttled
    assert sum("daily" in d.reason for d in decisions if d.verdict == "rejected") >= len(decisions) - L.max_recommendations_per_day - 5
    for d in ok:                                                                           # conviction 10x never breaches a per-trade cap
        cap = EQ * (L.option_max_loss_pct if d.kind == "option" else L.risk_per_trade_pct) / 100
        assert d.risk_dollars <= cap + 1e-6
        if d.kind == "option":
            assert d.units <= L.contracts_per_trade
    for k, u in report.utilization.items():                                                # no portfolio limit ends up breached
        assert u["used"] <= u["limit"] + 1e-6, (k, u)


def test_breakers_fire_in_order_and_persist(tmp_path):
    L = RiskLimits()
    st = store(tmp_path)
    eng = RiskEngine(L, st)
    ref = RiskEngine(L, store(tmp_path, "ref"))
    ref.breakers.update(EQ * 0.965, AS_OF)
    normal, _, _ = ref.approve_slate([equity_entry("H0", 50.0, 45.0, conviction=0.2)], PortfolioState(), EQ * 0.965, AS_OF)
    eng.breakers.update(EQ, AS_OF)
    assert eng.breakers.update(EQ * 0.965, AS_OF).level == "halve"
    halved, _, _ = eng.approve_slate([equity_entry("H1", 50.0, 45.0, conviction=0.2)], PortfolioState(), EQ * 0.965, AS_OF)
    assert normal[0].units > 1 and 0 < halved[0].units <= normal[0].units // 2 + 1        # same trade, half the size
    assert eng.breakers.update(EQ * 0.94, AS_OF).level == "halt"
    halted, _, _ = eng.approve_slate([equity_entry("H2", 50.0, 49.0)], PortfolioState(), EQ * 0.94, AS_OF)
    assert halted[0].verdict == "rejected"
    nxt = AS_OF + timedelta(days=3)
    assert eng.breakers.update(EQ * 0.80, nxt).level == "full_stop"                        # 20% from peak
    eng2 = RiskEngine(L, store(tmp_path))                                                    # "restart"
    s = eng2.breakers.update(EQ * 0.95, nxt + timedelta(days=1))
    assert s.level == "full_stop" and not s.allow_new_entries                              # needs a manual reset, survives restart
    blocked, _, _ = eng2.approve_slate([equity_entry("H3", 50.0, 49.0)], PortfolioState(), EQ * 0.95, nxt + timedelta(days=1))
    assert blocked[0].verdict == "rejected"
