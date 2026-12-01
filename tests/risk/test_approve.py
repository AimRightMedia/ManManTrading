"""CHECK 4: the approve() pipeline -- 50 recommendations, rate limit, sleeve budgets, RiskReport."""

import json
from dataclasses import replace

import pytest

from adesk.audit import AuditLog
from adesk.risk.engine import CHECK_ORDER, RiskEngine
from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState, Position, UnitExposure
from risk_fixtures import AS_OF, engine, equity_entry, option_entry, store

EQ = 100_000.0


def fifty():
    out = []
    for i in range(50):
        if i % 3 == 0:
            out.append(equity_entry(f"E{i:02d}", 50 + i, 50 + i - 2.5, conviction=0.4 + (i % 7) / 10, sector=f"sec{i % 9}"))
        elif i % 3 == 1:
            out.append(option_entry(f"I{i:02d}", max_loss=300 + 5 * i, conviction=0.5 + (i % 5) / 10, sector=f"sec{i % 9}", delta=-10, vega=-6, gamma=-0.5))
        else:
            out.append(option_entry(f"A{i:02d}", max_loss=250, conviction=0.6, sleeve="asymmetric", sector=f"sec{i % 9}", delta=25, vega=8, gamma=0.4,
                                    structure="call_debit_spread"))
    return out


def test_every_rec_gets_verdict_size_reason_and_cap_throttles(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    eng = RiskEngine(RiskLimits(), store(tmp_path), audit)
    decisions, report, P = eng.approve_slate(fifty(), PortfolioState(), EQ, AS_OF)
    assert len(decisions) == 50
    for d in decisions:
        assert d.verdict in ("approved", "modified", "rejected") and d.reason
        assert (d.units > 0) == (d.verdict != "rejected")
    passed = [d for d in decisions if d.verdict != "rejected"]
    assert len(passed) == 5                                                  # default max_recommendations_per_day
    assert sum(d.reason.startswith("daily_limit") for d in decisions) == 45
    assert store(tmp_path).load().recommendations_today[AS_OF.isoformat()] == 5
    # a second run the same day approves nothing new (persisted counter)
    d2, _, _ = eng.approve_slate(fifty()[:3], P, EQ, AS_OF)
    assert all(d.reason.startswith("daily_limit") for d in d2)
    kinds = [json.loads(l)["kind"] for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert kinds.count("risk_decision") == 53 and kinds.count("risk_report") == 2


def test_check_order_is_fixed(tmp_path):
    eng = engine(tmp_path, replace(RiskLimits(), max_recommendations_per_day=20))
    d = eng.approve(option_entry("Q1", max_loss=300), PortfolioState(), EQ, AS_OF)
    seen = [c["check"] for c in d.checks]
    assert seen == [c for c in CHECK_ORDER if c in seen]
    assert seen == ["validate", "breakers", "daily_limit", "sizing", "per_name", "premium_at_risk", "sleeve_budget", "delta", "vega", "gamma",
                    "cluster", "sector", "gross_leverage"]


def test_invalid_recs_rejected_first(tmp_path):
    eng = engine(tmp_path)
    bad_dte = option_entry("Z", dte=10)
    assert eng.approve(bad_dte, PortfolioState(), EQ, AS_OF).reason.startswith("validate: leg DTE 10")
    undefined = option_entry("Z")
    undefined["trade"]["economics"]["max_loss"] = float("inf")
    assert eng.approve(undefined, PortfolioState(), EQ, AS_OF).reason.startswith("validate")
    nostop = equity_entry("Z", 100, 100)
    assert eng.approve(nostop, PortfolioState(), EQ, AS_OF).reason.startswith("validate")
    assert store(tmp_path).load().recommendations_today == {}               # rejections don't consume the daily cap


def test_sleeve_budgets_bind_after_sizing(tmp_path):
    # total risk budget 20% of $100k: income 45% = $9,000, asymmetric 35% = $7,000, equity 20% = $4,000
    lim = replace(RiskLimits(), max_recommendations_per_day=20)
    eng = engine(tmp_path, lim)
    entries = [equity_entry(f"E{i}", 20, 16, sector=f"s{i}") for i in range(6)]         # $4 stop on $20 stock: 500 sh = $2,000 risk, $10k MV
    decisions, report, P = eng.approve_slate(entries, PortfolioState(), EQ, AS_OF)
    assert [d.units for d in decisions] == [500, 500, 0, 0, 0, 0]
    assert decisions[2].reason.startswith("sleeve_budget") and "$4,000.00" in decisions[2].reason
    assert report.sleeve_budgets["equity"] == {"used": 4000.0, "limit": 4000.0, "pct": 100.0}
    inc = [option_entry(f"I{i}", max_loss=500, sector=f"x{i}", delta=0, vega=0, gamma=0) for i in range(5)]   # 3 contracts = $1,500 each
    d_inc, rep2, _ = eng.approve_slate(inc, P, EQ, AS_OF)
    assert [d.units for d in d_inc] == [3, 3, 3, 3, 3]
    assert rep2.sleeve_budgets["income"]["used"] == 7500.0 and rep2.sleeve_budgets["income"]["limit"] == 9000.0


def test_risk_report_hand_verified(tmp_path):
    eng = engine(tmp_path, replace(RiskLimits(), max_recommendations_per_day=20))
    P = PortfolioState([
        Position("o1", "SPY", "option", "income", 4, UnitExposure(risk=400, capital=400, delta=-1_500, vega=-20, gamma=-300), "etf"),
        Position("o2", "AAPL", "equity", "equity", 100, UnitExposure(risk=5, capital=150, delta=180), "technology"),
    ])
    _, r, _ = eng.approve_slate([], P, EQ, AS_OF)
    print("\n" + r.text())
    # premium at risk: 4 x $400 = $1,600 of 25% x $100k = $25,000 -> 6.4%
    assert r.utilization["premium_at_risk"] == {"used": 1600.0, "limit": 25000.0, "pct": 6.4}
    # delta: |4 x -1,500 + 100 x 180| = $12,000 of 100% x $100k -> 12.0%
    assert r.utilization["delta"] == {"used": 12000.0, "limit": 100000.0, "pct": 12.0}
    # vega: |4 x -20| = $80 of 0.5% x $100k = $500 -> 16.0%
    assert r.utilization["vega"] == {"used": 80.0, "limit": 500.0, "pct": 16.0}
    # gross leverage: (1,600 + 15,000) / (1.0 x 100k) -> 16.6%
    assert r.utilization["gross_leverage"]["pct"] == pytest.approx(16.6)
    assert r.breaker["level"] == "normal"
