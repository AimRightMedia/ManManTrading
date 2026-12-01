"""CHECK 2: delta/vega/gamma, sector, cluster and leverage limits trim or reject, recomputed after every add."""

from dataclasses import replace

import pytest

from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState, Position, UnitExposure
from risk_fixtures import AS_OF, engine, equity_entry, option_entry

EQ = 100_000.0
L = replace(RiskLimits(), max_recommendations_per_day=20, contracts_per_trade=50, option_max_loss_pct=3.0, per_name_pct=25.0,
            sector_pct=35.0, cluster_pct=40.0, premium_at_risk_pct=40.0, total_risk_budget_pct=30.0)


def seeded(**unit):
    base = dict(risk=0.0, capital=0.0, delta=0.0, vega=0.0, gamma=0.0)
    return PortfolioState([Position("open-1", "OLD", "option", "income", 1, UnitExposure(**(base | unit)), "other", "open")])


def check(d, name):
    return next(c for c in d.checks if c["check"] == name)


def test_delta_limit_trims_with_reason(tmp_path):
    eng = engine(tmp_path, L)
    P = seeded(delta=95_000.0)                                    # 95% of the 100% delta limit used
    d = eng.approve(option_entry("AAA", max_loss=100, delta=+50.0, vega=0, gamma=0), P, EQ, AS_OF)   # $5,000 delta per contract @ $100 spot
    c = check(d, "delta")
    assert d.verdict == "modified" and d.units == 1 and c["allowed"] == 1 and c["limit"] == 100_000
    assert "delta limit $100,000.00" in d.reason and "trimmed 30 -> 1" in d.reason
    P.add(d.position)
    assert abs(P.totals()["delta"]) <= 100_000
    d2 = eng.approve(option_entry("AAB", max_loss=100, delta=+50.0, vega=0, gamma=0), P, EQ, AS_OF)
    assert d2.verdict == "rejected" and d2.reason.startswith("delta")
    # a trade that REDUCES the breach is still allowed
    d3 = eng.approve(option_entry("AAC", max_loss=100, delta=-50.0, vega=0, gamma=0), P, EQ, AS_OF)
    assert d3.units > 0


def test_vega_limit(tmp_path):
    eng = engine(tmp_path, L)
    P = seeded(vega=-480.0)                                       # limit 0.5% x 100k = $500/vol pt
    d = eng.approve(option_entry("AAA", max_loss=100, delta=0, vega=-8.0, gamma=0), P, EQ, AS_OF)
    assert d.units == 2 and "vega limit $500.00" in d.reason
    P.add(d.position)
    assert eng.approve(option_entry("AAB", max_loss=100, delta=0, vega=-8.0, gamma=0), P, EQ, AS_OF).reason.startswith("vega")


def test_gamma_limit(tmp_path):
    eng = engine(tmp_path, L)
    P = seeded(gamma=-9_800.0)                                    # 10% x 100k = $10,000 of delta per 1% move
    # -1.5 share-gamma x $100 x $1 = -$150 per contract
    d = eng.approve(option_entry("AAA", max_loss=100, delta=0, vega=0, gamma=-1.5), P, EQ, AS_OF)
    assert d.units == 1 and "gamma limit $10,000.00" in d.reason
    P.add(d.position)
    assert eng.approve(option_entry("AAB", max_loss=100, delta=0, vega=0, gamma=-1.5), P, EQ, AS_OF).reason.startswith("gamma")


def test_sector_limit(tmp_path):
    eng = engine(tmp_path, L)
    P = PortfolioState([Position("o", "T1", "equity", "equity", 300, UnitExposure(4, 100, 100), "technology")])   # $30k of 35k
    d = eng.approve(equity_entry("T2", 100, 96, sector="technology"), P, EQ, AS_OF)
    assert d.units == 50 and "sector limit $35,000.00" in d.reason
    P.add(d.position)
    assert eng.approve(equity_entry("T3", 100, 96, sector="technology"), P, EQ, AS_OF).reason.startswith("sector")
    assert eng.approve(equity_entry("F1", 100, 96, sector="financials"), P, EQ, AS_OF).units > 0


def test_cluster_limit(tmp_path):
    eng = engine(tmp_path, L, clusters={"TWIN_A": 7, "TWIN_B": 7})
    P = PortfolioState([Position("o", "TWIN_A", "equity", "equity", 380, UnitExposure(4, 100, 100), "staples")])   # $38k of 40k
    d = eng.approve(equity_entry("TWIN_B", 100, 96, sector="other"), P, EQ, AS_OF)
    assert d.units == 20 and "cluster limit $40,000.00" in d.reason


def test_greeks_recomputed_after_each_add(tmp_path):
    eng = engine(tmp_path, L)
    entries = [option_entry(f"N{i}", max_loss=200, delta=2.0, vega=-10.0, gamma=-1.0, sector=f"s{i}") for i in range(12)]
    decisions, report, P = eng.approve_slate(entries, PortfolioState(), EQ, AS_OF)
    tot = P.totals()
    assert abs(tot["delta"]) <= 100_000 and abs(tot["vega"]) <= 500 + 1e-9 and abs(tot["gamma"]) <= 10_000
    running = PortfolioState()
    for d in decisions:                                            # each check saw the portfolio INCLUDING earlier approvals
        if d.position is None:
            continue
        assert check(d, "vega")["before"] == pytest.approx(running.totals()["vega"], abs=0.01)
        running.add(d.position)
    assert any(d.verdict == "rejected" and d.reason.startswith("vega") for d in decisions)


def test_fifty_max_conviction_names_cannot_breach_leverage(tmp_path):
    lim = replace(L, max_recommendations_per_day=20, per_name_pct=25.0, sector_pct=35.0, cluster_pct=40.0, delta_pct=150.0)
    eng = engine(tmp_path, lim)
    entries = [equity_entry(f"S{i:02d}", 100, 99, conviction=1.0, sector=f"sec{i % 10}") for i in range(50)]   # 1% stop -> $2k risk = $200k notional
    decisions, report, P = eng.approve_slate(entries, PortfolioState(), EQ, AS_OF)
    gross = P.totals()["capital"] / EQ
    assert gross <= lim.gross_leverage + 1e-9                           # cash account: 1.0x
    assert any(d.reason.startswith("gross_leverage") for d in decisions)
    margin = replace(lim, account_type="margin", gross_leverage=1.5)
    (tmp_path / "m").mkdir()
    _, _, P2 = engine(tmp_path / "m", margin).approve_slate(entries, PortfolioState(), EQ, AS_OF)
    assert P2.totals()["capital"] / EQ <= 1.5 + 1e-9


def test_margin_leverage_ceiling_is_hard():
    from adesk.risk.limits import RiskConfigError
    with pytest.raises(RiskConfigError):
        RiskLimits(account_type="margin", gross_leverage=1.6)
    with pytest.raises(RiskConfigError):
        RiskLimits(account_type="cash", gross_leverage=1.2)
