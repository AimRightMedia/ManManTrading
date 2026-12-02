"""Every hard ceiling in adesk/risk/limits.py: config may tighten, never loosen."""

from __future__ import annotations

import pytest

from adesk.risk import limits as L
from adesk.risk.limits import RiskConfigError, RiskLimits

CEILINGS = {
    "risk_per_trade_pct": L.RISK_PER_TRADE_CEILING_PCT, "option_max_loss_pct": L.OPTION_MAX_LOSS_CEILING_PCT,
    "contracts_per_trade": L.CONTRACTS_PER_TRADE_CEILING, "premium_at_risk_pct": L.PREMIUM_AT_RISK_CEILING_PCT,
    "per_name_pct": L.PER_NAME_CEILING_PCT, "cluster_pct": L.CLUSTER_CEILING_PCT, "sector_pct": L.SECTOR_CEILING_PCT,
    "delta_pct": L.DELTA_CEILING_PCT, "vega_pct": L.VEGA_CEILING_PCT, "gamma_pct": L.GAMMA_CEILING_PCT,
    "total_risk_budget_pct": L.TOTAL_RISK_BUDGET_CEILING_PCT, "max_recommendations_per_day": L.MAX_RECS_PER_DAY_CEILING,
    "kelly_fraction": L.KELLY_FRACTION_CEILING,
}


@pytest.mark.parametrize("name,ceiling", sorted(CEILINGS.items()))
def test_each_ceiling_rejects_a_looser_setting(name, ceiling):
    over = ceiling + 1 if isinstance(ceiling, int) else ceiling * 1.01
    with pytest.raises(RiskConfigError, match=name):
        RiskLimits(**{name: over})
    RiskLimits(**{name: ceiling})                                    # exactly at the ceiling is allowed


def test_ceiling_values_are_the_spec():
    assert (L.DELTA_CEILING_PCT, L.VEGA_CEILING_PCT, L.GAMMA_CEILING_PCT) == (150.0, 2.0, 25.0)
    assert (L.CASH_LEVERAGE_CEILING, L.MARGIN_LEVERAGE_CEILING, L.TOTAL_RISK_BUDGET_CEILING_PCT, L.MAX_RECS_PER_DAY_CEILING) == (1.0, 1.5, 30.0, 20)


@pytest.mark.parametrize("acct,lev,ok", [("cash", 1.0, True), ("cash", 1.01, False), ("margin", 1.5, True), ("margin", 1.51, False)])
def test_leverage_ceilings(acct, lev, ok):
    if ok:
        RiskLimits(account_type=acct, gross_leverage=lev)
    else:
        with pytest.raises(RiskConfigError):
            RiskLimits(account_type=acct, gross_leverage=lev)


def test_premium_at_risk_check_trims_or_rejects(tmp_path):
    from datetime import date

    from adesk.risk.engine import RiskEngine
    from adesk.risk.portfolio import PortfolioState
    from risk_fixtures import option_entry, store

    eng = RiskEngine(RiskLimits(premium_at_risk_pct=1.0, option_max_loss_pct=1.0), store(tmp_path))
    ds, rep, _ = eng.approve_slate([option_entry("P1", max_loss=400.0), option_entry("P2", max_loss=400.0, sector="energy"),
                                    option_entry("P3", max_loss=400.0, sector="health")], PortfolioState(), 100_000.0, date(2026, 11, 30))
    assert rep.utilization["premium_at_risk"]["used"] <= 1_000.0 + 1e-6
    assert any(d.verdict == "rejected" and "premium_at_risk" in d.reason for d in ds) or any(d.verdict == "modified" for d in ds)
