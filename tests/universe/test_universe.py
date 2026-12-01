"""Checkpoint 1: hard gates, funnel, point-in-time universe, earnings."""

from __future__ import annotations

from datetime import date

import pytest

from adesk.universe.sources import CsvEarnings, ExplicitList, MembershipFile
from adesk.universe.universe import GATES, GateConfig, UniverseBuilder
from universe_helpers import TODAY
from universe_sim import SimMarket, SimProvider


def test_funnel_today(screener):
    u = screener.builder.build_universe(TODAY)
    f = u.funnel
    assert list(f) == ["start"] + [f"after_{g}" for g in GATES]
    assert all(a >= b for a, b in zip(f.values(), list(f.values())[1:]))     # monotone funnel
    t = u.table.set_index("symbol")
    assert t.at["THIN", "failed_gate"] == "liquidity"
    assert t.at["PENNY", "failed_gate"] == "price"
    assert t.at["WIDE", "failed_gate"] == "equity_spread"
    assert t.at["NOOPT", "failed_gate"] == "option_oi"
    assert t.at["WIDEO", "failed_gate"] == "option_spread"
    # options universe is strictly inside the equity universe
    assert set(u.options) < set(u.equity) and {"NOOPT", "WIDEO"} <= set(u.equity) - set(u.options)
    assert "GONE" not in t.index and "NEWCO" in u.options
    print("\n" + u.funnel_str())


def test_point_in_time_two_years_ago(screener):
    then = date(2024, 11, 29)
    u_then, u_now = screener.builder.build_universe(then), screener.builder.build_universe(TODAY)
    assert u_then.point_in_time and not u_then.warnings
    assert "GONE" in u_then.equity and "GONE" not in u_now.table["symbol"].values   # delisted name kept historically
    assert "NEWCO" not in u_then.table["symbol"].values                              # not yet listed
    assert len(u_then.equity) >= 0.8 * len(u_now.equity)
    assert set(u_then.equity) - set(u_now.equity)


def test_price_gate_uses_unadjusted_price(market):
    """SPLT traded 10x higher (unadjusted) before its 2025-03-03 split."""
    p = SimProvider(market)
    b = UniverseBuilder(p, market.membership(), GateConfig(min_price=300.0), sectors=market.sectors, today=TODAY)
    t = b.build_universe(date(2025, 2, 27)).table.set_index("symbol")
    assert t.at["SPLT", "price"] == pytest.approx(10 * p.bars("SPLT", date(2025, 2, 27), date(2025, 2, 27))["close"].iloc[-1])
    assert t.at["SPLT", "failed_gate"] != "price"           # adjusted (~1/10) would have failed it
    assert t.at["SPLT", "adj_factor"] == pytest.approx(10.0)


def test_historical_chain_without_oi_uses_volume_proxy():
    m = SimMarket(historical_oi=False)
    b = UniverseBuilder(SimProvider(m), m.membership(), GateConfig(), sectors=m.sectors, today=TODAY)
    t = b.build_universe(TODAY).table.set_index("symbol")
    assert t.loc[t["options_eligible"], "oi_proxy"].all()
    assert t.at["NOOPT", "failed_gate"] == "option_oi" and "proxy" in t.at["NOOPT", "reason"]


def test_static_list_warns_for_past_dates(market):
    b = UniverseBuilder(SimProvider(market), ExplicitList(("TRND0", "CALM0")), GateConfig(), today=TODAY)
    assert b.build_universe(date(2024, 6, 3)).warnings
    assert not b.build_universe(TODAY).warnings


def test_exclusion_and_earnings_flag(market, tmp_path):
    csv = tmp_path / "e.csv"
    csv.write_text("symbol,date\nTRND0,2026-12-04\nTRND1,2027-03-01\n")
    b = UniverseBuilder(SimProvider(market), market.membership(), GateConfig(), exclude=("CALM0",),
                        earnings=CsvEarnings.load(csv, known_days_ahead=45), sectors=market.sectors, today=TODAY)
    t = b.build_universe(TODAY).table.set_index("symbol")
    assert t.at["CALM0", "failed_gate"] == "exclusion"
    assert t.at["TRND0", "days_to_earnings"] == 4 and t.at["TRND0", "earnings_soon"]
    assert t.at["TRND1", "days_to_earnings"] != t.at["TRND1", "days_to_earnings"]   # 91 days out -> unknown (NaN)


def test_membership_file_roundtrip(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("# comment\nsymbol,start_date,end_date,sector\nAAA,2020-01-01,,tech\nBBB,2020-01-01,2023-12-31,energy\n")
    m = MembershipFile.load(p)
    assert m.members(date(2023, 6, 1)) == ["AAA", "BBB"] and m.members(date(2024, 6, 1)) == ["AAA"]
    assert m.sectors() == {"AAA": "tech", "BBB": "energy"}
