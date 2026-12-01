"""CHECK 1: percentage sizing scales with equity, respects caps, Kelly is point-in-time and only reduces."""

import math
import random
from dataclasses import replace
from datetime import date, timedelta

import pytest

from adesk.risk import limits as C
from adesk.risk.limits import RiskConfigError, RiskLimits
from adesk.risk.portfolio import PortfolioState
from adesk.risk.sizing import ClosedTrade, kelly_estimate, size_equity, size_structure
from risk_fixtures import AS_OF, engine, equity_entry, option_entry

L = RiskLimits()
EQUITIES = (10_000, 100_000, 500_000)


def test_equity_sizing_is_proportional_to_equity():
    sizes = {eq: size_equity(100.0, 96.0, 1.0, eq, 2.0, L) for eq in EQUITIES}
    # 2% x equity / $4 stop distance
    assert [sizes[eq].units for eq in EQUITIES] == [50, 500, 2500]
    for eq in EQUITIES:
        assert sizes[eq].units * 4.0 <= eq * C.RISK_PER_TRADE_CEILING_PCT / 100
        assert sizes[eq].units * 4.0 == pytest.approx(eq * 0.02)
    assert size_equity(100.0, 96.0, 0.5, 100_000, 2.0, L).units == 250            # conviction scales
    assert size_equity(100.0, 97.0, 1.0, 10_000, 2.0, L).units == 66              # floor, never round up


def test_structure_sizing_is_proportional_and_capped():
    # $350 max loss / contract, 1.5% of equity
    got = {eq: size_structure(350.0, 1.0, eq, L).units for eq in EQUITIES}
    assert got[10_000] == 0                       # $150 budget < $350: no trade rather than oversizing
    assert got[100_000] == 4                      # floor(1500/350)
    assert got[500_000] == L.contracts_per_trade  # floor(7500/350)=21 -> capped at 10
    for eq, n in got.items():
        assert n * 350.0 <= eq * C.OPTION_MAX_LOSS_CEILING_PCT / 100
    # cheaper structure at $10k: proportional
    assert size_structure(50.0, 1.0, 10_000, L).units == 3
    assert size_structure(50.0, 1.0, 100_000, L).units == 10          # 30 -> contracts cap
    loose = replace(L, contracts_per_trade=C.CONTRACTS_PER_TRADE_CEILING)
    assert size_structure(50.0, 1.0, 100_000, loose).units == 30


def test_undefined_risk_never_sized():
    assert size_structure(math.inf, 1.0, 100_000, L).units == 0


@pytest.mark.parametrize("conv", [1.0, 1.7, 10.0])
def test_conviction_cannot_breach_caps(conv):
    assert size_equity(100, 96, conv, 100_000, 2, L).units * 4 <= 100_000 * L.risk_per_trade_pct / 100
    assert size_structure(100, conv, 100_000, L).units * 100 <= 100_000 * L.option_max_loss_pct / 100


def test_ceilings_are_hard():
    for kw in ({"risk_per_trade_pct": 4.01}, {"option_max_loss_pct": 3.5}, {"premium_at_risk_pct": 41}, {"per_name_pct": 26},
               {"contracts_per_trade": 51}, {"kelly_fraction": 0.75}, {"cluster_pct": 45}, {"sector_pct": 36}):
        with pytest.raises(RiskConfigError):
            RiskLimits(**kw)
    RiskLimits(risk_per_trade_pct=4.0, option_max_loss_pct=3.0)        # at the ceiling is fine


def test_per_name_cap_spans_equity_and_options(tmp_path):
    eng = engine(tmp_path, replace(L, max_recommendations_per_day=20))
    P = PortfolioState()
    d1 = eng.approve(equity_entry("XYZ", 100, 90, sector="s1"), P, 100_000, AS_OF)          # 200 sh = $20k > 15% cap -> 150 sh
    assert d1.verdict == "modified" and d1.units == 150 and "per_name" in d1.reason
    P.add(d1.position)
    d2 = eng.approve(option_entry("XYZ", max_loss=300, sector="s1"), P, 100_000, AS_OF)
    assert d2.verdict == "rejected" and d2.reason.startswith("per_name")


# ---------------------------------------------------------------- Kelly
def _ledger(n=80, seed=1, p=0.55, win=1.8):
    rnd = random.Random(seed)
    start = date(2025, 1, 2)
    return [ClosedTrade(f"t{i}", "equity", start + timedelta(days=3 * i), win if rnd.random() < p else -1.0) for i in range(n)]


def test_kelly_never_raises_size():
    good = [ClosedTrade(f"t{i}", "equity", date(2025, 1, 1), 5.0 if i % 10 else -1.0) for i in range(60)]   # huge edge
    k = kelly_estimate(good, "equity", AS_OF, replace(L, kelly_enabled=True))
    assert k.active and k.risk_pct > L.risk_per_trade_pct          # raw kelly says MORE...
    flat = size_equity(100, 96, 1.0, 100_000, 2, L).units
    assert size_equity(100, 96, 1.0, 100_000, 2, L, kelly=k).units == flat     # ...but size cannot rise above the % cap


def test_kelly_reduces_and_negative_edge_zeroes():
    lim = replace(L, kelly_enabled=True)
    led = _ledger(p=0.42, win=1.6)
    k = kelly_estimate(led, "equity", AS_OF, lim)
    assert k.active and k.risk_pct < L.risk_per_trade_pct
    assert size_equity(100, 96, 1.0, 100_000, 2, L, kelly=k).units < size_equity(100, 96, 1.0, 100_000, 2, L).units
    bad = [ClosedTrade(f"t{i}", "equity", date(2025, 1, 1), -1.0 if i % 3 else 0.5) for i in range(40)]
    kb = kelly_estimate(bad, "equity", AS_OF, lim)
    assert kb.f_star < 0 and size_equity(100, 96, 1.0, 100_000, 2, L, kelly=kb).units == 0


def test_kelly_point_in_time():
    lim = replace(L, kelly_enabled=True, kelly_min_trades=30)
    led = _ledger()
    t_date = led[59].closed_on
    truncated = [t for t in led if t.closed_on <= t_date]                       # (a) only history up to T
    garbage_future = [replace(t, r_multiple=50.0) for t in led if t.closed_on > t_date]
    a = kelly_estimate(truncated, "equity", t_date, lim)
    b = kelly_estimate(truncated + garbage_future, "equity", t_date, lim)        # (b) full ledger incl. (corrupted) future
    assert a == b and a.n == 60
    sa = size_equity(100, 96, 1.0, 100_000, 2, L, kelly=a)
    sb = size_equity(100, 96, 1.0, 100_000, 2, L, kelly=b)
    assert sa.units == sb.units


def test_kelly_inactive_below_min_count():
    lim = replace(L, kelly_enabled=True, kelly_min_trades=30)
    led = _ledger()
    k = kelly_estimate(led, "equity", led[20].closed_on, lim)
    assert not k.active and k.n == 21
    assert size_equity(100, 96, 1.0, 100_000, 2, L, kelly=k).units == size_equity(100, 96, 1.0, 100_000, 2, L).units
