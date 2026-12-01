"""Checkpoints for the risk layer (synthetic, offline).

    python scripts/risk_checkpoints.py

Prints sizing across account sizes, Greek/exposure limit trims, the breaker
path incl. a simulated restart, and a 50-recommendation run with its RiskReport.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests" / "risk")]

from adesk.logging_setup import setup_logging  # noqa: E402
from adesk.risk.breakers import CircuitBreakers  # noqa: E402
from adesk.risk.engine import RiskEngine  # noqa: E402
from adesk.risk.limits import RiskConfigError, RiskLimits  # noqa: E402
from adesk.risk.portfolio import PortfolioState, Position, UnitExposure  # noqa: E402
from adesk.risk.sizing import size_equity, size_structure  # noqa: E402
from adesk.state import StateStore  # noqa: E402
from risk_fixtures import AS_OF, equity_entry, option_entry  # noqa: E402

TMP = Path(tempfile.mkdtemp())
setup_logging(log_dir=TMP / "logs", console=False)
L = RiskLimits()


def store(name: str) -> StateStore:
    return StateStore(TMP / f"{name}.json", TMP / f"{name}.duckdb")


def main() -> None:
    print("=== Checkpoint 1: sizing (equity $100 entry / $96 stop; credit spread $350 max loss) ===")
    print(f"{'equity':>10}{'shares':>8}{'risk $':>9}{'risk %':>8}{'contracts':>11}{'max loss $':>12}{'%':>6}")
    for eq in (10_000, 100_000, 500_000):
        s, o = size_equity(100, 96, 1.0, eq, 2.0, L), size_structure(350, 1.0, eq, L)
        print(f"{eq:>10,}{s.units:>8}{s.units * 4:>9,.0f}{s.units * 4 / eq * 100:>8.2f}{o.units:>11}{o.units * 350:>12,.0f}{o.units * 350 / eq * 100:>6.2f}")
    print("  ($10k: one $350 spread would be 3.5% > 1.5% -> 0 contracts; $500k: 21 -> capped at 10 contracts/trade)")

    print("\n=== Checkpoint 2: Greek / exposure limits ===")
    lim = replace(L, max_recommendations_per_day=20, contracts_per_trade=50, option_max_loss_pct=3.0)
    for name, seed, entry in [
        ("delta", dict(delta=95_000.0), option_entry("AAA", max_loss=100, delta=50, vega=0, gamma=0)),
        ("vega", dict(vega=-480.0), option_entry("AAA", max_loss=100, delta=0, vega=-8, gamma=0)),
        ("gamma", dict(gamma=-9_800.0), option_entry("AAA", max_loss=100, delta=0, vega=0, gamma=-1.5)),
    ]:
        eng = RiskEngine(lim, store(f"g-{name}"))
        P = PortfolioState([Position("open", "OLD", "option", "income", 1, UnitExposure(**({"risk": 0, "capital": 0, "delta": 0} | seed)))])
        d1 = eng.approve(entry, P, 100_000, AS_OF)
        P.add(d1.position)
        d2 = eng.approve(dict(entry, recommendation_id="again"), P, 100_000, AS_OF)
        print(f"  {name:<6} 1st: {d1.verdict:<9} {d1.units:>3}  {d1.reason}")
        print(f"  {name:<6} 2nd: {d2.verdict:<9} {d2.units:>3}  {d2.reason}")
    eng = RiskEngine(replace(L, max_recommendations_per_day=20, per_name_pct=25.0, sector_pct=35.0, delta_pct=150.0), store("lev"))
    ents = [equity_entry(f"S{i:02d}", 100, 99, sector=f"sec{i % 10}") for i in range(50)]
    ds, _, P = eng.approve_slate(ents, PortfolioState(), 100_000, AS_OF)
    print(f"  50 max-conviction names: gross leverage {P.totals()['capital'] / 100_000:.3f}x (cash cap 1.0x); "
          f"{sum(d.reason.startswith('gross_leverage') for d in ds)} rejected at the leverage limit")

    print("\n=== Checkpoint 3: circuit breakers ===")
    d0 = date(2026, 11, 2)
    cb = CircuitBreakers(L, store("brk"))
    for eq in (100_000, 97_500, 97_000, 95_000):
        s = cb.update(eq, d0)
        print(f"  {d0} equity {eq:>8,}: {s.level:<9} size x{s.size_factor:g}  day dd {s.daily_drawdown_pct:.2f}%")
    eq, day = 100_000.0, d0 + timedelta(days=1)
    cb = CircuitBreakers(L, store("brk2"))
    while True:
        s = cb.update(eq, day)
        if s.level == "full_stop":
            break
        eq *= 0.983
        day += timedelta(days=1)
    print(f"  slow bleed: FULL STOP on {day} at equity {eq:,.0f} ({s.peak_drawdown_pct:.2f}% from peak)")
    restarted = RiskEngine(L, store("brk2"))          # new objects, same files on disk
    d = restarted.approve(equity_entry(), PortfolioState(), eq, day + timedelta(days=1))
    print(f"  after restart: {d.verdict} -- {d.reason[:110]}")
    try:
        RiskLimits(peak_full_stop_pct=25.0)
    except RiskConfigError as exc:
        print(f"  config loosening rejected: {exc}")

    print("\n=== Checkpoint 4: 50 recommendations through approve() ===")
    from test_approve import fifty  # noqa: E402

    eng = RiskEngine(L, store("run"))
    ds, report, _ = eng.approve_slate(fifty(), PortfolioState(), 100_000, AS_OF)
    for d in ds[:8]:
        print(f"  {d.symbol:<5}{d.kind:<7}{d.sleeve:<11}{d.verdict:<9}{d.units:>5}  {d.reason[:100]}")
    print(f"  ... {report.counts}")
    eng = RiskEngine(replace(L, max_recommendations_per_day=20), store("hand"))
    P = PortfolioState([
        Position("o1", "SPY", "option", "income", 4, UnitExposure(risk=400, capital=400, delta=-1_500, vega=-20, gamma=-300), "etf"),
        Position("o2", "AAPL", "equity", "equity", 100, UnitExposure(risk=5, capital=150, delta=180), "technology"),
    ])
    ds, report, _ = eng.approve_slate([equity_entry("MSFT", 20, 16, sector="software"), equity_entry("XOM", 20, 16, sector="energy")], P, 100_000, AS_OF)
    print()
    print(report.text())
    print("\nhand check: premium at risk 4 x $400 = $1,600 / $25,000 = 6.4%;"
          " vega |4 x -20| = $80 / $500 = 16.0%;"
          " equity sleeve risk 100 x $5 + 2 x 500 x $4 = $4,500 vs $4,000 budget -> second name trimmed to 375 sh -> $4,000 = 100%")


if __name__ == "__main__":
    main()
