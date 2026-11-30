"""adesk -- a regime-aware stock and options *recommendation* system.

ARCHITECTURAL GUARANTEE
-----------------------
This package reads market data and produces ranked trade recommendations.
It never submits, modifies, or cancels a brokerage order. There is no
execution module, by design, and the test suite asserts that no module in
this package references a broker's order-placement endpoints. The human
operator is the execution layer.
"""

__version__ = "0.1.0"

#: Subpackages that make up the system, in pipeline order. Used by the
#: scaffold tests to import everything. Note: there is deliberately no
#: ``execution`` entry and there never will be.
SUBPACKAGES: tuple[str, ...] = (
    "auth",
    "data",
    "regime",
    "greeks",
    "universe",
    "signals",
    "structures",
    "analyst",
    "risk",
    "rank",
    "backtest",
    "track",
    "report",
    "monitor",
)
