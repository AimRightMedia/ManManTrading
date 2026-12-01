"""End-to-end run orchestration (stub).

Future responsibility -- one run, in order:

    1. load config, logging, state
    2. auth + data sync (quotes, bars, chains, balances, positions)
    3. circuit breakers           (risk)   -> may stop the run here
    4. regime classification      (regime) -> may stand aside here
    5. universe filtering         (universe)
    6. signals per sleeve         (signals, greeks)
    7. structure construction     (structures)
    8. analyst review, veto-only  (analyst)
    9. risk sizing + limits       (risk: RiskEngine.approve_slate -- every entry, fixed check order)
   10. ranking + daily cap        (rank)
   11. audit, state, history     (audit, state)
   12. brief + alerts            (report); exit alerts (track)

The run ends with recommendations delivered to a human. It never ends with
an order.
"""

from __future__ import annotations

from typing import Any

from adesk.schemas import Recommendation


def run_once(config: Any) -> list[Recommendation]:
    """Execute one full recommendation cycle and return the slate."""
    raise NotImplementedError
