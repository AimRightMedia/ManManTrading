"""Monitoring dashboard.

Future responsibility:
    * Streamlit app showing current regime and probabilities, today's
      ranked slate, tracked positions and exposures vs. limits, breaker
      status, analyst vetoes and the audit trail.
    * Auto-refresh every ``delivery.dashboard_refresh_seconds``.
    * Read-only: the dashboard displays state; it has no buttons that act
      on a brokerage account.

Streamlit is imported lazily inside :func:`render` so importing this
module stays cheap and side-effect free.
"""

from __future__ import annotations

from typing import Any


def health_check(config: Any) -> dict[str, Any]:
    """Staleness of data, last successful run, log/audit writability."""
    raise NotImplementedError


def render(config: Any) -> None:
    """Entry point for ``streamlit run``; draws the dashboard."""
    raise NotImplementedError
