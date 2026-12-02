"""Monitoring dashboard entry points.

The Streamlit app lives in :mod:`adesk.monitor.app` (``streamlit run adesk/monitor/app.py -- --settings ...``).
Read-only: the dashboard displays state; it has no buttons that act on a brokerage account.
Streamlit is imported lazily so importing this module stays cheap and side-effect free.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def health_check(config: Any, now: datetime | None = None) -> dict[str, Any]:
    """The same health report the dashboard shows at the top of every page, as a plain dict."""
    from adesk.monitor.data import DashboardData
    from adesk.monitor.health import HealthConfig, health_report

    data = DashboardData(config)
    m = data.monitor()
    try:
        rep = data.risk_report()
        h = health_report(m, now or datetime.now(timezone.utc), HealthConfig.from_config(config), breaker=(rep or {}).get("breaker"))
    finally:
        m.close()
    return {"status": h.status, "at": h.at.isoformat(), "checks": [c.__dict__ for c in h.checks]}


def render(config: Any) -> None:
    """Entry point for ``streamlit run``; draws the dashboard."""
    from adesk.monitor.app import main

    main(config)
