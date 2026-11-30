"""Reports and alert delivery.

Future responsibility:
    * Render the pre-market brief (regime, breaker status, ranked slate,
      exit alerts, analyst vetoes) as Markdown/HTML.
    * Deliver briefs and intraday alerts to the channels configured under
      ``delivery`` (console, file, webhook). Delivery is notification only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adesk.schemas import Recommendation, RegimeState


def render_brief(recommendations: list[Recommendation], regime: RegimeState, exit_alerts: list[Any], breaker_status: Any) -> str:
    """Markdown pre-market brief."""
    raise NotImplementedError


def write_brief(markdown: str, out_dir: Path) -> Path:
    """Persist the brief to disk; return its path."""
    raise NotImplementedError


def send_alert(message: str, delivery_cfg: dict[str, Any], severity: str = "info") -> None:
    """Fan an alert out to every enabled channel."""
    raise NotImplementedError
