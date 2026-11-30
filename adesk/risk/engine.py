"""Risk engine.

Future responsibility:
    * Size each candidate from per-trade equity risk percent and per-
      structure max-loss percent.
    * Enforce every limit in ``risk``: per-name cap, total premium at risk,
      portfolio delta / vega / gamma caps, sector cap, correlated-cluster
      cap, gross leverage and the daily recommendation cap.
    * Evaluate the three circuit breakers (daily loss, weekly loss,
      drawdown from equity peak) before anything else runs.
    * The risk engine has final authority; neither ranking nor the analyst
      can override a rejection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from adesk.schemas import Candidate, RiskVerdict


@dataclass(frozen=True)
class PortfolioSnapshot:
    """Aggregate exposures of currently tracked positions."""

    equity: float
    net_delta_dollars: float = 0.0
    net_vega_dollars: float = 0.0
    net_gamma_dollars: float = 0.0
    premium_at_risk: float = 0.0
    gross_exposure: float = 0.0
    risk_by_name: dict[str, float] = field(default_factory=dict)
    risk_by_sector: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CircuitBreakerStatus:
    """Which breakers are tripped and what that means for this run."""

    daily_loss_tripped: bool
    weekly_loss_tripped: bool
    drawdown_tripped: bool
    allow_new_recommendations: bool
    size_multiplier: float
    reasons: tuple[str, ...] = ()


class RiskEngine:
    """Applies the ``risk`` section of settings to candidates."""

    def __init__(self, risk_cfg: dict[str, Any]) -> None:
        self.cfg = risk_cfg

    def check_circuit_breakers(self, equity: float, equity_peak: float, daily_pnl: float, weekly_pnl: float) -> CircuitBreakerStatus:
        """Evaluate breakers; tripped breakers block or shrink new ideas."""
        raise NotImplementedError

    def size(self, candidate: Candidate, equity: float, size_multiplier: float = 1.0) -> int:
        """Contracts or shares allowed by per-trade risk limits."""
        raise NotImplementedError

    def evaluate(self, candidate: Candidate, portfolio: PortfolioSnapshot, sectors: dict[str, str], recommendations_today: int, breakers: CircuitBreakerStatus) -> RiskVerdict:
        """Full limit check for one candidate against the portfolio."""
        raise NotImplementedError

    def correlated_clusters(self, returns: Any, threshold: float) -> dict[str, int]:
        """Assign symbols to correlation clusters for the cluster cap."""
        raise NotImplementedError
