"""Ranker.

Future responsibility:
    * Combine quant score, regime confidence, liquidity quality and
      expected value per unit of risk into a single comparable score.
    * Respect sleeve risk budgets so one sleeve cannot crowd out the others.
    * Produce the final ordered slate, truncated to the daily cap.
"""

from __future__ import annotations

from typing import Any

from adesk.schemas import Candidate, Recommendation, RegimeState, RiskVerdict


def score(candidate: Candidate, regime: RegimeState, weights: dict[str, float]) -> float:
    """Single comparable score for one candidate."""
    raise NotImplementedError


def rank_candidates(approved: list[tuple[Candidate, RiskVerdict]], regime: RegimeState, sleeves_cfg: dict[str, Any], max_recommendations: int) -> list[Recommendation]:
    """Order risk-approved candidates into the final recommendation slate."""
    raise NotImplementedError
