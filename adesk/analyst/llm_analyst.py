"""LLM analyst (veto-only).

Future responsibility:
    * Receive a candidate plus context (regime, features, recent news
      headlines if configured) and return PASS or VETO with a reason.
    * Authority is strictly veto-only: the analyst can remove a candidate
      from the slate but can never create, resize, re-strike or re-rank one.
      This is enforced structurally: its only output type is
      :class:`~adesk.schemas.AnalystVerdict` with ``decision`` in
      {"pass", "veto"}.
    * Enforce the per-run call budget and cost ceiling from ``analyst``.
    * Write every prompt and raw response to its own append-only audit log
      (``paths.analyst_audit_log``), separate from the recommendation log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adesk.schemas import AnalystVerdict, Candidate, RegimeState


class BudgetExceeded(RuntimeError):
    """Raised when the per-run call budget or cost ceiling would be exceeded."""


class LLMAnalyst:
    """Veto-only reviewer backed by the Anthropic API."""

    def __init__(self, analyst_cfg: dict[str, Any], api_key: str, audit_path: Path) -> None:
        self.cfg = analyst_cfg
        self._api_key = api_key
        self.audit_path = Path(audit_path)
        self.calls_this_run: int = 0
        self.cost_this_run_usd: float = 0.0

    def __repr__(self) -> str:  # never leak secrets into logs
        return f"LLMAnalyst(model={self.cfg.get('model')!r})"

    def build_prompt(self, candidate: Candidate, regime: RegimeState, context: dict[str, Any]) -> str:
        """Render the review prompt for one candidate."""
        raise NotImplementedError

    def review(self, candidate: Candidate, regime: RegimeState, context: dict[str, Any] | None = None) -> AnalystVerdict:
        """Return PASS or VETO for one candidate, within budget."""
        raise NotImplementedError

    def review_batch(self, candidates: list[Candidate], regime: RegimeState) -> list[AnalystVerdict]:
        """Review a slate; stops (fail-mode per config) when budget is spent."""
        raise NotImplementedError

    def reset_budget(self) -> None:
        """Start a new run's call/cost accounting."""
        raise NotImplementedError
