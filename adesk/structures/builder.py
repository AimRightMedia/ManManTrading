"""Structure builder.

Future responsibility:
    * Income sleeve: short-delta credit spreads / iron condors inside the
      configured delta and DTE windows, with wing width and minimum credit.
    * Asymmetric sleeve: debit spreads meeting the minimum reward-to-risk.
    * Equity sleeve: share-based entries with ATR stops.
    * Compute max loss, max profit and breakevens for every structure.
    * Reject anything that is not in ``DEFINED_RISK_STRUCTURES`` (options)
      or ``EQUITY_LONG``. Naked short options are impossible to emit.
"""

from __future__ import annotations

from typing import Any

from adesk.schemas import Candidate, OptionContract, TradeStructure


def build_income_candidates(underlying: str, spot: float, chain: list[OptionContract], income_cfg: dict[str, Any]) -> list[Candidate]:
    """Credit spreads / iron condors matching the income sleeve rules."""
    raise NotImplementedError


def build_asymmetric_candidates(underlying: str, spot: float, chain: list[OptionContract], asym_cfg: dict[str, Any]) -> list[Candidate]:
    """Debit spreads matching the asymmetric sleeve rules."""
    raise NotImplementedError


def build_equity_candidate(underlying: str, spot: float, atr_value: float, equity_cfg: dict[str, Any]) -> Candidate | None:
    """Share-based entry with ATR-multiple stop."""
    raise NotImplementedError


def compute_payoff(structure: TradeStructure) -> TradeStructure:
    """Return a copy with max_loss, max_profit and breakevens filled in."""
    raise NotImplementedError


def exit_plan(structure: TradeStructure, sleeve_cfg: dict[str, Any]) -> dict[str, Any]:
    """Profit target, stop and time-exit rules to show with the recommendation."""
    raise NotImplementedError
