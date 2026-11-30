"""Backtest engine.

Future responsibility:
    * Replay the full recommendation pipeline day by day using only data
      available at that time (point-in-time Polygon chains, no lookahead).
    * Simulate the operator taking every recommendation, filling at the
      real historical bid/ask (sell at bid, buy at ask), plus commissions.
    * Apply exit rules (profit targets, stops, time exits) exactly as the
      live tracker would alert them.
    * Report per-sleeve and per-regime performance, drawdowns and breaker
      activations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class BacktestResult:
    """Outputs of a backtest run."""

    start: date
    end: date
    equity_curve: Any = None  # pd.Series once implemented
    trades: Any = None  # pd.DataFrame once implemented
    metrics: dict[str, float] = field(default_factory=dict)


def run_backtest(config: Any, start: date, end: date, initial_equity: float) -> BacktestResult:
    """Walk-forward simulation over [start, end]."""
    raise NotImplementedError


def fill_price(bid: float, ask: float, side: str, slippage_pct_of_spread: float = 0.0) -> float:
    """Conservative simulated fill at the touch (plus optional slippage)."""
    raise NotImplementedError


def summarize(result: BacktestResult) -> pd.DataFrame:
    """Tabular metrics: CAGR, Sharpe, max DD, win rate, by sleeve/regime."""
    raise NotImplementedError
