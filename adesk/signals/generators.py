"""Signal generators.

Future responsibility:
    * Equity sleeve: trend/breakout/momentum signals with ATR context.
    * Options sleeves: IV rank / IV percentile, term structure, skew and
      expected-move features that decide *whether* an income or asymmetric
      structure is worth building on a name.
    * Every signal is gated by the current regime against each sleeve's
      ``allowed_regimes``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from adesk.schemas import RegimeState, Sleeve

if TYPE_CHECKING:
    import pandas as pd


def atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average true range."""
    raise NotImplementedError


def iv_rank(iv_history: pd.Series, lookback_days: int = 252) -> float:
    """Current IV's rank within its trailing range, 0-100."""
    raise NotImplementedError


def equity_signals(bars: pd.DataFrame, equity_cfg: dict[str, Any]) -> pd.DataFrame:
    """Per-symbol equity entry signals and scores."""
    raise NotImplementedError


def options_signals(bars: pd.DataFrame, iv_history: pd.DataFrame, sleeve_cfg: dict[str, Any]) -> pd.DataFrame:
    """Per-symbol volatility features for the options sleeves."""
    raise NotImplementedError


def regime_allows(sleeve: Sleeve, regime: RegimeState, sleeve_cfg: dict[str, Any], min_confidence: float) -> bool:
    """True if the sleeve may produce candidates under this regime."""
    raise NotImplementedError
