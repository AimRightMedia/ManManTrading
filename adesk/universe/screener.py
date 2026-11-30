"""Universe builder.

Future responsibility:
    * Start from index membership or the explicit ticker list in
      ``universe``.
    * Drop names failing minimum price, average dollar volume, option open
      interest, and maximum bid/ask spread (percent of mid).
    * Attach sector labels so the risk engine can enforce sector caps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


def load_base_universe(universe_cfg: dict[str, Any]) -> list[str]:
    """Return the raw ticker list before liquidity filtering."""
    raise NotImplementedError


def apply_liquidity_filters(snapshot: pd.DataFrame, universe_cfg: dict[str, Any]) -> pd.DataFrame:
    """Filter a per-symbol liquidity snapshot; returns survivors with reasons."""
    raise NotImplementedError


def attach_sectors(symbols: list[str]) -> dict[str, str]:
    """Map each symbol to its GICS-style sector."""
    raise NotImplementedError


def build_universe(universe_cfg: dict[str, Any], snapshot: pd.DataFrame) -> pd.DataFrame:
    """End-to-end: base list -> filters -> sectors."""
    raise NotImplementedError
