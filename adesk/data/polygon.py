"""Polygon.io client for historical option chains with real bid/ask.

Future responsibility:
    * Enumerate option contracts that existed on a historical date
      (point-in-time, survivorship-free).
    * Pull historical NBBO quotes (real bid/ask, not mid or last trade)
      for contracts so backtests fill at realistic prices.
    * Pull daily stock aggregates for regime/feature backfill.

Implemented with plain ``requests``. Read-only by nature.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from adesk.schemas import OptionContract

if TYPE_CHECKING:
    import pandas as pd

BASE_URL: str = "https://api.polygon.io"


class PolygonClient:
    """Historical market-data client used primarily by ``adesk.backtest``."""

    def __init__(self, api_key: str, timeout_seconds: float = 15.0, max_requests_per_minute: int = 5) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_requests_per_minute = max_requests_per_minute

    def __repr__(self) -> str:  # never leak secrets into logs
        return "PolygonClient(api_key=***)"

    def get_option_contracts(self, underlying: str, as_of: date, expiration_gte: date | None = None, expiration_lte: date | None = None) -> list[OptionContract]:
        """Contracts listed on ``as_of`` (no quotes attached)."""
        raise NotImplementedError

    def get_option_quotes(self, option_symbol: str, start: date, end: date) -> pd.DataFrame:
        """Historical bid/ask quotes for one contract."""
        raise NotImplementedError

    def get_chain_snapshot(self, underlying: str, as_of: date) -> list[OptionContract]:
        """Reconstructed end-of-day chain with bid/ask for ``as_of``."""
        raise NotImplementedError

    def get_stock_aggregates(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        """OHLCV aggregates for an equity or ETF."""
        raise NotImplementedError
