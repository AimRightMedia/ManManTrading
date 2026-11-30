"""Read-only TradeStation v3 WebAPI client.

Future responsibility:
    * Live quotes, historical bars, option expirations and option chains
      (market-data endpoints).
    * Account sync: balances and positions (brokerage *read* endpoints),
      used to size recommendations and track what the operator holds.

Hard constraints (architectural, not configurable):
    * HTTP ``GET`` only. The client refuses any other method.
    * Only paths under :data:`ALLOWED_PATH_PREFIXES` may be requested.
    * No order-placement, order-modification or order-cancel endpoints are
      referenced anywhere in this module or this package.

Implemented with plain ``requests``; no third-party TradeStation SDK.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from adesk.schemas import OptionContract

if TYPE_CHECKING:
    import pandas as pd

    from adesk.auth.tradestation_oauth import TokenManager

BASE_URLS: dict[str, str] = {
    "sim": "https://sim-api.tradestation.com/v3",
    "live": "https://api.tradestation.com/v3",
}

#: The only HTTP methods this client may issue.
ALLOWED_HTTP_METHODS: frozenset[str] = frozenset({"GET"})

#: The only API path prefixes this client may touch.
ALLOWED_PATH_PREFIXES: tuple[str, ...] = ("/marketdata/", "/brokerage/accounts")


class ReadOnlyViolation(RuntimeError):
    """Raised if code attempts a non-GET method or a non-allow-listed path."""


class TradeStationClient:
    """Thin, read-only wrapper around the raw v3 REST API."""

    def __init__(self, token_manager: TokenManager, environment: str = "sim", timeout_seconds: float = 10.0, max_retries: int = 3) -> None:
        self.token_manager = token_manager
        self.environment = environment
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Issue an authenticated GET after enforcing the read-only allow-list."""
        raise NotImplementedError

    # -- market data -------------------------------------------------------
    def get_quotes(self, symbols: list[str]) -> pd.DataFrame:
        """Latest quote snapshot for each symbol (bid, ask, last, volume)."""
        raise NotImplementedError

    def get_bars(self, symbol: str, interval: int = 1, unit: str = "Daily", start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
        """Historical OHLCV bars indexed by timestamp."""
        raise NotImplementedError

    def get_option_expirations(self, underlying: str) -> list[date]:
        """Listed expirations for an underlying."""
        raise NotImplementedError

    def get_option_chain(self, underlying: str, expiration: date, strike_range: int | None = None) -> list[OptionContract]:
        """Option chain snapshot for one expiration, with bid/ask and OI."""
        raise NotImplementedError

    # -- account sync (read-only) ----------------------------------------
    def get_balances(self, account_id: str) -> dict[str, float]:
        """Account equity, cash and buying power."""
        raise NotImplementedError

    def get_positions(self, account_id: str) -> pd.DataFrame:
        """Current positions held in the account."""
        raise NotImplementedError
