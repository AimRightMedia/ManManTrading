"""TradeStation v3 OAuth2 token management (read-only scopes only).

Future responsibility:
    * Exchange the long-lived refresh token (``TS_REFRESH_TOKEN``) for a
      short-lived access token via the TradeStation sign-in service.
    * Cache the access token in memory and refresh it shortly before expiry.
    * Request only read scopes (market data + account read). Trading scopes
      are never requested; this system cannot place orders.

Implemented with plain ``requests``; no third-party TradeStation SDK.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

#: Token endpoint for the TradeStation sign-in service.
TOKEN_URL: str = "https://signin.tradestation.com/oauth/token"

#: Scopes this system is allowed to request. Read-only by design.
READ_ONLY_SCOPES: tuple[str, ...] = ("openid", "offline_access", "MarketData", "ReadAccount")


@dataclass(frozen=True)
class AccessToken:
    """A bearer token and its absolute expiry time (UTC)."""

    token: str
    expires_at: datetime
    scope: str = ""


class TokenManager:
    """Holds credentials and hands out a valid access token on demand."""

    def __init__(self, client_id: str, client_secret: str, refresh_token: str, timeout_seconds: float = 10.0) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.timeout_seconds = timeout_seconds
        self._token: AccessToken | None = None

    def __repr__(self) -> str:  # never leak secrets into logs
        return f"TokenManager(client_id={self.client_id[:4]}***)"

    def get_access_token(self) -> str:
        """Return a valid bearer token, refreshing if within the expiry buffer."""
        raise NotImplementedError

    def refresh(self) -> AccessToken:
        """Force a refresh-token grant and cache the result."""
        raise NotImplementedError

    def is_expired(self, buffer_seconds: int = 60) -> bool:
        """True if there is no token or it expires within ``buffer_seconds``."""
        raise NotImplementedError
