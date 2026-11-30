"""TradeStation v3 OAuth2: one-time login and a self-refreshing token manager.

THE SCOPE LIST IS THE SECURITY MODEL
------------------------------------
This system requests ``MarketData``, ``ReadAccount`` and ``OptionSpreads``
and deliberately does NOT request ``Trade``. A token minted without
``Trade`` is structurally incapable of placing an order, so even a
catastrophic bug elsewhere cannot execute. The scope list is a module
constant, not a setting, and every token response (login and every refresh)
is checked: if a forbidden scope is ever granted, :class:`ForbiddenScopeError`
is raised immediately and the token is discarded. If the granted scopes
cannot be determined at all, :class:`ScopeVerificationError` is raised:
the check fails closed.

The ONLY HTTP POSTs in the whole package live in this module, and they go
only to :data:`TOKEN_URL` on the sign-in host (the token exchange and the
refresh). Everything that touches the API host is a GET, in
``adesk.data.tradestation``.

Flow:
    1. ``login()`` once: browser -> authorize URL -> localhost:8080 catches
       ``?code=`` -> exchange for tokens -> refresh token saved to ``.env``.
    2. ``TokenManager`` forever: refresh token -> 20-minute access tokens.
       ``get_token()`` refreshes when < 2 minutes remain; a background thread
       refreshes proactively at the 15-minute mark so callers never block.
"""

from __future__ import annotations

import base64
import json
import os
import secrets as pysecrets
import threading
import time
import webbrowser
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import requests
from dotenv import set_key

from adesk.logging_setup import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------
# Constants (deliberately NOT configurable)
# --------------------------------------------------------------------------
SIGNIN_HOST: str = "https://signin.tradestation.com"
AUTHORIZE_URL: str = f"{SIGNIN_HOST}/authorize"
TOKEN_URL: str = f"{SIGNIN_HOST}/oauth/token"
AUDIENCE: str = "https://api.tradestation.com"
DEFAULT_REDIRECT_URI: str = "http://localhost:8080"

#: Exactly the scopes requested. No ``Trade``. Do not add it "just in case".
REQUESTED_SCOPES: tuple[str, ...] = (
    "openid",
    "offline_access",
    "profile",
    "MarketData",
    "ReadAccount",
    "OptionSpreads",
)
#: Kept for backward compatibility with the scaffold name.
READ_ONLY_SCOPES = REQUESTED_SCOPES

#: Case-insensitive substrings that must never appear in a granted scope.
FORBIDDEN_SCOPE_SUBSTRINGS: tuple[str, ...] = ("trade",)

#: Scopes the data layer needs; missing ones are logged as warnings.
REQUIRED_DATA_SCOPES: tuple[str, ...] = ("MarketData", "ReadAccount")

ACCESS_TOKEN_REFRESH_MARGIN_SECONDS: int = 120  # get_token() refreshes inside this window
PROACTIVE_REFRESH_AFTER_SECONDS: int = 15 * 60  # background thread refreshes at this age


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class AuthError(RuntimeError):
    """Base class for authentication failures."""


class ForbiddenScopeError(AuthError):
    """A token was granted a scope that could allow trading. Fatal."""


class ScopeVerificationError(AuthError):
    """Granted scopes could not be determined, so read-only cannot be proven."""


class TokenRefreshError(AuthError):
    """The sign-in service rejected or failed a token request."""


class LoginError(AuthError):
    """The one-time browser login did not complete."""


# --------------------------------------------------------------------------
# Scope guard
# --------------------------------------------------------------------------
def _scope_tokens(scope: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(scope, (list, tuple)):
        return [str(s) for s in scope]
    return str(scope).split()


def assert_read_only_scopes(scope: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Raise unless ``scope`` is known and contains nothing trade-capable.

    Returns the parsed scope tokens on success.
    """
    if scope is None or (isinstance(scope, str) and not scope.strip()):
        raise ScopeVerificationError("token response carried no scope information; refusing to use it")
    tokens = _scope_tokens(scope)
    bad = [t for t in tokens if any(f in t.lower() for f in FORBIDDEN_SCOPE_SUBSTRINGS)]
    if bad:
        raise ForbiddenScopeError(
            f"granted scope includes forbidden trade-capable scope(s) {bad}; "
            "this system must never hold a token that can place orders"
        )
    missing = [s for s in REQUIRED_DATA_SCOPES if s not in tokens]
    if missing:
        log.warning("granted scope is missing data scope(s)", extra={"ctx": {"missing": missing}})
    return tokens


# Guard the constant itself at import time.
assert_read_only_scopes(" ".join(REQUESTED_SCOPES))


def _jwt_scope_claim(token: str) -> str | list[str] | None:
    """Best-effort read of the ``scope`` claim of a JWT access token (no verification)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except (IndexError, ValueError):
        return None
    return claims.get("scope") or claims.get("scp")


def granted_scope(token_response: Mapping[str, Any]) -> str | list[str] | None:
    """The granted scope from a token response, falling back to the JWT claim."""
    scope = token_response.get("scope")
    if scope:
        return scope
    access = token_response.get("access_token")
    return _jwt_scope_claim(access) if access else None


# --------------------------------------------------------------------------
# The only POST in the package: sign-in host, /oauth/token
# --------------------------------------------------------------------------
def _post_token_request(form: Mapping[str, str], session: requests.Session | None, timeout: float) -> dict[str, Any]:
    """POST form data to the sign-in token endpoint and return the JSON body."""
    assert TOKEN_URL.startswith(SIGNIN_HOST + "/") and urlparse(TOKEN_URL).path == "/oauth/token"
    http = session or requests
    try:
        resp = http.post(
            TOKEN_URL,
            data=dict(form),
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise TokenRefreshError(f"token request failed: {type(exc).__name__}: {exc}") from exc
    try:
        body = resp.json()
    except ValueError:
        body = {}
    if resp.status_code != 200:
        err = body.get("error") or resp.status_code
        desc = body.get("error_description", "")
        hint = " (refresh token revoked or expired: run `python main.py login`)" if err == "invalid_grant" else ""
        raise TokenRefreshError(f"sign-in service returned {err}: {desc}{hint}")
    if "access_token" not in body:
        raise TokenRefreshError("sign-in service response has no access_token")
    return body


# --------------------------------------------------------------------------
# .env persistence
# --------------------------------------------------------------------------
def save_refresh_token(env_path: Path | str, refresh_token: str, key: str = "TS_REFRESH_TOKEN") -> Path:
    """Write/replace ``key`` in ``env_path`` (created with 0600 if missing)."""
    path = Path(env_path)
    if not path.exists():
        path.touch(mode=0o600)
    set_key(str(path), key, refresh_token, quote_mode="never")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


# --------------------------------------------------------------------------
# Phase 1: one-time login
# --------------------------------------------------------------------------
def build_authorize_url(client_id: str, state: str, redirect_uri: str = DEFAULT_REDIRECT_URI) -> str:
    """Authorize URL for the authorization-code flow with read-only scopes."""
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "audience": AUDIENCE,
        "state": state,
        "scope": " ".join(REQUESTED_SCOPES),
    }
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


@dataclass(frozen=True)
class LoginResult:
    """Outcome of :func:`login`. Holds no token values in its repr."""

    env_path: Path
    scope: str
    access_token_expires_in: int

    def __repr__(self) -> str:
        return f"LoginResult(env_path={str(self.env_path)!r}, scope={self.scope!r})"


class _CallbackServer(HTTPServer):
    result: dict[str, str]
    done: threading.Event


class _CallbackHandler(BaseHTTPRequestHandler):
    server: _CallbackServer

    def do_GET(self) -> None:  # noqa: N802 -- localhost redirect catcher only
        query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        if "code" not in query and "error" not in query:
            self.send_response(404)
            self.end_headers()
            return
        self.server.result = query
        ok = "code" in query
        self.send_response(200 if ok else 400)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        msg = "adesk login complete. You can close this tab." if ok else "adesk login failed. Check the terminal."
        self.wfile.write(f"<html><body><p>{msg}</p></body></html>".encode())
        self.server.done.set()

    def log_message(self, format: str, *args: Any) -> None:  # silence default stderr logging
        return


def login(
    client_id: str,
    client_secret: str,
    env_path: Path | str = ".env",
    redirect_uri: str = DEFAULT_REDIRECT_URI,
    timeout_seconds: float = 300.0,
    open_browser: Callable[[str], Any] = webbrowser.open,
    session: requests.Session | None = None,
    request_timeout: float = 15.0,
) -> LoginResult:
    """Interactive one-time login. Saves the refresh token to ``env_path``.

    Opens the browser to the authorize URL, catches the redirect on the
    redirect URI's localhost port, exchanges the code, verifies the granted
    scopes are read-only, and writes ``TS_REFRESH_TOKEN`` to ``.env``.
    """
    if not client_id or not client_secret:
        raise LoginError("TS_CLIENT_ID and TS_CLIENT_SECRET must be set before login")
    parsed = urlparse(redirect_uri)
    if parsed.hostname not in ("localhost", "127.0.0.1") or not parsed.port:
        raise LoginError(f"redirect_uri must be http://localhost:<port>, got {redirect_uri!r}")

    state = pysecrets.token_urlsafe(32)
    server = _CallbackServer(("127.0.0.1", parsed.port), _CallbackHandler)
    server.result = {}
    server.done = threading.Event()
    thread = threading.Thread(target=server.serve_forever, name="adesk-login-callback", daemon=True)
    thread.start()
    try:
        url = build_authorize_url(client_id, state, redirect_uri)
        print(f"Opening browser for TradeStation login. If it does not open, visit:\n  {url}\n")
        open_browser(url)
        if not server.done.wait(timeout_seconds):
            raise LoginError(f"no redirect received on {redirect_uri} within {timeout_seconds:.0f}s")
    finally:
        server.shutdown()
        server.server_close()

    result = server.result
    if "error" in result:
        raise LoginError(f"authorization denied: {result.get('error')}: {result.get('error_description', '')}")
    if not pysecrets.compare_digest(result.get("state", ""), state):
        raise LoginError("state mismatch on redirect; possible CSRF, aborting")

    body = _post_token_request(
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "client_secret": client_secret,
            "code": result["code"],
            "redirect_uri": redirect_uri,
        },
        session,
        request_timeout,
    )
    tokens = assert_read_only_scopes(granted_scope(body))
    refresh_token = body.get("refresh_token")
    if not refresh_token:
        raise LoginError("no refresh_token returned; is offline_access enabled for this API key?")
    path = save_refresh_token(env_path, refresh_token)
    log.info("login complete; refresh token saved", extra={"ctx": {"env": path, "scope": " ".join(tokens)}})
    return LoginResult(env_path=path, scope=" ".join(tokens), access_token_expires_in=int(body.get("expires_in", 0)))


# --------------------------------------------------------------------------
# Phase 2: token manager
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AccessToken:
    """A bearer token, when it was issued and when it expires (epoch seconds)."""

    token: str
    issued_at: float
    expires_at: float
    scope: str = ""

    def __repr__(self) -> str:
        exp = datetime.fromtimestamp(self.expires_at, tz=timezone.utc).isoformat()
        return f"AccessToken(token=***, expires_at={exp}, scope={self.scope!r})"

    def seconds_left(self, now: float) -> float:
        return self.expires_at - now


class TokenManager:
    """Thread-safe holder of the access token with proactive background refresh.

    * :meth:`get_token` returns the cached token when it has more than
      ``refresh_margin_seconds`` left, otherwise refreshes first.
    * :meth:`start_background_refresh` runs a daemon thread that refreshes
      at ``proactive_refresh_after_seconds`` after issue (15 min of a 20 min
      token) so request paths never block on a refresh.
    * Every refresh re-asserts read-only scopes. A forbidden scope is fatal:
      the token is discarded and every later :meth:`get_token` re-raises.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        *,
        timeout_seconds: float = 15.0,
        refresh_margin_seconds: float = ACCESS_TOKEN_REFRESH_MARGIN_SECONDS,
        proactive_refresh_after_seconds: float = PROACTIVE_REFRESH_AFTER_SECONDS,
        retry_backoff_seconds: float = 15.0,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.time,
        env_path: Path | str | None = None,
    ) -> None:
        if not (client_id and client_secret and refresh_token):
            raise AuthError("TokenManager needs client_id, client_secret and refresh_token")
        self.client_id = client_id
        self._client_secret = client_secret
        self._refresh_token = refresh_token
        self.timeout_seconds = timeout_seconds
        self.refresh_margin_seconds = refresh_margin_seconds
        self.proactive_refresh_after_seconds = proactive_refresh_after_seconds
        self.retry_backoff_seconds = retry_backoff_seconds
        self.env_path = Path(env_path) if env_path else None
        self._session = session or requests.Session()
        self._clock = clock
        self._lock = threading.RLock()
        self._token: AccessToken | None = None
        self._fatal: AuthError | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self.refresh_count = 0

    @classmethod
    def from_config(cls, config: Any, env_path: Path | str | None = None) -> TokenManager:
        auth = config.section("auth") if hasattr(config, "section") else {}
        return cls(
            config.secrets.ts_client_id,
            config.secrets.ts_client_secret,
            config.secrets.ts_refresh_token,
            timeout_seconds=float(auth.get("request_timeout_seconds", 15.0)),
            refresh_margin_seconds=float(auth.get("refresh_margin_seconds", ACCESS_TOKEN_REFRESH_MARGIN_SECONDS)),
            proactive_refresh_after_seconds=float(auth.get("proactive_refresh_after_seconds", PROACTIVE_REFRESH_AFTER_SECONDS)),
            env_path=env_path,
        )

    def __repr__(self) -> str:  # never leak secrets into logs
        return f"TokenManager(client_id={self.client_id[:4]}***, token={self._token!r})"

    # -- public API --------------------------------------------------------
    def get_token(self) -> str:
        """A valid bearer token, refreshing first if under the margin."""
        with self._lock:
            if self._fatal is not None:
                raise self._fatal
            if self.is_expired(self.refresh_margin_seconds):
                self._refresh_locked(trigger="on_demand" if self._token else "initial")
            assert self._token is not None
            return self._token.token

    #: Scaffold-era name.
    get_access_token = get_token

    def force_refresh(self, reason: str = "forced") -> AccessToken:
        """Refresh now regardless of expiry (used after a 401)."""
        with self._lock:
            if self._fatal is not None:
                raise self._fatal
            return self._refresh_locked(trigger=reason)

    refresh = force_refresh

    def invalidate(self) -> None:
        """Drop the cached token so the next :meth:`get_token` must refresh."""
        with self._lock:
            self._token = None

    def is_expired(self, buffer_seconds: float = 0.0) -> bool:
        """True if there is no token or it expires within ``buffer_seconds``."""
        with self._lock:
            return self._token is None or self._token.seconds_left(self._clock()) <= buffer_seconds

    @property
    def current(self) -> AccessToken | None:
        return self._token

    # -- background refresh ------------------------------------------------
    def start_background_refresh(self) -> None:
        """Start the proactive refresh daemon (idempotent)."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="adesk-token-refresh", daemon=True)
        self._thread.start()
        log.info("background token refresh started", extra={"ctx": {"refresh_after_s": self.proactive_refresh_after_seconds}})

    def stop_background_refresh(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)
        self._thread = None

    def __enter__(self) -> TokenManager:
        self.start_background_refresh()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop_background_refresh()

    def seconds_until_proactive_refresh(self) -> float:
        with self._lock:
            if self._token is None:
                return 0.0
            lifetime = self._token.expires_at - self._token.issued_at
            refresh_age = min(self.proactive_refresh_after_seconds, max(lifetime - self.refresh_margin_seconds, 0.0))
            return max(self._token.issued_at + refresh_age - self._clock(), 0.0)

    def _run(self) -> None:
        delay = 0.0
        while not self._stop.is_set():
            self._wake.wait(delay)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                if self.seconds_until_proactive_refresh() <= 0:
                    with self._lock:
                        self._refresh_locked(trigger="background")
                delay = max(self.seconds_until_proactive_refresh(), 0.05)
            except (ForbiddenScopeError, ScopeVerificationError):
                log.critical("background refresh stopped: scope check failed")
                return
            except AuthError as exc:
                log.error("background token refresh failed; will retry", extra={"ctx": {"error": exc, "retry_in_s": self.retry_backoff_seconds}})
                delay = self.retry_backoff_seconds

    # -- internals ---------------------------------------------------------
    def _refresh_locked(self, trigger: str) -> AccessToken:
        """Refresh-token grant. Caller must hold ``self._lock``."""
        issued = self._clock()
        body = _post_token_request(
            {
                "grant_type": "refresh_token",
                "client_id": self.client_id,
                "client_secret": self._client_secret,
                "refresh_token": self._refresh_token,
            },
            self._session,
            self.timeout_seconds,
        )
        try:
            tokens = assert_read_only_scopes(granted_scope(body))
        except AuthError as exc:
            self._token = None
            self._fatal = exc
            log.critical("token scope check FAILED; token discarded", extra={"ctx": {"error": exc}})
            raise
        new_refresh = body.get("refresh_token")
        if new_refresh and new_refresh != self._refresh_token:
            self._refresh_token = new_refresh
            if self.env_path:
                save_refresh_token(self.env_path, new_refresh)
            log.info("refresh token rotated by sign-in service", extra={"ctx": {"persisted": bool(self.env_path)}})
        expires_in = float(body.get("expires_in", 1200))
        self._token = AccessToken(body["access_token"], issued, issued + expires_in, " ".join(tokens))
        self.refresh_count += 1
        log.info(
            "access token refreshed",
            extra={
                "ctx": {
                    "trigger": trigger,
                    "expires_in_s": int(expires_in),
                    "expires_at": datetime.fromtimestamp(issued + expires_in, tz=timezone.utc).isoformat(),
                    "refresh_count": self.refresh_count,
                    "scope": self._token.scope,
                }
            },
        )
        return self._token
