"""In-memory stand-ins for requests.Session. No network."""

from __future__ import annotations

import base64
import itertools
import json
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urlparse

import requests

_counter = itertools.count(1)


def make_response(status: int = 200, body: Any = None, headers: dict[str, str] | None = None) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp._content = json.dumps(body if body is not None else {}).encode()
    resp.headers.update(headers or {})
    return resp


def fake_jwt(scope: str | list[str]) -> str:
    def seg(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    return f"{seg({'alg': 'none'})}.{seg({'scope': scope, 'n': next(_counter)})}.sig"


class FakeSignin:
    """Fake session for the sign-in host's /oauth/token."""

    def __init__(self, scope: str | None = "openid offline_access profile MarketData ReadAccount OptionSpreads",
                 expires_in: int = 1200, status: int = 200, rotate_refresh: bool = False, include_scope: bool = True) -> None:
        self.scope = scope
        self.expires_in = expires_in
        self.status = status
        self.rotate_refresh = rotate_refresh
        self.include_scope = include_scope
        self.posts: list[tuple[str, dict]] = []

    def post(self, url: str, data: dict | None = None, headers: dict | None = None, timeout: float | None = None) -> requests.Response:
        self.posts.append((url, dict(data or {})))
        if self.status != 200:
            return make_response(self.status, {"error": "invalid_grant", "error_description": "Unknown or invalid refresh token."})
        n = next(_counter)
        body: dict[str, Any] = {"access_token": f"access-{n}", "expires_in": self.expires_in, "token_type": "Bearer", "id_token": "x"}
        if self.include_scope and self.scope is not None:
            body["scope"] = self.scope
        if data and data.get("grant_type") == "authorization_code":
            body["refresh_token"] = "refresh-from-login"
        elif self.rotate_refresh:
            body["refresh_token"] = f"rotated-{n}"
        return make_response(200, body)


class FakeAPI:
    """Fake session for the API host. ``routes`` maps a path prefix to a handler."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, Callable[[str, dict], requests.Response | Any]]] = []
        self.calls: list[tuple[str, str, dict, dict]] = []  # (host, decoded path, params, headers)
        self.queue: list[requests.Response] = []

    def route(self, prefix: str, handler: Callable[[str, dict], Any]) -> None:
        self.routes.append((prefix, handler))

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, timeout: float | None = None) -> requests.Response:
        u = urlparse(url)
        path = unquote(u.path)
        self.calls.append((f"{u.scheme}://{u.netloc}", path, dict(params or {}), dict(headers or {})))
        if self.queue:
            return self.queue.pop(0)
        for prefix, handler in self.routes:
            if path.startswith(prefix):
                out = handler(path, dict(params or {}))
                return out if isinstance(out, requests.Response) else make_response(200, out)
        return make_response(404, {"Message": f"no fake route for {path}"})
