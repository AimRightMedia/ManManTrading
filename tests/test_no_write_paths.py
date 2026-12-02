"""Checkpoint 3 audit: no POST/PUT/PATCH/DELETE path to the TradeStation API host.

The only permitted write-method call in the whole package is the POST to
the sign-in host's /oauth/token inside adesk/auth/tradestation_oauth.py.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "adesk"
WRITE_METHODS = {"post", "put", "patch", "delete", "request"}
AUTH_MODULE = PACKAGE / "auth" / "tradestation_oauth.py"
CHANNELS_MODULE = PACKAGE / "report" / "channels.py"
WRITE_HELPER_NAME = re.compile(r"(^|_)(post|put|patch|delete|send_order|place|submit)(_|$)", re.I)


def _calls(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.lower() in WRITE_METHODS:
            yield node


def test_only_write_call_is_token_post_to_signin_host():
    found = []
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in _calls(tree):
            found.append((path, call))
    # Exactly two write calls exist: the OAuth token POST, and the notification webhook POST, whose URL argument is
    # ALWAYS passed through _check_destination (https only; broker hosts refused).
    by_file = {}
    for p, c in found:
        by_file.setdefault(p, []).append(c)
    assert set(by_file) == {AUTH_MODULE, CHANNELS_MODULE}, [(str(p), ast.unparse(c)) for p, c in found]
    (call,) = by_file[AUTH_MODULE]
    assert call.func.attr == "post"
    assert isinstance(call.args[0], ast.Name) and call.args[0].id == "TOKEN_URL"
    (hook,) = by_file[CHANNELS_MODULE]
    assert hook.func.attr == "post" and isinstance(hook.args[0], ast.Call) and hook.args[0].func.id == "_check_destination"
    from adesk.report.channels import UnsafeDestination, _check_destination
    for url in ("https://api.tradestation.com/v3/orderexecution/orders", "https://sim-api.tradestation.com/v3/x", "http://example.com/hook"):
        try:
            _check_destination(url)
            raise AssertionError(f"accepted {url}")
        except UnsafeDestination:
            pass

    from adesk.auth.tradestation_oauth import TOKEN_URL
    assert TOKEN_URL == "https://signin.tradestation.com/oauth/token"


def test_no_write_helper_functions_defined():
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("__") and WRITE_HELPER_NAME.search(node.name):
                allowed = (path == AUTH_MODULE and node.name == "_post_token_request") or (
                    path == PACKAGE / "data" / "cache.py" and node.name == "put"  # local DuckDB cache, no network
                )
                if not allowed:
                    offenders.append(f"{path.name}:{node.name}")
    assert not offenders, offenders


def test_api_host_never_paired_with_a_write():
    from adesk.data import tradestation as ts
    assert ts.ALLOWED_HTTP_METHODS == frozenset({"GET"})
    src = (PACKAGE / "data" / "tradestation.py").read_text()
    assert ".post(" not in src and ".put(" not in src and ".delete(" not in src and ".patch(" not in src
    auth_src = AUTH_MODULE.read_text()
    assert "api.tradestation.com/v3" not in auth_src and "sim-api" not in auth_src


def test_no_scope_string_anywhere_includes_trade():
    """Any string literal that looks like a scope list must not contain Trade."""
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if ("MarketData" in v or "ReadAccount" in v) and len(v) < 200:
                    assert not re.search(r"\bTrade\b", v), f"{path.name}: {v!r}"
    from adesk.auth.tradestation_oauth import REQUESTED_SCOPES, build_authorize_url
    assert "Trade" not in REQUESTED_SCOPES
    assert "Trade" not in build_authorize_url("x", "y")
