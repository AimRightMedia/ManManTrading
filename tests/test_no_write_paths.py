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
    assert len(found) == 1, [(str(p), ast.unparse(c)) for p, c in found]
    path, call = found[0]
    assert path == AUTH_MODULE and call.func.attr == "post"
    assert isinstance(call.args[0], ast.Name) and call.args[0].id == "TOKEN_URL"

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
