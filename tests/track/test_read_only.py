"""Phase 4: the tracking package can only READ. No POST/PUT/PATCH/DELETE to any broker endpoint, no write-shaped
helpers, and a token carrying the Trade scope is refused before any account data is read."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from adesk.auth.tradestation_oauth import REQUESTED_SCOPES, ForbiddenScopeError, assert_read_only_scopes
from adesk.track.store import TrackStore
from adesk.track.sync import sync_fills, sync_positions, verify_read_only
from track_fakes import AS_OF, FakeBroker

PKG = Path(__file__).resolve().parents[2] / "adesk" / "track"
WRITE_ATTRS = {"post", "put", "patch", "delete", "request", "send"}
WRITE_NAME = re.compile(r"(^|_)(post|put|patch|delete|place|submit|cancel|modify|replace_order|send_order)(_|$)", re.I)


def _trees():
    return [(p, ast.parse(p.read_text())) for p in sorted(PKG.glob("*.py"))]


def test_package_makes_no_write_calls():
    bad = []
    for p, tree in _trees():
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr.lower() in WRITE_ATTRS:
                bad.append(f"{p.name}: {ast.unparse(n)}")
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and WRITE_NAME.search(n.name):
                bad.append(f"{p.name}: def {n.name}")
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r"orderexecution|/v3/orderexecution", n.value, re.I):
                bad.append(f"{p.name}: {n.value!r}")
    assert not bad, bad


def test_package_imports_no_http_library_directly():
    for p, tree in _trees():
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
                assert not any(m.split(".")[0] in {"requests", "httpx", "urllib3", "aiohttp", "http"} for m in mods), (p.name, mods)


def test_broker_calls_are_get_only_and_scoped_to_reads():
    b = FakeBroker()
    s = TrackStore()
    sync_positions(b.client, s)
    sync_fills(b.client, s, today=AS_OF)
    paths = [c[1] for c in b.api.calls]
    assert paths and all(p.startswith("/v3/brokerage/accounts") for p in paths)
    assert not any(seg in p for p in paths for seg in ("orderexecution", "/orders/", "confirm"))
    assert not hasattr(b.api, "post") and b.client.check_path("/v3/brokerage/accounts/X/positions") is None
    with pytest.raises(Exception):
        b.client.check_path("/v3/orderexecution/orders")


def test_granted_scopes_exclude_trade():
    assert "Trade" not in REQUESTED_SCOPES
    b = FakeBroker()
    sync_positions(b.client, TrackStore())                      # forces a token fetch; the fake grants read-only scopes
    tok = b.client.token_manager.current
    assert tok is not None and "Trade" not in tok.scope.split()
    assert verify_read_only(b.client) == tok.scope.split()


def test_trade_scope_is_refused_before_any_account_read():
    b = FakeBroker()
    b.signin.scope = "openid offline_access MarketData ReadAccount Trade"
    with pytest.raises(ForbiddenScopeError):
        sync_positions(b.client, TrackStore())
    assert not b.api.calls                                       # nothing was read with a trade-capable token
    with pytest.raises(ForbiddenScopeError):
        assert_read_only_scopes("ReadAccount Trade")
