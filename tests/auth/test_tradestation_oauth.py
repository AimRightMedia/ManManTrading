"""Phase 1-2: login, scope guard, token manager, background refresh (offline)."""

from __future__ import annotations

import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from dotenv import dotenv_values

from adesk.auth import tradestation_oauth as oauth
from adesk.auth.tradestation_oauth import (
    ForbiddenScopeError,
    LoginError,
    ScopeVerificationError,
    TokenManager,
    TokenRefreshError,
    assert_read_only_scopes,
    build_authorize_url,
    login,
)
from ts_fakes import FakeSignin, fake_jwt


# -- scope guard -----------------------------------------------------------------
def test_requested_scopes_exact_and_exclude_trade():
    assert oauth.REQUESTED_SCOPES == ("openid", "offline_access", "profile", "MarketData", "ReadAccount", "OptionSpreads")
    assert not any("trade" in s.lower() for s in oauth.REQUESTED_SCOPES)


@pytest.mark.parametrize("scope", ["openid MarketData ReadAccount Trade", "MarketData trade", ["MarketData", "Trade"], "MarketData TradeOptions"])
def test_trade_scope_is_rejected(scope):
    with pytest.raises(ForbiddenScopeError):
        assert_read_only_scopes(scope)


@pytest.mark.parametrize("scope", [None, "", "   "])
def test_unknown_scope_fails_closed(scope):
    with pytest.raises(ScopeVerificationError):
        assert_read_only_scopes(scope)


def test_scope_falls_back_to_jwt_claim():
    body = {"access_token": fake_jwt(["MarketData", "ReadAccount"])}
    assert oauth.granted_scope(body) == ["MarketData", "ReadAccount"]
    body = {"access_token": fake_jwt("MarketData Trade")}
    with pytest.raises(ForbiddenScopeError):
        assert_read_only_scopes(oauth.granted_scope(body))


def test_authorize_url():
    url = build_authorize_url("cid", "st8")
    q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
    assert url.startswith("https://signin.tradestation.com/authorize?")
    assert q == {
        "response_type": "code", "client_id": "cid", "redirect_uri": "http://localhost:8080",
        "audience": "https://api.tradestation.com", "state": "st8",
        "scope": "openid offline_access profile MarketData ReadAccount OptionSpreads",
    }


# -- Phase 1: login ---------------------------------------------------------------
def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fake_browser(state_override: str | None = None, error: str | None = None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route localhost via a proxy
    def open_browser(url: str) -> None:
        q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        cb = q["redirect_uri"].replace("localhost", "127.0.0.1")
        query = f"error={error}" if error else f"code=auth-code-123&state={state_override or q['state']}"
        def hit():
            time.sleep(0.05)
            try:
                opener.open(f"{cb}/?{query}", timeout=5).read()
            except Exception:
                pass
        threading.Thread(target=hit, daemon=True).start()
    return open_browser


def test_login_writes_refresh_token_and_checks_scopes(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text("TS_CLIENT_ID=cid\nOTHER=keep\n")
    signin = FakeSignin()
    port = _free_port()
    result = login("cid", "csecret", env_path=env, redirect_uri=f"http://localhost:{port}",
                   timeout_seconds=5, open_browser=_fake_browser(), session=signin)
    values = dotenv_values(env)
    assert values["TS_REFRESH_TOKEN"] == "refresh-from-login"
    assert values["OTHER"] == "keep"
    assert "Trade" not in result.scope and "MarketData" in result.scope
    url, form = signin.posts[0]
    assert url == "https://signin.tradestation.com/oauth/token"
    assert form["grant_type"] == "authorization_code" and form["code"] == "auth-code-123"
    assert form["redirect_uri"] == f"http://localhost:{port}"
    assert "refresh-from-login" not in repr(result)
    assert (env.stat().st_mode & 0o777) == 0o600


def test_login_rejects_trade_scope_and_does_not_save(tmp_path: Path):
    env = tmp_path / ".env"
    with pytest.raises(ForbiddenScopeError):
        login("cid", "cs", env_path=env, redirect_uri=f"http://localhost:{_free_port()}", timeout_seconds=5,
              open_browser=_fake_browser(), session=FakeSignin(scope="openid MarketData Trade"))
    assert not env.exists()


def test_login_rejects_state_mismatch(tmp_path: Path):
    with pytest.raises(LoginError, match="state mismatch"):
        login("cid", "cs", env_path=tmp_path / ".env", redirect_uri=f"http://localhost:{_free_port()}",
              timeout_seconds=5, open_browser=_fake_browser(state_override="evil"), session=FakeSignin())


def test_login_denied(tmp_path: Path):
    with pytest.raises(LoginError, match="denied"):
        login("cid", "cs", env_path=tmp_path / ".env", redirect_uri=f"http://localhost:{_free_port()}",
              timeout_seconds=5, open_browser=_fake_browser(error="access_denied"), session=FakeSignin())


def test_login_requires_client_credentials(tmp_path):
    with pytest.raises(LoginError):
        login("", "", env_path=tmp_path / ".env")


# -- Phase 2: token manager ----------------------------------------------------
class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t
    def __call__(self) -> float:
        return self.t


def _tm(signin=None, clock=None, **kw) -> TokenManager:
    return TokenManager("cid", "csecret", "rtok", session=signin or FakeSignin(), clock=clock or Clock(), **kw)


def test_get_token_caches_then_force_expire_mints_new():
    signin = FakeSignin()
    tm = _tm(signin)
    t1, t2 = tm.get_token(), tm.get_token()
    assert t1 == t2 and tm.refresh_count == 1
    tm.invalidate()
    t3 = tm.get_token()
    assert t3 != t1 and tm.refresh_count == 2
    assert all(form["grant_type"] == "refresh_token" and form["refresh_token"] == "rtok" for _, form in signin.posts)


def test_refreshes_inside_two_minute_margin():
    clock = Clock()
    tm = _tm(clock=clock)
    t1 = tm.get_token()
    clock.t += 1200 - 121          # 121 s left: still valid
    assert tm.get_token() == t1
    clock.t += 2                   # 119 s left: must refresh first
    assert tm.get_token() != t1 and tm.refresh_count == 2


def test_refresh_rechecks_scopes_and_is_fatal():
    signin = FakeSignin()
    tm = _tm(signin)
    tm.get_token()
    signin.scope = "openid MarketData ReadAccount Trade"
    with pytest.raises(ForbiddenScopeError):
        tm.force_refresh()
    assert tm.current is None
    signin.scope = "MarketData ReadAccount"   # even if it "recovers", the manager stays dead
    with pytest.raises(ForbiddenScopeError):
        tm.get_token()


def test_missing_scope_on_refresh_fails_closed():
    with pytest.raises(ScopeVerificationError):
        _tm(FakeSignin(include_scope=False)).get_token()


def test_invalid_grant_message():
    with pytest.raises(TokenRefreshError, match="main.py login"):
        _tm(FakeSignin(status=400)).get_token()


def test_rotated_refresh_token_is_persisted(tmp_path):
    env = tmp_path / ".env"
    tm = _tm(FakeSignin(rotate_refresh=True), env_path=env)
    tm.get_token()
    assert dotenv_values(env)["TS_REFRESH_TOKEN"].startswith("rotated-")


def test_repr_hides_secrets():
    tm = _tm()
    tm.get_token()
    r = repr(tm)
    assert "csecret" not in r and "rtok" not in r and "access-" not in r


def test_thread_safety_single_refresh_under_contention():
    signin = FakeSignin()
    tm = _tm(signin)
    out: list[str] = []
    threads = [threading.Thread(target=lambda: out.append(tm.get_token())) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(out)) == 1 and len(signin.posts) == 1


def test_proactive_schedule_is_15_minutes():
    clock = Clock()
    tm = _tm(clock=clock)
    tm.get_token()
    assert tm.seconds_until_proactive_refresh() == pytest.approx(900)
    clock.t += 600
    assert tm.seconds_until_proactive_refresh() == pytest.approx(300)


def test_background_thread_refreshes_on_schedule():
    signin = FakeSignin()
    tm = TokenManager("cid", "cs", "rt", session=signin, proactive_refresh_after_seconds=0.2)
    tm.get_token()
    with tm:
        time.sleep(1.1)
    n = tm.refresh_count
    assert n >= 4, n                 # initial + ~5 background refreshes
    time.sleep(0.4)
    assert tm.refresh_count == n     # stopped cleanly


def test_background_thread_survives_transient_failure():
    signin = FakeSignin()
    tm = TokenManager("cid", "cs", "rt", session=signin, proactive_refresh_after_seconds=0.1, retry_backoff_seconds=0.1)
    tm.get_token()
    signin.status = 503
    tm.start_background_refresh()
    time.sleep(0.35)
    signin.status = 200
    time.sleep(0.5)
    tm.stop_background_refresh()
    assert tm.refresh_count >= 2 and tm._fatal is None
