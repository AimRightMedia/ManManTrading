"""Real API wiring, read-only. There is no order path, so there is nothing to place or cancel."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

pytestmark = pytest.mark.live


def test_tradestation_auth_is_read_only(ts_client):
    from adesk.auth.tradestation_oauth import REQUESTED_SCOPES, assert_read_only_scopes

    ts_client.token_manager.get_token()
    tok = ts_client.token_manager.current
    scopes = assert_read_only_scopes(tok.scope)                      # raises on any trade-capable scope
    assert "Trade" not in scopes and set(scopes) <= set(REQUESTED_SCOPES) | {"openid", "offline_access", "profile"}


def test_tradestation_bars_and_chain(ts_client):
    from adesk.data.tradestation import LiquidityThresholds  # noqa: F401  (import check)

    bars = ts_client.get_bars("SPY", interval=1, unit="Daily", barsback=30)
    assert len(bars) >= 15 and list(bars.columns)[:5] == ["open", "high", "low", "close", "volume"]
    assert str(bars.index.tz) == "America/New_York" and bars.index.is_monotonic_increasing
    exps = ts_client.list_expirations("SPY")
    assert len(exps) > 0
    exp = next(e for e in exps["expiration"] if e >= date.today() + timedelta(days=7))
    chain = ts_client.build_chain("SPY", exp, 10)
    assert len(chain) >= 10 and {"call", "put"} <= set(chain["right"])


def test_tradestation_account_reads(ts_client, ts_account):
    bal = ts_client.get_balances(ts_account)
    assert float(bal["Equity"]) > 0
    pos = ts_client.get_positions(ts_account)
    assert pos is not None                                            # may be empty; the call itself must succeed
    hist = ts_client.get_historical_orders(ts_account, since=date.today() - timedelta(days=30))
    assert hist is not None


def test_polygon_historical_chain(polygon_key, tmp_path):
    """A point-in-time historical chain through the same provider the backtester uses."""
    from adesk.data.cache import MarketDataCache
    from adesk.data.polygon import PolygonHistorical, PolygonHTTP
    from adesk.data.provider import PolygonProvider

    prov = PolygonProvider(PolygonHistorical(PolygonHTTP(polygon_key), MarketDataCache(tmp_path / "c.duckdb")), strikes_around_spot=10)
    as_of = date.today() - timedelta(days=60)
    while as_of.weekday() >= 5:
        as_of -= timedelta(days=1)
    exps = prov.expirations("SPY", as_of, max_dte=60)
    assert exps and all(e >= as_of for e in exps)
    chain = prov.chain("SPY", exps[min(2, len(exps) - 1)], as_of)
    assert len(chain) > 0 and {"strike", "right", "bid", "ask"} <= set(chain.columns)
