"""Both providers satisfy the DataProvider protocol with identical chain schemas."""

from __future__ import annotations

from datetime import date

import pytest

from adesk.auth.tradestation_oauth import TokenManager
from adesk.data.cache import MarketDataCache
from adesk.data.polygon import PolygonHTTP, PolygonHistorical
from adesk.data.provider import CHAIN_COLUMNS, DataProvider, PolygonProvider, ProviderTimeTravelError, TradeStationProvider
from adesk.data.tradestation import LiquidityThresholds, TradeStationClient
from polygon_fake import FakePolygonMarket
from ts_fakes import FakeAPI, FakeSignin

TODAY = date(2026, 11, 30)


@pytest.fixture
def ts_provider():
    api = FakeAPI()
    api.route("/v3/marketdata/options/strikes/", lambda p, q: {"Strikes": [["600"], ["605"]]})
    api.route("/v3/marketdata/options/expirations/", lambda p, q: {"Expirations": [{"Date": "2026-12-18T00:00:00Z", "Type": "Monthly"}]})

    def quotes(p, q):
        syms = p.split("/quotes/")[1].split(",")
        return {"Quotes": [{"Symbol": s, "Last": "601", "Bid": "4.9", "Ask": "5.1", "DailyOpenInterest": "900"} for s in syms]}

    api.route("/v3/marketdata/quotes/", quotes)
    api.route("/v3/marketdata/barcharts/", lambda p, q: {"Bars": [{"TimeStamp": "2026-11-27T18:00:00Z", "Open": "1", "High": "2", "Low": "0.5", "Close": "1.5", "TotalVolume": "10"}]})
    client = TradeStationClient(TokenManager("c", "s", "r", session=FakeSignin()), "sim", session=api, liquidity=LiquidityThresholds(10, 500))
    return TradeStationProvider(client, today=lambda: TODAY)


@pytest.fixture
def pg_provider(tmp_path):
    hist = PolygonHistorical(PolygonHTTP("k", session=FakePolygonMarket()), MarketDataCache(tmp_path / "c.duckdb"), final_through=lambda: date(2026, 11, 25))
    yield PolygonProvider(hist, strikes_around_spot=6)
    hist.cache.close()


def test_both_satisfy_protocol(ts_provider, pg_provider):
    assert isinstance(ts_provider, DataProvider) and isinstance(pg_provider, DataProvider)


def test_identical_chain_schema(ts_provider, pg_provider):
    live = ts_provider.chain("SPY", date(2026, 12, 18), TODAY)
    hist = pg_provider.chain("SPY", date(2025, 6, 20), date(2025, 5, 30))
    assert tuple(live.columns) == CHAIN_COLUMNS == tuple(hist.columns)
    assert live["tradeable"].all() and hist["tradeable"].any()


def test_live_provider_refuses_time_travel(ts_provider):
    with pytest.raises(ProviderTimeTravelError):
        ts_provider.chain("SPY", date(2025, 6, 20), date(2025, 5, 30))
    assert ts_provider.expirations("SPY", TODAY) == [date(2026, 12, 18)]


def test_historical_provider_expirations_and_spot(pg_provider):
    exps = pg_provider.expirations("SPY", date(2025, 5, 30), max_dte=60)
    assert exps == [date(2025, 6, 20), date(2025, 7, 18)]
    assert pg_provider.spot("SPY", date(2025, 5, 30)) > 0
    bars = pg_provider.bars("SPY", date(2025, 5, 1), date(2025, 5, 30))
    assert list(bars.columns) == ["open", "high", "low", "close", "volume"] and len(bars) == 21
