"""Phase 3-4: GET helper, env switching, retries, bars, quotes, chains (offline)."""

from __future__ import annotations

import math
from datetime import date

import pandas as pd
import pytest

from adesk.auth.tradestation_oauth import TokenManager
from adesk.data import tradestation as ts
from adesk.data.tradestation import (
    LiquidityThresholds,
    ReadOnlyViolation,
    TradeStationAPIError,
    TradeStationAuthError,
    TradeStationClient,
    TradeStationRateLimitError,
)
from ts_fakes import FakeAPI, FakeSignin, make_response

TODAY = date(2026, 11, 30)


@pytest.fixture
def signin():
    return FakeSignin()


@pytest.fixture
def api():
    return FakeAPI()


@pytest.fixture
def client(api, signin, monkeypatch):
    monkeypatch.delenv("TS_ENVIRONMENT", raising=False)
    sleeps: list[float] = []
    tm = TokenManager("cid", "cs", "rt", session=signin)
    c = TradeStationClient(tm, environment="sim", session=api, sleep=sleeps.append,
                           backoff_seconds=1.0, max_retries=3, liquidity=LiquidityThresholds(10.0, 500))
    c.sleeps = sleeps
    return c


# -- base URL from TS_ENVIRONMENT at call time ----------------------------------------
def test_base_url_switches_with_env_var_at_call_time(api, signin, monkeypatch):
    c = TradeStationClient(TokenManager("c", "s", "r", session=signin), environment=lambda: __import__("os").environ.get("TS_ENVIRONMENT") or "sim", session=api)
    api.route("/v3/marketdata/quotes/", lambda p, q: {"Quotes": [{"Symbol": "MSFT", "Last": "1"}]})
    monkeypatch.setenv("TS_ENVIRONMENT", "sim")
    c.ts_get("/v3/marketdata/quotes/MSFT")
    monkeypatch.setenv("TS_ENVIRONMENT", "live")
    c.ts_get("/v3/marketdata/quotes/MSFT")
    monkeypatch.delenv("TS_ENVIRONMENT")
    c.ts_get("/v3/marketdata/quotes/MSFT")
    assert [h for h, *_ in api.calls] == ["https://sim-api.tradestation.com", "https://api.tradestation.com", "https://sim-api.tradestation.com"]


def test_from_config_resolves_env_per_call(tmp_settings, dummy_env_file, monkeypatch):
    from adesk.config import load_config
    monkeypatch.delenv("TS_ENVIRONMENT", raising=False)
    cfg = load_config(tmp_settings, dummy_env_file, environ={})
    c = TradeStationClient.from_config(cfg, TokenManager("c", "s", "r", session=FakeSignin()))
    assert c.base_url == "https://sim-api.tradestation.com"
    monkeypatch.setenv("TS_ENVIRONMENT", "live")
    assert c.base_url == "https://api.tradestation.com"
    assert c.liquidity == LiquidityThresholds(10.0, 500)


def test_invalid_environment(api, signin):
    c = TradeStationClient(TokenManager("c", "s", "r", session=signin), environment="paper", session=api)
    with pytest.raises(ValueError):
        c.base_url


# -- path allow-list -----------------------------------------------------------------
@pytest.mark.parametrize("path", [
    "https://evil.example/v3/marketdata/quotes/X", "/v3/marketdata/stream/options/chains/SPY",
    "/v2/data/quote/X", "/v3/marketdata/../brokerage/x", "v3/marketdata/quotes/X", "/v3/brokerage/orders",
])
def test_disallowed_paths(client, path):
    with pytest.raises(ReadOnlyViolation):
        client.ts_get(path)


# -- auth + retry behavior ---------------------------------------------------------
def test_bearer_header_and_json(client, api):
    api.route("/v3/marketdata/quotes/", lambda p, q: {"Quotes": [{"Symbol": "MSFT", "Last": "412.5"}]})
    body = client.ts_get("/v3/marketdata/quotes/MSFT")
    assert body["Quotes"][0]["Last"] == "412.5"
    assert api.calls[0][3]["Authorization"].startswith("Bearer access-")


def test_401_refreshes_once_and_retries(client, api, signin):
    api.queue = [make_response(401)]
    api.route("/v3/marketdata/", lambda p, q: {"ok": 1})
    assert client.ts_get("/v3/marketdata/quotes/MSFT") == {"ok": 1}
    assert len(signin.posts) == 2  # initial token + one refresh
    assert api.calls[0][3]["Authorization"] != api.calls[1][3]["Authorization"]


def test_401_twice_raises_after_single_refresh(client, api, signin):
    api.queue = [make_response(401), make_response(401)]
    with pytest.raises(TradeStationAuthError):
        client.ts_get("/v3/marketdata/quotes/MSFT")
    assert len(signin.posts) == 2 and len(api.calls) == 2


def test_429_exponential_backoff_then_success(client, api):
    api.queue = [make_response(429), make_response(429), make_response(503)]
    api.route("/v3/marketdata/", lambda p, q: {"ok": 1})
    assert client.ts_get("/v3/marketdata/quotes/MSFT") == {"ok": 1}
    assert len(client.sleeps) == 3
    assert 1.0 <= client.sleeps[0] < 1.2 and 2.0 <= client.sleeps[1] < 2.3 and 4.0 <= client.sleeps[2] < 4.5


def test_429_retry_after_honored(client, api):
    api.queue = [make_response(429, headers={"Retry-After": "7"})]
    api.route("/v3/marketdata/", lambda p, q: {"ok": 1})
    client.ts_get("/v3/marketdata/quotes/MSFT")
    assert client.sleeps == [7.0]


def test_429_exhaustion_raises(client, api):
    api.queue = [make_response(429)] * 4
    with pytest.raises(TradeStationRateLimitError):
        client.ts_get("/v3/marketdata/quotes/MSFT")
    assert len(client.sleeps) == 3


def test_other_errors_raise(client, api):
    api.queue = [make_response(404, {"Message": "Invalid symbol"})]
    with pytest.raises(TradeStationAPIError, match="Invalid symbol"):
        client.ts_get("/v3/marketdata/quotes/ZZZZ")


# -- bars -------------------------------------------------------------------------
def _bar(ts_, o, c, v):
    return {"TimeStamp": ts_, "Open": str(o), "High": str(max(o, c) + 1), "Low": str(min(o, c) - 1), "Close": str(c), "TotalVolume": str(v), "BarStatus": "Closed"}


def test_get_bars_clean_frame(client, api):
    bars = [_bar("2026-11-25T21:00:00Z", 10, 11, 100), _bar("2026-11-24T21:00:00Z", 9, 10, 90),
            _bar("2026-11-26T21:00:00Z", 11, 12, 110), _bar("2026-11-26T21:00:00Z", 11, 12.5, 120)]
    api.route("/v3/marketdata/barcharts/", lambda p, q: {"Bars": bars})
    df = client.get_bars("MSFT", 1, "Daily", 250)
    assert api.calls[0][1] == "/v3/marketdata/barcharts/MSFT"
    assert api.calls[0][2] == {"interval": 1, "unit": "Daily", "barsback": 250}
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert all(str(t) == "float64" for t in df.dtypes)
    assert str(df.index.tz) == "America/New_York"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert len(df) == 3 and df["close"].iloc[-1] == 12.5   # duplicate kept last


def test_get_bars_validation(client):
    with pytest.raises(ValueError):
        client.get_bars("MSFT", unit="Hourly")
    with pytest.raises(ValueError):
        client.get_bars("MSFT", barsback=10, firstdate=date(2024, 1, 1))
    with pytest.raises(ValueError):
        client.get_bars("MSFT", interval=5, unit="Daily")
    with pytest.raises(ValueError):
        client.get_bars("MSFT", barsback=100_000)


def test_get_bars_firstdate_param(client, api):
    api.route("/v3/marketdata/barcharts/", lambda p, q: {"Bars": []})
    df = client.get_bars("SPY", 5, "Minute", firstdate=date(2026, 11, 2))
    assert api.calls[0][2] == {"interval": 5, "unit": "Minute", "firstdate": "2026-11-02T00:00:00Z"}
    assert df.empty and str(df.index.tz) == "America/New_York"


# -- quotes -------------------------------------------------------------------------
def _quote_handler(path, params):
    syms = path.split("/v3/marketdata/quotes/")[1].split(",")
    quotes = [{"Symbol": s, "Last": "100", "Bid": "99.5", "Ask": "100.5", "Volume": "1000", "DailyOpenInterest": "1200"} for s in syms if s != "BAD"]
    errors = [{"Symbol": "BAD", "Error": "INVALID SYMBOL"}] if "BAD" in syms else []
    return {"Quotes": quotes, "Errors": errors}


def test_get_quotes_dict_and_batching(client, api):
    client.quote_batch_size = 2
    api.route("/v3/marketdata/quotes/", _quote_handler)
    out = client.get_quotes(["MSFT", "AAPL", "SPY", "BAD", "MSFT"])
    assert set(out) == {"MSFT", "AAPL", "SPY"}
    assert out["MSFT"]["mid"] == 100.0 and out["MSFT"]["open_interest"] == 1200.0
    assert len(api.calls) == 2  # 4 unique symbols / 2 per batch


def test_quote_batches_respect_url_length():
    syms = [f"SPY 261218C{k}" for k in range(500, 700)]
    batches = list(ts.batched(syms, max_count=1000, max_chars=300))
    assert sum(len(b) for b in batches) == len(syms) and len(batches) > 5
    for b in batches:
        assert len(",".join(ts.quote(s, safe="") for s in b)) <= 300


def test_option_symbols_url_encoded(client, api):
    api.route("/v3/marketdata/quotes/", _quote_handler)
    client.get_quotes(["SPY 261218C600"])
    assert api.calls[0][1] == "/v3/marketdata/quotes/SPY 261218C600"  # decoded by fake; sent as %20


# -- option symbols ----------------------------------------------------------------
@pytest.mark.parametrize("args,expected", [
    (("MSFT", date(2022, 9, 16), "call", 305.0), "MSFT 220916C305"),
    (("spy", date(2024, 12, 20), "put", 602.5), "SPY 241220P602.5"),
    (("F", date(2025, 1, 17), "c", 12.25), "F 250117C12.25"),
])
def test_ts_option_symbol(args, expected):
    assert ts.ts_option_symbol(*args) == expected


def test_occ_symbol():
    assert ts.occ_osi_symbol("SPY", date(2024, 12, 20), "call", 602.5) == "SPY   241220C00602500"


# -- expirations / strikes ---------------------------------------------------------
EXPS = {"Expirations": [
    {"Date": "2026-12-04T00:00:00Z", "Type": "Weekly"},
    {"Date": "2026-12-18T00:00:00Z", "Type": "Monthly"},
    {"Date": "2026-12-31T00:00:00Z", "Type": "EOM"},
    {"Date": "2027-01-15T00:00:00Z", "Type": "Monthly"},
    {"Date": "2026-11-30T00:00:00Z", "Type": "Weekly"},
]}


def test_list_expirations(client, api):
    api.route("/v3/marketdata/options/expirations/", lambda p, q: EXPS)
    df = client.list_expirations("SPY", today=TODAY)
    assert list(df.columns) == ["expiration", "type", "dte"]
    assert df["expiration"].is_monotonic_increasing
    assert df.iloc[0]["dte"] == 0 and df.iloc[-1]["expiration"] == date(2027, 1, 15)


def test_nearest_expiration(client, api):
    api.route("/v3/marketdata/options/expirations/", lambda p, q: EXPS)
    assert client.nearest_expiration("SPY", 30, today=TODAY) == date(2026, 12, 31)          # 31 dte
    assert client.nearest_expiration("SPY", 30, "Monthly", today=TODAY) == date(2026, 12, 18)  # 18 vs 46
    assert client.nearest_expiration("SPY", 0, today=TODAY) == date(2026, 12, 4)            # min_dte=1 skips 0dte


def test_get_strikes(client, api):
    api.route("/v3/marketdata/options/strikes/", lambda p, q: {"SpreadType": "Single", "Strikes": [["605"], ["600"], ["602.5"], ["600"]]})
    assert client.get_strikes("SPY", date(2026, 12, 18)) == [600.0, 602.5, 605.0]
    assert api.calls[0][2] == {"expiration": "12-18-2026"}


# -- chain ------------------------------------------------------------------------
def test_build_chain_with_liquidity(client, api):
    exp = date(2026, 12, 18)
    strikes = [590, 595, 600, 605, 610, 615, 620]
    quotes = {"SPY": {"Last": "601"}}
    for k in strikes:
        for r in "CP":
            quotes[f"SPY 261218{r}{k}"] = {"Bid": "4.90", "Ask": "5.10", "DailyOpenInterest": "5000", "Last": "5", "Volume": "10"}
    quotes["SPY 261218C600"] = {"Bid": "4.00", "Ask": "6.00", "DailyOpenInterest": "5000"}   # 40% spread
    quotes["SPY 261218P600"] = {"Bid": "4.90", "Ask": "5.10", "DailyOpenInterest": "10"}     # low OI
    quotes["SPY 261218C620"] = {"Bid": "0", "Ask": "0.05", "DailyOpenInterest": "9000"}      # no bid
    del quotes["SPY 261218P620"]                                                            # no quote at all

    def handler(path, params):
        syms = path.split("/v3/marketdata/quotes/")[1].split(",")
        return {"Quotes": [{"Symbol": s, **quotes[s]} for s in syms if s in quotes]}

    api.route("/v3/marketdata/quotes/", handler)
    api.route("/v3/marketdata/options/strikes/", lambda p, q: {"Strikes": [[str(k)] for k in strikes]})
    chain = client.build_chain("SPY", exp, strikes_around_spot=7, today=TODAY)

    assert len(chain) == 14 and set(chain["right"]) == {"call", "put"}
    assert not chain.duplicated(["strike", "right"]).any()
    for col in ("bid", "ask", "mid", "open_interest", "spread_pct_of_mid", "tradeable", "dte", "underlying_price"):
        assert col in chain
    row = chain.set_index(["strike", "right"])
    assert row.loc[(595, "call"), "tradeable"] and row.loc[(595, "call"), "mid"] == pytest.approx(5.0)
    assert row.loc[(595, "call"), "spread_pct_of_mid"] == pytest.approx(4.0)
    assert not row.loc[(600, "call"), "tradeable"] and "spread>10%" in row.loc[(600, "call"), "untradeable_reason"]
    assert not row.loc[(600, "put"), "tradeable"] and "oi<500" in row.loc[(600, "put"), "untradeable_reason"]
    assert not row.loc[(620, "call"), "tradeable"] and "no_two_sided_quote" in row.loc[(620, "call"), "untradeable_reason"]
    assert not row.loc[(620, "put"), "tradeable"] and math.isnan(row.loc[(620, "put"), "mid"])
    assert row["dte"].iloc[0] == 18 and row["underlying_price"].iloc[0] == 601.0


def test_strikes_around_spot_limits_quotes(client, api):
    api.route("/v3/marketdata/quotes/", lambda p, q: {"Quotes": [{"Symbol": "SPY", "Last": "600"}]})
    api.route("/v3/marketdata/options/strikes/", lambda p, q: {"Strikes": [[str(k)] for k in range(400, 801, 5)]})
    chain = client.build_chain("SPY", date(2026, 12, 18), strikes_around_spot=4, today=TODAY)
    assert sorted(chain["strike"].unique()) == [595.0, 600.0, 605.0, 610.0] or sorted(chain["strike"].unique()) == [590.0, 595.0, 600.0, 605.0]
    assert not chain["tradeable"].any()  # no option quotes -> nothing tradeable


# -- account reads -------------------------------------------------------------------
def test_historical_orders_clip_and_paginate(client, api):
    pages = iter([{"Orders": [{"OrderID": "1"}], "NextToken": "t2"}, {"Orders": [{"OrderID": "2"}]}])
    api.route("/v3/brokerage/accounts/", lambda p, q: next(pages))
    df = client.get_historical_orders("SIM123", since=date(2026, 1, 1), today=TODAY)
    assert list(df["OrderID"]) == ["1", "2"]
    assert api.calls[0][2] == {"since": "09-01-2026"}
    assert api.calls[1][2] == {"since": "09-01-2026", "nextToken": "t2"}


def test_balances_positions(client, api):
    api.route("/v3/brokerage/accounts/SIM123/balances", lambda p, q: {"Balances": [{"Equity": "25000"}]})
    api.route("/v3/brokerage/accounts/SIM123/positions", lambda p, q: {"Positions": [{"Symbol": "SPY"}]})
    assert client.get_balances("SIM123")["Equity"] == "25000"
    assert list(client.get_positions("SIM123")["Symbol"]) == ["SPY"]


def test_annotate_liquidity_pure():
    df = pd.DataFrame({"bid": [1.0, 1.0, float("nan")], "ask": [1.05, 2.0, 1.0], "open_interest": [600, 600, 600]})
    out = ts.annotate_liquidity(df, LiquidityThresholds(10.0, 500))
    assert list(out["tradeable"]) == [True, False, False]


def test_from_config_saves_rotated_refresh_token_to_env_file(tmp_settings, dummy_env_file, tmp_path):
    """A rotated refresh token must survive a restart: the client's token manager writes it back to .env."""
    from adesk.config import load_config
    cfg = load_config(tmp_settings, dummy_env_file, environ={})
    assert TradeStationClient.from_config(cfg).token_manager.env_path == dummy_env_file
    secrets_only_in_environ = {k: "x" for k in ("TS_CLIENT_ID", "TS_CLIENT_SECRET", "TS_REFRESH_TOKEN", "TS_ACCOUNT_ID",
                                                "POLYGON_API_KEY", "ANTHROPIC_API_KEY")}
    no_file = load_config(tmp_settings, tmp_path / "absent.env", environ=secrets_only_in_environ)
    assert TradeStationClient.from_config(no_file).token_manager.env_path is None   # never creates a stray .env
