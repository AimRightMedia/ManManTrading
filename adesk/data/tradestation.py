"""Read-only TradeStation v3 WebAPI data layer.

Everything here is an HTTP ``GET`` against the API host. There is no POST,
PUT, PATCH or DELETE helper for the API host anywhere in this package, on
purpose: omitting the write helper removes an entire category of accident.
(The only POSTs in the package go to the sign-in host's ``/oauth/token`` and
live in :mod:`adesk.auth.tradestation_oauth`.) The token itself is minted
without the ``Trade`` scope, so even a forged write could not execute.

Hard constraints enforced by :meth:`TradeStationClient.ts_get`:
    * Only paths under :data:`ALLOWED_PATH_PREFIXES` may be requested.
    * Streaming endpoints (``/v3/marketdata/stream/...``) are refused.
    * The base URL is resolved from ``TS_ENVIRONMENT`` at *call time*
      (``sim`` -> sim-api host, ``live`` -> api host); never hardcoded.

Outputs are clean pandas objects: float OHLCV with a tz-aware ascending
index, and option chains with bid/ask/mid/OI plus a liquidity annotation
(``spread_pct_of_mid`` and a ``tradeable`` flag driven by ``universe``
thresholds). Downstream layers must only pick ``tradeable`` rows.

TradeStation returns option prices and open interest but no Greeks; those
are computed in :mod:`adesk.greeks`.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from adesk.auth.tradestation_oauth import TokenManager
from adesk.logging_setup import get_logger

log = get_logger(__name__)

#: API hosts by environment. Selected per call from TS_ENVIRONMENT.
BASE_URLS: dict[str, str] = {
    "sim": "https://sim-api.tradestation.com",
    "live": "https://api.tradestation.com",
}

#: The only HTTP methods this module may issue against the API host.
ALLOWED_HTTP_METHODS: frozenset[str] = frozenset({"GET"})

#: The only API path prefixes this client may touch.
ALLOWED_PATH_PREFIXES: tuple[str, ...] = ("/v3/marketdata/", "/v3/brokerage/accounts")

#: Never requested: streaming responses are not JSON snapshots.
FORBIDDEN_PATH_PREFIXES: tuple[str, ...] = ("/v3/marketdata/stream/",)

BAR_UNITS: frozenset[str] = frozenset({"Minute", "Daily", "Weekly", "Monthly"})
MAX_BARSBACK: int = 57_600
MARKET_TZ = ZoneInfo("America/New_York")
HISTORICAL_ORDERS_MAX_DAYS: int = 90

RETRYABLE_STATUS: frozenset[int] = frozenset({429, 502, 503, 504})


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class TradeStationError(RuntimeError):
    """Base class for data-layer failures."""


class ReadOnlyViolation(TradeStationError):
    """A disallowed path or method was requested."""


class TradeStationAuthError(TradeStationError):
    """401 persisted after one token refresh and retry."""


class TradeStationRateLimitError(TradeStationError):
    """429/5xx persisted after all backoff retries."""


class TradeStationAPIError(TradeStationError):
    """Any other non-2xx response."""

    def __init__(self, status: int, message: str, path: str) -> None:
        self.status = status
        super().__init__(f"GET {path} -> HTTP {status}: {message}")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LiquidityThresholds:
    """Per-leg thresholds from the ``universe`` section of settings.yaml."""

    max_spread_pct_of_mid: float = 10.0
    #: ``None`` disables the OI check (historical quotes carry no open interest).
    min_open_interest: int | None = 500

    @classmethod
    def from_universe(cls, universe_cfg: Mapping[str, Any]) -> LiquidityThresholds:
        return cls(
            max_spread_pct_of_mid=float(universe_cfg.get("max_bid_ask_spread_pct_of_mid", 10.0)),
            min_open_interest=int(universe_cfg.get("min_option_open_interest", 500)),
        )


def _f(value: Any) -> float:
    """TradeStation sends numbers as strings; parse to float (NaN if blank)."""
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def format_strike(strike: float) -> str:
    """Strike text as used in TradeStation option symbols: 305, 602.5, 7.25."""
    text = f"{strike:.4f}".rstrip("0").rstrip(".")
    return text


def ts_option_symbol(underlying: str, expiration: date, right: str, strike: float) -> str:
    """TradeStation option symbol, e.g. ``MSFT 220916C305`` / ``SPY 241220P602.5``.

    This is the OSI-derived form the TradeStation quotes endpoint expects:
    ``<ROOT> <YYMMDD><C|P><strike>`` with the strike unpadded.
    """
    r = right.lower()
    if r not in ("call", "put", "c", "p"):
        raise ValueError(f"right must be call/put, got {right!r}")
    return f"{underlying.upper()} {expiration:%y%m%d}{r[0].upper()}{format_strike(strike)}"


def occ_osi_symbol(underlying: str, expiration: date, right: str, strike: float) -> str:
    """Standard 21-char OCC OSI symbol, e.g. ``SPY   241220C00602500`` (for Polygon interop)."""
    r = right.lower()[0].upper()
    return f"{underlying.upper():<6}{expiration:%y%m%d}{r}{int(round(strike * 1000)):08d}"


def batched(items: list[str], max_count: int, max_chars: int) -> Iterator[list[str]]:
    """Split symbols into batches limited by count and by encoded URL-path length."""
    batch: list[str] = []
    length = 0
    for sym in items:
        enc = len(quote(sym, safe="")) + 3  # + encoded comma
        if batch and (len(batch) >= max_count or length + enc > max_chars):
            yield batch
            batch, length = [], 0
        batch.append(sym)
        length += enc
    if batch:
        yield batch


def _today_market() -> date:
    return datetime.now(MARKET_TZ).date()


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------
class TradeStationClient:
    """GET-only wrapper around the raw v3 REST API."""

    def __init__(
        self,
        token_manager: TokenManager,
        environment: str | Callable[[], str] = "sim",
        *,
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        quote_batch_size: int = 50,
        max_symbols_path_chars: int = 1800,
        liquidity: LiquidityThresholds | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.token_manager = token_manager
        self._environment = environment
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.quote_batch_size = quote_batch_size
        self.max_symbols_path_chars = max_symbols_path_chars
        self.liquidity = liquidity or LiquidityThresholds()
        self._session = session or requests.Session()
        self._sleep = sleep

    @classmethod
    def from_config(cls, config: Any, token_manager: TokenManager | None = None) -> TradeStationClient:
        ts = (config.section("data") or {}).get("tradestation", {})
        configured_env = config.ts_environment
        return cls(
            token_manager or TokenManager.from_config(config, env_path=getattr(config, "env_file", None)),
            environment=lambda: os.environ.get("TS_ENVIRONMENT") or configured_env,
            timeout_seconds=float(ts.get("request_timeout_seconds", 10)),
            max_retries=int(ts.get("max_retries", 3)),
            backoff_seconds=float(ts.get("backoff_seconds", 1.0)),
            quote_batch_size=int(ts.get("quote_batch_size", 50)),
            max_symbols_path_chars=int(ts.get("max_symbols_path_chars", 1800)),
            liquidity=LiquidityThresholds.from_universe(config.section("universe")),
        )

    # -- base URL, resolved per call ---------------------------------------
    @property
    def environment(self) -> str:
        env = self._environment() if callable(self._environment) else self._environment
        env = (env or "").strip().lower()
        if env not in BASE_URLS:
            raise ValueError(f"TS_ENVIRONMENT must be one of {sorted(BASE_URLS)}, got {env!r}")
        return env

    @property
    def base_url(self) -> str:
        return BASE_URLS[self.environment]

    # -- the one request primitive: GET ---------------------------------
    @staticmethod
    def check_path(path: str) -> None:
        """Raise :class:`ReadOnlyViolation` unless ``path`` is an allowed read path."""
        if "://" in path or ".." in path or not path.startswith("/"):
            raise ReadOnlyViolation(f"path must be a relative API path, got {path!r}")
        if path.startswith(FORBIDDEN_PATH_PREFIXES):
            raise ReadOnlyViolation(f"streaming endpoints are not used: {path!r}")
        if not path.startswith(ALLOWED_PATH_PREFIXES):
            raise ReadOnlyViolation(f"path not in read-only allow-list: {path!r}")

    def _backoff(self, attempt: int, resp: requests.Response | None) -> float:
        retry_after = resp.headers.get("Retry-After") if resp is not None else None
        if retry_after:
            try:
                return min(float(retry_after), self.max_backoff_seconds)
            except ValueError:
                pass
        base = self.backoff_seconds * (2**attempt)
        return min(base + random.uniform(0, base * 0.1), self.max_backoff_seconds)

    def ts_get(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Authenticated GET returning parsed JSON.

        * Bearer header from the :class:`TokenManager`.
        * Base URL from ``TS_ENVIRONMENT`` at call time.
        * 401 -> refresh token once and retry once, then raise.
        * 429 / 502 / 503 / 504 -> exponential backoff (honors Retry-After).
        """
        self.check_path(path)
        url = self.base_url + path
        refreshed = False
        attempt = 0
        while True:
            headers = {"Authorization": f"Bearer {self.token_manager.get_token()}", "Accept": "application/json"}
            try:
                resp = self._session.get(url, params=dict(params or {}), headers=headers, timeout=self.timeout_seconds)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt >= self.max_retries:
                    raise TradeStationError(f"GET {path} failed after {attempt + 1} attempts: {exc}") from exc
                delay = self._backoff(attempt, None)
                log.warning("network error; retrying", extra={"ctx": {"path": path, "attempt": attempt + 1, "sleep_s": round(delay, 2)}})
                self._sleep(delay)
                attempt += 1
                continue

            if resp.status_code == 401:
                if refreshed:
                    raise TradeStationAuthError(f"GET {path} -> 401 after token refresh")
                log.warning("401 from API; refreshing token and retrying once", extra={"ctx": {"path": path}})
                self.token_manager.force_refresh(reason="http_401")
                refreshed = True
                continue

            if resp.status_code in RETRYABLE_STATUS:
                if attempt >= self.max_retries:
                    raise TradeStationRateLimitError(f"GET {path} -> HTTP {resp.status_code} after {attempt + 1} attempts")
                delay = self._backoff(attempt, resp)
                log.warning("throttled/unavailable; backing off", extra={"ctx": {"path": path, "status": resp.status_code, "attempt": attempt + 1, "sleep_s": round(delay, 2)}})
                self._sleep(delay)
                attempt += 1
                continue

            if not 200 <= resp.status_code < 300:
                try:
                    body = resp.json()
                    msg = body.get("Message") or body.get("Error") or str(body)
                except ValueError:
                    msg = resp.text[:300]
                raise TradeStationAPIError(resp.status_code, msg, path)

            try:
                return resp.json()
            except ValueError as exc:
                raise TradeStationAPIError(resp.status_code, "response was not JSON", path) from exc

    # -- bars ----------------------------------------------------------------
    def get_bars(
        self,
        symbol: str,
        interval: int = 1,
        unit: str = "Daily",
        barsback: int | None = None,
        firstdate: date | datetime | str | None = None,
        lastdate: date | datetime | str | None = None,
        tz: str | ZoneInfo = MARKET_TZ,
    ) -> pd.DataFrame:
        """OHLCV bars as floats with a tz-aware, ascending, unique index.

        Exactly one of ``barsback`` or ``firstdate`` is used (``barsback``
        defaults to 250 when neither is given).
        """
        if unit not in BAR_UNITS:
            raise ValueError(f"unit must be one of {sorted(BAR_UNITS)}, got {unit!r}")
        if unit == "Minute" and not 1 <= interval <= 1440:
            raise ValueError("Minute interval must be between 1 and 1440")
        if unit != "Minute" and interval != 1:
            raise ValueError(f"{unit} bars require interval=1")
        if barsback is not None and firstdate is not None:
            raise ValueError("pass barsback or firstdate, not both")
        params: dict[str, Any] = {"interval": interval, "unit": unit}
        if firstdate is not None:
            params["firstdate"] = _iso(firstdate)
        else:
            barsback = 250 if barsback is None else barsback
            if not 1 <= barsback <= MAX_BARSBACK:
                raise ValueError(f"barsback must be between 1 and {MAX_BARSBACK}")
            params["barsback"] = barsback
        if lastdate is not None:
            params["lastdate"] = _iso(lastdate)

        body = self.ts_get(f"/v3/marketdata/barcharts/{quote(symbol, safe='')}", params)
        return bars_to_frame(body.get("Bars", []), tz)

    # -- quotes --------------------------------------------------------------
    def get_quotes(self, symbols: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Quote snapshot keyed by symbol, batched to respect URL limits.

        Each value has floats ``last``, ``bid``, ``ask``, ``mid``, ``volume``,
        ``open_interest`` (NaN when absent) plus ``raw``. Symbols the API
        rejects are logged and omitted.
        """
        wanted = list(dict.fromkeys(s.strip() for s in symbols if s and s.strip()))
        out: dict[str, dict[str, Any]] = {}
        for batch in batched(wanted, self.quote_batch_size, self.max_symbols_path_chars):
            path = "/v3/marketdata/quotes/" + ",".join(quote(s, safe="") for s in batch)
            body = self.ts_get(path)
            for q in body.get("Quotes", []):
                out[q.get("Symbol", "")] = parse_quote(q)
            errors = body.get("Errors") or []
            if errors:
                log.warning("quote errors", extra={"ctx": {"errors": [(e.get("Symbol"), e.get("Error") or e.get("Message")) for e in errors][:10]}})
        return out

    # -- options metadata ------------------------------------------------
    def list_expirations(self, underlying: str, today: date | None = None) -> pd.DataFrame:
        """Expirations as a DataFrame: ``expiration`` (date), ``type``, ``dte``; ascending."""
        body = self.ts_get(f"/v3/marketdata/options/expirations/{quote(underlying, safe='')}")
        today = today or _today_market()
        rows = []
        for e in body.get("Expirations", []):
            exp = pd.Timestamp(e["Date"]).date()
            rows.append({"expiration": exp, "type": e.get("Type", ""), "dte": (exp - today).days})
        df = pd.DataFrame(rows, columns=["expiration", "type", "dte"])
        return df.sort_values("expiration").drop_duplicates("expiration").reset_index(drop=True)

    def get_strikes(self, underlying: str, expiration: date) -> list[float]:
        """Sorted strikes listed for one expiration."""
        body = self.ts_get(
            f"/v3/marketdata/options/strikes/{quote(underlying, safe='')}",
            {"expiration": expiration.strftime("%m-%d-%Y")},
        )
        strikes: set[float] = set()
        for item in body.get("Strikes", []):
            value = item[0] if isinstance(item, list) and item else item
            v = _f(value)
            if not math.isnan(v):
                strikes.add(v)
        return sorted(strikes)

    def nearest_expiration(
        self,
        underlying: str,
        target_dte: int,
        expiration_type: str | None = None,
        min_dte: int = 1,
        today: date | None = None,
    ) -> date:
        """The listed expiration whose DTE is closest to ``target_dte``.

        ``expiration_type`` (e.g. ``"Monthly"``) restricts candidates;
        expirations with DTE below ``min_dte`` are ignored. Ties go to the
        later expiration (more time is the conservative choice).
        """
        df = self.list_expirations(underlying, today=today)
        if expiration_type:
            df = df[df["type"].str.lower() == expiration_type.lower()]
        df = df[df["dte"] >= min_dte]
        if df.empty:
            raise TradeStationError(f"no {expiration_type or ''} expirations for {underlying} with dte >= {min_dte}")
        dist = (df["dte"] - target_dte).abs()
        best = df.assign(_d=dist).sort_values(["_d", "dte"], ascending=[True, False]).iloc[0]
        return best["expiration"]

    # -- chain snapshot ------------------------------------------------------
    def build_chain(
        self,
        underlying: str,
        expiration: date,
        strikes_around_spot: int | None = None,
        today: date | None = None,
    ) -> pd.DataFrame:
        """Snapshot chain: one row per (strike, right) with liquidity annotation.

        There is no REST snapshot of a full chain (the chain endpoint is
        streaming), so this pulls strikes, constructs option symbols and
        quotes them in batches. ``strikes_around_spot`` limits to the N
        strikes nearest the underlying price to save requests.
        """
        und_quotes = self.get_quotes([underlying])
        und_quote = und_quotes.get(underlying) or und_quotes.get(underlying.upper())
        spot = und_quote["last"] if und_quote else math.nan
        strikes = self.get_strikes(underlying, expiration)
        if strikes_around_spot and not math.isnan(spot):
            strikes = sorted(sorted(strikes, key=lambda k: abs(k - spot))[:strikes_around_spot])

        symbols: dict[str, tuple[float, str]] = {}
        for k in strikes:
            for right in ("call", "put"):
                symbols[ts_option_symbol(underlying, expiration, right, k)] = (k, right)
        quotes = self.get_quotes(list(symbols))

        today = today or _today_market()
        rows = []
        for sym, (k, right) in symbols.items():
            q = quotes.get(sym, {})
            rows.append(
                {
                    "underlying": underlying.upper(),
                    "expiration": expiration,
                    "dte": (expiration - today).days,
                    "strike": k,
                    "right": right,
                    "symbol": sym,
                    "bid": q.get("bid", math.nan),
                    "ask": q.get("ask", math.nan),
                    "last": q.get("last", math.nan),
                    "volume": q.get("volume", math.nan),
                    "open_interest": q.get("open_interest", math.nan),
                    "underlying_price": spot,
                }
            )
        chain = pd.DataFrame(rows)
        if chain.empty:
            return chain
        chain = annotate_liquidity(chain, self.liquidity)
        return chain.sort_values(["strike", "right"]).reset_index(drop=True)

    # -- account (read-only; for tracking, never trading) ----------------
    def get_accounts(self) -> pd.DataFrame:
        return pd.DataFrame(self.ts_get("/v3/brokerage/accounts").get("Accounts", []))

    def get_balances(self, account_id: str) -> dict[str, Any]:
        """Raw balance record for one account (Equity, BuyingPower, CashBalance...)."""
        body = self.ts_get(f"/v3/brokerage/accounts/{quote(account_id, safe='')}/balances")
        balances = body.get("Balances") or []
        if not balances:
            raise TradeStationError(f"no balances returned for account {account_id[:3]}***")
        return balances[0]

    def get_positions(self, account_id: str) -> pd.DataFrame:
        return pd.DataFrame(self.ts_get(f"/v3/brokerage/accounts/{quote(account_id, safe='')}/positions").get("Positions", []))

    def get_orders(self, account_id: str) -> pd.DataFrame:
        """Working orders (read-only view)."""
        return pd.DataFrame(self._paged(f"/v3/brokerage/accounts/{quote(account_id, safe='')}/orders", {}, "Orders"))

    def get_historical_orders(self, account_id: str, since: date, today: date | None = None) -> pd.DataFrame:
        """Filled/closed order history since ``since`` (clipped to ~90 days)."""
        today = today or _today_market()
        floor = today - timedelta(days=HISTORICAL_ORDERS_MAX_DAYS)
        if since < floor:
            log.warning("historicalorders 'since' clipped to 90-day window", extra={"ctx": {"requested": since, "used": floor}})
            since = floor
        return pd.DataFrame(
            self._paged(
                f"/v3/brokerage/accounts/{quote(account_id, safe='')}/historicalorders",
                {"since": since.strftime("%m-%d-%Y")},
                "Orders",
            )
        )

    def _paged(self, path: str, params: dict[str, Any], key: str, max_pages: int = 50) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        params = dict(params)
        for _ in range(max_pages):
            body = self.ts_get(path, params)
            records.extend(body.get(key, []))
            token = body.get("NextToken")
            if not token:
                break
            params["nextToken"] = token
        return records


# --------------------------------------------------------------------------
# Pure transforms (unit-tested without HTTP)
# --------------------------------------------------------------------------
def _iso(d: date | datetime | str) -> str:
    if isinstance(d, str):
        return d
    if isinstance(d, datetime):
        return d.isoformat().replace("+00:00", "Z")
    return f"{d.isoformat()}T00:00:00Z"


def bars_to_frame(bars: list[dict[str, Any]], tz: str | ZoneInfo = MARKET_TZ) -> pd.DataFrame:
    """TradeStation ``Bars`` -> float OHLCV, tz-aware ascending unique index."""
    cols = ["open", "high", "low", "close", "volume"]
    if not bars:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz=tz, name="timestamp"), dtype=float)
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([b["TimeStamp"] for b in bars], utc=True),
            "open": [_f(b.get("Open")) for b in bars],
            "high": [_f(b.get("High")) for b in bars],
            "low": [_f(b.get("Low")) for b in bars],
            "close": [_f(b.get("Close")) for b in bars],
            "volume": [_f(b.get("TotalVolume")) for b in bars],
        }
    )
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index = df.index.tz_convert(tz)
    return df.astype(float)


def parse_quote(q: Mapping[str, Any]) -> dict[str, Any]:
    bid, ask = _f(q.get("Bid")), _f(q.get("Ask"))
    mid = (bid + ask) / 2 if bid > 0 and ask > 0 and ask >= bid else math.nan
    return {
        "symbol": q.get("Symbol"),
        "last": _f(q.get("Last")),
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "volume": _f(q.get("Volume")),
        "open_interest": _f(q.get("DailyOpenInterest")),
        "raw": dict(q),
    }


def annotate_liquidity(chain: pd.DataFrame, thresholds: LiquidityThresholds) -> pd.DataFrame:
    """Add mid, spread, spread_pct_of_mid, tradeable and untradeable_reason.

    A row is tradeable only if it has a two-sided, uncrossed quote, the
    spread as % of mid is within threshold, and open interest meets the
    minimum. Missing data is never tradeable.
    """
    df = chain.copy()
    bid, ask = df["bid"].astype(float), df["ask"].astype(float)
    two_sided = (bid > 0) & (ask > 0) & (ask >= bid)
    df["mid"] = ((bid + ask) / 2).where(two_sided)
    df["spread"] = (ask - bid).where(two_sided)
    df["spread_pct_of_mid"] = (df["spread"] / df["mid"] * 100.0).where(df["mid"] > 0)
    oi = df["open_interest"].astype(float)

    reasons = pd.Series([[] for _ in range(len(df))], index=df.index, dtype=object)
    def add(mask: pd.Series, text: str) -> None:
        for i in df.index[mask.fillna(True)]:
            reasons[i].append(text)

    add(~two_sided, "no_two_sided_quote")
    add(two_sided & ~(df["spread_pct_of_mid"] <= thresholds.max_spread_pct_of_mid), f"spread>{thresholds.max_spread_pct_of_mid:g}%")
    if thresholds.min_open_interest is not None:
        add(~(oi >= thresholds.min_open_interest), f"oi<{thresholds.min_open_interest}")
    df["untradeable_reason"] = reasons.map(lambda r: ",".join(r))
    df["tradeable"] = df["untradeable_reason"] == ""
    return df
