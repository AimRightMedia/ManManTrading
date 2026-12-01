"""Polygon.io historical market data for the BACKTESTER, behind a DuckDB cache.

Why this module exists
----------------------
TradeStation has no historical option chains. Without real historical
bid/ask, every options backtest is a model's opinion of what fills would
have been. This layer gives the backtester the actual NBBO quote for each
contract on each day, the contract list *as it existed that day*, and
split-adjusted equity history. Live recommendations never use it.

Contracts: survivorship
-----------------------
``/v3/reference/options/contracts`` is always queried with ``as_of`` set
to the historical date, so the chain contains only contracts that existed
then. Querying without ``as_of`` returns today's view, which includes
strikes listed later (e.g. after a big move) and would leak the future into
strike selection. Polygon's ``expired`` flag is ambiguous for past
``as_of`` dates, so by default both ``expired=false`` and ``expired=true``
are queried and unioned; the union is correct under either interpretation.
Polygon exposes no listing date, so :meth:`PolygonHistorical.survivorship_check`
proves the point with activity evidence (quotes/trades) instead.

Quotes: what "the price on day d" means
---------------------------------------
For each contract and session the cache stores the prevailing NBBO at the
snapshot time (default 15:45 ET, or 15 minutes before an early close): the
last ``/v3/quotes`` record with ``sip_timestamp`` between that session's open
and the snapshot time. ``quote_ts`` is kept so staleness is visible. A day
with no quote is cached as ``has_quote = false``, never interpolated.

Equity bars: adjustment policy (read this)
------------------------------------------
* SPLIT-ADJUSTED: yes. Bars are requested with ``adjusted=true``.
* DIVIDEND-ADJUSTED: NO. Polygon's ``adjusted`` flag covers splits only.
  Close-to-close returns therefore exclude dividends (SPY: roughly
  1.2-1.8 %/yr, paid quarterly as small ex-date drops). Use these bars for
  price-level features and option moneyness; add dividends explicitly for
  any total-return calculation. Each frame carries
  ``attrs["split_adjusted"]`` and ``attrs["dividend_adjusted"]``.
* Option strikes are NOT adjusted historically, so chain moneyness uses the
  UNADJUSTED underlying close of that day (``adjusted=False``).

Every bar's timestamp is its CLOSE time in America/New_York: a bar is only
knowable once it has closed, which keeps downstream code look-ahead safe.

All requests are GETs to ``api.polygon.io``; the key travels in an
``Authorization`` header, never in a URL or a log line.
"""

from __future__ import annotations

import math
import random
import re
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from adesk.data import calendar as mcal
from adesk.data.cache import MarketDataCache
from adesk.data.tradestation import LiquidityThresholds, annotate_liquidity
from adesk.logging_setup import get_logger

log = get_logger(__name__)

BASE_URL: str = "https://api.polygon.io"
MARKET_TZ = mcal.MARKET_TZ
SPLIT_ADJUSTED: bool = True
DIVIDEND_ADJUSTED: bool = False

INTRADAY_SPANS: dict[str, int] = {"minute": 1, "hour": 60}
RESAMPLED_SPANS: dict[str, str] = {"week": "W-FRI", "month": "ME"}
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

_OSI = re.compile(r"^(?:O:)?([A-Z.]{1,6})\s*(\d{6})([CP])(\d{8})$")


# --------------------------------------------------------------------------
# Errors and symbols
# --------------------------------------------------------------------------
class PolygonError(RuntimeError):
    """Base class for Polygon failures."""


class PolygonRateLimitError(PolygonError):
    pass


class PolygonAPIError(PolygonError):
    def __init__(self, status: int, message: str, path: str) -> None:
        self.status = status
        super().__init__(f"GET {path} -> HTTP {status}: {message}")


@dataclass(frozen=True)
class OptionId:
    underlying: str
    expiration: date
    right: str  # call | put
    strike: float

    @property
    def polygon(self) -> str:
        return f"O:{self.underlying}{self.expiration:%y%m%d}{self.right[0].upper()}{int(round(self.strike * 1000)):08d}"


def parse_osi(symbol: str) -> OptionId:
    """Accepts ``O:SPY241220C00602500``, ``SPY241220C00602500`` or padded ``SPY   241220C00602500``."""
    m = _OSI.match(symbol.strip().upper().replace("  ", " "))
    if not m:
        m = _OSI.match(re.sub(r"\s+", "", symbol.strip().upper()))
    if not m:
        raise ValueError(f"not an OSI option symbol: {symbol!r}")
    root, ymd, cp, strike = m.groups()
    exp = datetime.strptime(ymd, "%y%m%d").date()
    return OptionId(root, exp, "call" if cp == "C" else "put", int(strike) / 1000.0)


def to_polygon_ticker(symbol: str) -> str:
    return parse_osi(symbol).polygon


def _normalize_ticker(t: str) -> str:
    """Option symbols -> ``O:`` form; anything else is a stock ticker (upper-cased)."""
    if t.startswith("O:"):
        return t
    try:
        return to_polygon_ticker(t)
    except ValueError:
        return t.strip().upper()


def _ns(dt: datetime) -> int:
    return int(dt.timestamp() * 1_000_000_000)


# --------------------------------------------------------------------------
# Transport: GET-only, throttled, paginated, backoff on 429/5xx
# --------------------------------------------------------------------------
class PolygonHTTP:
    def __init__(
        self,
        api_key: str,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 15.0,
        max_requests_per_minute: int = 300,
        max_retries: int = 5,
        backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key:
            raise PolygonError("POLYGON_API_KEY is required")
        self._api_key = api_key
        self._session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_requests_per_minute = max_requests_per_minute
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._sleep = sleep
        self._clock = clock
        self._recent: deque[float] = deque()
        self.request_count = 0

    def __repr__(self) -> str:
        return f"PolygonHTTP(api_key=***, requests={self.request_count})"

    def _throttle(self) -> None:
        if self.max_requests_per_minute <= 0:
            return
        now = self._clock()
        while self._recent and now - self._recent[0] >= 60.0:
            self._recent.popleft()
        if len(self._recent) >= self.max_requests_per_minute:
            wait = 60.0 - (now - self._recent[0])
            if wait > 0:
                self._sleep(wait)
            self._recent.popleft()
        self._recent.append(self._clock())

    def get(self, path_or_url: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """One GET (with retries). ``path_or_url`` may be a ``next_url``."""
        if path_or_url.startswith("http"):
            u = urlparse(path_or_url)
            if f"{u.scheme}://{u.netloc}" != BASE_URL:
                raise PolygonError(f"refusing to follow URL off {BASE_URL}: {u.netloc}")
            url, label = path_or_url, u.path
        else:
            if not path_or_url.startswith("/"):
                raise PolygonError(f"path must start with '/': {path_or_url!r}")
            url, label = BASE_URL + path_or_url, path_or_url
        attempt = 0
        while True:
            self._throttle()
            self.request_count += 1
            try:
                resp = self._session.get(url, params=dict(params or {}), headers={"Authorization": f"Bearer {self._api_key}"}, timeout=self.timeout_seconds)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt >= self.max_retries:
                    raise PolygonError(f"GET {label} failed: {exc}") from exc
                self._sleep(self._delay(attempt, None))
                attempt += 1
                continue
            if resp.status_code in RETRYABLE_STATUS:
                if attempt >= self.max_retries:
                    raise PolygonRateLimitError(f"GET {label} -> HTTP {resp.status_code} after {attempt + 1} attempts")
                delay = self._delay(attempt, resp)
                log.warning("polygon throttled/unavailable; backing off", extra={"ctx": {"path": label, "status": resp.status_code, "sleep_s": round(delay, 2)}})
                self._sleep(delay)
                attempt += 1
                continue
            if resp.status_code != 200:
                try:
                    msg = resp.json().get("message") or resp.json().get("error") or resp.text[:200]
                except ValueError:
                    msg = resp.text[:200]
                raise PolygonAPIError(resp.status_code, msg, label)
            body = resp.json()
            if body.get("status") == "ERROR":
                raise PolygonAPIError(resp.status_code, body.get("error", "status=ERROR"), label)
            return body

    def get_all(self, path: str, params: Mapping[str, Any] | None = None, max_pages: int = 1000) -> tuple[list[dict[str, Any]], int]:
        """Follow ``next_url`` pagination; returns (results, pages)."""
        results: list[dict[str, Any]] = []
        body = self.get(path, params)
        pages = 1
        results.extend(body.get("results") or [])
        while body.get("next_url") and pages < max_pages:
            body = self.get(body["next_url"])
            pages += 1
            results.extend(body.get("results") or [])
        return results, pages

    def _delay(self, attempt: int, resp: requests.Response | None) -> float:
        ra = resp.headers.get("Retry-After") if resp is not None else None
        if ra:
            try:
                return min(float(ra), self.max_backoff_seconds)
            except ValueError:
                pass
        base = self.backoff_seconds * 2**attempt
        return min(base + random.uniform(0, base * 0.1), self.max_backoff_seconds)


# --------------------------------------------------------------------------
# Historical layer
# --------------------------------------------------------------------------
CHAIN_HIST_COLUMNS = [
    "underlying", "as_of", "expiration", "dte", "strike", "right", "symbol",
    "bid", "ask", "mid", "spread", "spread_pct_of_mid", "volume", "open_interest",
    "quote_ts", "underlying_price", "tradeable", "untradeable_reason",
]


class PolygonHistorical:
    """Cache-first historical data access for the backtester."""

    def __init__(
        self,
        http: PolygonHTTP,
        cache: MarketDataCache,
        *,
        snapshot_time: dtime = dtime(15, 45),
        query_both_expired_flags: bool = True,
        liquidity: LiquidityThresholds | None = None,
        final_through: Callable[[], date] = mcal.last_completed_session,
        intraday_chunk_days: int = 30,
    ) -> None:
        self.http = http
        self.cache = cache
        self.snapshot_time = snapshot_time
        self.query_both_expired_flags = query_both_expired_flags
        # Historical OI is not available from quotes: liquidity is spread-only.
        self.liquidity = liquidity or LiquidityThresholds(max_spread_pct_of_mid=10.0, min_open_interest=None)
        self._final_through = final_through
        self.intraday_chunk_days = intraday_chunk_days

    @classmethod
    def from_config(cls, config: Any, cache: MarketDataCache | None = None, http: PolygonHTTP | None = None) -> PolygonHistorical:
        pc = (config.section("data") or {}).get("polygon", {})
        cc = (config.section("data") or {}).get("cache", {})
        hh, mm = str(pc.get("quote_snapshot_time", "15:45")).split(":")
        return cls(
            http or PolygonHTTP(
                config.secrets.polygon_api_key,
                timeout_seconds=float(pc.get("request_timeout_seconds", 15)),
                max_requests_per_minute=int(pc.get("max_requests_per_minute", 300)),
                max_retries=int(pc.get("max_retries", 5)),
                backoff_seconds=float(pc.get("backoff_seconds", 1.0)),
            ),
            cache or MarketDataCache(config.root / cc.get("db_path", "cache/market_data.duckdb")),
            snapshot_time=dtime(int(hh), int(mm)),
            query_both_expired_flags=bool(pc.get("query_both_expired_flags", True)),
            liquidity=LiquidityThresholds(float(config.get("universe.max_bid_ask_spread_pct_of_mid", 10.0)), None),
        )

    @property
    def final_through(self) -> date:
        return self._final_through()

    # ======================================================================
    # Phase 2: equity bars
    # ======================================================================
    def get_historical_bars(self, symbol: str, start: date, end: date, timespan: str = "day", adjusted: bool = SPLIT_ADJUSTED) -> pd.DataFrame:
        """OHLCV for ``symbol`` over [start, end], cache-first.

        Returns float columns open/high/low/close/volume indexed by bar CLOSE
        time (tz-aware America/New_York), ascending and unique.

        Adjustment: split-adjusted when ``adjusted`` (default True);
        NEVER dividend-adjusted (``attrs['dividend_adjusted'] is False``).
        ``timespan`` is minute | hour | day | week | month; week/month are
        resampled from cached daily bars (no extra API calls).
        """
        symbol = symbol.upper()
        if timespan in RESAMPLED_SPANS:
            daily = self.get_historical_bars(symbol, start, end, "day", adjusted)
            return _resample(daily, RESAMPLED_SPANS[timespan], adjusted)
        if timespan not in ("day", *INTRADAY_SPANS):
            raise ValueError(f"timespan must be minute|hour|day|week|month, got {timespan!r}")
        if end < start:
            raise ValueError("end before start")
        key = f"{symbol}|{timespan}|adj={int(adjusted)}"
        final = self.final_through
        for g0, g1 in self.cache.missing("equity_bars", key, start, end):
            chunk = timedelta(days=self.intraday_chunk_days if timespan in INTRADAY_SPANS else 3650)
            c0 = g0
            while c0 <= g1:
                c1 = min(g1, c0 + chunk - timedelta(days=1))
                frame = self._fetch_equity_aggs(symbol, c0, c1, timespan, adjusted)
                cov_end = min(c1, final)
                self.cache.upsert("equity_bars", frame, ("equity_bars", key, c0, cov_end) if cov_end >= c0 else None)
                c0 = c1 + timedelta(days=1)
        df = self.cache.query(
            """SELECT ts, open, high, low, close, volume FROM equity_bars
               WHERE symbol = ? AND timespan = ? AND adjusted = ? AND session BETWEEN ? AND ? ORDER BY ts""",
            [symbol, timespan, adjusted, start, end],
        )
        return _bars_frame(df, adjusted)

    def _fetch_equity_aggs(self, symbol: str, start: date, end: date, timespan: str, adjusted: bool) -> pd.DataFrame:
        results, pages = self.http.get_all(
            f"/v2/aggs/ticker/{symbol}/range/1/{timespan}/{start.isoformat()}/{end.isoformat()}",
            {"adjusted": str(adjusted).lower(), "sort": "asc", "limit": 50000},
        )
        log.info("polygon fetch equity aggs", extra={"ctx": {"symbol": symbol, "timespan": timespan, "adjusted": adjusted, "from": start, "to": end, "rows": len(results), "pages": pages}})
        return self._aggs_to_rows(results, timespan, extra={"symbol": symbol, "timespan": timespan, "adjusted": adjusted})

    def _aggs_to_rows(self, results: list[dict[str, Any]], timespan: str, extra: dict[str, Any]) -> pd.DataFrame:
        cols = ["ts", "session", "open", "high", "low", "close", "volume", "vwap", "n_trades"]
        if not results:
            return pd.DataFrame(columns=[*extra, *cols])
        start_utc = pd.to_datetime([r["t"] for r in results], unit="ms", utc=True)
        local = start_utc.tz_convert(MARKET_TZ)
        if timespan == "day":
            sessions = [t.date() for t in local]
            sched = mcal.schedule(min(sessions), max(sessions))
            closes = {ix.date(): c for ix, c in zip(sched.index, sched["market_close"])}
            ts = [closes.get(s, pd.Timestamp(datetime.combine(s, dtime(16, 0)), tz=MARKET_TZ)) for s in sessions]
        else:
            step = pd.Timedelta(minutes=INTRADAY_SPANS[timespan])
            ts = list(start_utc + step)
            sessions = [t.date() for t in local]
        df = pd.DataFrame(
            {
                "ts": pd.to_datetime(ts, utc=True),
                "session": pd.to_datetime(sessions),
                "open": [float(r.get("o", math.nan)) for r in results],
                "high": [float(r.get("h", math.nan)) for r in results],
                "low": [float(r.get("l", math.nan)) for r in results],
                "close": [float(r.get("c", math.nan)) for r in results],
                "volume": [float(r.get("v", math.nan)) for r in results],
                "vwap": [float(r["vw"]) if r.get("vw") is not None else math.nan for r in results],
                "n_trades": [int(r["n"]) if r.get("n") is not None else None for r in results],
            }
        )
        for k, v in reversed(list(extra.items())):
            df.insert(0, k, v)
        return df.drop_duplicates([*extra, "ts"] if "ts" in df else None, keep="last")

    def underlying_close(self, symbol: str, session: date, adjusted: bool = False) -> float:
        """Close on ``session`` (UNADJUSTED by default: matches that day's strikes)."""
        bars = self.get_historical_bars(symbol, session - timedelta(days=7), session, "day", adjusted)
        bars = bars[bars.index.date <= session]
        if bars.empty or bars.index[-1].date() != session:
            raise PolygonError(f"no {symbol} bar on {session}")
        return float(bars["close"].iloc[-1])

    # ======================================================================
    # Phase 3: contracts, quotes, chains
    # ======================================================================
    def list_contracts(self, underlying: str, as_of: date, exp_from: date, exp_to: date) -> pd.DataFrame:
        """Contracts that existed on ``as_of`` with expiration in [exp_from, exp_to] (cache-first)."""
        underlying = underlying.upper()
        exp_from = max(exp_from, as_of)  # nothing expiring before as_of is in that day's chain
        key = f"{underlying}|{as_of.isoformat()}"
        final = as_of <= self.final_through
        for g0, g1 in self.cache.missing("option_contracts", key, exp_from, exp_to):
            frame = self._fetch_contracts(underlying, as_of, g0, g1, pin_as_of=True)
            self.cache.upsert("option_contracts", frame, ("option_contracts", key, g0, g1) if final else None)
        return self.cache.query(
            """SELECT ticker, expiration, strike, option_right AS "right", shares_per_contract, exercise_style
               FROM option_contracts WHERE underlying = ? AND as_of = ? AND expiration BETWEEN ? AND ?
               ORDER BY expiration, strike, "right" """,
            [underlying, as_of, exp_from, exp_to],
        ).assign(expiration=lambda d: pd.to_datetime(d["expiration"]).dt.date)

    def _fetch_contracts(self, underlying: str, as_of: date | None, exp_from: date, exp_to: date, pin_as_of: bool) -> pd.DataFrame:
        base: dict[str, Any] = {
            "underlying_ticker": underlying,
            "expiration_date.gte": exp_from.isoformat(),
            "expiration_date.lte": exp_to.isoformat(),
            "limit": 1000,
            "sort": "ticker",
            "order": "asc",
        }
        if pin_as_of and as_of is not None:
            base["as_of"] = as_of.isoformat()
        flags = ("false", "true") if self.query_both_expired_flags else ("false",)
        seen: dict[str, dict[str, Any]] = {}
        pages = 0
        for flag in flags:
            res, p = self.http.get_all("/v3/reference/options/contracts", {**base, "expired": flag})
            pages += p
            for r in res:
                seen[r["ticker"]] = r
        log.info("polygon fetch contracts", extra={"ctx": {"underlying": underlying, "as_of": as_of if pin_as_of else "UNPINNED", "exp_from": exp_from, "exp_to": exp_to, "rows": len(seen), "pages": pages}})
        rows = []
        for r in seen.values():
            exp = date.fromisoformat(r["expiration_date"])
            if not exp_from <= exp <= exp_to:
                continue
            rows.append(
                {
                    "underlying": underlying,
                    "as_of": pd.Timestamp(as_of) if as_of else pd.NaT,
                    "ticker": r["ticker"],
                    "expiration": pd.Timestamp(exp),
                    "strike": float(r["strike_price"]),
                    "option_right": str(r.get("contract_type", "")).lower(),
                    "shares_per_contract": float(r.get("shares_per_contract", 100) or 100),
                    "exercise_style": r.get("exercise_style"),
                    "primary_exchange": r.get("primary_exchange"),
                }
            )
        return pd.DataFrame(rows, columns=["underlying", "as_of", "ticker", "expiration", "strike", "option_right", "shares_per_contract", "exercise_style", "primary_exchange"])

    def quotes_on(self, tickers: Iterable[str], session: date) -> pd.DataFrame:
        """Snapshot NBBO for each ticker on ``session`` (cache-first; one call per uncached ticker).

        Works for option contracts (OSI/Polygon form) and plain stock tickers alike.
        """
        tickers = [_normalize_ticker(t) for t in tickers]
        if not tickers:
            return pd.DataFrame(columns=["ticker", "session", "has_quote", "bid", "ask", "bid_size", "ask_size", "quote_ts"])
        if not mcal.is_trading_day(session):
            raise ValueError(f"{session} is not a trading day")
        have = set(
            self.cache.query(
                f"SELECT ticker FROM option_quotes WHERE session = ? AND ticker IN ({','.join('?' * len(tickers))})",
                [session, *tickers],
            )["ticker"]
        )
        todo = [t for t in tickers if t not in have]
        if todo:
            opened = mcal.session_open(session)
            snap = mcal.snapshot_time(session, self.snapshot_time)
            final = session <= self.final_through
            rows = []
            for t in todo:
                body = self.http.get(
                    f"/v3/quotes/{t}",
                    {"timestamp.gte": _ns(opened), "timestamp.lte": _ns(snap), "order": "desc", "sort": "timestamp", "limit": 1},
                )
                res = body.get("results") or []
                q = res[0] if res else None
                rows.append(
                    {
                        "ticker": t,
                        "session": pd.Timestamp(session),
                        "has_quote": q is not None,
                        "bid": float(q["bid_price"]) if q and q.get("bid_price") is not None else math.nan,
                        "ask": float(q["ask_price"]) if q and q.get("ask_price") is not None else math.nan,
                        "bid_size": float(q.get("bid_size", math.nan)) if q else math.nan,
                        "ask_size": float(q.get("ask_size", math.nan)) if q else math.nan,
                        "quote_ts": pd.Timestamp(q["sip_timestamp"], unit="ns", tz="UTC") if q and q.get("sip_timestamp") else pd.NaT,
                        "snapshot_ts": pd.Timestamp(snap).tz_convert("UTC"),
                    }
                )
            frame = pd.DataFrame(rows)
            log.info("polygon fetch quotes", extra={"ctx": {"session": session, "requested": len(todo), "with_quote": int(frame["has_quote"].sum())}})
            if final:  # a past session's NBBO at the snapshot time is final
                self.cache.upsert("option_quotes", frame)
            else:
                cached = self.cache.query(
                    f"SELECT ticker, session, has_quote, bid, ask, bid_size, ask_size, quote_ts FROM option_quotes WHERE session = ? AND ticker IN ({','.join('?' * len(tickers))})",
                    [session, *tickers],
                )
                return pd.concat([cached, frame.drop(columns="snapshot_ts")], ignore_index=True)
        return self.cache.query(
            f"""SELECT ticker, session, has_quote, bid, ask, bid_size, ask_size, quote_ts FROM option_quotes
                WHERE session = ? AND ticker IN ({','.join('?' * len(tickers))})""",
            [session, *tickers],
        )

    def option_daily_aggs(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Daily OHLCV trades for one contract (cache-first, range coverage)."""
        ticker = to_polygon_ticker(ticker)
        final = self.final_through
        for g0, g1 in self.cache.missing("option_aggs", ticker, start, end):
            results, pages = self.http.get_all(f"/v2/aggs/ticker/{ticker}/range/1/day/{g0.isoformat()}/{g1.isoformat()}", {"adjusted": "true", "sort": "asc", "limit": 50000})
            log.info("polygon fetch option aggs", extra={"ctx": {"ticker": ticker, "from": g0, "to": g1, "rows": len(results), "pages": pages}})
            rows = self._aggs_to_rows(results, "day", extra={"ticker": ticker}).drop(columns=["ts"])
            cov_end = min(g1, final)
            self.cache.upsert("option_aggs", rows, ("option_aggs", ticker, g0, cov_end) if cov_end >= g0 else None)
        df = self.cache.query(
            "SELECT session, open, high, low, close, volume, vwap, n_trades FROM option_aggs WHERE ticker = ? AND session BETWEEN ? AND ? ORDER BY session",
            [ticker, start, end],
        )
        df["session"] = pd.to_datetime(df["session"]).dt.date
        return df

    def get_historical_chain(
        self,
        underlying: str,
        as_of_date: date,
        expiration: date | None = None,
        *,
        strikes_around_spot: int | None = None,
        strike_band_pct: float | None = None,
        include_volume: bool = True,
    ) -> pd.DataFrame:
        """The chain exactly as it existed on ``as_of_date``.

        Contracts come from the ``as_of``-pinned listing; each is joined to its
        snapshot NBBO on that session (and, if ``include_volume``, that day's
        traded volume). ``expiration`` defaults to the nearest standard
        monthly with >= 1 DTE. Columns: :data:`CHAIN_HIST_COLUMNS`.
        ``open_interest`` is NaN (not available historically), so
        ``tradeable`` is driven by quote presence and spread only.
        """
        underlying = underlying.upper()
        if not mcal.is_trading_day(as_of_date):
            raise ValueError(f"{as_of_date} is not a trading day")
        expiration = expiration or mcal.nearest_monthly_expiration(as_of_date)
        contracts = self.list_contracts(underlying, as_of_date, expiration, expiration)
        spot = self.underlying_close(underlying, as_of_date, adjusted=False)
        contracts = _select_strikes(contracts, spot, strikes_around_spot, strike_band_pct)
        if contracts.empty:
            return pd.DataFrame(columns=CHAIN_HIST_COLUMNS)
        quotes = self.quotes_on(list(contracts["ticker"]), as_of_date).set_index("ticker")
        vol: dict[str, float] = {}
        if include_volume:
            for t in contracts["ticker"]:
                a = self.option_daily_aggs(t, as_of_date, as_of_date)
                vol[t] = float(a["volume"].iloc[0]) if len(a) else 0.0
        df = pd.DataFrame(
            {
                "underlying": underlying,
                "as_of": as_of_date,
                "expiration": contracts["expiration"].values,
                "dte": [(e - as_of_date).days for e in contracts["expiration"]],
                "strike": contracts["strike"].astype(float).values,
                "right": contracts["right"].values,
                "symbol": contracts["ticker"].values,
                "bid": [quotes["bid"].get(t, math.nan) for t in contracts["ticker"]],
                "ask": [quotes["ask"].get(t, math.nan) for t in contracts["ticker"]],
                "volume": [vol.get(t, math.nan) for t in contracts["ticker"]],
                "open_interest": math.nan,
                "quote_ts": [quotes["quote_ts"].get(t, pd.NaT) for t in contracts["ticker"]],
                "underlying_price": spot,
            }
        )
        df = annotate_liquidity(df, self.liquidity)
        return df[CHAIN_HIST_COLUMNS].sort_values(["strike", "right"]).reset_index(drop=True)

    def get_option_price_series(self, osi_symbol: str, start: date, end: date, with_quotes: bool = True) -> pd.DataFrame:
        """Daily history of one contract for marking a position through its life.

        Indexed by every trading session in [start, min(end, expiration)].
        Trade columns (open/high/low/close/volume) are NaN on no-trade days;
        with ``with_quotes`` each session also gets the snapshot bid/ask/mid,
        which is what positions should be marked at (one call per session).
        """
        oid = parse_osi(osi_symbol)
        ticker = oid.polygon
        end = min(end, oid.expiration)
        days = mcal.trading_days(start, end)
        out = pd.DataFrame(index=pd.Index(days, name="session"))
        aggs = self.option_daily_aggs(ticker, start, end).set_index("session")
        out = out.join(aggs[["open", "high", "low", "close", "volume"]])
        out["volume"] = out["volume"].fillna(0.0)
        if with_quotes:
            bids, asks, qts = [], [], []
            for d in days:
                q = self.quotes_on([ticker], d)
                row = q.iloc[0] if len(q) else None
                bids.append(row["bid"] if row is not None else math.nan)
                asks.append(row["ask"] if row is not None else math.nan)
                qts.append(row["quote_ts"] if row is not None else pd.NaT)
            out["bid"], out["ask"], out["quote_ts"] = bids, asks, qts
            two = (out["bid"] > 0) & (out["ask"] >= out["bid"])
            out["mid"] = ((out["bid"] + out["ask"]) / 2).where(two)
        out.attrs.update({"ticker": ticker, "expiration": oid.expiration, "strike": oid.strike, "right": oid.right})
        return out

    # ======================================================================
    # Diagnostics
    # ======================================================================
    def chain_coverage(self, underlying: str, start: date, end: date, min_quoted_contracts: int = 10) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Per trading day: was usable chain data cached? (cache only; no API calls).

        A day is usable when at least ``min_quoted_contracts`` contracts listed
        as of that day have a two-sided snapshot quote. Returns the per-day
        frame and a summary with the usable fraction and the largest holes,
        so the backtester knows where its data is thin.
        """
        underlying = underlying.upper()
        days = mcal.trading_days(start, end)
        stats = self.cache.query(
            """SELECT c.as_of AS session, COUNT(*) AS listed,
                      COUNT(q.ticker) AS quote_rows,
                      COUNT(*) FILTER (WHERE q.has_quote AND q.bid > 0 AND q.ask >= q.bid) AS two_sided
               FROM option_contracts c
               LEFT JOIN option_quotes q ON q.ticker = c.ticker AND q.session = c.as_of
               WHERE c.underlying = ? AND c.as_of BETWEEN ? AND ?
               GROUP BY 1""",
            [underlying, start, end],
        )
        stats["session"] = pd.to_datetime(stats["session"]).dt.date
        per_day = pd.DataFrame({"session": days}).merge(stats, on="session", how="left").fillna({"listed": 0, "quote_rows": 0, "two_sided": 0})
        per_day[["listed", "quote_rows", "two_sided"]] = per_day[["listed", "quote_rows", "two_sided"]].astype(int)
        per_day["usable"] = per_day["two_sided"] >= min_quoted_contracts
        gaps: list[tuple[date, date, int]] = []
        run_start = None
        run_len = 0
        for d, ok in zip(per_day["session"], per_day["usable"]):
            if not ok:
                run_start = run_start or d
                run_len += 1
            elif run_start:
                gaps.append((run_start, prev, run_len))
                run_start, run_len = None, 0
            prev = d
        if run_start:
            gaps.append((run_start, prev, run_len))
        gaps.sort(key=lambda g: -g[2])
        n = len(per_day)
        summary = {
            "underlying": underlying,
            "trading_days": n,
            "usable_days": int(per_day["usable"].sum()),
            "usable_fraction": round(float(per_day["usable"].mean()) if n else 0.0, 4),
            "days_with_no_listing": int((per_day["listed"] == 0).sum()),
            "longest_gap_days": gaps[0][2] if gaps else 0,
            "largest_gaps": [(a.isoformat(), b.isoformat(), k) for a, b, k in gaps[:5]],
        }
        return per_day, summary

    def survivorship_check(self, underlying: str, as_of: date, expiration: date, sample: int = 25, min_extra_fraction: float = 0.02) -> dict[str, Any]:
        """Prove the as_of-pinned chain excludes contracts listed after ``as_of``.

        Polygon exposes no listing date, so listing is evidenced by activity:
        a snapshot quote on ``as_of`` or a trade on/before it. Checks:

        1. pinned set is a strict subset of the unpinned (today's) set, and
           at least ``min_extra_fraction`` of the unpinned set is extra;
        2. no pinned contract shows first activity strictly after ``as_of``
           while having no quote on ``as_of`` (a "listed later" leak);
        3. sampled unpinned-only contracts have no quote on ``as_of`` and no
           trade on/before it (they genuinely did not exist yet).
        """
        underlying = underlying.upper()
        pinned = self.list_contracts(underlying, as_of, expiration, expiration)
        unpinned = self._fetch_contracts(underlying, None, expiration, expiration, pin_as_of=False)
        p_set, u_set = set(pinned["ticker"]), set(unpinned["ticker"])
        extra = sorted(u_set - p_set)
        missing_from_unpinned = sorted(p_set - u_set)

        window_start = as_of - timedelta(days=90)
        def activity(ticker: str) -> tuple[bool, date | None]:
            q = self.quotes_on([ticker], as_of)
            has_q = bool(len(q) and q["has_quote"].iloc[0])
            aggs = self.option_daily_aggs(ticker, window_start, min(expiration, self.final_through))
            first = aggs["session"].min() if len(aggs) else None
            return has_q, first

        rng = random.Random(0)
        pinned_sample = rng.sample(sorted(p_set), min(sample, len(p_set)))
        leaks = []
        for t in pinned_sample:
            has_q, first = activity(t)
            if not has_q and first is not None and first > as_of:
                leaks.append(t)
        extra_sample = rng.sample(extra, min(sample, len(extra)))
        extra_existed = []
        for t in extra_sample:
            has_q, first = activity(t)
            if has_q or (first is not None and first <= as_of):
                extra_existed.append(t)
        extra_fraction = len(extra) / len(u_set) if u_set else 0.0
        report = {
            "underlying": underlying, "as_of": as_of.isoformat(), "expiration": expiration.isoformat(),
            "pinned_contracts": len(p_set), "unpinned_contracts": len(u_set),
            "listed_after_as_of": len(extra), "extra_fraction": round(extra_fraction, 4),
            "pinned_not_in_unpinned": missing_from_unpinned[:10],
            "pinned_sampled": len(pinned_sample), "pinned_listed_later_leaks": leaks,
            "extra_sampled": len(extra_sample), "extra_that_existed_on_as_of": extra_existed,
            "strike_range_pinned": (float(pinned["strike"].min()), float(pinned["strike"].max())) if len(pinned) else None,
            "strike_range_unpinned": (float(unpinned["strike"].min()), float(unpinned["strike"].max())) if len(unpinned) else None,
        }
        report["passed"] = (
            not missing_from_unpinned and not leaks and not extra_existed and extra_fraction >= min_extra_fraction
        )
        return report


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _bars_frame(df: pd.DataFrame, adjusted: bool) -> pd.DataFrame:
    cols = ["open", "high", "low", "close", "volume"]
    if df.empty:
        out = pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz=MARKET_TZ, name="timestamp"), dtype=float)
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True)).tz_convert(MARKET_TZ)
        out = pd.DataFrame(df[cols].to_numpy(dtype=float), index=idx.rename("timestamp"), columns=cols)
        out = out[~out.index.duplicated(keep="last")].sort_index()
    out.attrs.update({"split_adjusted": bool(adjusted), "dividend_adjusted": DIVIDEND_ADJUSTED, "source": "polygon"})
    return out


def _resample(daily: pd.DataFrame, rule: str, adjusted: bool) -> pd.DataFrame:
    if daily.empty:
        return daily
    g = daily.resample(rule, label="right", closed="right")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum()}).dropna(subset=["close"])
    last_ts = daily.index.to_series().resample(rule, label="right", closed="right").last().dropna()
    out.index = pd.DatetimeIndex(last_ts.loc[out.index].tolist()).tz_convert(MARKET_TZ)  # stamp at the last session close
    out.index.name = "timestamp"
    out.attrs.update({"split_adjusted": bool(adjusted), "dividend_adjusted": DIVIDEND_ADJUSTED, "source": "polygon"})
    return out


def _select_strikes(contracts: pd.DataFrame, spot: float, around: int | None, band_pct: float | None) -> pd.DataFrame:
    if contracts.empty:
        return contracts
    keep = contracts
    if band_pct is not None:
        keep = keep[(keep["strike"] - spot).abs() <= spot * band_pct / 100.0]
    if around:
        strikes = sorted(keep["strike"].unique(), key=lambda k: (abs(k - spot), k))[:around]
        keep = keep[keep["strike"].isin(strikes)]
    return keep.reset_index(drop=True)
