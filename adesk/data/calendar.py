"""NYSE trading calendar helpers (thin wrapper over pandas_market_calendars).

Used for gap checks, coverage diagnostics, backfill planning, quote snapshot
times on early-close days, and monthly-expiration logic.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

MARKET_TZ = ZoneInfo("America/New_York")
EXCHANGE = "XNYS"


@lru_cache(maxsize=4)
def _calendar(exchange: str = EXCHANGE):
    return mcal.get_calendar(exchange)


@lru_cache(maxsize=256)
def _schedule(start: date, end: date, exchange: str = EXCHANGE) -> pd.DataFrame:
    return _calendar(exchange).schedule(start_date=start, end_date=end)


def schedule(start: date, end: date, exchange: str = EXCHANGE) -> pd.DataFrame:
    """Sessions in [start, end] with tz-aware ``market_open`` / ``market_close`` (UTC)."""
    if end < start:
        return pd.DataFrame(columns=["market_open", "market_close"])
    return _schedule(start, end, exchange)


def trading_days(start: date, end: date, exchange: str = EXCHANGE) -> list[date]:
    """Trading sessions in [start, end] inclusive, ascending."""
    return [ts.date() for ts in schedule(start, end, exchange).index]


def is_trading_day(d: date, exchange: str = EXCHANGE) -> bool:
    return len(schedule(d, d, exchange)) == 1


def session_close(d: date, exchange: str = EXCHANGE) -> datetime:
    """Close time of session ``d`` in New York time (13:00 on half days)."""
    s = schedule(d, d, exchange)
    if s.empty:
        raise ValueError(f"{d} is not a trading day")
    return s["market_close"].iloc[0].tz_convert(MARKET_TZ).to_pydatetime()


def session_open(d: date, exchange: str = EXCHANGE) -> datetime:
    s = schedule(d, d, exchange)
    if s.empty:
        raise ValueError(f"{d} is not a trading day")
    return s["market_open"].iloc[0].tz_convert(MARKET_TZ).to_pydatetime()


def snapshot_time(d: date, preferred: time = time(15, 45), before_close: timedelta = timedelta(minutes=15)) -> datetime:
    """When to sample the daily option quote: ``preferred`` ET, or 15 min before an early close."""
    close = session_close(d)
    pref = datetime.combine(d, preferred, MARKET_TZ)
    return min(pref, close - before_close)


def previous_trading_day(d: date) -> date:
    days = trading_days(d - timedelta(days=10), d - timedelta(days=1))
    return days[-1]


def last_completed_session(now: datetime | None = None) -> date:
    """Most recent session whose data can be treated as final (closed > 2h ago)."""
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    for d in reversed(trading_days(now.date() - timedelta(days=10), now.date())):
        if session_close(d) + timedelta(hours=2) <= now:
            return d
    raise RuntimeError("no completed session in the last 10 days")


def monthly_expiration(year: int, month: int) -> date:
    """Standard monthly option expiration: third Friday, or the prior trading day if it is a holiday."""
    first = date(year, month, 1)
    third_friday = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
    d = third_friday
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def monthly_expirations(start: date, end: date) -> list[date]:
    out = []
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        e = monthly_expiration(y, m)
        if start <= e <= end:
            out.append(e)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def is_monthly_expiration(d: date) -> bool:
    return monthly_expiration(d.year, d.month) == d


def nearest_monthly_expiration(as_of: date, min_dte: int = 1) -> date:
    """First standard monthly expiration at least ``min_dte`` days after ``as_of``."""
    for e in monthly_expirations(as_of, as_of + timedelta(days=70)):
        if (e - as_of).days >= min_dte:
            return e
    raise RuntimeError("no monthly expiration found")
