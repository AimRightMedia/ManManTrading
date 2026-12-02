"""Provider-neutral data interface.

The backtester and the live loop depend on :class:`DataProvider`, never on a
concrete vendor. Two adapters satisfy it:

* :class:`TradeStationProvider` -- live, read-only; ``as_of`` must be today
  (it cannot time-travel and refuses to pretend it can).
* :class:`PolygonProvider` -- historical, cache-backed; ``as_of`` is any
  past session, with survivorship-safe contract listings.

Shared conventions:
    * Bars: float ``open/high/low/close/volume``, tz-aware America/New_York
      index stamped at bar CLOSE time, ascending.
    * Chains: exactly :data:`CHAIN_COLUMNS`. ``tradeable`` is the only
      liquidity gate downstream code may use.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Protocol, runtime_checkable

import pandas as pd

from adesk.data import calendar as mcal

BAR_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
CHAIN_COLUMNS: tuple[str, ...] = (
    "underlying", "expiration", "dte", "strike", "right", "symbol",
    "bid", "ask", "mid", "spread_pct_of_mid", "volume", "open_interest",
    "underlying_price", "tradeable", "untradeable_reason",
)


class ProviderTimeTravelError(ValueError):
    """A live provider was asked for a historical ``as_of``."""


@runtime_checkable
class DataProvider(Protocol):
    name: str

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame: ...

    def spot(self, symbol: str, as_of: date) -> float: ...

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        """Equity NBBO snapshot: ``{"bid", "ask", "mid", "spread_pct"}`` (spread in % of mid)."""
        ...

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]: ...

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame: ...


def _quote_dict(bid: float, ask: float) -> dict[str, float]:
    import math

    two = bid > 0 and ask >= bid
    mid = (bid + ask) / 2 if two else math.nan
    return {"bid": bid, "ask": ask, "mid": mid, "spread_pct": (ask - bid) / mid * 100 if two else math.nan}


def _standard_chain(df: pd.DataFrame) -> pd.DataFrame:
    return df.reindex(columns=list(CHAIN_COLUMNS)).reset_index(drop=True)


class TradeStationProvider:
    """Live adapter over :class:`adesk.data.tradestation.TradeStationClient`."""

    name = "tradestation"
    _UNITS = {"minute": ("Minute", 1), "day": ("Daily", 1), "week": ("Weekly", 1), "month": ("Monthly", 1)}

    def __init__(self, client, strikes_around_spot: int | None = 40, today=None) -> None:
        self.client = client
        self.strikes_around_spot = strikes_around_spot
        self._today = today or (lambda: datetime.now(mcal.MARKET_TZ).date())

    def _require_today(self, as_of: date) -> None:
        if as_of != self._today():
            raise ProviderTimeTravelError(f"live provider only serves today ({self._today()}), not {as_of}")

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        unit, interval = self._UNITS[timespan]
        df = self.client.get_bars(symbol, interval=interval, unit=unit, firstdate=start, lastdate=end + timedelta(days=1))
        return df[(df.index.date >= start) & (df.index.date <= end)][list(BAR_COLUMNS)]

    def spot(self, symbol: str, as_of: date) -> float:
        self._require_today(as_of)
        q = self.client.get_quotes([symbol])
        return float((q.get(symbol) or q.get(symbol.upper()))["last"])

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        self._require_today(as_of)
        q = self.client.get_quotes([symbol])
        q = q.get(symbol) or q.get(symbol.upper()) or {}
        out = _quote_dict(float(q.get("bid", float("nan"))), float(q.get("ask", float("nan"))))
        ts = (q.get("raw") or {}).get("TradeTime")
        if ts:
            out["ts"] = pd.Timestamp(ts).tz_localize("UTC") if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts).tz_convert("UTC")
        return out

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]:
        self._require_today(as_of)
        df = self.client.list_expirations(underlying, today=as_of)
        return [e for e, d in zip(df["expiration"], df["dte"]) if 0 <= d <= max_dte]

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame:
        self._require_today(as_of)
        return _standard_chain(self.client.build_chain(underlying, expiration, self.strikes_around_spot, today=as_of))


class PolygonProvider:
    """Historical adapter over :class:`adesk.data.polygon.PolygonHistorical`."""

    name = "polygon"

    def __init__(self, historical, strikes_around_spot: int | None = 40, include_volume: bool = False) -> None:
        self.hist = historical
        self.strikes_around_spot = strikes_around_spot
        self.include_volume = include_volume

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        return self.hist.get_historical_bars(symbol, start, end, timespan)[list(BAR_COLUMNS)]

    def spot(self, symbol: str, as_of: date) -> float:
        return self.hist.underlying_close(symbol, as_of, adjusted=False)

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        q = self.hist.quotes_on([symbol], as_of)
        if not len(q) or not bool(q["has_quote"].iloc[0]):
            return _quote_dict(float("nan"), float("nan"))
        return _quote_dict(float(q["bid"].iloc[0]), float(q["ask"].iloc[0]))

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]:
        c = self.hist.list_contracts(underlying, as_of, as_of, as_of + timedelta(days=max_dte))
        return sorted(set(c["expiration"]))

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame:
        return _standard_chain(
            self.hist.get_historical_chain(underlying, as_of, expiration, strikes_around_spot=self.strikes_around_spot, include_volume=self.include_volume)
        )
