"""Point-in-time inputs for universe construction: membership, sectors, earnings.

Survivorship
------------
A ticker list written TODAY is survivorship-biased when used for a past
date: it omits names that were in the index then but have since been
removed, delisted or acquired. For backtests use a membership file with
date ranges (``universe.source: membership_file``)::

    symbol,start_date,end_date,sector
    AAPL,1990-01-01,,technology
    XYZ,2015-03-20,2023-06-30,industrials     # removed/delisted: still present for 2015-2023

``end_date`` blank = still a member. :class:`ExplicitList` is fine for live
use and is reported as ``point_in_time = False`` so backtests can warn.

Earnings
--------
Earnings dates come from a user-maintained CSV (``symbol,date``). To stay
point-in-time, a date is only "known" if it is at most
``known_days_ahead`` days after ``as_of`` (companies typically confirm
4-6 weeks ahead); further-out dates are reported as unknown rather than
leaking an exact future date into a historical screen.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class MembershipSource(Protocol):
    point_in_time: bool

    def members(self, as_of: date) -> list[str]: ...


@dataclass(frozen=True)
class ExplicitList:
    """A fixed ticker list. NOT point-in-time (survivorship-biased for the past)."""

    tickers: tuple[str, ...]
    point_in_time: bool = False

    def members(self, as_of: date) -> list[str]:
        return sorted({t.upper() for t in self.tickers})


@dataclass(frozen=True)
class Membership:
    symbol: str
    start: date
    end: date | None = None
    sector: str | None = None

    def active(self, d: date) -> bool:
        return self.start <= d and (self.end is None or d <= self.end)


@dataclass
class MembershipFile:
    """Dated membership (index constituents with add/remove dates)."""

    rows: list[Membership]
    point_in_time: bool = True

    @classmethod
    def load(cls, path: Path | str) -> MembershipFile:
        rows = []
        with open(path, newline="") as fh:
            for r in csv.DictReader(line for line in fh if not line.lstrip().startswith("#")):
                rows.append(Membership(
                    r["symbol"].strip().upper(), date.fromisoformat(r["start_date"].strip()),
                    date.fromisoformat(r["end_date"].strip()) if (r.get("end_date") or "").strip() else None,
                    (r.get("sector") or "").strip() or None,
                ))
        return cls(rows)

    def members(self, as_of: date) -> list[str]:
        return sorted({m.symbol for m in self.rows if m.active(as_of)})

    def sectors(self) -> dict[str, str]:
        return {m.symbol: m.sector for m in self.rows if m.sector}


@runtime_checkable
class EarningsCalendar(Protocol):
    def next_earnings(self, symbol: str, as_of: date) -> date | None: ...


@dataclass
class NoEarnings:
    def next_earnings(self, symbol: str, as_of: date) -> date | None:
        return None


@dataclass
class CsvEarnings:
    dates: Mapping[str, list[date]]
    known_days_ahead: int = 45

    @classmethod
    def load(cls, path: Path | str, known_days_ahead: int = 45) -> CsvEarnings:
        out: dict[str, list[date]] = {}
        with open(path, newline="") as fh:
            for r in csv.DictReader(line for line in fh if not line.lstrip().startswith("#")):
                out.setdefault(r["symbol"].strip().upper(), []).append(date.fromisoformat(r["date"].strip()))
        return cls({k: sorted(v) for k, v in out.items()}, known_days_ahead)

    def next_earnings(self, symbol: str, as_of: date) -> date | None:
        for d in self.dates.get(symbol.upper(), []):
            if d >= as_of:
                return d if (d - as_of).days <= self.known_days_ahead else None
        return None


def days_to_earnings(cal: EarningsCalendar, symbol: str, as_of: date) -> int | None:
    d = cal.next_earnings(symbol, as_of)
    return None if d is None else (d - as_of).days


def membership_from_config(cfg: Any) -> MembershipSource:
    u = cfg.section("universe")
    if u.get("source", "tickers") == "membership_file":
        return MembershipFile.load(cfg.root / u["membership_file"])
    return ExplicitList(tuple(u.get("tickers", [])))


def earnings_from_config(cfg: Any) -> EarningsCalendar:
    u = cfg.section("universe")
    path = u.get("earnings_file")
    if path and (cfg.root / path).exists():
        return CsvEarnings.load(cfg.root / path, int(u.get("earnings_known_days_ahead", 45)))
    return NoEarnings()


def sector_map_from_config(cfg: Any, membership: MembershipSource | None = None) -> dict[str, str]:
    sectors = {k.upper(): v for k, v in (cfg.get("universe.sectors") or {}).items()}
    if isinstance(membership, MembershipFile):
        sectors = {**sectors, **membership.sectors()}
    return sectors
