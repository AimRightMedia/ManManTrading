"""Point-in-time qualitative material for the analyst.

Every item carries ``published_at`` (tz-aware). A provider is asked for
material "as of" a cutoff timestamp and must return ONLY items published at
or before it. :class:`PointInTimeGuard` wraps any provider and enforces this
again (dropping and logging offenders), because retrieving today's news
into a backtest of last year is the single worst leak this layer could
introduce: it looks spectacular and means nothing.

Scheduled catalysts (earnings dates, product events, regulatory dates) are
items whose ``published_at`` is when the event was ANNOUNCED; their
``event_date`` may lie in the future relative to the cutoff -- that is
legitimately known -- but an event announced after the cutoff is not.

Implementations:
    FixtureNewsProvider  deterministic, in-memory/JSON (tests, backtests)
    PolygonNewsProvider  Polygon ``/v2/reference/news`` with ``published_utc.lte``
                         (GET-only via the Polygon client). Polygon supplies
                         news; estimates/guidance need another source and are
                         reported as unavailable rather than invented.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from adesk.data import calendar as mcal
from adesk.logging_setup import get_logger

log = get_logger(__name__)

KINDS = ("news", "earnings_result", "guidance", "estimate_revision", "catalyst", "filing", "sector", "macro")


@dataclass(frozen=True)
class NewsItem:
    symbol: str                     # ticker, or "MACRO" / sector name for context items
    kind: str                       # one of KINDS
    published_at: datetime          # tz-aware; when the material became public
    headline: str
    summary: str = ""
    source: str = ""
    event_date: date | None = None  # for catalysts: the scheduled date
    url: str = ""
    data: dict[str, Any] = field(default_factory=dict)   # structured fields (e.g. eps actual/estimate)

    def __post_init__(self) -> None:
        if self.published_at.tzinfo is None:
            raise ValueError("published_at must be timezone-aware")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["published_at"] = self.published_at.isoformat()
        d["event_date"] = self.event_date.isoformat() if self.event_date else None
        return d


def cutoff_for(as_of: date, cutoff_time: time = time(16, 0)) -> datetime:
    """Decision cutoff for an as-of date (default: that day's 16:00 ET close)."""
    return datetime.combine(as_of, cutoff_time, mcal.MARKET_TZ)


@runtime_checkable
class NewsProvider(Protocol):
    def items(self, symbol: str, cutoff: datetime, lookback_days: int = 14) -> list[NewsItem]:
        """Material about ``symbol`` (plus its sector/macro context) published in (cutoff - lookback, cutoff]."""
        ...


class PointInTimeGuard:
    """Enforces published_at <= cutoff on any provider, whatever it returns."""

    def __init__(self, inner: NewsProvider) -> None:
        self.inner = inner
        self.dropped: list[NewsItem] = []

    def items(self, symbol: str, cutoff: datetime, lookback_days: int = 14) -> list[NewsItem]:
        out = []
        for it in self.inner.items(symbol, cutoff, lookback_days):
            if it.published_at > cutoff:
                self.dropped.append(it)
                log.warning("future-dated item dropped (point-in-time)", extra={"ctx": {"symbol": symbol, "published": it.published_at.isoformat(), "cutoff": cutoff.isoformat()}})
                continue
            out.append(it)
        return sorted(out, key=lambda i: i.published_at, reverse=True)


class FixtureNewsProvider:
    """Deterministic provider over a fixed item list (honours the cutoff itself)."""

    def __init__(self, items: Iterable[NewsItem]) -> None:
        self._items = list(items)

    @classmethod
    def load(cls, path: Path | str) -> FixtureNewsProvider:
        raw = json.loads(Path(path).read_text())
        return cls(NewsItem(**{**r, "published_at": datetime.fromisoformat(r["published_at"]),
                               "event_date": date.fromisoformat(r["event_date"]) if r.get("event_date") else None}) for r in raw)

    def items(self, symbol: str, cutoff: datetime, lookback_days: int = 14) -> list[NewsItem]:
        start = cutoff - timedelta(days=lookback_days)
        sym = symbol.upper()
        return [i for i in self._items
                if (i.symbol.upper() == sym or i.kind in ("macro",) or i.data.get("applies_to") and sym in i.data["applies_to"])
                and start < i.published_at <= cutoff]


class PolygonNewsProvider:
    """Polygon news, filtered server-side AND client-side to the cutoff."""

    def __init__(self, http: Any, max_items: int = 50) -> None:
        self.http = http
        self.max_items = max_items

    def items(self, symbol: str, cutoff: datetime, lookback_days: int = 14) -> list[NewsItem]:
        start = cutoff - timedelta(days=lookback_days)
        results, _ = self.http.get_all("/v2/reference/news", {
            "ticker": symbol.upper(), "published_utc.gte": start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "published_utc.lte": cutoff.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "order": "desc", "sort": "published_utc", "limit": min(self.max_items, 1000),
        }, max_pages=1)
        out = []
        for r in results[: self.max_items]:
            try:
                ts = datetime.fromisoformat(r["published_utc"].replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            out.append(NewsItem(symbol.upper(), "news", ts, r.get("title", ""), r.get("description", "") or "",
                                (r.get("publisher") or {}).get("name", ""), url=r.get("article_url", "")))
        return out
