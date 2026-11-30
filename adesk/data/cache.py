"""DuckDB cache for historical market data, with explicit range coverage.

Why coverage is tracked separately from rows
--------------------------------------------
"Do I already have this range?" cannot be answered from rows alone:
holidays, halted days and contracts with no quotes produce *no* rows, so a
row-gap looks identical to a never-fetched range. Every fetch therefore
records the exact interval it covered in the ``coverage`` table, in the
same transaction as the rows it wrote. A request is served by:

    missing = requested range - union(covered intervals)
    fetch only ``missing``  ->  upsert rows + mark coverage (atomically)
    return rows for the whole requested range from the cache

Rules that keep partial fills correct:
    * Intervals are closed date ranges ``[start, end]`` and are merged when
      overlapping *or adjacent* (``end + 1 day == next start``).
    * Coverage is only recorded through the last *final* date (the last
      completed session). Data for today/the future is returned but never
      marked covered, so it is re-fetched until it is final.
    * Rows are upserted on their primary key, so re-fetching an interval
      after an interruption can never duplicate rows.

The "range" axis is usually trading date. For ``option_contracts`` it is
the *expiration* date, keyed by (underlying, as_of): asking for one more
expiration window on the same as_of date only fetches the new window.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb
import pandas as pd

DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS coverage (
        dataset    VARCHAR NOT NULL,
        key        VARCHAR NOT NULL,
        start_date DATE NOT NULL,
        end_date   DATE NOT NULL,
        fetched_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (dataset, key, start_date)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS equity_bars (
        symbol     VARCHAR NOT NULL,
        timespan   VARCHAR NOT NULL,
        adjusted   BOOLEAN NOT NULL,
        ts         TIMESTAMPTZ NOT NULL,   -- bar CLOSE time
        session    DATE NOT NULL,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
        vwap DOUBLE, n_trades BIGINT,
        fetched_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (symbol, timespan, adjusted, ts)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS option_contracts (
        underlying   VARCHAR NOT NULL,
        as_of        DATE NOT NULL,
        ticker       VARCHAR NOT NULL,     -- Polygon form: O:SPY241220C00602500
        expiration   DATE NOT NULL,
        strike       DOUBLE NOT NULL,
        option_right VARCHAR NOT NULL,     -- call | put
        shares_per_contract DOUBLE,
        exercise_style VARCHAR,
        primary_exchange VARCHAR,
        fetched_at   TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (underlying, as_of, ticker)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS option_aggs (
        ticker     VARCHAR NOT NULL,
        session    DATE NOT NULL,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
        vwap DOUBLE, n_trades BIGINT,
        fetched_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (ticker, session)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS option_quotes (
        ticker     VARCHAR NOT NULL,
        session    DATE NOT NULL,
        has_quote  BOOLEAN NOT NULL,       -- false = fetched, no quote existed
        bid DOUBLE, ask DOUBLE, bid_size DOUBLE, ask_size DOUBLE,
        quote_ts   TIMESTAMPTZ,            -- SIP timestamp of the NBBO used
        snapshot_ts TIMESTAMPTZ,           -- the cutoff it was sampled at
        fetched_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (ticker, session)
    )
    """,
)

TABLES: tuple[str, ...] = ("equity_bars", "option_contracts", "option_aggs", "option_quotes")

#: (table, primary-key columns) for upserts
PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "equity_bars": ("symbol", "timespan", "adjusted", "ts"),
    "option_contracts": ("underlying", "as_of", "ticker"),
    "option_aggs": ("ticker", "session"),
    "option_quotes": ("ticker", "session"),
}

Interval = tuple[date, date]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping or day-adjacent closed date intervals."""
    out: list[list[date]] = []
    for s, e in sorted(intervals):
        if e < s:
            continue
        if out and s <= out[-1][1] + timedelta(days=1):
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def subtract_intervals(start: date, end: date, covered: Iterable[Interval]) -> list[Interval]:
    """Parts of ``[start, end]`` not inside any covered interval."""
    gaps: list[Interval] = []
    cursor = start
    for s, e in merge_intervals(covered):
        if e < cursor:
            continue
        if s > end:
            break
        if s > cursor:
            gaps.append((cursor, min(end, s - timedelta(days=1))))
        cursor = max(cursor, e + timedelta(days=1))
        if cursor > end:
            break
    if cursor <= end:
        gaps.append((cursor, end))
    return gaps


class MarketDataCache:
    """Thread-safe DuckDB cache with coverage bookkeeping."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = duckdb.connect(str(self.db_path))
        for stmt in DDL:
            self._con.execute(stmt)

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> MarketDataCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- low level -----------------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[duckdb.DuckDBPyConnection]:
        with self._lock:
            self._con.execute("BEGIN TRANSACTION")
            try:
                yield self._con
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
            self._con.execute("COMMIT")

    def query(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        with self._lock:
            return self._con.execute(sql, list(params or [])).df()

    # -- coverage -----------------------------------------------------------
    def covered(self, dataset: str, key: str) -> list[Interval]:
        rows = self.query("SELECT start_date, end_date FROM coverage WHERE dataset = ? AND key = ? ORDER BY start_date", [dataset, key])
        return [(_d(r.start_date), _d(r.end_date)) for r in rows.itertuples()]

    def missing(self, dataset: str, key: str, start: date, end: date) -> list[Interval]:
        """Sub-ranges of ``[start, end]`` not yet fetched for (dataset, key)."""
        return subtract_intervals(start, end, self.covered(dataset, key))

    def _mark_locked(self, con: duckdb.DuckDBPyConnection, dataset: str, key: str, start: date, end: date) -> None:
        """Record ``[start, end]`` as covered, re-merging that key's intervals."""
        if end < start:
            return
        existing = con.execute("SELECT start_date, end_date FROM coverage WHERE dataset = ? AND key = ?", [dataset, key]).fetchall()
        merged = merge_intervals([(_d(s), _d(e)) for s, e in existing] + [(start, end)])
        con.execute("DELETE FROM coverage WHERE dataset = ? AND key = ?", [dataset, key])
        now = datetime.now(timezone.utc)
        con.executemany(
            "INSERT INTO coverage VALUES (?, ?, ?, ?, ?)", [[dataset, key, s, e, now] for s, e in merged]
        )

    def mark_covered(self, dataset: str, key: str, start: date, end: date) -> None:
        with self.transaction() as con:
            self._mark_locked(con, dataset, key, start, end)

    # -- writes -------------------------------------------------------------
    def upsert(self, table: str, frame: pd.DataFrame, coverage: tuple[str, str, date, date] | None = None) -> int:
        """Insert-or-replace ``frame`` into ``table`` and, in the same transaction,
        mark ``coverage`` (dataset, key, start, end). Returns rows written."""
        if table not in PRIMARY_KEYS:
            raise ValueError(f"unknown table {table!r}")
        n = 0 if frame is None else len(frame)
        with self.transaction() as con:
            if n:
                df = frame.copy()
                df["fetched_at"] = datetime.now(timezone.utc)
                cols = list(df.columns)
                con.register("_incoming", df)
                try:
                    con.execute(f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _incoming")
                finally:
                    con.unregister("_incoming")
            if coverage is not None:
                self._mark_locked(con, *coverage)
        return n

    # -- diagnostics ----------------------------------------------------------
    def duplicate_count(self, table: str) -> int:
        pk = ", ".join(PRIMARY_KEYS[table])
        return int(self.query(f"SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT {pk} FROM {table})) AS d FROM {table}")["d"].iloc[0])

    def cache_stats(self) -> dict[str, Any]:
        """Row counts, per-symbol date coverage and on-disk size."""
        with self._lock:
            self._con.execute("CHECKPOINT")
        stats: dict[str, Any] = {"db_path": str(self.db_path), "rows": {}}
        for t in TABLES:
            stats["rows"][t] = int(self.query(f"SELECT COUNT(*) AS n FROM {t}")["n"].iloc[0])
        stats["equity_coverage"] = self.query(
            """SELECT symbol, timespan, adjusted, MIN(session) AS first, MAX(session) AS last, COUNT(*) AS bars
               FROM equity_bars GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"""
        )
        stats["option_coverage"] = self.query(
            """SELECT c.underlying, COUNT(DISTINCT c.as_of) AS as_of_days, COUNT(DISTINCT c.ticker) AS contracts,
                      MIN(c.as_of) AS first_as_of, MAX(c.as_of) AS last_as_of,
                      COUNT(DISTINCT q.ticker || CAST(q.session AS VARCHAR)) FILTER (WHERE q.has_quote) AS quotes
               FROM option_contracts c LEFT JOIN option_quotes q ON q.ticker = c.ticker AND q.session = c.as_of
               GROUP BY 1 ORDER BY 1"""
        )
        stats["coverage_intervals"] = self.query(
            "SELECT dataset, COUNT(DISTINCT key) AS keys, COUNT(*) AS intervals FROM coverage GROUP BY 1 ORDER BY 1"
        )
        size = sum(p.stat().st_size for p in self.db_path.parent.glob(self.db_path.name + "*") if p.is_file())
        stats["size_bytes"] = size
        stats["size_mb"] = round(size / 1e6, 3)
        return stats


def format_cache_stats(stats: dict[str, Any]) -> str:
    lines = [f"cache: {stats['db_path']}  ({stats['size_mb']} MB on disk)", "rows: " + ", ".join(f"{k}={v}" for k, v in stats["rows"].items())]
    for title, key in (("equity coverage", "equity_coverage"), ("option coverage", "option_coverage"), ("coverage intervals", "coverage_intervals")):
        df = stats[key]
        lines.append(f"{title}:")
        lines.append("  (none)" if df.empty else df.to_string(index=False))
    return "\n".join(lines)


def _d(v: Any) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return pd.Timestamp(v).date()


# Backward-compatible name from the scaffold.
DataCache = MarketDataCache
