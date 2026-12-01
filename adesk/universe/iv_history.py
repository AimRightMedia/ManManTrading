"""Per-underlying implied-volatility history (30-day constant-maturity ATM IV).

IV rank / percentile need a daily IV series per symbol. It is built from
chains (via a :class:`~adesk.data.provider.DataProvider`), enriched with the
in-house Greeks engine, and persisted in the market-data DuckDB file
(``iv_history`` table) so each (symbol, session) is computed once.

Point-in-time: the value for session d uses only the chain as of d. The
live provider can only produce today's value, so the history accumulates
from the live loop, and historical days come from the Polygon provider
(``backfill`` warms the needed chains).
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import duckdb
import pandas as pd

from adesk.data import calendar as mcal
from adesk.greeks.chain import atm_iv, constant_maturity_iv, enrich_chain
from adesk.logging_setup import get_logger

log = get_logger(__name__)

DDL = """
CREATE TABLE IF NOT EXISTS iv_history (
    symbol VARCHAR NOT NULL, session DATE NOT NULL, iv30 DOUBLE, source VARCHAR,
    computed_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (symbol, session)
)"""


@runtime_checkable
class IVSource(Protocol):
    def iv_series(self, symbol: str, end: date, lookback_days: int = 400) -> pd.Series:
        """30d ATM IV indexed by session close timestamps, dated <= ``end``."""
        ...


class IVHistoryStore:
    def __init__(self, db_path: Path | str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(db_path))
        self.con.execute(DDL)

    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        return self.con.execute(
            "SELECT session, iv30 FROM iv_history WHERE symbol = ? AND session BETWEEN ? AND ? ORDER BY session", [symbol, start, end]
        ).df()

    def record(self, symbol: str, session: date, iv30: float, source: str) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO iv_history VALUES (?, ?, ?, ?, ?)",
            [symbol, session, None if not math.isfinite(iv30) else iv30, source, datetime.now(timezone.utc)],
        )

    def close(self) -> None:
        self.con.close()


class ChainIVSource:
    """Computes missing days from provider chains; serves everything from the store."""

    def __init__(self, provider: Any, store: IVHistoryStore, rate: Any, dividend_yields: Any,
                 target_days: int = 30, max_dte: int = 75, compute_missing: bool = True) -> None:
        self.provider, self.store, self.rate, self.divs = provider, store, rate, dividend_yields
        self.target_days, self.max_dte, self.compute_missing = target_days, max_dte, compute_missing

    def iv30(self, symbol: str, session: date) -> float:
        exps = [e for e in self.provider.expirations(symbol, session, max_dte=self.max_dte) if (e - session).days >= 7]
        exps = sorted(exps, key=lambda e: abs((e - session).days - self.target_days))[:2]
        if not exps:
            return math.nan
        spot = self.provider.spot(symbol, session)
        chain = pd.concat([self.provider.chain(symbol, e, session) for e in exps], ignore_index=True)
        chain["as_of"] = session
        val = mcal.snapshot_time(session) if session < datetime.now(mcal.MARKET_TZ).date() else None
        e = enrich_chain(chain, spot, self.rate, self.divs.q(symbol), valuation_time=val)
        return constant_maturity_iv(atm_iv(e), self.target_days)

    def iv_series(self, symbol: str, end: date, lookback_days: int = 400) -> pd.Series:
        start = end - timedelta(days=lookback_days)
        have = self.store.get(symbol, start, end)
        if self.compute_missing:
            done = set(pd.to_datetime(have["session"]).dt.date)
            for d in mcal.trading_days(start, end):
                if d not in done:
                    try:
                        v = self.iv30(symbol, d)
                    except Exception as exc:
                        log.debug("iv30 failed", extra={"ctx": {"symbol": symbol, "session": d, "error": exc}})
                        v = math.nan
                    self.store.record(symbol, d, v, getattr(self.provider, "name", "provider"))
            have = self.store.get(symbol, start, end)
        idx = pd.DatetimeIndex([mcal.session_close(pd.Timestamp(s).date()) for s in have["session"]])
        return pd.Series(have["iv30"].to_numpy(dtype=float), index=idx, name=symbol)
