"""DuckDB store for the tracking layer -- the LONG-TERM record of fills and positions.

The broker's historical-orders endpoint only reaches back ~90 days, so every sync persists everything it sees here.
Nothing in this store is ever sent anywhere; it is local SQL.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

DDL = [
    """CREATE TABLE IF NOT EXISTS sync_runs (
        run_id VARCHAR, kind VARCHAR, ts TIMESTAMPTZ, account VARCHAR, details JSON)""",
    """CREATE TABLE IF NOT EXISTS balances (
        snapshot_id VARCHAR, ts TIMESTAMPTZ, account VARCHAR, equity DOUBLE, buying_power DOUBLE, cash DOUBLE, raw JSON)""",
    """CREATE TABLE IF NOT EXISTS position_snapshots (
        snapshot_id VARCHAR, ts TIMESTAMPTZ, account VARCHAR, holding_key VARCHAR, kind VARCHAR, symbol VARCHAR, structure VARCHAR,
        quantity INTEGER, entry_price DOUBLE, mark DOUBLE, market_value DOUBLE, unrealized_pnl DOUBLE, min_dte INTEGER,
        legs JSON, flags JSON)""",
    """CREATE TABLE IF NOT EXISTS fills (
        order_id VARCHAR, leg_index INTEGER, account VARCHAR, filled_at TIMESTAMPTZ, symbol VARCHAR, underlying VARCHAR,
        asset_type VARCHAR, opt_right VARCHAR, strike DOUBLE, expiration DATE, side INTEGER, open_close VARCHAR, quantity INTEGER,
        price DOUBLE, commission DOUBLE, order_type VARCHAR, status VARCHAR, order_net_price DOUBLE, first_seen_at TIMESTAMPTZ, raw JSON,
        PRIMARY KEY (order_id, leg_index))""",
    """CREATE TABLE IF NOT EXISTS position_events (
        ts TIMESTAMPTZ, snapshot_id VARCHAR, event VARCHAR, holding_key VARCHAR, symbol VARCHAR, structure VARCHAR,
        prev_qty INTEGER, new_qty INTEGER, recommendation_id VARCHAR, detail VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS rec_ledger (
        recommendation_id VARCHAR PRIMARY KEY, as_of DATE, symbol VARCHAR, kind VARCHAR, sleeve VARCHAR, strategy VARCHAR,
        structure VARCHAR, direction INTEGER, status VARCHAR, conviction DOUBLE, quant_conviction DOUBLE, analyst_status VARCHAR,
        analyst_multiplier DOUBLE, sized_quantity INTEGER, quant_sized_quantity INTEGER, entry_price DOUBLE, stop DOUBLE, target DOUBLE,
        horizon_days INTEGER, regime VARCHAR, legs JSON, exit_plan JSON, payload JSON)""",
    """CREATE TABLE IF NOT EXISTS matches (
        holding_key VARCHAR, recommendation_id VARCHAR, matched_at TIMESTAMPTZ, confidence DOUBLE, components JSON, deviation JSON)""",
    """CREATE TABLE IF NOT EXISTS rec_status (
        recommendation_id VARCHAR PRIMARY KEY, status VARCHAR, holding_key VARCHAR, updated_at TIMESTAMPTZ)""",
    """CREATE TABLE IF NOT EXISTS track_equity (
        track VARCHAR, d DATE, equity DOUBLE, realized DOUBLE, unrealized DOUBLE, open_positions INTEGER)""",
    """CREATE TABLE IF NOT EXISTS track_trades (
        track VARCHAR, trade_id VARCHAR, recommendation_id VARCHAR, symbol VARCHAR, kind VARCHAR, sleeve VARCHAR, strategy VARCHAR,
        structure VARCHAR, regime VARCHAR, conviction DOUBLE, quant_conviction DOUBLE, manual BOOLEAN, shadow BOOLEAN, quantity INTEGER,
        entry_date DATE, entry_price DOUBLE, modeled_entry_price DOUBLE, exit_date DATE, exit_price DOUBLE, exit_reason VARCHAR,
        pnl DOUBLE, costs DOUBLE, risk DOUBLE, slippage DOUBLE, assumed_slippage DOUBLE)""",
]


def _j(x: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, (date, datetime)):
            return o.isoformat()
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "__dict__"):
            return o.__dict__
        return str(o)

    return json.dumps(x, default=default, sort_keys=True)


class TrackStore:
    def __init__(self, path: Path | str = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(self.path)
        for d in DDL:
            self.con.execute(d)

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> TrackStore:
        return self

    def __exit__(self, *a: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ generic
    def insert(self, table: str, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        cols = list(rows[0])
        vals = [[(_j(r[c]) if isinstance(r[c], (dict, list)) else r[c]) for c in cols] for r in rows]
        self.con.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", vals)
        return len(rows)

    def frame(self, sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
        return self.con.execute(sql, list(params)).df()

    def log_run(self, run_id: str, kind: str, account: str, details: dict[str, Any]) -> None:
        self.insert("sync_runs", [{"run_id": run_id, "kind": kind, "ts": datetime.now(timezone.utc), "account": account, "details": details}])

    # ------------------------------------------------------------------ fills
    def upsert_fills(self, rows: list[dict[str, Any]]) -> int:
        """Insert fills not seen before; returns how many were new. Existing fills are never rewritten."""
        new = 0
        for r in rows:
            hit = self.con.execute("SELECT 1 FROM fills WHERE order_id = ? AND leg_index = ?", [r["order_id"], r["leg_index"]]).fetchone()
            if hit is None:
                new += self.insert("fills", [r])
        return new

    def fills(self, since: date | None = None) -> pd.DataFrame:
        if since is None:
            return self.frame("SELECT * FROM fills ORDER BY filled_at, order_id, leg_index")
        return self.frame("SELECT * FROM fills WHERE filled_at >= ? ORDER BY filled_at, order_id, leg_index", [since])

    def last_run(self, kind: str) -> datetime | None:
        r = self.con.execute("SELECT max(ts) FROM sync_runs WHERE kind = ?", [kind]).fetchone()
        return None if r is None or r[0] is None else pd.Timestamp(r[0]).to_pydatetime()

    # ------------------------------------------------------------------ snapshots
    def last_snapshot(self, account: str) -> pd.DataFrame:
        sid = self.con.execute("SELECT snapshot_id FROM balances WHERE account = ? ORDER BY ts DESC LIMIT 1", [account]).fetchone()
        if sid is None:
            return pd.DataFrame()
        return self.frame("SELECT * FROM position_snapshots WHERE snapshot_id = ?", [sid[0]])

    # ------------------------------------------------------------------ recommendation ledger
    def upsert_recommendations(self, rows: list[dict[str, Any]]) -> int:
        n = 0
        for r in rows:
            self.con.execute("DELETE FROM rec_ledger WHERE recommendation_id = ?", [r["recommendation_id"]])
            n += self.insert("rec_ledger", [r])
        return n

    def set_rec_status(self, rec_id: str, status: str, holding_key: str | None = None) -> None:
        self.con.execute("DELETE FROM rec_status WHERE recommendation_id = ?", [rec_id])
        self.insert("rec_status", [{"recommendation_id": rec_id, "status": status, "holding_key": holding_key, "updated_at": datetime.now(timezone.utc)}])

    def replace_track(self, track: str, equity: pd.DataFrame, trades: pd.DataFrame) -> None:
        self.con.execute("DELETE FROM track_equity WHERE track = ?", [track])
        self.con.execute("DELETE FROM track_trades WHERE track = ?", [track])
        if len(equity):
            e = equity.reset_index().rename(columns={"index": "d"})
            e["track"] = track
            self.insert("track_equity", e[["track", "d", "equity", "realized", "unrealized", "open_positions"]].to_dict("records"))
        if len(trades):
            cols = [r[0] for r in self.con.execute("DESCRIBE track_trades").fetchall()]
            t = trades.copy()
            t["track"] = track
            for c in cols:
                if c not in t:
                    t[c] = None
            t = t[cols].astype(object).where(pd.notna(t[cols]), None)
            self.insert("track_trades", t.to_dict("records"))
