"""The monitor store: heartbeats, feed checks, token events, usage, the regime log, alert ledger, brief archive.

SQLite (stdlib, WAL mode) rather than DuckDB on purpose: the main loop WRITES here while the dashboard READS from a
separate process, and SQLite handles one writer + concurrent readers across processes. Everything here is
operational telemetry; nothing in it can reach a brokerage account.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DDL = [
    "CREATE TABLE IF NOT EXISTS heartbeats (kind TEXT, ts TEXT, ok INTEGER, details TEXT)",
    "CREATE TABLE IF NOT EXISTS feed_checks (feed TEXT, ts TEXT, ok INTEGER, latency_ms REAL, error TEXT)",
    "CREATE TABLE IF NOT EXISTS token_events (ts TEXT, ok INTEGER, expires_at TEXT, error TEXT)",
    "CREATE TABLE IF NOT EXISTS usage (kind TEXT, ts TEXT, amount REAL)",
    "CREATE TABLE IF NOT EXISTS regime_log (ts TEXT, label TEXT, confidence REAL, probs TEXT, proxy_close REAL)",
    "CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT, kind TEXT, urgency TEXT, created TEXT, "
    "status TEXT, sent_at TEXT, payload TEXT)",
    "CREATE TABLE IF NOT EXISTS deliveries (ts TEXT, kind TEXT, channel TEXT, ok INTEGER, detail TEXT)",
    "CREATE TABLE IF NOT EXISTS archive (day TEXT, kind TEXT, path TEXT, created TEXT, meta TEXT)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_key ON alerts(key, created)",
    "CREATE INDEX IF NOT EXISTS ix_hb ON heartbeats(kind, ts)",
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime | None) -> str:
    ts = ts or utcnow()
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat()


def parse_ts(s: str | None) -> datetime | None:
    return None if not s else datetime.fromisoformat(s)


class MonitorStore:
    def __init__(self, path: Path | str, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            if not self.path.exists():
                self.con = sqlite3.connect(":memory:", check_same_thread=False)
                for d in DDL:
                    self.con.execute(d)
            else:
                self.con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False, timeout=5)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
            self.con.execute("PRAGMA journal_mode=WAL")
            for d in DDL:
                self.con.execute(d)
            self.con.commit()

    def close(self) -> None:
        self.con.close()

    def _w(self, sql: str, args: Iterable[Any]) -> int:
        if self.read_only:
            raise PermissionError("monitor store opened read-only")
        cur = self.con.execute(sql, list(args))
        self.con.commit()
        return int(cur.lastrowid or 0)

    def frame(self, sql: str, args: Iterable[Any] = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.con, params=list(args))

    # -------------------------------------------------------------- writers (the main loop calls these)
    def heartbeat(self, kind: str, ok: bool = True, details: dict[str, Any] | None = None, ts: datetime | None = None) -> None:
        """kind: premarket | intraday | eod | sync | brief. A completed cycle writes one."""
        self._w("INSERT INTO heartbeats VALUES (?,?,?,?)", [kind, _iso(ts), int(ok), json.dumps(details or {}, default=str)])

    def feed_check(self, feed: str, ok: bool, latency_ms: float | None = None, error: str | None = None, ts: datetime | None = None) -> None:
        self._w("INSERT INTO feed_checks VALUES (?,?,?,?,?)", [feed, _iso(ts), int(ok), latency_ms, error])

    def token_event(self, ok: bool, expires_at: datetime | None = None, error: str | None = None, ts: datetime | None = None) -> None:
        self._w("INSERT INTO token_events VALUES (?,?,?,?)", [_iso(ts), int(ok), _iso(expires_at) if expires_at else None, error])

    def usage(self, kind: str, amount: float, ts: datetime | None = None) -> None:
        """kind: polygon_calls | analyst_usd."""
        self._w("INSERT INTO usage VALUES (?,?,?)", [kind, _iso(ts), float(amount)])

    def regime(self, label: str, confidence: float, probs: dict[str, float], proxy_close: float | None = None, ts: datetime | None = None) -> None:
        self._w("INSERT INTO regime_log VALUES (?,?,?,?,?)", [_iso(ts), label, float(confidence), json.dumps(probs), proxy_close])

    def archive(self, day: str, kind: str, path: Path | str, meta: dict[str, Any] | None = None) -> None:
        self._w("INSERT INTO archive VALUES (?,?,?,?,?)", [day, kind, str(path), _iso(None), json.dumps(meta or {}, default=str)])

    def delivery(self, kind: str, channel: str, ok: bool, detail: str = "", ts: datetime | None = None) -> None:
        self._w("INSERT INTO deliveries VALUES (?,?,?,?,?)", [_iso(ts), kind, channel, int(ok), detail[:2000]])

    # -------------------------------------------------------------- alert ledger
    def alert_add(self, key: str, kind: str, urgency: str, status: str, payload: dict[str, Any], ts: datetime | None = None,
                  sent_at: datetime | None = None) -> int:
        return self._w("INSERT INTO alerts (key, kind, urgency, created, status, sent_at, payload) VALUES (?,?,?,?,?,?,?)",
                       [key, kind, urgency, _iso(ts), status, _iso(sent_at) if sent_at else None, json.dumps(payload, default=str)])

    def alert_mark_sent(self, ids: Iterable[int], ts: datetime | None = None) -> None:
        ids = list(ids)
        if ids:
            self._w(f"UPDATE alerts SET status = 'sent', sent_at = ? WHERE id IN ({','.join('?' for _ in ids)})", [_iso(ts), *ids])

    def alert_last(self, key: str, since: datetime) -> dict[str, Any] | None:
        """Latest alert for ``key`` that was delivered or is waiting in the digest queue."""
        r = self.con.execute("SELECT id, status, created, payload FROM alerts WHERE key = ? AND created >= ? AND status IN ('sent', 'queued') "
                             "ORDER BY created DESC LIMIT 1", [key, _iso(since)]).fetchone()
        return None if r is None else {"id": r[0], "status": r[1], "created": parse_ts(r[2]), "payload": json.loads(r[3])}

    def alerts_queued(self) -> list[dict[str, Any]]:
        rows = self.con.execute("SELECT id, key, kind, urgency, created, payload FROM alerts WHERE status = 'queued' ORDER BY created").fetchall()
        return [{"id": r[0], "key": r[1], "kind": r[2], "urgency": r[3], "created": parse_ts(r[4]), "payload": json.loads(r[5])} for r in rows]

    def alerts_sent_since(self, since: datetime, urgency: str | None = None) -> int:
        q = "SELECT COUNT(*) FROM alerts WHERE status = 'sent' AND sent_at >= ?" + (" AND urgency = ?" if urgency else "")
        return int(self.con.execute(q, [_iso(since)] + ([urgency] if urgency else [])).fetchone()[0])

    def last_digest(self) -> datetime | None:
        r = self.con.execute("SELECT MAX(ts) FROM deliveries WHERE kind = 'digest' AND ok = 1").fetchone()
        return parse_ts(r[0]) if r and r[0] else None

    # -------------------------------------------------------------- readers
    def last_heartbeat(self, kinds: Iterable[str] | None = None, ok_only: bool = True) -> tuple[str, datetime] | None:
        q = "SELECT kind, ts FROM heartbeats WHERE 1=1"
        args: list[Any] = []
        if kinds:
            kinds = list(kinds)
            q += f" AND kind IN ({','.join('?' for _ in kinds)})"
            args += kinds
        if ok_only:
            q += " AND ok = 1"
        r = self.con.execute(q + " ORDER BY ts DESC, rowid DESC LIMIT 1", args).fetchone()
        return None if r is None else (r[0], parse_ts(r[1]))

    def last_feed(self, feed: str) -> dict[str, Any] | None:
        r = self.con.execute("SELECT ts, ok, latency_ms, error FROM feed_checks WHERE feed = ? ORDER BY ts DESC, rowid DESC LIMIT 1", [feed]).fetchone()
        return None if r is None else {"ts": parse_ts(r[0]), "ok": bool(r[1]), "latency_ms": r[2], "error": r[3]}

    def last_token(self) -> dict[str, Any] | None:
        r = self.con.execute("SELECT ts, ok, expires_at, error FROM token_events ORDER BY ts DESC, rowid DESC LIMIT 1").fetchone()
        return None if r is None else {"ts": parse_ts(r[0]), "ok": bool(r[1]), "expires_at": parse_ts(r[2]), "error": r[3]}

    def usage_since(self, kind: str, since: datetime) -> float:
        r = self.con.execute("SELECT COALESCE(SUM(amount), 0) FROM usage WHERE kind = ? AND ts >= ?", [kind, _iso(since)]).fetchone()
        return float(r[0])

    def regime_log(self) -> pd.DataFrame:
        df = self.frame("SELECT * FROM regime_log ORDER BY ts")
        if len(df):
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            df["probs"] = df["probs"].map(json.loads)
        return df

    def archive_index(self, kind: str | None = None) -> pd.DataFrame:
        return self.frame("SELECT * FROM archive" + (" WHERE kind = ?" if kind else "") + " ORDER BY created DESC", [kind] if kind else [])
