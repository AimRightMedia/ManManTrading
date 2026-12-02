"""Read-only data access for the dashboard, the brief, the alerter and the recap.

Everything here READS: the JSON state snapshot, the append-only audit log, the DuckDB stores (opened
``read_only=True``), the SQLite monitor store (``mode=ro``), the structured log file, and -- optionally -- the
GET-only TradeStation client for live positions and quotes. There is no method that writes, and no path to an order.

Reads are cached with short TTLs (keyed by file modification time where possible) so a dashboard refreshing every
minute neither re-parses the audit log nor hammers the broker.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from adesk.backtest import metrics as M
from adesk.monitor.store import MonitorStore
from adesk.state import StateStore, SystemState
from adesk.track.monitor import PositionReview, evaluate_open_positions
from adesk.track.positions import AccountSnapshot, BrokerLeg, EquityHolding, OptionStructure, StructureLeg, parse_positions, reassemble
from adesk.track.recs import RecRecord

TRACKS = ("actual", "recommended", "quant_only")
LOG_LINE = re.compile(r"^(?P<ts>\S+ \S+|\S+) \| (?P<level>\w+)\s* \| (?P<name>[^|]+?) \| (?P<msg>.*)$")


class TTLCache:
    def __init__(self) -> None:
        self._d: dict[Any, tuple[float, Any]] = {}

    def get(self, key: Any, ttl: float, fn: Callable[[], Any]) -> Any:
        now = time.monotonic()
        hit = self._d.get(key)
        if hit is not None and now - hit[0] < ttl:
            return hit[1]
        v = fn()
        self._d[key] = (now, v)
        return v

    def clear(self) -> None:
        self._d.clear()


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


@dataclass
class Notes:
    """Non-fatal read problems, surfaced on the page instead of crashing it."""

    items: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        if msg not in self.items:
            self.items.append(msg)


class DashboardData:
    def __init__(self, config: Any, client: Any | None = None, account_id: str | None = None, cache_ttl: float | None = None,
                 broker_ttl: float | None = None, now: Callable[[], datetime] | None = None) -> None:
        self.config = config
        self.client = client
        self.account_id = account_id
        mon = config.section("monitor") if hasattr(config, "section") else {}
        self.ttl = float(cache_ttl if cache_ttl is not None else mon.get("cache_ttl_seconds", 30))
        self.broker_ttl = float(broker_ttl if broker_ttl is not None else mon.get("broker_cache_ttl_seconds", 30))
        self.cache = TTLCache()
        self.notes = Notes()
        self.now = now or (lambda: datetime.now(timezone.utc))

    # ------------------------------------------------------------------ paths
    def p(self, key: str) -> Path:
        return self.config.path(f"paths.{key}")

    # ------------------------------------------------------------------ state + audit
    def state(self) -> SystemState:
        snap = self.p("state_snapshot")
        return self.cache.get(("state", _mtime(snap)), self.ttl, lambda: StateStore(snap, self.p("history_db")).load() if snap.exists() else SystemState())

    def _audit(self) -> dict[str, list[dict[str, Any]]]:
        path = self.p("audit_log")

        def load() -> dict[str, list[dict[str, Any]]]:
            out: dict[str, list[dict[str, Any]]] = {}
            if not path.exists():
                self.notes.add(f"audit log {path.name} not found")
                return out
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            env = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        out.setdefault(env.get("kind", "?"), []).append(env)
            return out

        return self.cache.get(("audit", _mtime(path)), 3600, load)

    def audit_records(self, kind: str | None = None) -> list[dict[str, Any]]:
        a = self._audit()
        return [r for k, v in a.items() if kind in (None, k) for r in v]

    def slate(self, day: date | None = None) -> dict[str, Any] | None:
        """The latest slate (optionally the latest one for ``day``)."""
        rows = self.audit_records("slate")
        if day is not None:
            rows = [r for r in rows if r["record"].get("as_of") == day.isoformat()]
        return rows[-1]["record"] if rows else None

    def slates(self) -> list[dict[str, Any]]:
        return [r["record"] for r in self.audit_records("slate")]

    def risk_report(self, day: date | None = None) -> dict[str, Any] | None:
        rows = self.audit_records("risk_report")
        if day is not None:
            rows = [r for r in rows if r["record"].get("as_of") == day.isoformat()]
        return rows[-1]["record"] if rows else None

    def rejection_log(self) -> pd.DataFrame:
        """Every drop reason: slate stages (analyst / normalization / conflicts / diversification) + risk rejections."""
        rows = []
        for s in self.slates():
            for d in s.get("dropped", []):
                rows.append({"as_of": s["as_of"], "stage": d.get("stage"), "symbol": d.get("symbol"), "recommendation_id": d.get("recommendation_id"),
                             "reason": d.get("reason")})
        for r in self.audit_records("risk_report"):
            rep = r["record"]
            for d in rep.get("rejected", []):
                rows.append({"as_of": rep["as_of"], "stage": "risk", "symbol": d["symbol"], "recommendation_id": d["recommendation_id"], "reason": d["reason"]})
        return pd.DataFrame(rows, columns=["as_of", "stage", "symbol", "recommendation_id", "reason"])

    # ------------------------------------------------------------------ DuckDB (read-only)
    def _duck(self, path: Path, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        if not path.exists():
            self.notes.add(f"{path.name} not found")
            return pd.DataFrame()
        try:
            con = duckdb.connect(str(path), read_only=True)
        except duckdb.Error as exc:                    # the writer holds the lock right now
            self.notes.add(f"{path.name} busy ({type(exc).__name__}); showing cached data")
            return pd.DataFrame()
        try:
            return con.execute(sql, params or []).df()
        except duckdb.Error as exc:
            self.notes.add(f"{path.name}: {exc}")
            return pd.DataFrame()
        finally:
            con.close()

    def track(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        path = self.p("track_db")
        return self.cache.get(("track", sql, tuple(params or []), _mtime(path)), self.ttl, lambda: self._duck(path, sql, params))

    def curves(self) -> pd.DataFrame:
        """date x track equity (actual, recommended, quant_only)."""
        df = self.track("SELECT track, d, equity, realized, unrealized, open_positions FROM track_equity ORDER BY d")
        if df.empty:
            return pd.DataFrame(columns=list(TRACKS))
        return df.pivot(index="d", columns="track", values="equity").reindex(columns=[t for t in TRACKS if t in set(df["track"])])

    def track_trades(self, track: str | None = None) -> pd.DataFrame:
        return self.track("SELECT * FROM track_trades" + (" WHERE track = ?" if track else ""), [track] if track else None)

    def track_metrics(self) -> pd.DataFrame:
        df = self.track("SELECT track, d, equity, realized, unrealized, open_positions FROM track_equity ORDER BY d")
        trades = self.track_trades()
        rows = {}
        for k, g in df.groupby("track") if len(df) else []:
            g = g.set_index("d")
            start = float(g["equity"].iloc[0] - g["realized"].iloc[0] - g["unrealized"].iloc[0])
            t = trades[(trades["track"] == k) & trades["exit_date"].notna()] if len(trades) else pd.DataFrame(columns=["pnl"])
            perf = M.performance(g.assign(n_equity=g["open_positions"]), t, start)
            perf["open_trades"] = int(((trades["track"] == k) & trades["exit_date"].isna()).sum()) if len(trades) else 0
            rows[k] = perf
        cols = ["total_return", "cagr", "sharpe", "sortino", "max_drawdown", "trades", "open_trades", "win_rate", "avg_win", "avg_loss", "profit_factor", "costs"]
        return pd.DataFrame(rows).T.reindex(columns=cols) if rows else pd.DataFrame(columns=cols)

    def trackset(self) -> Any:
        """The persisted tracks as a :class:`adesk.track.tracks.TrackSet` (so the tracking layer's own analysis runs on them)."""
        from adesk.track.tracks import TrackSet, TrackTrade

        df = self.track("SELECT track, d, equity, realized, unrealized, open_positions FROM track_equity ORDER BY d")
        if df.empty:
            return None
        curves, start = {}, None
        for k, g in df.groupby("track"):
            g = g.set_index("d")
            curves[k] = g.assign(n_equity=g["open_positions"], n_options=0)
            start = float(g["equity"].iloc[0] - g["realized"].iloc[0] - g["unrealized"].iloc[0])
        tr = self.track_trades()
        names = set(TrackTrade.__dataclass_fields__) - {"marks"}
        trades: dict[str, list[Any]] = {k: [] for k in curves}
        for r in tr.to_dict("records") if len(tr) else []:
            kw = {k: (None if isinstance(v, float) and math.isnan(v) and k in ("exit_date", "exit_price", "recommendation_id") else v)
                  for k, v in r.items() if k in names}
            for k in ("entry_date", "exit_date"):
                if kw.get(k) is not None and hasattr(kw[k], "date") and not isinstance(kw[k], date):
                    kw[k] = kw[k].date()
                elif isinstance(kw.get(k), pd.Timestamp):
                    kw[k] = kw[k].date()
            if kw.get("exit_date") is not None and pd.isna(kw["exit_date"]):
                kw["exit_date"] = None
            trades.setdefault(r["track"], []).append(TrackTrade(**kw))
        return TrackSet(curves, trades, start)

    def rec_history(self) -> list[RecRecord]:
        df = self.track("SELECT * FROM rec_ledger ORDER BY as_of")
        return [RecRecord.from_row(r) for r in df.to_dict("records")] if len(df) else []

    def matches(self) -> dict[str, str]:
        df = self.track("SELECT holding_key, recommendation_id FROM rec_status WHERE status = 'taken'")
        return dict(zip(df["holding_key"], df["recommendation_id"])) if len(df) else {}

    def deviations(self, day: date | None = None) -> pd.DataFrame:
        df = self.track("SELECT * FROM matches ORDER BY matched_at")
        if df.empty:
            return df
        df = df.drop_duplicates(["holding_key", "recommendation_id"], keep="last")
        if day is not None:
            df = df[pd.to_datetime(df["matched_at"]).dt.date == day]
        dev = pd.json_normalize(df["deviation"].map(lambda x: json.loads(x) if isinstance(x, str) else x)).set_index(df.index)
        return pd.concat([df[["holding_key", "recommendation_id", "confidence", "matched_at"]], dev], axis=1)

    def balances(self) -> pd.DataFrame:
        return self.track("SELECT ts, equity, buying_power, cash FROM balances ORDER BY ts")

    # ------------------------------------------------------------------ positions
    def snapshot(self, live: bool = False) -> AccountSnapshot | None:
        """Live from the broker (GET only, cached ``broker_ttl``) or the last persisted sync."""
        if live and self.client is not None and self.account_id:
            return self.cache.get(("live_snapshot",), self.broker_ttl, self._live_snapshot)
        return self._stored_snapshot()

    def _live_snapshot(self) -> AccountSnapshot:
        bal = self.client.get_balances(self.account_id)
        eq, legs, bad = parse_positions(self.client.get_positions(self.account_id))
        cash = float(bal.get("CashBalance", "nan"))
        return AccountSnapshot(self.now(), self.account_id, float(bal.get("Equity", "nan")), float(bal.get("BuyingPower", "nan")), cash, eq,
                               reassemble(legs, eq, cash), legs, bad)

    def _stored_snapshot(self) -> AccountSnapshot | None:
        b = self.track("SELECT * FROM balances ORDER BY ts DESC LIMIT 1")
        if b.empty:
            return None
        b = b.iloc[0]
        rows = self.track("SELECT * FROM position_snapshots WHERE snapshot_id = ?", [b["snapshot_id"]])
        eqs, sts, legs = [], [], []
        for r in rows.to_dict("records"):
            opened = None
            if r["kind"] == "equity":
                eqs.append(EquityHolding(r["symbol"], int(r["quantity"]), float(r["entry_price"]), float(r["mark"]), float(r["market_value"]),
                                         float(r["unrealized_pnl"]), opened))
                continue
            ls = json.loads(r["legs"]) if isinstance(r["legs"], str) else r["legs"]
            flags = json.loads(r["flags"]) if isinstance(r["flags"], str) else r["flags"]
            sl = [StructureLeg(l["symbol"], l["right"], float(l["strike"]), date.fromisoformat(str(l["expiration"])[:10]), int(l["ratio"]),
                               float(l["avg_price"]), float(l["mark"])) for l in ls]
            shape = "condor" if r["structure"] == "iron_condor" else ("single" if len(sl) == 1 else "vertical")
            if r["structure"] in ("diagonal", "calendar"):
                shape = "diagonal"
            sts.append(OptionStructure(r["symbol"], r["structure"], shape, int(r["quantity"]), sl, list(flags or []), opened))
            legs += [BrokerLeg(l.symbol, r["symbol"], l.expiration, l.right, l.strike, l.ratio * int(r["quantity"]), l.avg_price, l.mark) for l in sl]
        first = self.track("SELECT holding_key, min(ts) AS first_seen FROM position_snapshots GROUP BY holding_key")
        seen = dict(zip(first["holding_key"], pd.to_datetime(first["first_seen"], utc=True))) if len(first) else {}
        for h in [*eqs, *sts]:
            if h.key in seen:
                h.opened_at = seen[h.key].to_pydatetime()
        ts = pd.Timestamp(b["ts"]).to_pydatetime()
        return AccountSnapshot(ts, str(b.get("account", "")), float(b["equity"]), float(b["buying_power"]), float(b["cash"]), eqs, sts, legs)

    def spot(self, symbol: str) -> float | None:
        """Underlying price: live quote (cached) if a client is attached, else the last synced equity mark if held."""
        if self.client is not None:
            def q() -> float | None:
                try:
                    v = (self.client.get_quotes([symbol]).get(symbol) or {}).get("last")
                    return float(v) if v is not None and math.isfinite(float(v)) else None
                except Exception as exc:                # a dead feed must not take the page down
                    self.notes.add(f"quote {symbol}: {type(exc).__name__}")
                    return None
            v = self.cache.get(("spot", symbol), self.broker_ttl, q)
            if v is not None:
                return v
        snap = self._stored_snapshot()
        held = next((e.last for e in (snap.equities if snap else []) if e.symbol == symbol), None)
        if held is not None:
            return held
        return self._spot_from_regime_log(symbol)

    def _spot_from_regime_log(self, symbol: str) -> float | None:
        proxy = self.config.get("regime.proxy", "SPY") if hasattr(self.config, "get") else "SPY"
        if symbol != proxy:
            return None
        rl = self.regime_log()
        return float(rl["proxy_close"].dropna().iloc[-1]) if len(rl) and rl["proxy_close"].notna().any() else None

    def reviews(self, live: bool = False, as_of: date | None = None) -> list[PositionReview]:
        snap = self.snapshot(live)
        if snap is None:
            return []
        return evaluate_open_positions(snap, self.rec_history(), as_of or self.now().date(), spot_fn=self.spot, matches=self.matches())

    @staticmethod
    def net_greeks(reviews: list[PositionReview]) -> dict[str, float]:
        tot = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        missing = 0
        for r in reviews:
            if not r.greeks:
                missing += 1
            for k in tot:
                tot[k] += float(r.greeks.get(k, 0.0))
        tot["positions_without_greeks"] = missing
        return tot

    # ------------------------------------------------------------------ monitor store, regime, logs
    def monitor(self) -> MonitorStore:
        return MonitorStore(self.p("monitor_db"), read_only=True)

    def regime_log(self) -> pd.DataFrame:
        path = self.p("monitor_db")

        def load() -> pd.DataFrame:
            m = self.monitor()
            try:
                return m.regime_log()
            finally:
                m.close()

        return self.cache.get(("regime_log", _mtime(path), _mtime(path.with_name(path.name + "-wal"))), self.ttl, load)

    def regime_model(self) -> Any | None:
        from adesk.regime.engine import RegimeModelStore

        proxy = self.config.get("regime.proxy", "SPY")
        try:
            return self.cache.get(("model", proxy), 600, lambda: RegimeModelStore(self.p("model_dir") / "regime").load_latest(proxy))
        except Exception as exc:
            self.notes.add(f"regime model: {type(exc).__name__}: {exc}")
            return None

    def regime_summary(self) -> dict[str, Any]:
        """Current label/probs/confidence, run length vs historical average, transition matrix (if a model is stored)."""
        st = self.state().last_regime or {}
        rl = self.regime_log()
        out: dict[str, Any] = {"label": st.get("label"), "confidence": st.get("confidence"), "probabilities": st.get("probabilities") or {},
                               "as_of": st.get("as_of")}
        if not out["label"] and len(rl):
            last = rl.iloc[-1]
            out.update(label=last["label"], confidence=float(last["confidence"]), probabilities=last["probs"], as_of=str(last["ts"]))
        if len(rl):
            days = rl.assign(d=rl["ts"].dt.date).groupby("d").last()
            labels = days["label"]
            run = 0
            for v in reversed(labels.tolist()):
                if v != labels.iloc[-1]:
                    break
                run += 1
            runs = (labels != labels.shift()).cumsum()
            durations = labels.groupby(runs).agg(["first", "size"])
            completed = durations.iloc[:-1]
            avg = completed[completed["first"] == labels.iloc[-1]]["size"].mean() if len(completed) else math.nan
            prev = labels.iloc[-2] if len(labels) > 1 else None
            out.update(run_days=run, avg_run_days=float(avg) if avg == avg else None, previous_label=prev, changed_today=prev is not None and prev != labels.iloc[-1])
        m = self.regime_model()
        if m is not None:
            try:
                labels_m = list(m.labels) if hasattr(m, "labels") else None
                tm = np.asarray(m.transmat)
                out["transmat"] = pd.DataFrame(tm, index=labels_m, columns=labels_m) if labels_m and len(labels_m) == len(tm) else pd.DataFrame(tm)
                exp = m.expected_duration()
                out["expected_duration_bars"] = dict(exp) if hasattr(exp, "items") else exp
            except Exception as exc:
                self.notes.add(f"regime model diagnostics: {exc}")
        return out

    def log_tail(self, n: int = 200, min_level: str = "INFO") -> pd.DataFrame:
        path = self.p("logs_dir") / (self.config.get("logging.file_name", "adesk.log") if hasattr(self.config, "get") else "adesk.log")
        order = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}

        def load() -> pd.DataFrame:
            if not path.exists():
                return pd.DataFrame(columns=["ts", "level", "name", "message"])
            with open(path, encoding="utf-8", errors="replace") as fh:
                lines = deque(fh, maxlen=n * 4)
            rows = []
            for ln in lines:
                m = LOG_LINE.match(ln.rstrip("\n"))
                if m and order.get(m["level"], 0) >= order.get(min_level, 20):
                    rows.append({"ts": m["ts"], "level": m["level"], "name": m["name"].strip(), "message": m["msg"]})
            return pd.DataFrame(rows[-n:], columns=["ts", "level", "name", "message"])

        return self.cache.get(("logs", n, min_level, _mtime(path)), self.ttl, load)

    # ------------------------------------------------------------------ analyst
    def analyst_report(self) -> dict[str, Any] | None:
        from adesk.analyst.attribution import AttributionStore

        path = self.p("analyst_attribution_db")
        if not path.exists():
            return None
        try:
            s = AttributionStore.__new__(AttributionStore)
            s.con = duckdb.connect(str(path), read_only=True)
        except duckdb.Error as exc:
            self.notes.add(f"analyst attribution busy: {exc}")
            return None
        try:
            return s.analyst_report()
        except duckdb.Error as exc:
            self.notes.add(f"analyst attribution: {exc}")
            return None
        finally:
            s.con.close()

    def analyst_spend_today(self) -> float:
        start = datetime.combine(self.now().date(), datetime.min.time(), tzinfo=timezone.utc)
        m = self.monitor()
        try:
            return m.usage_since("analyst_usd", start)
        finally:
            m.close()
