"""The run cycle: one place where every component is wired together. It never ends with an order.

``Pipeline.run_cycle(mode)``

* ``premarket``: probe feeds + token -> sync fills & positions -> update regime -> EVALUATE OPEN POSITIONS (management
  first) -> breakers -> universe + screen -> equity & options recommendations (per symbol, guarded) -> analyst
  (veto/downgrade only) -> rank -> risk-approve -> record in the ledger -> brief -> alerts.
* ``intraday``: sync positions -> mark + exit conditions -> alerts.
* ``postclose``: sync fills & positions -> three performance tracks -> recap -> alerts.

Rules the code enforces:

* One failed request never kills the process: every cycle and every per-symbol step is isolated; transient network
  errors are retried with backoff (:func:`retry`).
* Never recommend from stale data: stale/missing bars, quotes or chains, or a feed that is down, SUPPRESS new
  recommendations (for that name, or for the whole cycle) and raise an alert -- while management of open positions
  still runs, because evaluating existing risk on slightly stale data is safer than not evaluating it.
* One structured decision line per symbol per cycle (regime, conviction, sleeve, action, reason), to the log and to
  ``paths.decision_log``.
* Every cycle writes a heartbeat (ok or failed) so the silent-system alarm can tell a quiet day from a dead loop.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

from adesk.audit import AuditLog
from adesk.data import calendar as mcal
from adesk.logging_setup import get_logger
from adesk.schemas import Recommendation  # noqa: F401  (kept for the legacy run_once signature)

log = get_logger(__name__)
dlog = get_logger("adesk.decisions")

MODES = ("premarket", "intraday", "postclose")


# ====================================================================================== resilience helpers
class FeedDown(RuntimeError):
    """A data feed is unavailable (after retries) or out of quota."""


class StaleData(RuntimeError):
    """Data exists but is too old / incomplete to recommend from."""


def is_transient(exc: BaseException) -> bool:
    from adesk.data.polygon import PolygonAPIError, PolygonRateLimitError
    from adesk.data.tradestation import TradeStationAPIError, TradeStationError, TradeStationRateLimitError

    if isinstance(exc, PolygonRateLimitError):
        return False                                  # quota exhausted: retrying makes it worse
    if isinstance(exc, (TradeStationAPIError, PolygonAPIError)):
        return getattr(exc, "status", 0) >= 500 or getattr(exc, "status", 0) == 429
    if isinstance(exc, TradeStationRateLimitError):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import requests

        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            return True
    except ImportError:  # pragma: no cover
        pass
    return isinstance(exc, TradeStationError) and "failed after" in str(exc)


def retry(fn: Callable[[], Any], attempts: int = 3, backoff: float = 2.0, sleep: Callable[[float], None] = time.sleep, what: str = "") -> Any:
    """Call ``fn``; retry transient failures with exponential backoff. Non-transient errors raise immediately."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if not is_transient(exc) or i == attempts - 1:
                raise
            delay = backoff * (2 ** i)
            log.warning("transient error, retrying", extra={"ctx": {"what": what, "attempt": i + 1, "delay_s": delay, "error": f"{type(exc).__name__}: {exc}"}})
            sleep(delay)
    raise AssertionError("unreachable")


class RetryingProvider:
    """Wraps any data provider so EVERY consumer (screener, engines, slate) gets retry-with-backoff on transient errors."""

    METHODS = ("bars", "spot", "quote", "expirations", "chain")

    def __init__(self, inner: Any, attempts: int = 3, backoff: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> None:
        self.inner, self.attempts, self.backoff, self.sleep = inner, attempts, backoff, sleep
        self.name = getattr(inner, "name", "provider")

    def __getattr__(self, item: str) -> Any:
        attr = getattr(self.inner, item)
        if item not in self.METHODS:
            return attr
        return lambda *a, **k: retry(lambda: attr(*a, **k), self.attempts, self.backoff, self.sleep, f"{item}{a[:1]}")


@dataclass(frozen=True)
class LoopConfig:
    quote_max_age_seconds: int = 900              # during the session
    closed_quote_tolerance_minutes: int = 30      # outside the session a quote must be from the last session's close (minus this)
    max_bar_lag_sessions: int = 1                 # the latest daily bar must be from the last completed session (or today)
    min_chain_rows: int = 8
    min_chain_two_sided_pct: float = 50.0
    retry_attempts: int = 3
    retry_backoff_seconds: float = 2.0
    bars_lookback_days: int = 800
    regime_lookback_days: int = 2200
    max_option_candidates: int = 10
    track_start: str | None = None                # first date of the performance tracks (default: first recommendation)

    @classmethod
    def from_config(cls, config: Any) -> LoopConfig:
        s = config.section("loop") if hasattr(config, "section") else {}
        return cls(**{k: v for k, v in s.items() if k in cls.__dataclass_fields__})


class DataGuard:
    """Freshness / completeness checks. Each returns ``None`` (ok) or a reason string."""

    def __init__(self, cfg: LoopConfig, now: Callable[[], datetime]) -> None:
        self.cfg, self.now = cfg, now

    def _market_open(self) -> bool:
        n = self.now()
        d = n.astimezone(mcal.MARKET_TZ).date()
        return mcal.is_trading_day(d) and mcal.session_open(d) <= n <= mcal.session_close(d)

    def _last_session(self) -> date:
        n = self.now()
        d = n.astimezone(mcal.MARKET_TZ).date()
        if mcal.is_trading_day(d) and n >= mcal.session_close(d):
            return d
        return mcal.previous_trading_day(d)

    def bars(self, bars: pd.DataFrame, symbol: str) -> str | None:
        if bars is None or bars.empty:
            return f"{symbol}: no bars"
        last = bars.index[-1].date()
        need = self._last_session()
        for _ in range(self.cfg.max_bar_lag_sessions - 1):
            need = mcal.previous_trading_day(need)
        if last < need:
            return f"{symbol}: latest bar {last} is older than the last completed session {self._last_session()}"
        return None

    def quote(self, q: dict[str, Any] | None, symbol: str) -> str | None:
        if not q:
            return f"{symbol}: no quote"
        if not (q.get("bid", 0) > 0 and q.get("ask", 0) >= q.get("bid", 0)):
            return f"{symbol}: no two-sided quote"
        ts = q.get("ts")
        if ts is None:
            return None                               # the provider does not timestamp quotes (point-in-time snapshot)
        ts = pd.Timestamp(ts).to_pydatetime()
        n = self.now()
        if self._market_open():
            age = (n - ts).total_seconds()
            if age > self.cfg.quote_max_age_seconds:
                return f"{symbol}: quote is {age / 60:.0f} min old (max {self.cfg.quote_max_age_seconds / 60:.0f})"
        else:
            close = mcal.session_close(self._last_session())
            if ts < close - timedelta(minutes=self.cfg.closed_quote_tolerance_minutes):
                return f"{symbol}: quote {ts:%Y-%m-%d %H:%M} UTC predates the last session's close"
        return None

    def chain(self, chain: pd.DataFrame | None, symbol: str) -> str | None:
        if chain is None or chain.empty:
            return f"{symbol}: option chain missing"
        need = {"right", "strike", "expiration", "bid", "ask"}
        if not need <= set(chain.columns):
            return f"{symbol}: malformed chain (missing columns {sorted(need - set(chain.columns))})"
        if len(chain) < self.cfg.min_chain_rows or set(chain["right"].dropna()) != {"call", "put"}:
            return f"{symbol}: incomplete chain ({len(chain)} rows, rights {sorted(set(chain['right'].dropna()))})"
        two = ((chain["bid"] > 0) & (chain["ask"] >= chain["bid"])).mean() * 100
        if two < self.cfg.min_chain_two_sided_pct:
            return f"{symbol}: only {two:.0f}% of the chain is two-sided"
        if "underlying_price" in chain and not chain["underlying_price"].notna().any():
            return f"{symbol}: chain has no underlying price"
        return None


# ====================================================================================== the cycle report
@dataclass
class CycleReport:
    mode: str
    cycle_id: str
    as_of: date
    started: datetime
    finished: datetime | None = None
    ok: bool = True
    error: str | None = None
    new_entries_allowed: bool = False
    suppressed: list[str] = field(default_factory=list)       # why new recommendations were suppressed (cycle-wide)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)             # order the steps actually ran in
    outputs: dict[str, Any] = field(default_factory=dict)

    def symbols(self) -> list[str]:
        return [d["symbol"] for d in self.decisions]


# ====================================================================================== the pipeline
class Pipeline:
    def __init__(self, config: Any, client: Any | None = None, provider: Any | None = None, *, screener: Any | None = None,
                 analyst_stack: Any | None = None, channels: Any | None = None, llm: Any | None = None, polygon: Any | None = None,
                 marker: Any | None = None, sectors: dict[str, str] | None = None, now: Callable[[], datetime] | None = None,
                 sleep: Callable[[float], None] = time.sleep, regime_engine: Any | None = None) -> None:
        from adesk.monitor.store import MonitorStore
        from adesk.risk.engine import RiskEngine
        from adesk.risk.limits import RiskLimits
        from adesk.state import StateStore

        self.config = config
        self.client = client
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.sleep = sleep
        self.cfg = LoopConfig.from_config(config)
        self.guard = DataGuard(self.cfg, self.now)
        if provider is None and client is not None:
            from adesk.data.provider import TradeStationProvider

            provider = TradeStationProvider(client, today=lambda: self.now().astimezone(mcal.MARKET_TZ).date())
        if provider is not None and not isinstance(provider, RetryingProvider):
            provider = RetryingProvider(provider, self.cfg.retry_attempts, self.cfg.retry_backoff_seconds, sleep)
        self.provider = provider
        self.polygon = polygon
        self.marker = marker
        self.llm = llm
        self.analyst_stack = analyst_stack
        self.proxy = config.get("regime.proxy", "SPY")
        self.state_store = StateStore(config.path("paths.state_snapshot"), config.path("paths.history_db"))
        self.monitor = MonitorStore(config.path("paths.monitor_db"))
        self.audit = AuditLog(config.path("paths.audit_log"))
        self.decision_log = AuditLog(config.path("paths.decision_log"))
        self.risk = RiskEngine(RiskLimits.from_settings(dict(config.section("risk")), dict(config.section("sleeves"))), self.state_store, audit=self.audit)
        if channels is None:
            from adesk.report.channels import Channels

            channels = Channels.from_config(config)
        self.channels = channels
        self._screener = screener
        self._regime_engine = regime_engine
        self.sectors = dict(sectors or {})
        self.state = self.state_store.load()                  # resume with full context
        self.stop_requested = False
        log.info("pipeline ready", extra={"ctx": {"resumed_from": self.state.updated_at, "last_regime": (self.state.last_regime or {}).get("label"),
                                                  "tracked_positions": len(self.state.tracked_positions), "full_stop": self.state.drawdown_halt_active}})

    # ------------------------------------------------------------------ wiring
    def track_store(self) -> Any:
        from adesk.track.store import TrackStore

        return TrackStore(self.config.path("paths.track_db"))

    def screener(self) -> Any:
        if self._screener is None:
            from adesk.greeks.rates import dividend_yields_from_settings, rate_source_from_settings
            from adesk.universe.iv_history import ChainIVSource, IVHistoryStore
            from adesk.universe.screener import ScreenConfig, Screener
            from adesk.universe.universe import UniverseBuilder

            builder = UniverseBuilder.from_config(self.config, self.provider)
            pricing = self.config.section("pricing")
            iv = ChainIVSource(self.provider, IVHistoryStore(self.config.root / "cache" / "iv_history.duckdb"), rate_source_from_settings(pricing),
                               dividend_yields_from_settings(pricing))
            self._screener = Screener(builder, ScreenConfig.from_config(self.config), iv, audit=AuditLog(self.config.path("paths.screen_audit_log")))
            self.sectors = {**builder.sectors, **self.sectors}
        return self._screener

    def regime_engine(self) -> Any:
        if self._regime_engine is None:
            from adesk.regime.engine import RegimeEngine

            self._regime_engine = RegimeEngine.from_config(self.config, self.proxy)
        return self._regime_engine

    def _r(self, fn: Callable[[], Any], what: str) -> Any:
        return retry(fn, self.cfg.retry_attempts, self.cfg.retry_backoff_seconds, self.sleep, what)

    def _as_of(self) -> date:
        return self.now().astimezone(mcal.MARKET_TZ).date()

    def _data_end(self, rep: CycleReport) -> date:
        """The last COMPLETED session: daily bars never extend past it (pre-market, today's bar does not exist yet --
        asking for it is how look-ahead creeps in when a provider happens to have more data)."""
        return min(rep.as_of, self.guard._last_session())

    # ------------------------------------------------------------------ decision lines
    def _decide(self, rep: CycleReport, symbol: str, action: str, reason: str, regime: str | None = None, conviction: float | None = None,
                sleeve: str | None = None, **extra: Any) -> None:
        if any(d["symbol"] == symbol for d in rep.decisions):          # exactly one line per symbol per cycle (first = most important)
            return
        line = {"cycle_id": rep.cycle_id, "mode": rep.mode, "as_of": rep.as_of.isoformat(), "symbol": symbol, "regime": regime,
                "conviction": None if conviction is None or not math.isfinite(conviction) else round(float(conviction), 4),
                "sleeve": sleeve, "action": action, "reason": reason, **extra}
        rep.decisions.append(line)
        dlog.info("decision", extra={"ctx": line})
        self.decision_log.append(line, kind="decision")

    def _error(self, rep: CycleReport, where: str, exc: BaseException, symbol: str | None = None) -> None:
        e = {"where": where, "symbol": symbol, "error": f"{type(exc).__name__}: {exc}"}
        rep.errors.append(e)
        log.error("step failed", exc_info=exc, extra={"ctx": {**e, "cycle_id": rep.cycle_id, "mode": rep.mode}})

    # ------------------------------------------------------------------ public entry point
    def run_cycle(self, mode: str) -> CycleReport:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        rep = CycleReport(mode, uuid.uuid4().hex[:12], self._as_of(), self.now())
        log.info("cycle start", extra={"ctx": {"mode": mode, "cycle_id": rep.cycle_id, "as_of": rep.as_of}})
        try:
            getattr(self, f"_{mode}")(rep)
        except Exception as exc:                                    # nothing escapes a cycle
            rep.ok = False
            rep.error = f"{type(exc).__name__}: {exc}"
            self._error(rep, "cycle", exc)
        finally:
            rep.finished = self.now()
            try:
                self.persist(rep)
            except Exception as exc:
                self._error(rep, "persist", exc)
            self.monitor.heartbeat({"postclose": "eod"}.get(mode, mode), rep.ok and not rep.error,
                                   {"cycle_id": rep.cycle_id, "decisions": len(rep.decisions), "errors": len(rep.errors), "suppressed": rep.suppressed[:5]})
            log.info("cycle end", extra={"ctx": {"mode": mode, "cycle_id": rep.cycle_id, "ok": rep.ok, "decisions": len(rep.decisions),
                                                 "errors": len(rep.errors), "seconds": round((rep.finished - rep.started).total_seconds(), 2)}})
        return rep

    # ------------------------------------------------------------------ shared steps
    def _probe(self, rep: CycleReport) -> dict[str, bool]:
        from adesk.monitor.probes import probe, record_token

        ok = {}
        if self.client is not None:
            record_token(self.monitor, self.client.token_manager)
            ok["tradestation"] = probe(self.monitor, "tradestation", lambda: self._r(lambda: self.client.get_quotes([self.proxy]), "probe tradestation"))
        if self.polygon is not None:
            def pg() -> Any:
                before = getattr(self.polygon, "request_count", 0)
                try:
                    return self.polygon.get("/v1/marketstatus/now")
                finally:
                    self.monitor.usage("polygon_calls", max(getattr(self.polygon, "request_count", before + 1) - before, 1))
            ok["polygon"] = probe(self.monitor, "polygon", pg)
        rep.outputs["feeds"] = ok
        rep.steps.append("probe")
        return ok

    def _sync(self, rep: CycleReport, fills: bool = True) -> Any:
        """Broker sync (GET only). On failure, fall back to the last persisted snapshot -- management still runs."""
        from adesk.track.match import MatchConfig, match_all, match_position_to_recommendation
        from adesk.track.recs import load_history
        from adesk.track.sync import sync_fills, sync_positions

        acct = self.config.secrets.ts_account_id or None
        mcfg = MatchConfig.from_settings((self.config.section("track") or {}).get("match"))
        ts = self.track_store()
        try:
            history = load_history(ts)
            rep.outputs["history"] = history
            if self.client is None:
                raise FeedDown("no broker client")
            if fills:
                try:
                    self._r(lambda: sync_fills(self.client, ts, account_id=acct, today=rep.as_of), "sync fills")
                except Exception as exc:
                    self._error(rep, "sync_fills", exc)

            def matcher(h: Any) -> str | None:
                m = match_position_to_recommendation(h, history, mcfg)
                return m.recommendation_id if m else None

            res = self._r(lambda: sync_positions(self.client, ts, acct, self.now(), matcher=matcher), "sync positions")
            report = match_all(res.snapshot.holdings, history, rep.as_of, mcfg, ts)
            self.monitor.heartbeat("sync", True, {"holdings": len(res.snapshot.holdings)})
            rep.outputs.update(snapshot=res.snapshot, matches={k: rid for rid, k in report.taken.items()}, sync_changes=len(res.changes), positions_stale=False)
            rep.steps.append("sync")
            return res.snapshot
        except Exception as exc:
            self._error(rep, "sync_positions", exc)
            ts.close()                                  # release the write handle before reading the last snapshot read-only
            from adesk.monitor.data import DashboardData

            snap = DashboardData(self.config).snapshot(False)
            rep.outputs.update(snapshot=snap, matches={}, positions_stale=True)
            rep.steps.append("sync(fallback: last persisted snapshot)")
            return snap
        finally:
            ts.close()

    def _spot(self, symbol: str) -> float | None:
        try:
            q = self.provider.quote(symbol, self._as_of())
            mid = q.get("mid")
            if mid is not None and math.isfinite(mid):
                return float(mid)
            return float(self.provider.spot(symbol, self._as_of()))
        except Exception:
            return None

    def _manage(self, rep: CycleReport, snap: Any, regime: str | None) -> list[Any]:
        """Management of open positions -- ALWAYS evaluated, before any new entry, even on stale data (flagged)."""
        from adesk.track.monitor import evaluate_open_positions

        if snap is None:
            rep.steps.append("manage(no positions known)")
            return []
        history = rep.outputs.get("history") or []
        reviews = evaluate_open_positions(snap, history, rep.as_of, spot_fn=self._spot, matches=rep.outputs.get("matches") or {})
        stale = rep.outputs.get("positions_stale")
        for r in reviews:
            rec = next((h for h in history if h.recommendation_id == r.recommendation_id), None)
            self._decide(rep, r.symbol, f"manage:{r.action}", (("[positions from last sync] " if stale else "") + r.reason), regime,
                         rec.conviction if rec else None, rec.sleeve if rec else "manual", structure=r.structure, quantity=r.quantity)
        rep.outputs["reviews"] = reviews
        rep.steps.append("manage")
        return reviews

    def _alerts(self, rep: CycleReport, extra: Sequence[Any] = ()) -> None:
        from adesk.monitor.alerts import AlertConfig, Alerter, detect_all
        from adesk.monitor.data import DashboardData

        try:
            cfg = AlertConfig.from_config(self.config)
            data = DashboardData(self.config, client=self.client, account_id=self.config.secrets.ts_account_id or None, now=self.now)
            al = Alerter(self.monitor, self.channels, cfg)
            res = al.process([*detect_all(data, self.monitor, self.now(), cfg), *extra], self.now())
            al.flush_digest(self.now())
            rep.outputs["alerts"] = {"sent": len(res.sent), "queued": len(res.queued), "deduped": len(res.deduped)}
        except Exception as exc:
            self._error(rep, "alerts", exc)
        rep.steps.append("alerts")

    def _data_alert(self, reasons: Iterable[str]) -> Any:
        from adesk.monitor.alerts import Alert, AlertConfig

        reasons = list(reasons)
        cfg = AlertConfig.from_config(self.config)
        return Alert("feed_failure", f"stale:{self._as_of()}", f"New recommendations suppressed: {len(reasons)} data problem(s)", "; ".join(reasons[:6]),
                     "check the data feeds; open positions are still being managed, new entries resume when data is fresh",
                     state=str(len(reasons)), link=cfg.link("overview"))

    # ------------------------------------------------------------------ premarket
    def _regime(self, rep: CycleReport) -> tuple[str, dict[str, float], float, str | None]:
        try:
            bars = self._r(lambda: self.provider.bars(self.proxy, self._data_end(rep) - timedelta(days=self.cfg.regime_lookback_days), self._data_end(rep)), "proxy bars")
            stale = self.guard.bars(bars, self.proxy)
            st, diag = self.regime_engine().update(bars)
            label, probs, conf = st.label, dict(st.probabilities), float(st.confidence)
            self.monitor.regime(label, conf, probs, float(bars["close"].iloc[-1]))
            self.state.last_regime = {"label": label, "confidence": conf, "probabilities": probs, "as_of": st.as_of.isoformat(), "actionable": diag.get("actionable")}
            rep.outputs["regime"] = self.state.last_regime
            rep.steps.append("regime")
            if stale is None and not diag.get("actionable", True):
                stale = f"regime confidence {conf:.2f} below the actionable threshold"
            return label, probs, conf, stale
        except Exception as exc:
            self._error(rep, "regime", exc)
            last = self.state.last_regime or {}
            rep.steps.append("regime(failed: using last known)")
            return last.get("label", "unknown"), dict(last.get("probabilities") or {}), float(last.get("confidence") or 0.0), f"regime update failed: {type(exc).__name__}"

    def _portfolio(self, snap: Any, reviews: Sequence[Any]) -> Any:
        from adesk.risk.portfolio import PortfolioState, Position, equity_unit, option_unit

        P = PortfolioState()
        by_key = {r.key: r for r in reviews}
        for h in snap.holdings if snap else []:
            r = by_key.get(h.key)
            sector = self.sectors.get(h.symbol, "unknown")
            if h.kind == "equity":
                stop = (r.plan or {}).get("stop") if r else None
                stop = stop if stop is not None and math.isfinite(stop) else h.last * 0.9
                P.add(Position(h.key, h.symbol, "equity", "equity", abs(h.quantity), equity_unit(h.last, stop, 1 if h.quantity > 0 else -1, 1.0), sector))
            else:
                widths = [max(l.strike for l in h.legs if l.right == rt) - min(l.strike for l in h.legs if l.right == rt) for rt in {l.right for l in h.legs}]
                width = max(widths) if widths else 0.0
                ml = (width + h.entry_net) * 100 if h.credit else abs(h.entry_net) * 100
                if h.naked:
                    ml = max(l.strike for l in h.legs) * 100           # undefined risk: count the assignment notional
                g = {k: v / max(h.quantity, 1) for k, v in (r.greeks if r else {}).items()}
                spot = self._spot(h.underlying) or max(l.strike for l in h.legs)
                g["delta"] = g.get("delta", 0.0)
                P.add(Position(h.key, h.underlying, "option", "income" if h.credit else "asymmetric", h.quantity,
                               option_unit(max(ml, 1.0), {"delta": g["delta"] / spot if spot else 0.0, **{k: g.get(k, 0.0) for k in ("gamma", "vega", "theta")}},
                                           spot, 1.0), sector))
        return P

    def _enriched_chain(self, sym: str, d: date) -> tuple[pd.DataFrame, float]:
        from adesk.greeks.chain import enrich_chain
        from adesk.structures import rules as R
        from adesk.structures.engine import OptionsConfig

        oc = getattr(self, "_oc", None) or OptionsConfig.from_config(self.config)
        self._oc = oc
        max_dte = max(oc.income.dte_max, oc.asymmetric.dte_max) + 10
        exps = [e for e in self._r(lambda: self.provider.expirations(sym, d, max_dte), f"{sym} expirations") if (e - d).days >= R.OPEN_DTE_FLOOR]
        parts = [self._r(lambda e=e: self.provider.chain(sym, e, d), f"{sym} chain {e}") for e in exps]
        raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        bad = self.guard.chain(raw, sym)
        if bad:
            raise StaleData(bad)
        spot = float(raw["underlying_price"].dropna().iloc[0])
        q = float(oc.dividend_yields.get(sym, oc.dividend_yields.get("__default__", 0.0)))
        return enrich_chain(raw, spot, oc.r, q, valuation_time=mcal.snapshot_time(d)), spot

    def _premarket(self, rep: CycleReport) -> None:
        from adesk.rank.slate import RankerConfig, SlateBuilder
        from adesk.signals.equity import EquityConfig, EquityEngine
        from adesk.structures.engine import OptionsConfig, OptionsEngine

        feeds = self._probe(rep)
        snap = self._sync(rep)
        regime, probs, conf, regime_problem = self._regime(rep)
        reviews = self._manage(rep, snap, regime)                     # MANAGEMENT FIRST, always
        equity = float(snap.equity) if snap is not None and math.isfinite(snap.equity) else float(self.config.get("account.manual_equity", 25000))
        breaker = self.risk.breakers.update(equity, rep.as_of)
        rep.outputs["breaker"] = breaker.to_dict()
        rep.steps.append("breakers")
        # ---- cycle-wide gates on NEW entries
        if feeds.get("tradestation") is False:
            rep.suppressed.append("TradeStation feed is down")
        if regime_problem:
            rep.suppressed.append(regime_problem)
        if regime == "unknown":
            rep.suppressed.append("regime unknown")
        if not breaker.allow_new_entries:
            rep.suppressed.append(f"circuit breaker {breaker.level}: no new entries")
        held = sorted({h.symbol for h in (snap.holdings if snap else [])})
        eq_recs: list[Any] = []
        op_recs: list[Any] = []
        stale_names: list[str] = []
        if not rep.suppressed:
            try:
                screen = self.screener().screen(self._data_end(rep), regime, probs, held=held)   # screen on the last completed session
                rep.steps.append("screen")
            except Exception as exc:
                self._error(rep, "screen", exc)
                rep.suppressed.append(f"screen failed: {type(exc).__name__}")
                screen = None
            if screen is not None:
                ecfg = EquityConfig.from_config(self.config)
                eng = EquityEngine(ecfg, audit=self.audit)
                oeng = OptionsEngine(getattr(self, "_oc", None) or OptionsConfig.from_config(self.config), audit=self.audit)
                self._oc = oeng.config
                market = self._r(lambda: self.provider.bars(self.proxy, self._data_end(rep) - timedelta(days=self.cfg.bars_lookback_days), self._data_end(rep)), "market bars")
                n_opt = 0
                for c in screen.candidates:
                    sym = c.symbol
                    try:
                        bars = self._r(lambda: self.provider.bars(sym, self._data_end(rep) - timedelta(days=self.cfg.bars_lookback_days), self._data_end(rep)), f"{sym} bars")
                        bad = self.guard.bars(bars, sym) or self.guard.quote(self._r(lambda: self.provider.quote(sym, rep.as_of), f"{sym} quote"), sym)
                        if bad:
                            raise StaleData(bad)
                        got = []
                        r = eng.recommend_equity(c, bars, regime, probs, as_of=rep.as_of, market_bars=market)
                        if r is not None and sym not in held:
                            eq_recs.append(r)
                            got.append(r)
                        chain_problem = None
                        if getattr(c, "options_eligible", False) and n_opt < self.cfg.max_option_candidates:
                            n_opt += 1
                            try:                                   # a bad chain drops this name's OPTIONS ideas only
                                chain, spot = self._enriched_chain(sym, rep.as_of)
                                ivr = c.iv_rank if c.iv_rank is not None and math.isfinite(c.iv_rank) else None
                                for o in oeng.propose_structure(sym, bars, chain, regime, probs, ivr, as_of=rep.as_of, spot=spot,
                                                                days_to_earnings=c.days_to_earnings):
                                    if sym not in held:
                                        op_recs.append(o)
                                        got.append(o)
                            except StaleData as exc:
                                chain_problem = str(exc)
                                stale_names.append(chain_problem)
                            except Exception as exc:               # a failed chain request: log with context, keep the equity idea
                                self._error(rep, "option_chain", exc, sym)
                                chain_problem = f"{sym}: option chain request failed ({type(exc).__name__}: {exc})"
                        if not got and chain_problem:
                            self._decide(rep, sym, "skipped:stale_data" if "request failed" not in chain_problem else "skipped:error", chain_problem,
                                         regime, None, None)
                        elif not got:
                            self._decide(rep, sym, "no_signal", "screened in, but no setup passed the equity/options engines", regime,
                                         getattr(c, "score", None), None)
                    except StaleData as exc:
                        stale_names.append(str(exc))
                        self._decide(rep, sym, "skipped:stale_data", str(exc), regime, None, None)
                    except Exception as exc:
                        self._error(rep, "candidate", exc, sym)
                        self._decide(rep, sym, "skipped:error", f"{type(exc).__name__}: {exc}", regime, None, None)
                rep.steps.append("recommend")
        if rep.suppressed:                                    # held names already carry their management line
            self._decide(rep, self.proxy, "suppressed", "new recommendations suppressed: " + "; ".join(rep.suppressed), regime, conf, None)
        rep.new_entries_allowed = not rep.suppressed
        decisions = None
        if eq_recs or op_recs:
            decisions = self._analyst(rep, eq_recs, op_recs, regime, probs)
            builder = SlateBuilder(RankerConfig.from_config(self.config),
                                   lambda s: self.provider.bars(s, self._data_end(rep) - timedelta(days=200), self._data_end(rep)), self.proxy, self.sectors, audit=self.audit)
            slate = builder.build_slate(rep.as_of, eq_recs, op_recs, decisions, ())
            rep.steps.append("rank")
            self.risk.clusters = {e.symbol: e.cluster for e in slate.entries}
            verdicts, report, _ = self.risk.approve_slate(slate.entries, self._portfolio(snap, reviews), equity, rep.as_of)
            rep.steps.append("risk")
            rep.outputs.update(slate=slate, risk_report=report)
            self._ledger(rep, slate, verdicts, eq_recs, op_recs, decisions, regime, equity)
            v_by = {v.recommendation_id: v for v in verdicts}
            for e in slate.entries:
                v = v_by.get(e.recommendation_id)
                act = "recommend" if v is not None and v.verdict != "rejected" else "rejected:risk"
                self._decide(rep, e.symbol, act, (f"rank {e.rank}: {e.strategy}; risk {v.verdict} -- {v.reason}" if v else "no risk verdict"), regime,
                             e.conviction, e.sleeve, units=v.units if v else 0, recommendation_id=e.recommendation_id)
            for d in slate.dropped:
                self._decide(rep, d["symbol"], f"dropped:{d['stage']}", d["reason"], regime, None, None, recommendation_id=d["recommendation_id"])
        if stale_names:
            rep.outputs["stale"] = stale_names
        if rep.suppressed or stale_names:
            rep.outputs["data_alert"] = self._data_alert(rep.suppressed + stale_names)
        self._brief(rep)
        self._alerts(rep, [rep.outputs["data_alert"]] if "data_alert" in rep.outputs else [])

    def _analyst(self, rep: CycleReport, eq: list[Any], op: list[Any], regime: str, probs: dict[str, float]) -> dict[str, Any] | None:
        """Veto/downgrade only (enforced in adesk.analyst.contract). Disabled -> exact pass-through."""
        if self.analyst_stack is None:
            if not self.config.get("analyst.enabled", False):
                rep.steps.append("analyst(disabled: pass-through)")
                return None
            from adesk.analyst.factory import build_analyst

            self.analyst_stack = build_analyst(self.config)
        from adesk.analyst.context import AnalystCandidate, assemble_context
        from adesk.analyst.contract import review_candidates

        st = self.analyst_stack
        cands = [AnalystCandidate.from_equity(r) for r in eq] + [AnalystCandidate.from_option(r) for r in op]
        a = self.config.section("analyst")
        try:
            out = review_candidates(cands, st.analyst,
                                    lambda c: assemble_context(c, rep.as_of, self.provider.bars(c.symbol, self._data_end(rep) - timedelta(days=200), self._data_end(rep)), regime, probs,
                                                               st.news, lookback_days=int(a.get("news_lookback_days", 14)), max_items=int(a.get("max_news_items", 15)),
                                                               max_tokens=int(a.get("max_context_tokens", 6000)), cutoff_time=st.cutoff_time),
                                    st.audit, st.attribution)
        except Exception as exc:
            self._error(rep, "analyst", exc)
            rep.steps.append("analyst(failed: quant-only)")
            return None
        spent = sum(getattr(d, "cost_usd", 0.0) or 0.0 for d in out)
        if spent:
            self.monitor.usage("analyst_usd", spent)
        rep.steps.append("analyst")
        return {d.candidate_id: d for d in out}

    def _ledger(self, rep: CycleReport, slate: Any, verdicts: Sequence[Any], eq: list[Any], op: list[Any], decisions: dict[str, Any] | None,
                regime: str, equity: float) -> None:
        """Record the slate + the analyst-vetoed candidates (with the size the quant-only track gives them)."""
        from adesk.rank.normalize import NormalizationConfig, normalize_equity, normalize_option
        from adesk.risk.sizing import size_equity, size_structure
        from adesk.track.recs import ingest_slate

        vetoed = []
        for r in [*eq, *op]:
            d = (decisions or {}).get(r.recommendation_id)
            if d is None or d.included:
                continue
            s = normalize_equity(r, NormalizationConfig()) if hasattr(r, "symbol") and hasattr(r, "entry") else normalize_option(r, NormalizationConfig())
            entry = {"recommendation_id": s.recommendation_id, "symbol": s.symbol, "kind": s.kind, "sleeve": s.sleeve, "strategy": s.strategy,
                     "direction": s.direction, "conviction": 0.0, "quant_conviction": s.quant_conviction, "analyst_status": "vetoed", "analyst_multiplier": 0.0,
                     "trade": s.trade}
            try:
                if s.kind == "equity":
                    q = size_equity(float(r.entry), float(r.stop), s.quant_conviction, equity, float(r.atr), self.risk.limits).units
                else:
                    q = size_structure(float(r.economics["max_loss"]), s.quant_conviction, equity, self.risk.limits, float(r.size_multiplier)).units
            except Exception:
                q = 0
            vetoed.append((entry, q))
        ts = self.track_store()
        try:
            ingest_slate(ts, slate.to_dict(), [v.to_dict() for v in verdicts], regime=regime, vetoed=vetoed)
        finally:
            ts.close()
        rep.steps.append("ledger")

    def _brief(self, rep: CycleReport) -> None:
        from adesk.monitor.data import DashboardData
        from adesk.report.brief import publish_brief

        try:
            data = DashboardData(self.config, client=self.client, account_id=self.config.secrets.ts_account_id or None, now=self.now)
            b = publish_brief(rep.as_of, self.config, self.channels, self.monitor, data, self.llm, live=self.client is not None)
            rep.outputs["brief"] = str(b.paths.get("md"))
        except Exception as exc:
            self._error(rep, "brief", exc)
        rep.steps.append("brief")

    # ------------------------------------------------------------------ intraday
    def _intraday(self, rep: CycleReport) -> None:
        self._probe(rep)
        snap = self._sync(rep, fills=False)
        regime = (self.state.last_regime or {}).get("label")
        self._manage(rep, snap, regime)
        self._alerts(rep)

    # ------------------------------------------------------------------ postclose
    def _postclose(self, rep: CycleReport) -> None:
        from adesk.monitor.data import DashboardData
        from adesk.report.eod import publish_recap

        self._probe(rep)
        snap = self._sync(rep, fills=True)
        regime = (self.state.last_regime or {}).get("label")
        self._manage(rep, snap, regime)
        try:
            self._tracks(rep, snap)
        except Exception as exc:
            self._error(rep, "tracks", exc)
        try:
            data = DashboardData(self.config, client=self.client, account_id=self.config.secrets.ts_account_id or None, now=self.now)
            r = publish_recap(rep.as_of, self.config, self.channels, self.monitor, data, live=self.client is not None)
            rep.outputs["recap"] = str(r.paths.get("md"))
        except Exception as exc:
            self._error(rep, "recap", exc)
        rep.steps.append("recap")
        self._alerts(rep)

    def _tracks(self, rep: CycleReport, snap: Any) -> None:
        from adesk.backtest.costs import CostModel
        from adesk.track.match import MatchConfig
        from adesk.track.recs import load_history
        from adesk.track.tracks import build_tracks

        marker = self.marker
        if marker is None and self.polygon is not None:
            from adesk.data.provider import PolygonProvider
            from adesk.track.tracks import ProviderMarker

            marker = self.marker = ProviderMarker(PolygonProvider(self.polygon))
        if marker is None:
            rep.steps.append("tracks(skipped: no historical marker)")
            return
        ts = self.track_store()
        try:
            hist = load_history(ts)
            if not hist:
                rep.steps.append("tracks(no recommendations yet)")
                return
            start = date.fromisoformat(self.cfg.track_start) if self.cfg.track_start else min(r.as_of for r in hist)
            eq0 = (self.config.section("track") or {}).get("start_equity")
            if eq0 is None:
                row = ts.con.execute("SELECT equity FROM balances ORDER BY ts LIMIT 1").fetchone()
                eq0 = float(row[0]) if row else float(self.config.get("account.manual_equity", 25000))
            build_tracks(hist, ts.fills(), marker, start, rep.as_of, float(eq0), CostModel.from_settings(self.config.get("backtest.costs") or {}),
                         cfg=MatchConfig.from_settings((self.config.section("track") or {}).get("match")), store=ts)
            rep.steps.append("tracks")
        finally:
            ts.close()

    # ------------------------------------------------------------------ persistence
    def persist(self, rep: CycleReport | None = None) -> None:
        """Write the state snapshot: regime, positions (replaced, never appended), equity peak, daily P&L, breaker status."""
        cur = self.state_store.load()                     # breakers persist their own fields; merge ours on top
        cur.last_regime = self.state.last_regime or cur.last_regime
        cur.last_run_at = self.now().isoformat()
        if rep is not None and rep.outputs.get("snapshot") is not None and not rep.outputs.get("positions_stale"):
            snap = rep.outputs["snapshot"]
            cur.tracked_positions = [{"key": h.key, "symbol": h.symbol, "kind": h.kind, "structure": getattr(h, "structure", "equity"), "quantity": h.quantity}
                                     for h in snap.holdings]
            cur.last_equity = float(snap.equity) if math.isfinite(snap.equity) else cur.last_equity
        self.state_store.save(cur)
        self.state = cur

    def close(self) -> None:
        try:
            self.persist()
        finally:
            self.monitor.close()


# ====================================================================================== scheduler
class Scheduler:
    """Runs ``run_cycle`` on the configured cadence, on trading days only, with the token manager's background refresh
    running independently. SIGINT/SIGTERM finish the current cycle, persist, and exit cleanly."""

    KIND_TO_MODE = {"premarket": "premarket", "intraday": "intraday", "eod": "postclose"}

    def __init__(self, pipeline: Pipeline, now: Callable[[], datetime] | None = None, wait: Callable[[float], bool] | None = None) -> None:
        import threading

        from adesk.monitor.health import HealthConfig

        self.p = pipeline
        self.now = now or pipeline.now
        self.stop_event = threading.Event()
        self.wait = wait or (lambda seconds: self.stop_event.wait(max(seconds, 0.0)))
        self.hc = HealthConfig.from_config(pipeline.config)
        self.ran: list[tuple[str, datetime]] = []

    def schedule_for(self, day: date) -> list[tuple[str, datetime]]:
        from adesk.monitor.health import expected_cycles

        return [(self.KIND_TO_MODE[k], t) for k, t in expected_cycles(day, self.hc)]

    def next_cycle(self, after: datetime) -> tuple[str, datetime]:
        d = after.astimezone(mcal.MARKET_TZ).date()
        for i in range(14):
            for mode, t in self.schedule_for(d + timedelta(days=i)):
                if t > after:
                    return mode, t
        raise RuntimeError("no trading day in the next two weeks?")

    def request_stop(self, *_: Any) -> None:
        log.info("shutdown requested: finishing the current cycle, then persisting and exiting")
        self.p.stop_requested = True
        self.stop_event.set()

    def install_signal_handlers(self) -> None:
        import signal

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self.request_stop)

    def catch_up(self) -> str | None:
        """Started mid-day after the pre-market cycle was due and none ran today: run it now (once)."""
        now = self.now()
        today = now.astimezone(mcal.MARKET_TZ).date()
        sched = self.schedule_for(today)
        if not sched or now >= sched[-1][1]:
            return None
        last = self.p.monitor.last_heartbeat(["premarket"], ok_only=False)
        if sched[0][1] <= now and (last is None or last[1].astimezone(mcal.MARKET_TZ).date() != today):
            return "premarket"
        return None

    def run(self, max_cycles: int | None = None, until: datetime | None = None, signals: bool = True) -> list[tuple[str, datetime]]:
        tm = getattr(self.p.client, "token_manager", None)
        if signals:
            self.install_signal_handlers()
        if tm is not None:
            tm.start_background_refresh()
        try:
            mode = self.catch_up()
            if mode:
                self._run(mode)
            while not self.stop_event.is_set() and (max_cycles is None or len(self.ran) < max_cycles):
                mode, when = self.next_cycle(self.now())
                if until is not None and when > until:
                    break
                log.info("next cycle", extra={"ctx": {"mode": mode, "at": when.isoformat()}})
                if self.wait((when - self.now()).total_seconds()):
                    break                                   # stop requested while sleeping
                self._run(mode)
        finally:
            if tm is not None:
                tm.stop_background_refresh()
            self.p.close()
            log.info("scheduler stopped cleanly", extra={"ctx": {"cycles": len(self.ran)}})
        return self.ran

    def _run(self, mode: str) -> None:
        self.p.run_cycle(mode)                              # never raises
        self.ran.append((mode, self.now()))


def run_once(config: Any, mode: str = "premarket") -> CycleReport:
    """One cycle against the live (read-only) TradeStation data layer."""
    from adesk.data.tradestation import TradeStationClient

    client = TradeStationClient.from_config(config)
    polygon = None
    if config.secrets.polygon_api_key:
        from adesk.data.polygon import PolygonHTTP

        polygon = PolygonHTTP(config.secrets.polygon_api_key)
    llm = None
    if config.get("analyst.enabled"):
        from adesk.analyst.client import AnthropicClient

        llm = AnthropicClient(config.secrets.anthropic_api_key)
    p = Pipeline(config, client, polygon=polygon, llm=llm)
    try:
        return p.run_cycle(mode)
    finally:
        p.close()
