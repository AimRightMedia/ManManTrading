"""System health: is the loop alive, are the feeds answering, is the token fresh, are budgets intact?

A recommendation system that quietly stopped running looks exactly like one with no recommendations, so the most
important check here is :func:`silent_check`: given the configured schedule (pre-market run, intraday cadence, EOD
run on trading days), it computes the latest cycle that SHOULD have completed by now and compares it to the last
heartbeat. A missing cycle is CRITICAL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from adesk.data import calendar as mcal
from adesk.monitor.store import MonitorStore

OK, WARN, BAD = "ok", "warn", "bad"
CYCLE_KINDS = ("premarket", "intraday", "eod")


@dataclass(frozen=True)
class HealthConfig:
    timezone: str = "America/New_York"
    premarket_run: str = "08:30"
    intraday_interval_minutes: int = 30
    eod_run: str = "16:15"
    grace_minutes: int = 20                      # how late a cycle may finish before it counts as missed
    token_min_seconds_left: int = 120
    feed_max_latency_ms: float = 5000.0
    feed_stale_minutes: int = 90
    polygon_daily_call_budget: int = 5000
    polygon_warn_pct: float = 80.0
    analyst_daily_budget_usd: float = 10.0
    analyst_warn_pct: float = 80.0
    sync_max_age_minutes: int = 120

    @classmethod
    def from_config(cls, config: Any) -> HealthConfig:
        sch = config.section("schedule") if hasattr(config, "section") else {}
        mon = config.section("monitor") if hasattr(config, "section") else {}
        kw = {k: sch[k] for k in ("timezone", "premarket_run", "intraday_interval_minutes", "eod_run") if k in sch}
        kw.update({k: v for k, v in mon.items() if k in cls.__dataclass_fields__})
        return cls(**kw)


@dataclass
class Check:
    name: str
    status: str                  # ok | warn | bad
    value: str
    detail: str = ""
    action: str = ""


@dataclass
class HealthReport:
    at: datetime
    checks: list[Check] = field(default_factory=list)

    @property
    def status(self) -> str:
        s = {c.status for c in self.checks}
        return BAD if BAD in s else (WARN if WARN in s else OK)

    @property
    def problems(self) -> list[Check]:
        return sorted([c for c in self.checks if c.status != OK], key=lambda c: c.status != BAD)

    def get(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)


def _hm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _age(now: datetime, ts: datetime | None) -> str:
    if ts is None:
        return "never"
    s = (now - ts).total_seconds()
    return f"{s / 60:.0f} min" if s < 5400 else (f"{s / 3600:.1f} h" if s < 172800 else f"{s / 86400:.1f} d")


def expected_cycles(day: date, cfg: HealthConfig) -> list[tuple[str, datetime]]:
    """Every cycle the schedule expects on ``day`` (UTC datetimes); empty on non-trading days."""
    if not mcal.is_trading_day(day):
        return []
    tz = ZoneInfo(cfg.timezone)
    loc = lambda t: datetime.combine(day, t, tzinfo=tz).astimezone(timezone.utc)
    out = [("premarket", loc(_hm(cfg.premarket_run)))]
    if cfg.intraday_interval_minutes > 0:
        t = mcal.session_open(day).astimezone(timezone.utc) + timedelta(minutes=cfg.intraday_interval_minutes)
        close = mcal.session_close(day).astimezone(timezone.utc)
        while t <= close:
            out.append(("intraday", t))
            t += timedelta(minutes=cfg.intraday_interval_minutes)
    eod = loc(_hm(cfg.eod_run))
    close = mcal.session_close(day).astimezone(timezone.utc)
    out.append(("eod", max(eod, close + timedelta(minutes=15))))
    return out


def last_expected_cycle(now: datetime, cfg: HealthConfig, lookback_days: int = 7) -> tuple[str, datetime] | None:
    """The most recent scheduled cycle whose grace period has already passed."""
    grace = timedelta(minutes=cfg.grace_minutes)
    local_today = now.astimezone(ZoneInfo(cfg.timezone)).date()
    for back in range(lookback_days + 1):
        d = local_today - timedelta(days=back)
        due = [(k, t) for k, t in expected_cycles(d, cfg) if t + grace <= now]
        if due:
            return due[-1]
    return None


def silent_check(store: MonitorStore, now: datetime, cfg: HealthConfig) -> Check:
    exp = last_expected_cycle(now, cfg)
    last = store.last_heartbeat(CYCLE_KINDS)
    last_ts = last[1] if last else None
    if exp is None:
        return Check("cycle", OK, f"last cycle {_age(now, last_ts)} ago", "no cycle due yet")
    kind, due = exp
    if last_ts is None or last_ts < due:
        return Check("cycle", BAD, f"SILENT: {kind} cycle due {due:%Y-%m-%d %H:%M} UTC never completed",
                     f"last completed cycle: {'never' if last is None else f'{last[0]} {_age(now, last_ts)} ago'}",
                     "the main loop has stopped or is failing: check the process / logs, then restart it")
    return Check("cycle", OK, f"last {last[0]} cycle {_age(now, last_ts)} ago", f"latest due: {kind} at {due:%H:%M} UTC")


def health_report(store: MonitorStore, now: datetime | None, cfg: HealthConfig, breaker: dict[str, Any] | None = None,
                  token: Any | None = None, track_last_sync: datetime | None = None) -> HealthReport:
    """``token``: an AccessToken-like object (``expires_at``, ``seconds_left(now)``) when the dashboard has a live
    token manager; otherwise the last token event the loop recorded is used."""
    now = now or datetime.now(timezone.utc)
    rep = HealthReport(now)
    rep.checks.append(silent_check(store, now, cfg))
    last = store.last_heartbeat(CYCLE_KINDS)
    rep.checks.append(Check("heartbeat", OK if last else BAD, f"{_age(now, last[1] if last else None)} ago" if last else "no heartbeat ever",
                            f"{last[0]} cycle" if last else "the loop has never reported", "" if last else "start the main loop"))
    # token
    if token is not None and getattr(token, "expires_at", None) is not None:
        left = (token.expires_at - now.timestamp()) if isinstance(token.expires_at, (int, float)) else (token.expires_at - now).total_seconds()
        st = BAD if left <= 0 else (WARN if left < cfg.token_min_seconds_left else OK)
        rep.checks.append(Check("token", st, "EXPIRED" if left <= 0 else f"{left / 60:.0f} min left", "live token manager",
                                "re-run `python main.py login` if refresh keeps failing" if st != OK else ""))
    else:
        t = store.last_token()
        if t is None:
            rep.checks.append(Check("token", WARN, "unknown", "no token refresh has been recorded", "run a cycle so the loop records token state"))
        elif not t["ok"]:
            rep.checks.append(Check("token", BAD, "REFRESH FAILED", t.get("error") or "", "re-run `python main.py login` (refresh token rejected?)"))
        else:
            exp = t["expires_at"]
            left = (exp - now).total_seconds() if exp else math.nan
            st = BAD if left <= 0 else (WARN if left < cfg.token_min_seconds_left else OK)
            rep.checks.append(Check("token", st, "EXPIRED" if left <= 0 else f"{left / 60:.0f} min left", f"last refresh {_age(now, t['ts'])} ago",
                                    "token is not being refreshed: the loop's refresh thread may be dead -- restart the loop" if st != OK else ""))
    # feeds
    for feed in ("tradestation", "polygon"):
        f = store.last_feed(feed)
        if f is None:
            rep.checks.append(Check(f"feed:{feed}", WARN, "never checked", "", "run a cycle (feed probes run every cycle)"))
            continue
        age_min = (now - f["ts"]).total_seconds() / 60
        if not f["ok"]:
            st, val, act = BAD, f"DOWN ({f['error'] or 'error'})", f"{feed} is failing: check status/credentials; live recommendations are on stale data"
        elif age_min > cfg.feed_stale_minutes:
            st, val, act = WARN, f"last check {_age(now, f['ts'])} ago", "feed probes have stopped: is the loop running?"
        elif (f["latency_ms"] or 0) > cfg.feed_max_latency_ms:
            st, val, act = WARN, f"slow ({f['latency_ms']:.0f} ms)", "responses are slow; watch for timeouts"
        else:
            st, val, act = OK, f"{f['latency_ms']:.0f} ms" if f["latency_ms"] is not None else "ok", ""
        rep.checks.append(Check(f"feed:{feed}", st, val, f"checked {_age(now, f['ts'])} ago", act))
    # budgets (calendar day in the schedule's time zone)
    tz = ZoneInfo(cfg.timezone)
    day_start = datetime.combine(now.astimezone(tz).date(), time(0), tzinfo=tz).astimezone(timezone.utc)
    used = store.usage_since("polygon_calls", day_start)
    left = cfg.polygon_daily_call_budget - used
    pct = 100 * used / cfg.polygon_daily_call_budget if cfg.polygon_daily_call_budget else 0
    rep.checks.append(Check("polygon_quota", BAD if left <= 0 else (WARN if pct >= cfg.polygon_warn_pct else OK), f"{left:,.0f} calls left",
                            f"{used:,.0f} of {cfg.polygon_daily_call_budget:,} today ({pct:.0f}%)", "backfills/backtests are eating the quota: pause them" if pct >= cfg.polygon_warn_pct else ""))
    spent = store.usage_since("analyst_usd", day_start)
    apct = 100 * spent / cfg.analyst_daily_budget_usd if cfg.analyst_daily_budget_usd else 0
    rep.checks.append(Check("analyst_cost", BAD if apct >= 100 else (WARN if apct >= cfg.analyst_warn_pct else OK), f"${spent:,.2f} of ${cfg.analyst_daily_budget_usd:,.2f}",
                            f"{apct:.0f}% of today's budget", "analyst budget nearly spent: later candidates follow analyst.on_budget_exhausted" if apct >= cfg.analyst_warn_pct else ""))
    # last successful sync
    sync = store.last_heartbeat(["sync"])
    sync_ts = max([t for t in (sync[1] if sync else None, track_last_sync) if t is not None], default=None)
    sage = (now - sync_ts).total_seconds() / 60 if sync_ts else math.inf
    rep.checks.append(Check("broker_sync", OK if sage <= cfg.sync_max_age_minutes else (WARN if math.isfinite(sage) else BAD),
                            f"{_age(now, sync_ts)} ago" if sync_ts else "never", "positions + fills",
                            "" if sage <= cfg.sync_max_age_minutes else "run `python main.py track-sync`; positions on screen may be stale"))
    # breakers
    if breaker:
        lvl = breaker.get("level", "normal")
        st = OK if lvl == "normal" else (WARN if lvl == "halve" else BAD)
        rep.checks.append(Check("breaker", st, lvl.upper(), "; ".join(breaker.get("reasons") or []) or
                                f"day dd {breaker.get('daily_drawdown_pct', 0):.2f}%, peak dd {breaker.get('peak_drawdown_pct', 0):.2f}%",
                                {"halve": "sizes are halved today", "halt": "no new entries today; manage open positions only",
                                 "full_stop": "FULL STOP: review the drawdown, then `python main.py risk-reset` if you choose to resume"}.get(lvl, "")))
    else:
        rep.checks.append(Check("breaker", WARN, "unknown", "no breaker state recorded yet", "run a cycle"))
    return rep
