"""Alerts: only for things that need a DECISION TODAY, each with the action to take and a link to the page.

An alert system that cries wolf gets muted, and then you miss the real one. So:

* detectors only fire on decision-requiring conditions (see :data:`KINDS`);
* URGENT kinds (stops, breakers, naked legs, a dead token, a limit breach, a silent system) go out immediately;
  everything else waits for the next DIGEST (at most one every ``digest_interval_minutes``);
* the same condition (same ``key``) alerts once per ``dedupe_hours`` -- unless its STATE changes (e.g. a breaker
  goes from halve to halt), which re-alerts;
* a storm valve caps urgent sends per hour; overflow folds into the digest instead of being lost.

Every alert is recorded in the monitor store (sent / queued / deduped), so the dashboard can show what was said.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from adesk.report.channels import Message

#: kind -> (urgent?, dashboard page)
KINDS: dict[str, tuple[bool, str]] = {
    "stop_hit": (True, "positions"),
    "breaker_trip": (True, "risk"),
    "unpaired_leg": (True, "positions"),
    "limit_breach": (True, "risk"),
    "token_failure": (True, "overview"),
    "system_silent": (True, "overview"),
    "profit_target": (False, "positions"),
    "dte_floor": (False, "positions"),
    "new_high_conviction": (False, "recommendations"),
    "feed_failure": (False, "overview"),
    "regime_change": (False, "regime"),
}


@dataclass
class Alert:
    kind: str
    key: str                       # identity of the CONDITION (dedupe unit)
    title: str
    detail: str
    action: str                    # what to do -- every alert has one
    state: str = ""                # a change of state re-alerts inside the dedupe window
    link: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def urgent(self) -> bool:
        return KINDS[self.kind][0]

    @property
    def page(self) -> str:
        return KINDS[self.kind][1]

    def fingerprint(self) -> str:
        return hashlib.sha1(f"{self.kind}|{self.key}|{self.state}".encode()).hexdigest()[:16]

    def line(self) -> str:
        return f"{'🚨 ' if self.urgent else ''}{self.title}\n   {self.detail}\n   ➜ {self.action}" + (f"\n   {self.link}" if self.link else "")


@dataclass(frozen=True)
class AlertConfig:
    high_conviction_threshold: float = 0.75
    regime_change_min_confidence: float = 0.70
    risk_utilization_warn_pct: float = 100.0
    digest_interval_minutes: int = 60
    dedupe_hours: float = 24.0
    reescalate_on_change: bool = True
    max_urgent_per_hour: int = 12
    dashboard_url: str = ""

    @classmethod
    def from_config(cls, config: Any) -> AlertConfig:
        d = config.section("delivery")
        a = dict(d.get("alerts") or {})
        kw = {k: v for k, v in a.items() if k in cls.__dataclass_fields__}
        return cls(**kw, dashboard_url=d.get("dashboard_url", ""))

    def link(self, page: str) -> str:
        return f"{self.dashboard_url.rstrip('/')}/?page={page}" if self.dashboard_url else f"(dashboard page: {page})"


# ====================================================================================== detectors
def _mk(cfg: AlertConfig, kind: str, key: str, title: str, detail: str, action: str, state: str = "", **data: Any) -> Alert:
    return Alert(kind, key, title, detail, action, state, cfg.link(KINDS[kind][1]), data)


def from_slate(slate: dict[str, Any] | None, cfg: AlertConfig, sizes: dict[str, int] | None = None) -> list[Alert]:
    out = []
    for e in (slate or {}).get("entries", []):
        if float(e.get("conviction") or 0) < cfg.high_conviction_threshold:
            continue
        t = e["trade"]
        if e["kind"] == "option":
            legs = " / ".join(f"{'+' if l['quantity'] > 0 else '-'}{l['right'][0].upper()}{l['strike']:g} {str(l['expiration'])[:10]}" for l in t.get("legs", []))
            what = f"{t.get('structure')} {legs}, max loss ${t.get('economics', {}).get('max_loss', 0):,.0f}"
        else:
            what = f"{t.get('direction', 'long')} entry {t.get('entry'):.2f}, stop {t.get('stop'):.2f}, target {t.get('target'):.2f}"
        size = (sizes or {}).get(e["recommendation_id"])
        out.append(_mk(cfg, "new_high_conviction", f"rec:{e['recommendation_id']}", f"New idea #{e['rank']}: {e['symbol']} (conviction {e['conviction']:.2f})",
                       what + (f", size {size}" if size else ""), f"review and decide whether to enter {e['symbol']} today (rank {e['rank']} on the slate)",
                       recommendation_id=e["recommendation_id"]))
    return out


def from_reviews(reviews: Iterable[Any], cfg: AlertConfig) -> list[Alert]:
    out = []
    for r in reviews:
        pos = f"{r.quantity}x {r.symbol} {r.structure}"
        pnl = f"P&L ${r.unrealized_pnl:+,.2f}" if math.isfinite(r.unrealized_pnl) else ""
        if r.action == "close_naked" or any(a["code"] == "UNPAIRED_SHORT_LEG" for a in r.alerts):
            out.append(_mk(cfg, "unpaired_leg", f"naked:{r.key}", f"NAKED short leg: {pos}", f"{r.reason}. {pnl}".strip(),
                           f"buy back the short leg (or add a protective long) at the open -- {r.symbol}"))
            continue
        if r.action == "close_stop":
            out.append(_mk(cfg, "stop_hit", f"stop:{r.key}", f"STOP hit: {pos}", f"{r.reason}. {pnl}".strip(), f"close {pos} at the open", state=r.action))
        elif r.action == "close_target":
            out.append(_mk(cfg, "profit_target", f"target:{r.key}", f"Profit target reached: {pos}", f"{r.reason}. {pnl}".strip(),
                           f"close {pos} to bank the gain (or decide to let it run under the trailing plan)", state=r.action))
        if r.action == "close_dte_floor" or any(a["code"] == "INSIDE_MANAGE_DTE_FLOOR" for a in r.alerts):
            out.append(_mk(cfg, "dte_floor", f"dte:{r.key}", f"DTE floor: {pos} at {r.dte} DTE", r.reason, f"close or roll {pos} before the close today"))
    return out


def from_risk(report: dict[str, Any] | None, cfg: AlertConfig) -> list[Alert]:
    if not report:
        return []
    out = []
    b = report.get("breaker") or {}
    lvl = b.get("level", "normal")
    if lvl != "normal":
        act = {"halve": "new entries are sized at half today -- review open risk", "halt": "no new entries today: manage open positions only",
               "full_stop": "FULL STOP: review the drawdown; resume only via `python main.py risk-reset`"}.get(lvl, "review risk")
        out.append(_mk(cfg, "breaker_trip", f"breaker:{report['as_of']}", f"Circuit breaker: {lvl.upper()}",
                       f"day drawdown {b.get('daily_drawdown_pct', 0):.2f}%, from peak {b.get('peak_drawdown_pct', 0):.2f}%. " + "; ".join(b.get("reasons") or []),
                       act, state=lvl))
    for name, u in (report.get("utilization") or {}).items():
        if float(u["pct"]) > cfg.risk_utilization_warn_pct + 1e-6:
            out.append(_mk(cfg, "limit_breach", f"limit:{name}", f"Risk limit breached: {name} at {u['pct']:.1f}%",
                           f"used ${u['used']:,.2f} vs limit ${u['limit']:,.2f}", f"reduce {name} exposure today (close or shrink the largest contributor)",
                           state=f"{int(float(u['pct']) // 10) * 10}"))
    return out


def from_health(store: Any, now: datetime, cfg: AlertConfig, silent: Any | None = None) -> list[Alert]:
    out = []
    t = store.last_token()
    if t is not None and not t["ok"]:
        out.append(_mk(cfg, "token_failure", "token", "TradeStation token refresh FAILED", t.get("error") or "refresh rejected",
                       "re-run `python main.py login` -- until then no live data, no sync, no recommendations"))
    for feed in ("tradestation", "polygon"):
        f = store.last_feed(feed)
        if f is not None and not f["ok"]:
            out.append(_mk(cfg, "feed_failure", f"feed:{feed}", f"Data feed down: {feed}", f.get("error") or "probe failed",
                           f"check {feed} status/credentials; treat today's output as stale until it recovers"))
    if silent is not None and silent.status == "bad":
        out.append(_mk(cfg, "system_silent", f"silent:{silent.value}", "SYSTEM SILENT: a scheduled cycle did not complete", f"{silent.value}. {silent.detail}",
                       silent.action or "check the main loop process and its log, then restart it"))
    return out


def from_regime(regime_log: Any, cfg: AlertConfig) -> list[Alert]:
    if regime_log is None or len(regime_log) < 2:
        return []
    days = regime_log.assign(d=regime_log["ts"].dt.date).groupby("d").last()
    if len(days) < 2:
        return []
    prev, cur = days.iloc[-2], days.iloc[-1]
    if prev["label"] == cur["label"] or float(cur["confidence"]) < cfg.regime_change_min_confidence:
        return []
    return [_mk(cfg, "regime_change", f"regime:{days.index[-1]}", f"Regime change: {prev['label']} -> {cur['label']} (confidence {cur['confidence']:.0%})",
                f"probabilities: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(cur["probs"].items(), key=lambda kv: -kv[1])),
                f"review open positions whose thesis assumed '{prev['label']}'; the next slate is built for '{cur['label']}'", state=str(cur["label"]))]


def detect_all(data: Any, store: Any, now: datetime, cfg: AlertConfig, live: bool = False, silent: Any | None = None) -> list[Alert]:
    rep = data.risk_report()
    sizes = {a["recommendation_id"]: int(a["units"]) for a in (rep or {}).get("approved", [])}
    return [*from_health(store, now, cfg, silent), *from_risk(rep, cfg), *from_reviews(data.reviews(live), cfg), *from_slate(data.slate(), cfg, sizes),
            *from_regime(data.regime_log(), cfg)]


# ====================================================================================== the alerter
@dataclass
class SubmitResult:
    sent: list[Alert] = field(default_factory=list)          # urgent, delivered immediately
    queued: list[Alert] = field(default_factory=list)        # waiting for the digest
    deduped: list[Alert] = field(default_factory=list)       # same condition already alerted inside the window
    deliveries: list[Any] = field(default_factory=list)


class Alerter:
    def __init__(self, store: Any, channels: Any, cfg: AlertConfig) -> None:
        self.store, self.channels, self.cfg = store, channels, cfg

    def process(self, alerts: Iterable[Alert], now: datetime | None = None) -> SubmitResult:
        now = now or datetime.now(timezone.utc)
        res = SubmitResult()
        window = now - timedelta(hours=self.cfg.dedupe_hours)
        seen: set[str] = set()
        for a in alerts:
            if a.key in seen:
                continue
            seen.add(a.key)
            payload = {**asdict(a), "fingerprint": a.fingerprint(), "urgent": a.urgent}
            prev = self.store.alert_last(a.key, window)
            if prev is not None and (not self.cfg.reescalate_on_change or prev["payload"].get("fingerprint") == a.fingerprint()):
                self.store.alert_add(a.key, a.kind, "urgent" if a.urgent else "normal", "deduped", payload, ts=now)
                res.deduped.append(a)
                continue
            if a.urgent and self.store.alerts_sent_since(now - timedelta(hours=1), "urgent") < self.cfg.max_urgent_per_hour:
                d = self.channels.deliver(Message("alert", a.title, f"{a.detail}\n\nACTION: {a.action}", "urgent", a.link, meta={"kind": a.kind, "key": a.key}))
                ok = any(x.ok for x in d) or not d
                for x in d:
                    self.store.delivery("alert", x.channel, x.ok, x.detail, ts=now)
                self.store.alert_add(a.key, a.kind, "urgent", "sent" if ok else "queued", payload, ts=now, sent_at=now if ok else None)
                (res.sent if ok else res.queued).append(a)
                res.deliveries += d
            else:
                self.store.alert_add(a.key, a.kind, "urgent" if a.urgent else "normal", "queued", payload, ts=now)
                res.queued.append(a)
        return res

    def digest_due(self, now: datetime) -> bool:
        last = self.store.last_digest()
        return last is None or now - last >= timedelta(minutes=self.cfg.digest_interval_minutes)

    def flush_digest(self, now: datetime | None = None, force: bool = False) -> Message | None:
        """Send everything queued as ONE message (if the interval has elapsed, or ``force``)."""
        now = now or datetime.now(timezone.utc)
        q = self.store.alerts_queued()
        if not q or not (force or self.digest_due(now)):
            return None
        order = {k: i for i, k in enumerate(KINDS)}
        q.sort(key=lambda r: (order.get(r["kind"], 99), r["created"]))
        lines = []
        for r in q:
            p = r["payload"]
            lines.append(f"- **{p['title']}** — {p['detail']}\n  ➜ {p['action']}" + (f" ({p['link']})" if p.get("link") else ""))
        msg = Message("digest", f"adesk digest: {len(q)} item(s) needing a decision today", "\n".join(lines), "normal",
                      self.cfg.link("overview"), meta={"count": len(q)})
        d = self.channels.deliver(msg)
        ok = any(x.ok for x in d) or not d
        for x in d:
            self.store.delivery("digest", x.channel, x.ok, x.detail, ts=now)
        if ok:
            self.store.alert_mark_sent([r["id"] for r in q], now)
        return msg


def run_alert_cycle(data: Any, store: Any, channels: Any, cfg: AlertConfig, now: datetime | None = None, live: bool = False,
                    silent: Any | None = None) -> tuple[SubmitResult, Message | None]:
    now = now or datetime.now(timezone.utc)
    al = Alerter(store, channels, cfg)
    res = al.process(detect_all(data, store, now, cfg, live, silent), now)
    return res, al.flush_digest(now)


__all__ = ["Alert", "AlertConfig", "Alerter", "KINDS", "detect_all", "run_alert_cycle", "date"]
