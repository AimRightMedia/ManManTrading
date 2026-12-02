"""CLI handlers: dashboard, brief, alerts, recap, health, monitor-tick (cron entry point)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any


def _parts(config: Any) -> tuple[Any, Any, Any]:
    from adesk.monitor.data import DashboardData
    from adesk.monitor.store import MonitorStore
    from adesk.report.channels import Channels

    return DashboardData(config), MonitorStore(config.path("paths.monitor_db")), Channels.from_config(config)


def _llm(config: Any) -> Any | None:
    a = config.section("analyst")
    if not a.get("enabled"):
        return None
    from adesk.analyst.client import AnthropicClient

    return AnthropicClient(config.secrets.anthropic_api_key, float(a.get("request_timeout_seconds", 60)))


def dashboard(settings: Path | None, env_file: Path | None, live: bool) -> int:
    app = Path(__file__).with_name("app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true", "--"]
    if settings:
        cmd += ["--settings", str(settings)]
    if env_file:
        cmd += ["--env-file", str(env_file)]
    if live:
        cmd.append("--live")
    return subprocess.call(cmd)


def brief(config: Any, day: date | None = None, deliver: bool = True, emit: Any = print) -> int:
    from adesk.report.brief import archive_brief, generate_brief, publish_brief

    data, store, ch = _parts(config)
    day = day or datetime.now(timezone.utc).date()
    if deliver:
        b = publish_brief(day, config, ch, store, data, _llm(config))
    else:
        b = generate_brief(day, config, data, _llm(config))
        archive_brief(b, config, store)
        emit(b.markdown)
    emit(f"brief archived: {b.paths['md']} (narrative: {b.narrative.source}" + (f", {len(b.narrative.issues)} invented number(s) rejected" if b.narrative.issues else "") + ")")
    return 0


def health(config: Any, emit: Any = print) -> int:
    from adesk.monitor.dashboard import health_check

    h = health_check(config)
    for c in sorted(h["checks"], key=lambda c: {"bad": 0, "warn": 1, "ok": 2}[c["status"]]):
        emit(f"[{c['status'].upper():<4}] {c['name']:<18} {c['value']}  {c['detail']}" + (f"\n        -> {c['action']}" if c["action"] else ""))
    return 1 if h["status"] == "bad" else 0


def alerts(config: Any, emit: Any = print) -> int:
    from adesk.monitor.alerts import AlertConfig, run_alert_cycle
    from adesk.monitor.health import HealthConfig, silent_check

    data, store, ch = _parts(config)
    now = datetime.now(timezone.utc)
    res, digest = run_alert_cycle(data, store, ch, AlertConfig.from_config(config), now, silent=silent_check(store, now, HealthConfig.from_config(config)))
    emit(f"alerts: {len(res.sent)} urgent sent, {len(res.queued)} queued, {len(res.deduped)} deduped; digest {'sent' if digest else 'not due'}")
    return 0


def recap(config: Any, day: date | None = None, emit: Any = print) -> int:
    from adesk.monitor.health import HealthConfig, health_report
    from adesk.report.eod import publish_recap

    data, store, ch = _parts(config)
    day = day or datetime.now(timezone.utc).date()
    h = health_report(store, datetime.now(timezone.utc), HealthConfig.from_config(config), breaker=(data.risk_report() or {}).get("breaker"))
    r = publish_recap(day, config, ch, store, data, health=h)
    emit(f"recap archived: {r.paths['md']}")
    return 0


def monitor_tick(config: Any, now: datetime | None = None, emit: Any = print) -> int:
    """Run from cron every few minutes, INDEPENDENT of the main loop: alerts (incl. the silent-system alarm),
    the digest, and the brief / recap when they are due."""
    from adesk.monitor.alerts import AlertConfig, run_alert_cycle
    from adesk.monitor.health import HealthConfig, silent_check
    from adesk.report.brief import brief_due, publish_brief
    from adesk.report.eod import publish_recap, recap_due

    data, store, ch = _parts(config)
    now = now or datetime.now(timezone.utc)
    sil = silent_check(store, now, HealthConfig.from_config(config))
    res, digest = run_alert_cycle(data, store, ch, AlertConfig.from_config(config), now, silent=sil)
    emit(f"{now:%H:%M} alerts sent {len(res.sent)} queued {len(res.queued)} deduped {len(res.deduped)}; digest {'sent' if digest else '-'}; cycle {sil.status}")
    d = brief_due(now, config, store)
    if d is not None:
        publish_brief(d, config, ch, store, data, _llm(config))
        emit(f"brief {d} published")
    d = recap_due(now, config, store)
    if d is not None:
        publish_recap(d, config, ch, store, data)
        emit(f"recap {d} published")
    return 0
