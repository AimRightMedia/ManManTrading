"""What the main loop records each cycle so the health bar and the silent-system alarm have something to read.

    from adesk.monitor.probes import record_cycle
    record_cycle(store, "intraday", client=ts_client, polygon=polygon_http, details={...})

All probes are READS (a quote GET, a market-status GET). The silent alarm itself must NOT depend on the loop: run
``python main.py monitor-tick`` from cron every few minutes so a dead loop is noticed by something that is alive.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from adesk.monitor.store import MonitorStore


def probe(store: MonitorStore, feed: str, fn: Any) -> bool:
    t0 = time.monotonic()
    try:
        fn()
    except Exception as exc:
        store.feed_check(feed, False, (time.monotonic() - t0) * 1000, f"{type(exc).__name__}: {str(exc)[:200]}")
        return False
    store.feed_check(feed, True, (time.monotonic() - t0) * 1000)
    return True


def record_token(store: MonitorStore, token_manager: Any) -> None:
    """Force a token read (refreshing if due) and record its freshness, or the failure."""
    try:
        token_manager.get_token()
        tok = token_manager.current
        exp = datetime.fromtimestamp(tok.expires_at, timezone.utc) if tok is not None and isinstance(tok.expires_at, (int, float)) else None
        store.token_event(True, expires_at=exp)
    except Exception as exc:
        store.token_event(False, error=f"{type(exc).__name__}: {str(exc)[:300]}")


def record_cycle(store: MonitorStore, kind: str, client: Any | None = None, polygon: Any | None = None, proxy: str = "SPY",
                 details: dict[str, Any] | None = None, ok: bool = True) -> None:
    if client is not None:
        record_token(store, client.token_manager)
        probe(store, "tradestation", lambda: client.get_quotes([proxy]))
    if polygon is not None:
        before = getattr(polygon, "request_count", 0)
        probe(store, "polygon", lambda: polygon.get("/v1/marketstatus/now"))
        store.usage("polygon_calls", max(getattr(polygon, "request_count", before + 1) - before, 1))
    store.heartbeat(kind, ok, details)
