"""Tiered circuit breakers with state that survives restarts.

Checked before every recommendation is emitted (``RiskEngine.approve``):
    day drawdown  >= daily_halve_pct (3%)  -> all NEW sizes x 0.5
    day drawdown  >= daily_halt_pct  (5%)  -> no new entries today
    peak drawdown >= peak_full_stop  (18%) -> FULL STOP: no new recommendations
                                              until a manual reset
Management recommendations on open positions always flow -- reducing risk
is always allowed.

State (persisted in state.json via :class:`adesk.state.StateStore`):
``equity_peak``, ``day_start_equity`` (first observation of each day, i.e.
the prior session's last equity), ``last_equity``, ``drawdown_halt_active``
(the full stop), and an append-only list of breaker events.

A manual reset requires the exact confirmation phrase, re-bases the peak to
current equity (otherwise the stop would re-trip immediately), and is logged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

from adesk.logging_setup import get_logger
from adesk.risk.limits import HALVE_SIZE_FACTOR, RiskLimits
from adesk.state import StateStore

log = get_logger(__name__)
RESET_PHRASE = "I have reviewed the drawdown and accept the risk of resuming"


@dataclass(frozen=True)
class BreakerStatus:
    level: str                    # normal | halve | halt | full_stop
    size_factor: float
    allow_new_entries: bool
    equity: float
    day_start_equity: float
    peak: float
    daily_drawdown_pct: float
    peak_drawdown_pct: float
    reasons: tuple[str, ...] = ()
    full_stop_since: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__} | {"reasons": list(self.reasons)}


class CircuitBreakers:
    def __init__(self, limits: RiskLimits, store: StateStore) -> None:
        self.limits = limits
        self.store = store

    def update(self, equity: float, as_of: date | datetime) -> BreakerStatus:
        """Record the latest equity, persist, and return the breaker status."""
        if not equity > 0:
            raise ValueError("account equity must be positive")
        d = as_of.date() if isinstance(as_of, datetime) else as_of
        st = self.store.load()
        key = d.isoformat()
        if key not in st.day_start_equity:
            st.day_start_equity[key] = float(st.last_equity) if st.last_equity else float(equity)
        start = st.day_start_equity[key]
        st.equity_peak = max(float(st.equity_peak or 0.0), float(equity))
        st.last_equity = float(equity)
        day_dd = max(0.0, (start - equity) / start * 100)
        peak_dd = max(0.0, (st.equity_peak - equity) / st.equity_peak * 100)
        st.daily_pnl[key] = float(equity - start)
        for k in sorted(st.day_start_equity)[:-90]:          # keep ~90 days of daily history
            st.day_start_equity.pop(k, None)
        if peak_dd >= self.limits.peak_full_stop_pct and not st.drawdown_halt_active:
            st.drawdown_halt_active = True
            st.full_stop_at = datetime.now(timezone.utc).isoformat()
            st.full_stop_reason = f"drawdown {peak_dd:.2f}% from peak {st.equity_peak:,.2f} >= {self.limits.peak_full_stop_pct:g}%"
            st.breaker_events.append({"at": st.full_stop_at, "as_of": key, "event": "full_stop", "detail": st.full_stop_reason})
            log.critical("CIRCUIT BREAKER: FULL STOP", extra={"ctx": {"equity": equity, "peak": st.equity_peak, "drawdown_pct": round(peak_dd, 2)}})
        self.store.save(st)
        return self._status(st, equity, start, day_dd, peak_dd)

    def _status(self, st, equity, start, day_dd, peak_dd) -> BreakerStatus:
        L = self.limits
        if st.drawdown_halt_active:
            return BreakerStatus("full_stop", 0.0, False, equity, start, st.equity_peak, day_dd, peak_dd,
                                 (f"FULL STOP since {st.full_stop_at}: {st.full_stop_reason}. Manual reset required.",), st.full_stop_at)
        if day_dd >= L.daily_halt_pct:
            return BreakerStatus("halt", 0.0, False, equity, start, st.equity_peak, day_dd, peak_dd,
                                 (f"day drawdown {day_dd:.2f}% >= {L.daily_halt_pct:g}%: no new entries today",))
        if day_dd >= L.daily_halve_pct:
            return BreakerStatus("halve", HALVE_SIZE_FACTOR, True, equity, start, st.equity_peak, day_dd, peak_dd,
                                 (f"day drawdown {day_dd:.2f}% >= {L.daily_halve_pct:g}%: new sizes halved",))
        return BreakerStatus("normal", 1.0, True, equity, start, st.equity_peak, day_dd, peak_dd)

    def manual_reset(self, confirmation: str, equity: float, who: str = "operator") -> None:
        if confirmation != RESET_PHRASE:
            raise PermissionError(f"reset refused: confirmation must be exactly {RESET_PHRASE!r}")
        st = self.store.load()
        if not st.drawdown_halt_active:
            return
        st.breaker_events.append({"at": datetime.now(timezone.utc).isoformat(), "event": "manual_reset", "by": who,
                                  "detail": f"peak re-based from {st.equity_peak} to {equity}; previous: {st.full_stop_reason}"})
        st.drawdown_halt_active, st.full_stop_at, st.full_stop_reason = False, None, None
        st.equity_peak = float(equity)
        self.store.save(st)
        log.warning("circuit breaker manually reset", extra={"ctx": {"by": who, "new_peak": equity}})
