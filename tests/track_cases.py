"""Checkpoint 2 cases: exact, one strike off, two days late at a different size, manual, never taken."""

from __future__ import annotations

from datetime import date
from typing import Any

from adesk.track.positions import parse_positions, reassemble
from adesk.track.recs import RecRecord
from track_fakes import opt, stk

AS_OF = date(2026, 11, 30)


def _pleg(sym: str, right: str, k: float, exp: date, q: int, mid: float, half: float = 0.05) -> dict[str, Any]:
    return {"symbol": f"{sym} {exp:%y%m%d}{right[0].upper()}{k:g}", "right": right, "strike": k, "expiration": exp, "bid": mid - half, "ask": mid + half,
            "mid": mid, "quantity": q}


def recommendations() -> list[RecRecord]:
    e1 = date(2026, 12, 31)
    e2 = date(2027, 1, 15)
    pcs = dict(kind="option", sleeve="income", strategy="put_credit_spread", structure="put_credit_spread", direction=1, regime="range",
               exit_plan={"kind": "credit", "profit_target_value": 0.525, "stop_value": 2.10, "time_exit_dte": 21, "time_exit_leg": "all"})
    return [
        RecRecord("REC-EXACT", date(2026, 11, 2), "SPY", conviction=0.7, quant_conviction=0.7, sized_quantity=2, quant_sized_quantity=2,
                  entry_price=-1.05, legs=[_pleg("SPY", "put", 560, e1, -1, 3.10), _pleg("SPY", "put", 555, e1, 1, 2.05)], **pcs),
        RecRecord("REC-STRIKE", date(2026, 11, 4), "QQQ", conviction=0.5, quant_conviction=0.6, analyst_multiplier=0.83, sized_quantity=1,
                  quant_sized_quantity=1, entry_price=-1.00, legs=[_pleg("QQQ", "put", 450, e2, -1, 2.90), _pleg("QQQ", "put", 440, e2, 1, 1.90)], **pcs),
        RecRecord("REC-LATE", date(2026, 11, 3), "MSFT", "equity", "equity", "trend_pullback", "equity_long", 1, conviction=0.6, quant_conviction=0.6,
                  sized_quantity=50, quant_sized_quantity=50, entry_price=405.0, stop=390.0, target=440.0, horizon_days=20, regime="bull"),
        RecRecord("REC-SKIP", date(2026, 11, 9), "IWM", "equity", "equity", "breakout", "equity_long", 1, conviction=0.4, quant_conviction=0.4,
                  sized_quantity=30, quant_sized_quantity=30, entry_price=230.0, stop=222.0, target=250.0, horizon_days=20, regime="bull"),
        RecRecord("REC-VETO", date(2026, 11, 9), "NFLX", "equity", "equity", "breakout", "equity_long", 1, status="vetoed", conviction=0.0,
                  quant_conviction=0.5, analyst_status="vetoed", analyst_multiplier=0.0, sized_quantity=0, quant_sized_quantity=12, entry_price=900.0,
                  stop=860.0, target=980.0, horizon_days=20, regime="bull"),
    ]


def holdings():
    rows = [
        opt("SPY 261231P560", -2, 3.10, 1.40, 1.50, ts="2026-11-02T20:00:00Z"),       # exact: same strikes, size, day, price
        opt("SPY 261231P555", 2, 2.05, 0.95, 1.05, ts="2026-11-02T20:00:00Z"),
        opt("QQQ 270115P455", -1, 3.40, 2.10, 2.20, ts="2026-11-04T20:00:00Z"),       # one strike (5) higher on both legs
        opt("QQQ 270115P445", 1, 2.30, 1.30, 1.40, ts="2026-11-04T20:00:00Z"),
        stk("MSFT", 40, 410.0, 422.5, ts="2026-11-05T15:00:00Z"),                     # 2 days late, 40 vs 50 shares, paid 410 vs 405
        opt("TSLA 261218P300", -3, 6.00, 7.40, 7.80, ts="2026-11-10T19:30:00Z"),      # manual: nothing recommended it
    ]
    eq, legs, _ = parse_positions(rows)
    return [*eq, *reassemble(legs, eq, cash=0.0)]


# --------------------------------------------------------------------------- checkpoint 4 cases
def monitor_cases():
    """A snapshot with: a spread past its profit target, one past its stop, one inside the DTE floor, an equity past
    its stop, an equity past its target, a naked short leg, and an unmatched (manual) position -- plus their recommendations."""
    from datetime import datetime, timezone

    from adesk.track.positions import AccountSnapshot

    now = datetime(2026, 11, 30, 21, tzinfo=timezone.utc)
    e_far, e_near = date(2027, 1, 15), date(2026, 12, 10)
    plan = {"kind": "credit", "profit_target_value": 0.50, "stop_value": 2.00, "time_exit_dte": 21, "time_exit_leg": "all"}
    pcs = dict(kind="option", sleeve="income", strategy="put_credit_spread", structure="put_credit_spread", direction=1, regime="range", exit_plan=plan,
               conviction=0.6, quant_conviction=0.6, sized_quantity=1, quant_sized_quantity=1, entry_price=-1.00)

    def spread(sym, k, exp, d0):
        return RecRecord(f"M-{sym}", d0, sym, legs=[_pleg(sym, "put", k, exp, -1, 3.0), _pleg(sym, "put", k - 5, exp, 1, 2.0)], **pcs)

    d0 = date(2026, 11, 2)
    recs = [spread("AAA", 100, e_far, d0), spread("BBB", 100, e_far, d0), spread("CCC", 100, e_near, date(2026, 10, 20)),
            RecRecord("M-EQS", d0, "EQS", "equity", "equity", "breakout", "equity_long", 1, conviction=0.5, quant_conviction=0.5, sized_quantity=50,
                      quant_sized_quantity=50, entry_price=50.0, stop=46.0, target=60.0, horizon_days=20),
            RecRecord("M-EQT", d0, "EQT", "equity", "equity", "breakout", "equity_long", 1, conviction=0.5, quant_conviction=0.5, sized_quantity=50,
                      quant_sized_quantity=50, entry_price=50.0, stop=46.0, target=60.0, horizon_days=20)]
    ts = "2026-11-02T20:00:00Z"
    rows = [
        opt("AAA 270115P100", -1, 3.00, 0.55, 0.65, ts), opt("AAA 270115P95", 1, 2.00, 0.25, 0.35, ts),    # cost to close 0.30 <= 0.50 target
        opt("BBB 270115P100", -1, 3.00, 5.90, 6.10, ts), opt("BBB 270115P95", 1, 2.00, 3.60, 3.80, ts),    # cost to close 2.30 >= 2.00 stop
        opt("CCC 261210P100", -1, 3.00, 2.45, 2.55, "2026-10-20T20:00:00Z"), opt("CCC 261210P95", 1, 2.00, 1.45, 1.55, "2026-10-20T20:00:00Z"),  # 10 DTE
        stk("EQS", 50, 50.0, 45.0, ts),                                                                   # through the 46 stop
        stk("EQT", 50, 50.0, 61.0, ts),                                                                   # past the 60 target
        opt("TSLA 261218P300", -3, 6.00, 7.40, 7.80, ts),                                                 # naked
        stk("ZZZ", 10, 20.0, 21.0, ts),                                                                   # manual
    ]
    eq, legs, _ = parse_positions(rows)
    snap = AccountSnapshot(now, "SIM", 100_000, 150_000, 0.0, eq, reassemble(legs, eq, cash=0.0), legs)
    return snap, recs
