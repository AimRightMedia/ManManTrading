"""Every-cycle review of open positions against their exit plans -> ADVISORY management recommendations.

Nothing here closes anything: the output is text for a human. Option structures are evaluated with the same
``evaluate_open_structure`` the backtester and slate use; equities with ``manage_position``. A matched position's
exit plan is RE-ANCHORED to your actual fill (same profit-target / stop percentages, applied to the credit or debit
you really got). Unmatched (manual) positions get the system's default plan and are flagged.

Alerts: past profit target, past stop, inside MANAGE_DTE_FLOOR, unpaired (naked) option leg, unmatched position.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from adesk.greeks.black_scholes import bs_greeks, implied_vol
from adesk.greeks.structure_math import Leg
from adesk.signals.levels import LevelRules, OpenPosition, manage_position
from adesk.structures import rules as R
from adesk.structures.engine import OpenStructure, evaluate_open_structure
from adesk.track.match import MatchConfig, match_position_to_recommendation
from adesk.track.positions import CRITICAL, INFO, WARNING, AccountSnapshot, EquityHolding, OptionStructure
from adesk.track.recs import RecRecord

ACTIONS = ("hold", "close_target", "close_stop", "close_dte_floor", "close_time", "roll", "adjust_stop", "close_naked", "review")
_MAP = {"close_profit": "close_target", "close_stop": "close_stop", "close_dte_floor": "close_dte_floor", "close_time": "close_time",
        "roll": "roll", "close_thesis": "close_time", "review": "review", "hold": "hold"}


@dataclass
class PositionReview:
    key: str
    symbol: str
    kind: str
    structure: str
    quantity: int
    action: str
    reason: str
    severity: str
    recommendation_id: str | None
    unrealized_pnl: float
    days_held: int | None
    dte: int | None
    mark: float
    greeks: dict[str, float] = field(default_factory=dict)
    plan_source: str = ""
    alerts: list[dict[str, str]] = field(default_factory=list)
    plan: dict[str, Any] = field(default_factory=dict)       # kind, target, stop, distance to each (in the plan's units), legs

    def line(self) -> str:
        dte = f" {self.dte} DTE" if self.dte is not None else ""
        held = f" held {self.days_held}d" if self.days_held is not None else ""
        g = (" | delta {delta:+.0f} gamma {gamma:+.1f} theta {theta:+.1f} vega {vega:+.1f}".format(**self.greeks)) if self.greeks else ""
        return (f"{self.action.upper():<16} {self.quantity}x {self.symbol} {self.structure}{dte}{held} | P&L ${self.unrealized_pnl:+,.2f}{g}\n"
                f"{'':<17}reason: {self.reason}  [{self.plan_source}{', rec ' + self.recommendation_id if self.recommendation_id else ''}]")


def _days(opened: datetime | None, as_of: date) -> int | None:
    return None if opened is None else (as_of - (opened.date() if isinstance(opened, datetime) else opened)).days


def _rescaled_plan(rec: RecRecord | None, s: OptionStructure) -> tuple[R.ExitPlan, str]:
    actual = abs(s.entry_net)
    widths = [max(l.strike for l in s.legs if l.right == r) - min(l.strike for l in s.legs if l.right == r) for r in {l.right for l in s.legs}]
    width = max(widths) if widths else 0.0
    if rec is not None and rec.exit_plan:
        p = R.ExitPlan(**{k: v for k, v in rec.exit_plan.items() if k in {f.name for f in dataclasses.fields(R.ExitPlan)}})
        modeled = abs(rec.entry_price)
        if modeled > 0 and actual > 0:
            k = actual / modeled
            tgt, stop = p.profit_target_value * k, p.stop_value * k
            if p.kind == "credit" and width:
                stop = min(stop, width)
            return dataclasses.replace(p, profit_target_value=tgt, stop_value=stop), "plan re-anchored to your fill"
        return p, "recommendation's plan"
    if s.credit:
        return R.credit_exit_plan(actual, width or actual * 3, 50, 1.0, 21), "DEFAULT plan (no recommendation)"
    return R.debit_exit_plan(actual, max(width - actual, actual), 50, 50, 21, short_leg_governs=s.shape == "diagonal"), "DEFAULT plan (no recommendation)"


def _greeks(s: OptionStructure, spot: float | None, as_of: date, rate: float) -> dict[str, float]:
    if spot is None or not math.isfinite(spot):
        return {}
    tot = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    for l in s.legs:
        T = max((l.expiration - as_of).days, 0.5) / 365.0
        iv = implied_vol(l.mark, spot, l.strike, T, rate, 0.0, l.right)
        sig = iv.iv if getattr(iv, "iv", None) and math.isfinite(iv.iv) else None
        if sig is None:
            return {}
        g = bs_greeks(spot, l.strike, T, rate, 0.0, sig, l.right)
        n = l.ratio * s.quantity * 100
        tot["delta"] += g.delta * n
        tot["gamma"] += g.gamma * n
        tot["theta"] += g.theta * n
        tot["vega"] += g.vega * n
    return tot


def _chain_from_marks(s: OptionStructure) -> pd.DataFrame:
    return pd.DataFrame([{"right": l.right, "strike": l.strike, "expiration": l.expiration, "mid": float(l.mark)} for l in s.legs])


def evaluate_open_positions(snapshot: AccountSnapshot, history: Sequence[RecRecord], as_of: date | None = None,
                            chain_fn: Callable[[str, date], pd.DataFrame] | None = None, bars_fn: Callable[[str], pd.DataFrame] | None = None,
                            spot_fn: Callable[[str], float] | None = None, matches: dict[str, str] | None = None,
                            cfg: MatchConfig = MatchConfig(), rate: float = 0.04) -> list[PositionReview]:
    """One review per holding. ``chain_fn`` (current chain) and ``bars_fn`` (daily bars) are optional: without them the
    broker's own position marks are used and equity stops are checked against the last price."""
    as_of = as_of or snapshot.as_of.date()
    recs = {r.recommendation_id: r for r in history}
    matches = dict(matches or {})
    out: list[PositionReview] = []
    for h in snapshot.holdings:
        rid = matches.get(h.key)
        if rid is None:
            m = match_position_to_recommendation(h, history, cfg)
            rid = m.recommendation_id if m else None
        rec = recs.get(rid) if rid else None
        alerts: list[dict[str, str]] = []
        if rec is None:
            alerts.append({"severity": WARNING, "code": "UNMATCHED_POSITION", "message": "no recommendation produced this position (manual trade): default management only"})
        out.append(_review_option(h, rec, as_of, chain_fn, spot_fn, rate, alerts) if isinstance(h, OptionStructure)
                   else _review_equity(h, rec, as_of, bars_fn, alerts))
    order = {CRITICAL: 0, WARNING: 1, INFO: 2}
    return sorted(out, key=lambda r: (order.get(r.severity, 3), r.action == "hold", r.symbol))


def _review_option(s: OptionStructure, rec: RecRecord | None, as_of: date, chain_fn: Any, spot_fn: Any, rate: float, alerts: list[dict[str, str]]) -> PositionReview:
    dte = s.min_dte(as_of)
    alerts = alerts + [f for f in s.flags if f["severity"] != INFO]
    spot = spot_fn(s.underlying) if spot_fn else None
    greeks = _greeks(s, spot, as_of, rate)
    base = dict(key=s.key, symbol=s.underlying, kind="option", structure=s.structure, quantity=s.quantity, recommendation_id=rec.recommendation_id if rec else None,
                days_held=_days(s.opened_at, as_of), dte=dte, greeks=greeks)
    if s.naked:
        if dte <= R.MANAGE_DTE_FLOOR:
            alerts.append({"severity": CRITICAL, "code": "INSIDE_MANAGE_DTE_FLOOR", "message": f"{dte} DTE <= {R.MANAGE_DTE_FLOOR}"})
        legs = [{"symbol": l.symbol, "right": l.right, "strike": l.strike, "expiration": l.expiration.isoformat(), "ratio": l.ratio,
                 "avg_price": l.avg_price, "mark": l.mark, "dte": (l.expiration - as_of).days} for l in s.legs]
        return PositionReview(**base, action="close_naked", severity=CRITICAL, unrealized_pnl=s.unrealized_pnl, mark=s.mark_net, plan_source="none",
                              reason=f"unpaired short {s.legs[0].right} -- undefined risk; buy it back or add a protective long leg now", alerts=alerts,
                              plan={"kind": "none", "legs": legs})
    plan, src = _rescaled_plan(rec, s)
    legs = [Leg(l.right, l.strike, l.ratio, abs(l.avg_price), l.expiration, symbol=l.symbol) for l in s.legs]
    os_ = OpenStructure(rec.recommendation_id if rec else s.key, s.underlying, s.structure, rec.sleeve if rec else "manual", legs,
                        (s.opened_at.date() if s.opened_at else as_of), plan, rec.regime if rec else "")
    chain = chain_fn(s.underlying, as_of) if chain_fn else _chain_from_marks(s)
    m = evaluate_open_structure(os_, chain, as_of)
    action = _MAP.get(m.action, m.action)
    pnl = m.pnl * s.quantity if math.isfinite(m.pnl) else s.unrealized_pnl
    if dte <= R.MANAGE_DTE_FLOOR:
        alerts.append({"severity": CRITICAL if os_.sleeve == "income" else WARNING, "code": "INSIDE_MANAGE_DTE_FLOOR",
                       "message": f"{dte} DTE <= MANAGE_DTE_FLOOR {R.MANAGE_DTE_FLOOR}: close or roll"})
    if action == "close_target":
        alerts.append({"severity": INFO, "code": "PAST_PROFIT_TARGET", "message": m.reason})
    if action == "close_stop":
        alerts.append({"severity": WARNING, "code": "PAST_STOP", "message": m.reason})
    sev = CRITICAL if any(a["severity"] == CRITICAL for a in alerts) else m.severity
    mk = m.mark if math.isfinite(m.mark) else math.nan
    if plan.kind == "credit":      # mark = cost to close: falls toward the target, rises toward the stop
        dist_t, dist_s = mk - plan.profit_target_value, plan.stop_value - mk
    else:                          # mark = value: rises toward the target, falls toward the stop
        dist_t, dist_s = plan.profit_target_value - mk, mk - plan.stop_value
    info = {"kind": plan.kind, "entry": abs(s.entry_net), "mark": mk, "target": plan.profit_target_value, "stop": plan.stop_value,
            "to_target": dist_t, "to_stop": dist_s, "time_exit_dte": plan.time_exit_dte, "description": plan.description,
            "legs": [{"symbol": l.symbol, "right": l.right, "strike": l.strike, "expiration": l.expiration.isoformat(), "ratio": l.ratio,
                      "avg_price": l.avg_price, "mark": l.mark, "dte": (l.expiration - as_of).days} for l in s.legs]}
    return PositionReview(**base, action=action, severity=sev, reason=m.reason, unrealized_pnl=pnl, mark=m.mark, plan_source=src, alerts=alerts, plan=info)


def _review_equity(e: EquityHolding, rec: RecRecord | None, as_of: date, bars_fn: Any, alerts: list[dict[str, str]]) -> PositionReview:
    base = dict(key=e.key, symbol=e.symbol, kind="equity", structure="equity_long" if e.quantity > 0 else "equity_short", quantity=e.quantity,
                recommendation_id=rec.recommendation_id if rec else None, days_held=_days(e.opened_at, as_of), dte=None,
                unrealized_pnl=e.unrealized_pnl if math.isfinite(e.unrealized_pnl) else (e.last - e.avg_price) * e.quantity, mark=e.last,
                greeks={"delta": float(e.quantity), "gamma": 0.0, "theta": 0.0, "vega": 0.0})
    if rec is None or not math.isfinite(rec.stop):
        return PositionReview(**base, action="review", severity=WARNING, reason="no recommendation / exit plan: set a stop and target manually",
                              plan_source="none", alerts=alerts)
    sign = 1 if e.quantity > 0 else -1
    stop = rec.payload.get("current_stop", rec.stop)
    pos = OpenPosition(e.symbol, "long" if sign > 0 else "short", e.avg_price, rec.stop, stop, rec.target,
                       e.opened_at.date() if e.opened_at else rec.as_of, rec.recommendation_id)
    if bars_fn is not None:
        rules = LevelRules(max_holding_days=int(rec.horizon_days or LevelRules.max_holding_days))
        m = manage_position(pos, bars_fn(e.symbol), as_of, rules)
        if m.action == "exit":
            action = "close_stop" if "stop" in m.reason.split("(")[0] and "target" not in m.reason else ("close_target" if "target" in m.reason else "close_time")
        else:
            action = "adjust_stop" if m.action == "raise_stop" else "hold"
        reason = m.reason
    else:
        px = e.last
        if sign * (px - stop) <= 0:
            action, reason = "close_stop", f"last {px:.2f} through stop {stop:.2f}"
        elif sign * (px - rec.target) >= 0:
            action, reason = "close_target", f"last {px:.2f} reached target {rec.target:.2f}"
        else:
            action, reason = "hold", f"last {px:.2f}; stop {stop:.2f}, target {rec.target:.2f}"
    if action == "close_target":
        alerts.append({"severity": INFO, "code": "PAST_PROFIT_TARGET", "message": reason})
    if action == "close_stop":
        alerts.append({"severity": WARNING, "code": "PAST_STOP", "message": reason})
    sev = WARNING if action.startswith("close") else INFO
    if any(a["severity"] == WARNING for a in alerts):
        sev = WARNING
    info = {"kind": "equity", "entry": e.avg_price, "mark": e.last, "target": rec.target, "stop": stop, "to_target": sign * (rec.target - e.last),
            "to_stop": sign * (e.last - stop), "time_exit_dte": None, "description": f"stop {stop:.2f}, target {rec.target:.2f}", "legs": []}
    return PositionReview(**base, action=action, severity=sev, reason=reason, plan_source="recommendation's stop/target", alerts=alerts, plan=info)


def all_alerts(reviews: Sequence[PositionReview]) -> list[dict[str, str]]:
    seen, out = set(), []
    for r in reviews:
        for a in r.alerts:
            k = (r.key, a["code"])
            if k not in seen:
                seen.add(k)
                out.append({**a, "symbol": r.symbol, "structure": r.structure})
    order = {CRITICAL: 0, WARNING: 1, INFO: 2}
    return sorted(out, key=lambda a: order.get(a["severity"], 3))
