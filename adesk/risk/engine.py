"""The risk gate. Every recommendation passes through ``RiskEngine.approve``;
there is no other path from the slate to the brief. Its answer is allowed to be no.

FIXED ORDER of checks in ``approve`` (documented, tested, never reordered):

  1. validate          well-formed: equity > 0, finite stop / max loss, defined risk,
                       option legs >= OPEN_DTE_FLOOR days
  2. circuit breakers  full stop / daily halt -> reject; daily halve -> sizes x 0.5
  3. daily rate limit  at most max_recommendations_per_day approvals per day
  4. sizing            % of equity x conviction (x Kelly cap, x breaker factor);
                       contracts-per-trade cap; zero units -> reject
  5. per-name cap      capital in this underlying (equity MV + option max loss)
  6. premium at risk   total option max loss (options only)
  7. sleeve budget     risk $ in the sleeve <= total_risk_budget x sleeve allocation
  8. delta / vega / gamma   portfolio Greeks, open + pending, recomputed after every add
  9. cluster / sector  capital per correlation cluster / sector
 10. gross leverage    (equity MV + option max loss) / equity
 11. verdict           approved (full size) | modified (trimmed or halved) | rejected

Each limit check TRIMS units to the largest count that keeps the limit (a
limit already breached by open positions only allows additions that do not
worsen it); a trim to zero is a rejection naming the limit and the amounts.
Everything is audited. Nothing here can place an order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any

from adesk.audit import AuditLog
from adesk.logging_setup import get_logger
from adesk.risk.breakers import BreakerStatus, CircuitBreakers
from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState, Position, UnitExposure, equity_unit, option_unit
from adesk.risk.sizing import ClosedTrade, kelly_estimate, size_equity, size_structure
from adesk.state import StateStore
from adesk.structures.rules import MANAGE_DTE_FLOOR, OPEN_DTE_FLOOR

log = get_logger(__name__)
CHECK_ORDER = ("validate", "breakers", "daily_limit", "sizing", "per_name", "premium_at_risk", "sleeve_budget",
               "delta", "vega", "gamma", "cluster", "sector", "gross_leverage")


@dataclass
class RiskDecision:
    recommendation_id: str
    symbol: str
    kind: str
    sleeve: str
    verdict: str                          # approved | modified | rejected
    units: int                            # shares or contracts (0 when rejected)
    sized_units: int                      # units from % sizing before portfolio limits
    risk_dollars: float
    risk_pct_of_equity: float
    reason: str
    checks: list[dict[str, Any]] = field(default_factory=list)
    position: Position | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["position"] = None if self.position is None else {"units": self.position.units, **asdict(self.position.unit)}
        return d


@dataclass
class RiskReport:
    as_of: str
    account_equity: float
    breaker: dict[str, Any]
    utilization: dict[str, dict[str, float]]          # limit -> {used, limit, pct}
    sleeve_budgets: dict[str, dict[str, float]]
    approved: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    dte_alerts: list[dict[str, Any]]
    counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def text(self) -> str:
        L = [f"RISK REPORT {self.as_of}  equity ${self.account_equity:,.2f}",
             f"breaker: {self.breaker['level']} (day dd {self.breaker['daily_drawdown_pct']:.2f}%, peak dd {self.breaker['peak_drawdown_pct']:.2f}%, size x{self.breaker['size_factor']:g})",
             f"verdicts: {self.counts}", "", f"{'limit':<18}{'used $':>14}{'limit $':>14}{'util %':>9}"]
        for k, u in self.utilization.items():
            L.append(f"{k:<18}{u['used']:>14,.2f}{u['limit']:>14,.2f}{u['pct']:>9.1f}")
        L.append("")
        for k, u in self.sleeve_budgets.items():
            L.append(f"sleeve {k:<11}{u['used']:>14,.2f}{u['limit']:>14,.2f}{u['pct']:>9.1f}")
        if self.rejected:
            L += ["", "rejections:"] + [f"  {r['symbol']:<7}{r['kind']:<7}{r['reason']}" for r in self.rejected]
        if self.dte_alerts:
            L += ["", "DTE floor:"] + [f"  {a['symbol']:<7}{a['dte']}d  {a['action']}" for a in self.dte_alerts]
        return "\n".join(L)


def _get(e: Any, k: str, default: Any = None) -> Any:
    return e.get(k, default) if isinstance(e, Mapping) else getattr(e, k, default)


def _max_units(units: int, after: Callable[[int], float], limit: float, current: float) -> int:
    """Largest u <= units with |after(u)| <= max(limit, |current|). Feasible set is a prefix (convex in u)."""
    cap = max(limit, abs(current)) + 1e-9
    if abs(after(units)) <= cap:
        return units
    lo, hi = 0, units                     # after(0) == current is always feasible
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if abs(after(mid)) <= cap:
            lo = mid
        else:
            hi = mid - 1
    return lo


class RiskEngine:
    def __init__(self, limits: RiskLimits, store: StateStore, audit: AuditLog | None = None,
                 closed_trades: Iterable[ClosedTrade] = (), spot_fn: Callable[[str], float] | None = None,
                 clusters: Mapping[str, Any] | None = None) -> None:
        self.limits = limits
        self.store = store
        self.breakers = CircuitBreakers(limits, store)
        self.audit = audit
        self.closed_trades = list(closed_trades)
        self.spot_fn = spot_fn
        self.clusters = dict(clusters or {})

    @classmethod
    def from_config(cls, config: Any, store: StateStore, audit: AuditLog | None = None, **kw: Any) -> RiskEngine:
        return cls(RiskLimits.from_settings(dict(config.section("risk")), dict(config.section("sleeves"))), store, audit, **kw)

    # ---------------------------------------------------------------- helpers
    def _unit(self, e: Any) -> tuple[UnitExposure, dict[str, Any]]:
        t = _get(e, "trade") or {}
        beta = float(_get(e, "beta", 1.0) or 1.0)
        if _get(e, "kind") == "equity":
            entry, stop = float(t["entry"]), float(t["stop"])
            d = 1 if str(t.get("direction", "long")) in ("long", "1") or _get(e, "direction", 1) == 1 else -1
            return equity_unit(entry, stop, d, beta), {"entry": entry, "stop": stop, "atr": t.get("atr")}
        econ = t.get("economics") or {}
        ml = float(econ.get("max_loss", math.inf))
        spot = self.spot_fn(_get(e, "symbol")) if self.spot_fn else t.get("spot")
        if spot is None:
            strikes = [float(l["strike"]) for l in t.get("legs", [])]
            spot = sum(strikes) / len(strikes) if strikes else math.nan
        return option_unit(ml, t.get("net_greeks") or econ.get("net_greeks") or {}, float(spot), beta), {"max_loss": ml, "spot": spot}

    def _validate(self, e: Any, equity: float) -> str | None:
        if not (equity > 0 and math.isfinite(equity)):
            return "account equity not positive/finite"
        t = _get(e, "trade") or {}
        if _get(e, "kind") == "equity":
            try:
                entry, stop = float(t["entry"]), float(t["stop"])
            except (KeyError, TypeError, ValueError):
                return "equity recommendation lacks entry/stop"
            if not (math.isfinite(entry) and math.isfinite(stop) and entry > 0 and entry != stop):
                return "equity recommendation has no valid stop distance"
            return None
        if _get(e, "kind") != "option":
            return f"unknown kind {_get(e, 'kind')!r}"
        econ = t.get("economics") or {}
        ml = econ.get("max_loss")
        if ml is None or not math.isfinite(float(ml)) or float(ml) <= 0 or econ.get("defined_risk") is False:
            return "option structure without finite defined max loss"
        dtes = [int(l["dte"]) for l in t.get("legs", []) if l.get("dte") is not None]
        if dtes and (min(dtes) < OPEN_DTE_FLOOR):
            return f"leg DTE {min(dtes)} < OPEN_DTE_FLOOR {OPEN_DTE_FLOOR}"
        return None

    def _today(self, as_of: date) -> int:
        return int(self.store.load().recommendations_today.get(as_of.isoformat(), 0))

    def _count(self, as_of: date) -> None:
        st = self.store.load()
        st.recommendations_today[as_of.isoformat()] = st.recommendations_today.get(as_of.isoformat(), 0) + 1
        self.store.save(st)

    # ------------------------------------------------------------- the gate
    def approve(self, recommendation: Any, portfolio_state: PortfolioState, account_equity: float, as_of: date,
                breaker: BreakerStatus | None = None) -> RiskDecision:
        e, L = recommendation, self.limits
        rid, sym, kind, sleeve = _get(e, "recommendation_id"), _get(e, "symbol"), _get(e, "kind"), _get(e, "sleeve")
        checks: list[dict[str, Any]] = []

        def reject(stage: str, why: str, sized: int = 0) -> RiskDecision:
            checks.append({"check": stage, "ok": False, "detail": why})
            return self._finish(RiskDecision(rid, sym, kind, sleeve, "rejected", 0, sized, 0.0, 0.0, f"{stage}: {why}", checks), as_of, account_equity)

        # 1 validate
        if (why := self._validate(e, account_equity)) is not None:
            return reject("validate", why)
        checks.append({"check": "validate", "ok": True})
        # 2 breakers (checked before EVERY recommendation)
        b = breaker or self.breakers.update(account_equity, as_of)
        if not b.allow_new_entries:
            return reject("breakers", "; ".join(b.reasons))
        checks.append({"check": "breakers", "ok": True, "level": b.level, "size_factor": b.size_factor})
        # 3 daily rate limit
        n_today = self._today(as_of)
        if n_today >= L.max_recommendations_per_day:
            return reject("daily_limit", f"{n_today} recommendations already approved today (max {L.max_recommendations_per_day})")
        checks.append({"check": "daily_limit", "ok": True, "used": n_today, "limit": L.max_recommendations_per_day})
        # 4 sizing
        unit, terms = self._unit(e)
        conv = float(_get(e, "conviction", 0.0) or 0.0)
        kelly = kelly_estimate(self.closed_trades, sleeve, as_of, L) if L.kelly_enabled else None
        if kind == "equity":
            s = size_equity(terms["entry"], terms["stop"], conv, account_equity, terms.get("atr"), L, b.size_factor, kelly)
        else:
            mult = float((_get(e, "trade") or {}).get("size_multiplier", 1.0) or 1.0)
            s = size_structure(terms["max_loss"], conv, account_equity, L, mult, b.size_factor, kelly)
        units = s.units
        checks.append({"check": "sizing", "ok": units > 0, "units": units, "budget": round(s.risk_dollars_budget, 2), "risk_pct": s.risk_pct_used,
                       "notes": list(s.notes)})
        if units <= 0:
            return reject("sizing", f"size rounds to zero (budget ${s.risk_dollars_budget:,.2f}, unit risk ${unit.risk:,.2f}; " + "; ".join(s.notes) + ")")
        sized = units
        trims: list[str] = []
        if b.size_factor < 1:
            trims.append(f"breaker {b.level}: size x{b.size_factor:g}")

        P, eq = portfolio_state, account_equity
        cl_of = lambda x: str(self.clusters.get(x, f"solo:{x}"))
        sec = _get(e, "sector") or "unknown"
        name_cap = P.capital_by_name().get(sym, 0.0)
        sector_cap = P.capital_by_sector().get(sec, 0.0)
        cluster_cap = P.capital_by_cluster(self.clusters).get(cl_of(sym), 0.0)
        tot = P.totals()
        limits_seq: list[tuple[str, float, float, float, bool]] = [   # name, current, per-unit, limit $, applies
            ("per_name", name_cap, unit.capital, eq * L.per_name_pct / 100, True),
            ("premium_at_risk", P.option_max_loss(), unit.risk, eq * L.premium_at_risk_pct / 100, kind == "option"),
            ("sleeve_budget", P.risk_by_sleeve().get(sleeve, 0.0), unit.risk, eq * L.sleeve_budget_pct(sleeve) / 100, True),
            ("delta", tot["delta"], unit.delta, eq * L.delta_pct / 100, True),
            ("vega", tot["vega"], unit.vega, eq * L.vega_pct / 100, True),
            ("gamma", tot["gamma"], unit.gamma, eq * L.gamma_pct / 100, True),
            ("cluster", cluster_cap, unit.capital, eq * L.cluster_pct / 100, True),
            ("sector", sector_cap, unit.capital, eq * L.sector_pct / 100, True),
            ("gross_leverage", tot["capital"], unit.capital, eq * L.gross_leverage, True),
        ]
        for name, cur, per, lim, applies in limits_seq:
            if not applies:
                continue
            allowed = _max_units(units, lambda u: cur + u * per, lim, cur)
            rec = {"check": name, "limit": round(lim, 2), "before": round(cur, 2), "after": round(cur + allowed * per, 2), "requested": units, "allowed": allowed}
            if allowed < units:
                msg = (f"{name} limit ${lim:,.2f}: current ${cur:,.2f} + {units} x ${per:,.2f} = ${cur + units * per:,.2f}"
                       f" -> trimmed {units} -> {allowed}")
                rec["ok"], rec["detail"] = allowed > 0, msg
                checks.append(rec)
                log.info("risk limit binding", extra={"ctx": {"id": rid, "limit": name, "limit_usd": round(lim, 2), "trim": units - allowed}})
                if allowed == 0:
                    return reject(name, msg, sized)
                trims.append(msg)
                units = allowed
            else:
                rec["ok"] = True
                checks.append(rec)
        verdict = "modified" if trims else "approved"
        pos = Position(rid, sym, kind, sleeve, units, unit, sec, "pending")
        risk = units * unit.risk
        d = RiskDecision(rid, sym, kind, sleeve, verdict, units, sized, risk, risk / eq * 100,
                         "; ".join(trims) if trims else "within all limits", checks, pos)
        self._count(as_of)
        return self._finish(d, as_of, eq)

    def _finish(self, d: RiskDecision, as_of: date, equity: float) -> RiskDecision:
        if self.audit is not None:
            self.audit.append({"stage": "risk", "as_of": as_of.isoformat(), "account_equity": equity, **d.to_dict()}, kind="risk_decision")
        return d

    # ------------------------------------------------------------------ runs
    def approve_slate(self, entries: Iterable[Any], portfolio_state: PortfolioState, account_equity: float, as_of: date,
                      open_structures: Iterable[Any] = ()) -> tuple[list[RiskDecision], RiskReport, PortfolioState]:
        """Approve in slate order; each approval is added as a PENDING position so
        Greeks/exposures are recomputed before the next recommendation."""
        P = portfolio_state.copy()
        b = self.breakers.update(account_equity, as_of)
        decisions = []
        for e in entries:
            d = self.approve(e, P, account_equity, as_of, breaker=b)
            decisions.append(d)
            if d.position is not None:
                P.add(d.position)
        report = self.report(P, account_equity, as_of, decisions, b, self.dte_floor_pass(open_structures, as_of))
        if self.audit is not None:
            self.audit.append({"stage": "risk_report", **report.to_dict()}, kind="risk_report")
        return decisions, report, P

    def report(self, P: PortfolioState, equity: float, as_of: date, decisions: list[RiskDecision], b: BreakerStatus,
               dte_alerts: list[dict[str, Any]] | None = None) -> RiskReport:
        L, tot = self.limits, P.totals()
        u = lambda used, lim: {"used": round(used, 2), "limit": round(lim, 2), "pct": round(100 * used / lim, 2) if lim else 0.0}
        names, sectors, clusters = P.capital_by_name(), P.capital_by_sector(), P.capital_by_cluster(self.clusters)
        util = {
            "per_name(max)": u(max(names.values(), default=0.0), equity * L.per_name_pct / 100),
            "premium_at_risk": u(P.option_max_loss(), equity * L.premium_at_risk_pct / 100),
            "total_risk_budget": u(tot["risk"], equity * L.total_risk_budget_pct / 100),
            "delta": u(abs(tot["delta"]), equity * L.delta_pct / 100),
            "vega": u(abs(tot["vega"]), equity * L.vega_pct / 100),
            "gamma": u(abs(tot["gamma"]), equity * L.gamma_pct / 100),
            "cluster(max)": u(max(clusters.values(), default=0.0), equity * L.cluster_pct / 100),
            "sector(max)": u(max(sectors.values(), default=0.0), equity * L.sector_pct / 100),
            "gross_leverage": u(tot["capital"], equity * L.gross_leverage),
            "daily_recs": u(self._today(as_of), L.max_recommendations_per_day),
        }
        by_sleeve = P.risk_by_sleeve()
        sleeves = {s: u(by_sleeve.get(s, 0.0), equity * L.sleeve_budget_pct(s) / 100) for s in L.sleeve_allocations}
        for s, v in sleeves.items():
            log.info("sleeve risk budget utilization", extra={"ctx": {"sleeve": s, **v}})
        brief = lambda d: {"recommendation_id": d.recommendation_id, "symbol": d.symbol, "kind": d.kind, "sleeve": d.sleeve, "verdict": d.verdict,
                           "units": d.units, "risk_dollars": round(d.risk_dollars, 2), "reason": d.reason}
        counts = {v: sum(d.verdict == v for d in decisions) for v in ("approved", "modified", "rejected")}
        return RiskReport(as_of.isoformat(), equity, b.to_dict(), util, sleeves, [brief(d) for d in decisions if d.verdict != "rejected"],
                          [brief(d) for d in decisions if d.verdict == "rejected"], dte_alerts or [], counts)

    def dte_floor_pass(self, open_structures: Iterable[Any], as_of: date) -> list[dict[str, Any]]:
        """Flag open structures at or approaching MANAGE_DTE_FLOOR (within the warning buffer)."""
        out = []
        for s in open_structures:
            legs = _get(s, "legs") or []
            exps = [date.fromisoformat(str(_get(l, "expiration"))[:10]) for l in legs if _get(l, "expiration")]
            if not exps:
                continue
            dte = (min(exps) - as_of).days
            if dte <= MANAGE_DTE_FLOOR:
                action = f"AT/BELOW manage floor {MANAGE_DTE_FLOOR}d: close or roll now"
            elif dte <= MANAGE_DTE_FLOOR + self.limits.dte_warning_buffer_days:
                action = f"approaching manage floor ({MANAGE_DTE_FLOOR}d) in {dte - MANAGE_DTE_FLOOR}d: plan exit"
            else:
                continue
            out.append({"id": _get(s, "structure_id") or _get(s, "recommendation_id"), "symbol": _get(s, "underlying") or _get(s, "symbol"),
                        "dte": dte, "action": action})
        return out


def filter_management(actions: Iterable[Mapping[str, Any]], breaker: BreakerStatus) -> list[dict[str, Any]]:
    """Management always flows. While new entries are blocked, a roll (which opens a new
    position) is converted to a close of the existing one."""
    out = []
    for a in actions:
        a = dict(a)
        if not breaker.allow_new_entries and str(a.get("action", "")).startswith("roll"):
            a["original_action"], a["action"] = a["action"], "close"
            a["note"] = f"roll converted to close: breaker {breaker.level} blocks new entries"
        out.append(a)
    return out
