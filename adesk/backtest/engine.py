"""Event-driven backtest core.

One session at a time, in order. For session d:

    1. FILL the orders decided at the previous session's close:
         equities at d's OPEN (+ slippage), option legs at d's real bid/ask
         snapshot (mid +/- a fraction of the half-spread), commissions on every leg.
         A fill stamped at or before its decision raises SameBarFillError.
    2. SETTLE option legs expiring on/before d at d's underlying close:
         OTM legs expire worthless, ITM legs are exercised / assigned (P&L = payoff).
         Shares left over after netting (pin risk: short ITM, long OTM) are carried
         and sold at the next open with costs -- the real weekend gap.
    3. MARK every position at d's close / chain quotes; recompute every leg's IV and
         Greeks from the day's quote; record theta. Missing quotes are repriced by
         Black-Scholes at the last known IV and FLAGGED, never silently interpolated.
    4. RECORD equity (cash + marks, costs already in cash), per-sleeve P&L, regime.
    5. DECIDE (only if d < end): the strategy sees data dated <= d through a
         guarded provider (future = LookAheadError) and returns orders that can only
         fill at session d+1.

Parameters can be FROZEN: the strategy's fingerprint is checked at every bar and
a change raises ParameterFreezeError (walk-forward out-of-sample segments).

This module simulates; it never places orders.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from datetime import date, datetime, timedelta
from typing import Any, Protocol

import numpy as np
import pandas as pd

from adesk.backtest.book import (Book, EquityPosition, Fill, OptionLeg, OptionPosition, SameBarFillError)  # noqa: F401
from adesk.backtest.costs import CostModel, fill_price  # noqa: F401  (fill_price re-exported)
from adesk.backtest.data import Clock, GuardedProvider, LookAheadError, MarketData  # noqa: F401
from adesk.data import calendar as mcal
from adesk.greeks.black_scholes import bs_greeks, bs_price, implied_vol
from adesk.greeks.chain import year_fraction
from adesk.logging_setup import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=None)
def _times(d: date) -> tuple[datetime, datetime, datetime]:
    return mcal.session_open(d), mcal.session_close(d), mcal.snapshot_time(d)


def session_open(d: date) -> datetime:
    return _times(d)[0]


def session_close(d: date) -> datetime:
    return _times(d)[1]


def snapshot_time(d: date) -> datetime:
    return _times(d)[2]


class ParameterFreezeError(AssertionError):
    """A parameter changed during a frozen (out-of-sample) segment."""


# --------------------------------------------------------------------------- orders
@dataclass
class EquityEntry:
    symbol: str
    direction: str
    shares: int
    stop: float
    target: float
    sleeve: str = "equity"
    strategy: str = ""
    reason: str = ""
    regime: str = ""
    beta: float = 1.0
    sector: str = "unknown"
    recommendation_id: str = ""


@dataclass
class EquityExit:
    position_id: str
    reason: str


@dataclass
class StopUpdate:
    position_id: str
    stop: float
    reason: str


@dataclass
class OptionEntry:
    underlying: str
    structure: str
    sleeve: str
    contracts: int
    legs: list[dict[str, Any]]          # right, strike, expiration, quantity (+ optional iv, bid, ask from decision day)
    kind: str                           # credit | debit
    exit_plan: Any
    reason: str = ""
    regime: str = ""
    beta: float = 1.0
    sector: str = "unknown"
    recommendation_id: str = ""


@dataclass
class OptionExit:
    position_id: str
    reason: str
    action: str = "close"


Order = EquityEntry | EquityExit | StopUpdate | OptionEntry | OptionExit


@dataclass
class DecisionContext:
    as_of: date
    decision_ts: datetime
    provider: GuardedProvider
    book: Book
    equity: float


@dataclass
class Decision:
    orders: list[Any] = field(default_factory=list)
    regime: str = ""
    regime_probs: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class Strategy(Protocol):
    def decide(self, ctx: DecisionContext) -> Decision: ...

    def fingerprint(self) -> str: ...


# --------------------------------------------------------------------------- settings / result
@dataclass(frozen=True)
class EngineSettings:
    rate: float = 0.04
    dividend_yields: Mapping[str, float] = field(default_factory=dict)
    missing_chain_policy: str = "skip"         # skip | reprice
    residual_shares: str = "next_open"         # next_open | expiration_close
    early_assignment_extrinsic: float = 0.05   # $ per share: short ITM leg with less extrinsic than this is flagged
    early_assignment_dte: int = 5
    allow_fractional_cash: bool = False        # False: entries that cannot be paid for are cut down

    def __post_init__(self) -> None:
        if self.missing_chain_policy not in ("skip", "reprice"):
            raise ValueError("missing_chain_policy must be skip or reprice")
        if self.residual_shares not in ("next_open", "expiration_close"):
            raise ValueError("residual_shares must be next_open or expiration_close")


@dataclass
class BacktestResult:
    start: date
    end: date
    equity_curve: pd.DataFrame = None              # index session date: equity, cash, regime, sleeve P&L columns
    trades: pd.DataFrame = None
    fills: pd.DataFrame = None
    skipped: pd.DataFrame = None
    decisions: list[dict[str, Any]] = field(default_factory=list)
    flags: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    initial_equity: float = 0.0
    label: str = ""

    @property
    def returns(self) -> pd.Series:
        eq = self.equity_curve["equity"]
        prev = eq.shift(1)
        prev.iloc[0] = self.initial_equity
        return eq / prev - 1


# --------------------------------------------------------------------------- the engine
class Backtester:
    def __init__(self, market: MarketData, strategy: Strategy, costs: CostModel = CostModel(), initial_equity: float = 100_000.0,
                 settings: EngineSettings = EngineSettings(), book: Book | None = None, guarded: GuardedProvider | None = None) -> None:
        self.m = market
        self.strategy = strategy
        self.costs = costs
        self.settings = settings
        self.book = book or Book(initial_equity)
        self.guarded = guarded or GuardedProvider(market, Clock())
        if self.guarded.m is not market:
            raise ValueError("guarded provider must wrap the same MarketData")
        self.clock = self.guarded.clock
        self.pending: list[tuple[datetime, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.flags: dict[str, int] = {}
        self.last_regime: str = ""
        self.last_day: date | None = None
        self.bar_hooks: list[Callable[[date, Backtester], None]] = []   # tests use this to try to break the freeze

    # ------------------------------------------------------------------ run
    def run(self, start: date, end: date, freeze: bool = False, label: str = "") -> BacktestResult:
        """Run [start, end]. Can be called repeatedly to continue the same book (walk-forward)."""
        days = [d for d in mcal.trading_days(start, end)]
        frozen_fp = self.strategy.fingerprint() if freeze else None
        first_row = len(self.rows)
        n_trades0, n_fills0, n_skip0 = len(self.book.trades), len(self.book.fills), len(self.book.skipped)
        start_equity = self.book.equity() if self.rows else self.book.initial
        for d in days:
            self.clock.now = None
            self._fill_pending(d)
            self._settle_expirations(d)
            self._mark(d)
            self._record(d)
            for hook in self.bar_hooks:
                hook(d, self)
            if frozen_fp is not None and self.strategy.fingerprint() != frozen_fp:
                raise ParameterFreezeError(f"strategy parameters changed during frozen segment {label or start}..{end} at {d}")
            self._decide(d)               # a decision on the last bar fills in the next segment (or never, at the very end)
            self.last_day = d
        if frozen_fp is not None and self.strategy.fingerprint() != frozen_fp:
            raise ParameterFreezeError(f"strategy parameters changed during frozen segment {label}")
        res = BacktestResult(days[0], days[-1], pd.DataFrame(self.rows[first_row:]).set_index("date"),
                             pd.DataFrame(self.book.trades[n_trades0:]), pd.DataFrame([f.__dict__ for f in self.book.fills[n_fills0:]]),
                             pd.DataFrame(self.book.skipped[n_skip0:]), self.decisions, dict(self.flags), initial_equity=start_equity, label=label)
        return res

    def _flag(self, name: str, pos: Any = None) -> None:
        self.flags[name] = self.flags.get(name, 0) + 1
        if pos is not None and name not in pos.flags:
            pos.flags.append(name)

    # ------------------------------------------------------------------ decide
    def _decide(self, d: date) -> None:
        self.clock.now = d
        ts = session_close(d)
        try:
            dec = self.strategy.decide(DecisionContext(d, ts, self.guarded, self.book, self.book.equity()))
        finally:
            self.clock.now = None
        self.last_regime = dec.regime or self.last_regime
        if self.rows:
            self.rows[-1]["regime"] = self.last_regime          # regime the system acted on at d's close
        # deferred orders (e.g. an exit waiting for a quote) stay queued; a repeat exit for the same position is dropped
        waiting = {o.position_id for _, o in self.pending if isinstance(o, (EquityExit, OptionExit))}
        self.pending += [(ts, o) for o in dec.orders if not (isinstance(o, (EquityExit, OptionExit)) and o.position_id in waiting)]
        self.decisions.append({"date": d, "regime": dec.regime, "n_orders": len(dec.orders), **dec.info})

    # ------------------------------------------------------------------ fills
    def _fill_pending(self, d: date) -> None:
        pending, self.pending = self.pending, []
        order_rank = {StopUpdate: 0, EquityExit: 1, OptionExit: 1, EquityEntry: 2, OptionEntry: 2}
        for decision_ts, o in sorted(pending, key=lambda x: order_rank[type(x[1])]):
            if decision_ts.date() >= d:
                raise SameBarFillError(f"order decided {decision_ts} cannot fill on {d}")
            if isinstance(o, StopUpdate):
                p = self.book.equities.get(o.position_id)
                if p is not None:
                    p.stop = o.stop
            elif isinstance(o, EquityExit):
                p = self.book.equities.get(o.position_id)
                if p is not None:
                    self._close_equity(p, d, decision_ts, o.reason)
            elif isinstance(o, EquityEntry):
                self._open_equity(o, d, decision_ts)
            elif isinstance(o, OptionExit):
                p = self.book.options.get(o.position_id)
                if p is not None:
                    self._close_option(p, d, decision_ts, o.reason, o.action)
            elif isinstance(o, OptionEntry):
                self._open_option(o, d, decision_ts)

    def _open_equity(self, o: EquityEntry, d: date, decision_ts: datetime) -> None:
        bar = self.m.bar(o.symbol, d)
        if bar is None or o.shares <= 0:
            self.book.skipped.append({"date": d, "symbol": o.symbol, "kind": "equity", "reason": "no bar on fill day" if bar is None else "zero size"})
            return
        side = "buy" if o.direction == "long" else "sell"
        px = self.costs.equity_fill(float(bar["open"]), side)
        sign = 1 if o.direction == "long" else -1
        if sign * (px - o.stop) <= 0:
            self.book.skipped.append({"date": d, "symbol": o.symbol, "kind": "equity", "reason": f"gapped through stop: open {px:.2f} vs stop {o.stop:.2f}"})
            return
        shares = o.shares
        if sign > 0 and not self.settings.allow_fractional_cash:
            afford = int((self.book.cash - self.costs.equity_commission(shares)) // px)
            if afford < shares:
                self.book.skipped.append({"date": d, "symbol": o.symbol, "kind": "equity", "reason": f"cash: cut {shares} -> {max(afford, 0)} shares"})
                shares = max(afford, 0)
                if shares == 0:
                    return
        ts = session_open(d)
        pos = EquityPosition(self.book.new_id("E"), o.symbol, o.sleeve, o.direction, shares, px, ts, d, o.stop, o.stop, o.target, o.strategy,
                             o.reason, o.regime, o.beta, o.sector, o.recommendation_id, mark=px)
        comm = self.costs.equity_commission(shares)
        self.book.record_fill(Fill(pos.id, pos.id, decision_ts, ts, o.symbol, "equity", side, shares, px, comm, abs(px - float(bar["open"])) * shares, o.reason))
        self.book.cash_flow(pos, -sign * shares * px, comm)
        self.book.equities[pos.id] = pos

    def _close_equity(self, p: EquityPosition, d: date, decision_ts: datetime, reason: str) -> None:
        bar = self.m.bar(p.symbol, d)
        if bar is None:
            self._flag("equity_exit_deferred_no_bar", p)
            self.pending.append((decision_ts, EquityExit(p.id, reason)))
            return
        side = "sell" if p.direction == "long" else "buy"
        px = self.costs.equity_fill(float(bar["open"]), side)
        ts = session_open(d)
        comm = self.costs.equity_commission(p.shares)
        self.book.record_fill(Fill(p.id + "x", p.id, decision_ts, ts, p.symbol, "equity", side, p.shares, px, comm, abs(px - float(bar["open"])) * p.shares, reason))
        self.book.cash_flow(p, p.signed_shares * px, comm)
        p.mark = 0.0
        sign = 1 if p.direction == "long" else -1
        self.book.close_position(p, {
            "id": p.id, "kind": "equity", "sleeve": p.sleeve, "symbol": p.symbol, "structure": p.strategy, "direction": p.direction, "units": p.shares,
            "entry_decision_ts": None, "entry_ts": p.entry_ts, "entry_price": p.entry_price, "exit_decision_ts": decision_ts, "exit_ts": ts, "exit_price": px,
            "pnl": p.cash_flows, "costs": p.costs, "r_multiple": sign * (px - p.entry_price) / abs(p.entry_price - p.initial_stop) if p.entry_price != p.initial_stop else math.nan,
            "entry_reason": p.entry_reason, "exit_reason": reason, "regime": p.regime, "flags": ",".join(p.flags), "assigned": False,
            "holding_days": (d - p.entry_date).days, "recommendation_id": p.recommendation_id})
        self.book.trades[-1]["entry_decision_ts"] = next((f.decision_ts for f in self.book.fills if f.position_id == p.id), None)

    # ------------------------------------------------------------------ options: pricing helpers
    def _q(self, und: str) -> float:
        dy = self.settings.dividend_yields
        return float(dy.get(und, dy.get("__default__", 0.0)))

    def _spot(self, und: str, d: date) -> float:
        try:
            return float(self.m.provider.spot(und, d))
        except Exception:
            return self.m.close(und, d)

    def _model_price(self, leg: OptionLeg | dict, und: str, d: date, iv: float) -> float:
        right, strike, exp = (leg.right, leg.strike, leg.expiration) if isinstance(leg, OptionLeg) else (leg["right"], float(leg["strike"]), _d(leg["expiration"]))
        T = year_fraction(snapshot_time(d), exp)
        return float(bs_price(self._spot(und, d), strike, max(T, 0.0), self.settings.rate, self._q(und), iv, right))

    def _open_option(self, o: OptionEntry, d: date, decision_ts: datetime) -> None:
        ts = snapshot_time(d)
        quotes, flags = [], []
        for leg in o.legs:
            q = self.m.leg_quote(o.underlying, _d(leg["expiration"]), leg["right"], float(leg["strike"]), d)
            if q is None:
                if self.settings.missing_chain_policy == "skip" or not math.isfinite(float(leg.get("iv") or math.nan)):
                    self.book.skipped.append({"date": d, "symbol": o.underlying, "kind": "option", "structure": o.structure,
                                              "reason": f"no quote on fill day for {leg['right']} {float(leg['strike']):g} {leg['expiration']}: trade skipped"})
                    self._flag("option_entry_skipped_missing_quote")
                    return
                mid = self._model_price(leg, o.underlying, d, float(leg["iv"]))
                half = max(0.01, (float(leg.get("ask", mid)) - float(leg.get("bid", mid))) / 2)
                q = {"bid": max(mid - half, 0.0), "ask": mid + half, "mid": mid}
                flags.append("model_fill")
            quotes.append(q)
        pos_id = self.book.new_id("O")
        legs, entry_val, spread_cost = [], 0.0, 0.0
        for leg, q in zip(o.legs, quotes):
            side = "buy" if int(leg["quantity"]) > 0 else "sell"
            px = self.costs.option_fill(q["bid"], q["ask"], side)
            n = abs(int(leg["quantity"])) * o.contracts
            comm = self.costs.option_commission(n)
            self.book.record_fill(Fill(pos_id, pos_id, decision_ts, ts, f"{o.underlying} {leg['expiration']} {leg['right'][0].upper()}{float(leg['strike']):g}",
                                       "option_leg", side, n, px, comm, abs(px - q["mid"]) * n * 100, o.reason, tuple(flags)))
            legs.append(OptionLeg(leg["right"], float(leg["strike"]), _d(leg["expiration"]), int(leg["quantity"]), px, mark=q["mid"], symbol=leg.get("symbol")))
            entry_val += int(leg["quantity"]) * px
            spread_cost += abs(px - q["mid"]) * n * 100
        entry_net = -entry_val if o.kind == "credit" else entry_val
        max_loss, max_profit = _payoff_extremes(legs, entry_val)
        pos = OptionPosition(pos_id, o.underlying, o.structure, o.sleeve, o.contracts, legs, o.kind, entry_net, max_loss, max_profit, o.exit_plan,
                             ts, d, o.reason, o.regime, min((l.expiration - d).days for l in legs), o.beta, o.sector, o.recommendation_id, flags=list(flags))
        for leg in legs:
            n = leg.quantity * o.contracts
            self.book.cash_flow(pos, -n * leg.entry_price * 100, self.costs.option_commission(n))
        if flags:
            self._flag("model_fill", pos)
        self.book.options[pos.id] = pos

    def _close_option(self, p: OptionPosition, d: date, decision_ts: datetime, reason: str, action: str = "close") -> None:
        ts = snapshot_time(d)
        quotes = []
        for leg in p.open_legs():
            q = self.m.leg_quote(p.underlying, leg.expiration, leg.right, leg.strike, d)
            if q is None:
                if self.settings.missing_chain_policy == "skip" or not math.isfinite(leg.iv):
                    self._flag("option_exit_deferred_missing_quote", p)
                    self.pending.append((decision_ts, OptionExit(p.id, reason + " [deferred: no quote]", action)))
                    return
                mid = self._model_price(leg, p.underlying, d, leg.iv)
                q = {"bid": max(mid * 0.97, 0.0), "ask": mid * 1.03 + 0.01, "mid": mid}
                self._flag("model_fill", p)
            quotes.append(q)
        exit_val = 0.0
        for leg, q in zip(p.open_legs(), quotes):
            side = "sell" if leg.quantity > 0 else "buy"
            px = self.costs.option_fill(q["bid"], q["ask"], side)
            n = abs(leg.quantity) * p.contracts
            comm = self.costs.option_commission(n)
            self.book.record_fill(Fill(p.id + "x", p.id, decision_ts, ts, f"{p.underlying} {leg.expiration} {leg.right[0].upper()}{leg.strike:g}", "option_leg",
                                       side, n, px, comm, abs(px - q["mid"]) * n * 100, reason))
            self.book.cash_flow(p, leg.quantity * p.contracts * px * 100, comm)
            exit_val += leg.quantity * px
            leg.settled, leg.mark = True, px
        self._finish_option(p, d, decision_ts, ts, -exit_val if p.kind == "credit" else exit_val, reason, action)

    def _finish_option(self, p: OptionPosition, d: date, decision_ts: datetime | None, ts: datetime, exit_net: float, reason: str, action: str) -> None:
        pnl = p.cash_flows
        gross = (p.entry_net - exit_net) * 100 * p.contracts if p.kind == "credit" else (exit_net - p.entry_net) * 100 * p.contracts
        self.book.close_position(p, {
            "id": p.id, "kind": "option", "sleeve": p.sleeve, "symbol": p.underlying, "structure": p.structure, "direction": p.kind, "units": p.contracts,
            "entry_decision_ts": next((f.decision_ts for f in self.book.fills if f.position_id == p.id), None), "entry_ts": p.entry_ts,
            "entry_price": p.entry_net, "exit_decision_ts": decision_ts, "exit_ts": ts, "exit_price": exit_net, "pnl": pnl, "costs": p.costs,
            "gross_pnl": gross, "max_profit": p.max_profit * p.contracts, "max_loss": p.max_loss * p.contracts,
            "pct_of_max_profit": gross / (p.max_profit * p.contracts) if p.max_profit > 0 else math.nan,
            "premium": p.entry_net * 100 * p.contracts, "entry_dte": p.entry_dte, "exit_dte": max(p.min_dte(d), 0), "action": action,
            "entry_reason": p.entry_reason, "exit_reason": reason, "regime": p.regime, "flags": ",".join(p.flags), "assigned": p.assigned_legs > 0,
            "assigned_legs": p.assigned_legs, "holding_days": (d - p.entry_date).days, "recommendation_id": p.recommendation_id})

    # ------------------------------------------------------------------ expiration
    def _settle_expirations(self, d: date) -> None:
        # residual shares from yesterday's assignments: sold at today's open
        for p in [p for p in self.book.equities.values() if "assignment_residual" in p.flags]:
            self._close_equity(p, d, session_close(self.last_day or d - timedelta(days=1)), "sell shares left by assignment (pin risk)")
        for p in list(self.book.options.values()):
            expiring = [l for l in p.open_legs() if l.expiration <= d]
            if not expiring:
                continue
            exp_day = max(l.expiration for l in expiring)
            S = self._spot(p.underlying, d if mcal.is_trading_day(exp_day) is False else exp_day)
            ts = session_close(d)
            shares = 0
            for leg in expiring:
                intrinsic = max(0.0, S - leg.strike) if leg.right == "call" else max(0.0, leg.strike - S)
                n = leg.quantity * p.contracts
                if intrinsic > 0:
                    side = "exercise" if leg.quantity > 0 else "assign"
                    if leg.quantity < 0:
                        p.assigned_legs += 1
                    fee = self.costs.assignment_fee * abs(n)
                    self.book.cash_flow(p, n * intrinsic * 100, fee)      # value of the delivery, valued at the expiration close
                    shares += n * 100 * (1 if leg.right == "call" else -1)
                else:
                    side, fee = "expire", 0.0
                self.book.fills.append(Fill(p.id + "e", p.id, ts - timedelta(seconds=1), ts, f"{p.underlying} {leg.expiration} {leg.right[0].upper()}{leg.strike:g}",
                                            "settlement", side, abs(n), intrinsic, fee, 0.0, f"expiration: underlying {S:.2f}"))
                leg.settled, leg.mark = True, intrinsic
            if shares and self.settings.residual_shares == "next_open":
                # delivery valued at S was already credited; hold the shares overnight and sell at the next open
                pos = EquityPosition(self.book.new_id("A"), p.underlying, p.sleeve, "long" if shares > 0 else "short", abs(shares), S, ts, d, 0.0 if shares > 0 else 1e12,
                                     0.0, math.nan, "assignment", f"residual shares from {p.id}", p.regime, mark=S, flags=["assignment_residual"])
                self.book.cash_flow(pos, -shares * S, 0.0)
                self.book.equities[pos.id] = pos
                self._flag("assignment_residual_shares", p)
            if not p.open_legs():
                exit_val = sum(l.quantity * l.mark for l in p.legs)
                self._finish_option(p, d, None, ts, -exit_val if p.kind == "credit" else exit_val,
                                    "expiration: " + ("assigned" if p.assigned_legs else "all legs settled") + f" (underlying {S:.2f})", "expire")

    # ------------------------------------------------------------------ marking
    def _mark(self, d: date) -> None:
        for p in self.book.equities.values():
            c = self.m.close(p.symbol, d)
            if math.isfinite(c):
                p.mark = c
        for p in self.book.options.values():
            S = self._spot(p.underlying, d)
            p.spot = S
            T_val = snapshot_time(d)
            tot = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
            for leg in p.open_legs():
                q = self.m.leg_quote(p.underlying, leg.expiration, leg.right, leg.strike, d)
                T = max(year_fraction(T_val, leg.expiration), 1e-6)
                if q is not None:
                    leg.mark = q["mid"]
                    r = implied_vol(q["mid"], S, leg.strike, T, self.settings.rate, self._q(p.underlying), leg.right)
                    if r.ok:
                        leg.iv = r.iv
                elif math.isfinite(leg.iv):
                    leg.mark = float(bs_price(S, leg.strike, T, self.settings.rate, self._q(p.underlying), leg.iv, leg.right))
                    self._flag("mark_repriced_missing_quote", p)
                else:
                    self._flag("mark_stale_missing_quote", p)
                if math.isfinite(leg.iv):
                    g = bs_greeks(S, leg.strike, T, self.settings.rate, self._q(p.underlying), leg.iv, leg.right)
                    leg.greeks = {"delta": g.delta, "gamma": g.gamma, "theta": g.theta, "vega": g.vega}
                    mult = leg.quantity * p.contracts * 100
                    for k in tot:
                        tot[k] += mult * leg.greeks[k]
                    intrinsic = max(0.0, S - leg.strike) if leg.right == "call" else max(0.0, leg.strike - S)
                    if leg.quantity < 0 and intrinsic > 0 and leg.mark - intrinsic < self.settings.early_assignment_extrinsic \
                            and (leg.expiration - d).days <= self.settings.early_assignment_dte:
                        self._flag("early_assignment_risk", p)
            p.greeks = tot
            p.mark_history.append((d, p.market_value(), tot["theta"]))

    def _record(self, d: date) -> None:
        row = {"date": d, "equity": self.book.equity(), "cash": self.book.cash, "regime": self.last_regime,
               "n_equity": len(self.book.equities), "n_options": len(self.book.options),
               "gross_exposure": sum(abs(p.market_value()) for p in self.book.equities.values()) + sum(p.max_loss * p.contracts for p in self.book.options.values()),
               "net_delta": sum(p.signed_shares * p.mark * p.beta for p in self.book.equities.values())
               + sum(p.greeks.get("delta", 0.0) * p.spot * p.beta for p in self.book.options.values()),
               "vega": sum(p.greeks.get("vega", 0.0) for p in self.book.options.values()),
               "theta": sum(p.greeks.get("theta", 0.0) for p in self.book.options.values())}
        for s, v in self.book.pnl_by_sleeve().items():
            row[f"pnl_{s}"] = v
        self.rows.append(row)


def run_backtest(config: Any, start: date, end: date, initial_equity: float, **kw: Any):
    """Walk-forward backtest from settings (see :mod:`adesk.backtest.runner`). Returns (WalkForwardResult, Report)."""
    from adesk.backtest.runner import run_backtest as _run

    return _run(config, start, end, initial_equity, **kw)


def summarize(result: Any) -> pd.DataFrame:
    """One-row metrics table for a BacktestResult or WalkForwardResult (out-of-sample curve for the latter)."""
    from adesk.backtest.metrics import performance

    curve = result.curve if hasattr(result, "curve") else result.equity_curve
    eq0 = result.start_equity if hasattr(result, "start_equity") else result.initial_equity
    return pd.DataFrame([performance(curve, result.trades, eq0)])


def _d(x: Any) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return date.fromisoformat(str(x)[:10])


def _payoff_extremes(legs: list[OptionLeg], entry_val: float) -> tuple[float, float]:
    """($ max loss, $ max profit) per contract at expiry, from the FILL prices (same-expiry payoff grid)."""
    ks = sorted({l.strike for l in legs})
    grid = [0.0, *ks, ks[-1] * 3]
    payoff = []
    for S in grid:
        v = sum(l.quantity * (max(0.0, S - l.strike) if l.right == "call" else max(0.0, l.strike - S)) for l in legs)
        payoff.append((v - entry_val) * 100)
    calls = sum(l.quantity for l in legs if l.right == "call")
    ml = -min(payoff) if calls >= 0 else math.inf
    return ml, max(payoff) if calls <= 0 else math.inf
