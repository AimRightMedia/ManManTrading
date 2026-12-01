"""Cash, positions, fills and the trade log. Every dollar moves through ``Book.cash_flow``."""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

_ids = itertools.count(1)


class SameBarFillError(AssertionError):
    """A fill was stamped at or before the decision that caused it."""


@dataclass
class Fill:
    order_id: str
    position_id: str
    decision_ts: datetime
    fill_ts: datetime
    symbol: str
    kind: str                 # equity | option_leg | settlement
    side: str                 # buy | sell | exercise | assign | expire
    units: int
    price: float              # per share
    commission: float
    spread_cost: float        # $ paid vs mid (options) / vs open (equities)
    note: str = ""
    flags: tuple[str, ...] = ()


@dataclass
class EquityPosition:
    id: str
    symbol: str
    sleeve: str
    direction: str            # long | short
    shares: int
    entry_price: float
    entry_ts: datetime
    entry_date: date
    stop: float
    initial_stop: float
    target: float
    strategy: str
    entry_reason: str
    regime: str
    beta: float = 1.0
    sector: str = "unknown"
    recommendation_id: str = ""
    mark: float = math.nan
    cash_flows: float = 0.0   # signed $, includes costs
    costs: float = 0.0
    flags: list[str] = field(default_factory=list)

    @property
    def signed_shares(self) -> int:
        return self.shares if self.direction == "long" else -self.shares

    def market_value(self) -> float:
        return self.signed_shares * self.mark

    def total_pnl(self) -> float:
        return self.cash_flows + self.market_value()


@dataclass
class OptionLeg:
    right: str
    strike: float
    expiration: date
    quantity: int             # per structure: + long, - short
    entry_price: float        # per share fill
    mark: float = math.nan
    iv: float = math.nan
    greeks: dict[str, float] = field(default_factory=dict)
    settled: bool = False
    symbol: str | None = None


@dataclass
class OptionPosition:
    id: str
    underlying: str
    structure: str
    sleeve: str
    contracts: int
    legs: list[OptionLeg]
    kind: str                 # credit | debit
    entry_net: float          # per share: credit received (credit) / debit paid (debit), at FILL prices
    max_loss: float           # $ per contract at fill prices
    max_profit: float         # $ per contract at fill prices
    exit_plan: Any
    entry_ts: datetime
    entry_date: date
    entry_reason: str
    regime: str
    entry_dte: int
    beta: float = 1.0
    sector: str = "unknown"
    recommendation_id: str = ""
    cash_flows: float = 0.0
    costs: float = 0.0
    flags: list[str] = field(default_factory=list)
    greeks: dict[str, float] = field(default_factory=dict)   # structure totals ($ units, x contracts)
    spot: float = math.nan
    assigned_legs: int = 0
    mark_history: list[tuple[date, float, float]] = field(default_factory=list)   # (date, value $, theta $/day)

    def open_legs(self) -> list[OptionLeg]:
        return [l for l in self.legs if not l.settled]

    def market_value(self) -> float:
        return sum(self.contracts * l.quantity * l.mark * 100 for l in self.open_legs())

    def total_pnl(self) -> float:
        return self.cash_flows + self.market_value()

    def min_dte(self, d: date) -> int:
        legs = self.open_legs() or self.legs
        return min((l.expiration - d).days for l in legs)


class Book:
    def __init__(self, cash: float) -> None:
        self.cash = float(cash)
        self.initial = float(cash)
        self.equities: dict[str, EquityPosition] = {}
        self.options: dict[str, OptionPosition] = {}
        self.fills: list[Fill] = []
        self.trades: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []
        self.closed_pnl_by_sleeve: dict[str, float] = {}

    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}{next(_ids):06d}"

    def record_fill(self, f: Fill) -> None:
        if not f.fill_ts > f.decision_ts:
            raise SameBarFillError(f"fill at {f.fill_ts} is not after its decision at {f.decision_ts} ({f.symbol} {f.side})")
        self.fills.append(f)

    def cash_flow(self, pos: EquityPosition | OptionPosition, amount: float, cost: float = 0.0) -> None:
        """amount: signed $ (negative = paid). cost: commissions/fees, always paid."""
        self.cash += amount - cost
        pos.cash_flows += amount - cost
        pos.costs += cost

    def equity(self) -> float:
        return self.cash + sum(p.market_value() for p in self.equities.values()) + sum(p.market_value() for p in self.options.values())

    def pnl_by_sleeve(self) -> dict[str, float]:
        out = dict(self.closed_pnl_by_sleeve)
        for p in [*self.equities.values(), *self.options.values()]:
            out[p.sleeve] = out.get(p.sleeve, 0.0) + p.total_pnl()
        return out

    def close_position(self, pos: EquityPosition | OptionPosition, trade: dict[str, Any]) -> None:
        self.closed_pnl_by_sleeve[pos.sleeve] = self.closed_pnl_by_sleeve.get(pos.sleeve, 0.0) + pos.cash_flows
        (self.equities if isinstance(pos, EquityPosition) else self.options).pop(pos.id, None)
        self.trades.append(trade)

    def snapshot(self) -> dict[str, Any]:
        return {"cash": self.cash, "equities": {k: asdict(v) for k, v in self.equities.items()},
                "options": {k: v.id for k, v in self.options.items()}}
