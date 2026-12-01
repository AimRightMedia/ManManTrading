"""Transaction costs, applied to EVERY fill (entries, exits, every leg) and booked in cash.

Options: fills use the real historical bid/ask of the session the order fills in.
    buy  = mid + f x half_spread       sell = mid - f x half_spread
    f = option_spread_fraction (default 0.25), or wide_spread_fraction (0.50) when
    the spread is wider than wide_spread_pct of mid. f = 1 means paying the full touch.
    Plus option_per_contract commission per contract per leg.
Equities: fill at the next session's OPEN, worse by equity_slippage_bps, plus
    equity_per_share commission (min equity_min_per_order per order).
Expiration settlement (exercise/assignment) costs assignment_fee per assigned leg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    option_per_contract: float = 0.65
    option_spread_fraction: float = 0.25
    wide_spread_pct: float = 10.0
    wide_spread_fraction: float = 0.50
    equity_per_share: float = 0.005
    equity_min_per_order: float = 1.00
    equity_slippage_bps: float = 5.0
    assignment_fee: float = 0.0

    def __post_init__(self) -> None:
        for k in ("option_spread_fraction", "wide_spread_fraction"):
            if not 0 <= getattr(self, k) <= 1:
                raise ValueError(f"{k} must be in [0, 1]")

    @classmethod
    def zero(cls) -> CostModel:
        return cls(0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_settings(cls, s: dict) -> CostModel:
        return cls(**{k: float(v) for k, v in (s or {}).items() if k in cls.__dataclass_fields__})

    # -- options -----------------------------------------------------------
    def spread_fraction(self, bid: float, ask: float) -> float:
        mid = (bid + ask) / 2
        wide = mid > 0 and (ask - bid) / mid * 100 > self.wide_spread_pct
        return self.wide_spread_fraction if wide else self.option_spread_fraction

    def option_fill(self, bid: float, ask: float, side: str) -> float:
        """Per-share fill price for one leg. side = buy | sell."""
        if not (math.isfinite(bid) and math.isfinite(ask)) or ask < bid or ask <= 0:
            raise ValueError(f"no two-sided quote (bid {bid}, ask {ask})")
        mid, half = (bid + ask) / 2, (ask - bid) / 2
        f = self.spread_fraction(bid, ask)
        return mid + f * half if side == "buy" else max(0.0, mid - f * half)

    def option_commission(self, contracts: int) -> float:
        return self.option_per_contract * abs(contracts)

    # -- equities ----------------------------------------------------------
    def equity_fill(self, open_price: float, side: str) -> float:
        s = self.equity_slippage_bps / 1e4
        return open_price * (1 + s) if side == "buy" else open_price * (1 - s)

    def equity_commission(self, shares: int) -> float:
        if shares == 0:
            return 0.0
        return max(self.equity_min_per_order, self.equity_per_share * abs(shares))


def fill_price(bid: float, ask: float, side: str, slippage_pct_of_spread: float = 0.25) -> float:
    """Option fill from a real quote: mid +/- slippage_pct_of_spread x half-spread against you."""
    return CostModel(option_spread_fraction=slippage_pct_of_spread, wide_spread_fraction=max(slippage_pct_of_spread, 0.5)).option_fill(bid, ask, side)
