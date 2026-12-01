"""Percentage-based position sizing (never fixed dollars) and the fractional-Kelly overlay.

Equities:  risk$ = equity x risk_pct x conviction x breaker_factor
           shares = floor(risk$ / |entry - stop|)
Options:   budget$ = equity x option_max_loss_pct x conviction x structure_multiplier x breaker_factor
           contracts = min(floor(budget$ / max_loss_per_contract), contracts_per_trade)
The same rule works unchanged on a $10K or a $500K account.

Kelly overlay (optional, ``risk.kelly.enabled``): per sleeve, from trades
CLOSED ON OR BEFORE the sizing date only (expanding window):
    p = win rate, b = mean win R / mean |loss R|, f* = p - (1 - p) / b
    kelly_pct = fraction x f* x 100   (% of equity risked)
    effective risk_pct = min(flat risk_pct, kelly_pct)   -- it can only REDUCE size
Inactive below ``min_closed_trades``; a non-positive f* means "no measured
edge" and sizes the sleeve to zero.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

from adesk.risk.limits import RiskLimits


@dataclass(frozen=True)
class ClosedTrade:
    trade_id: str
    sleeve: str
    closed_on: date
    r_multiple: float                 # realized P&L / initial risk


@dataclass(frozen=True)
class KellyEstimate:
    sleeve: str
    as_of: date
    active: bool
    n: int
    win_rate: float | None = None
    payoff_ratio: float | None = None
    f_star: float | None = None
    risk_pct: float | None = None     # fractional-Kelly % of equity (None when inactive)
    reason: str = ""


def kelly_estimate(trades: Iterable[ClosedTrade], sleeve: str, as_of: date, limits: RiskLimits) -> KellyEstimate:
    """Point-in-time Kelly estimate: only trades with closed_on <= as_of are used."""
    rs = [t.r_multiple for t in trades if t.sleeve == sleeve and t.closed_on <= as_of]
    n = len(rs)
    if n < limits.kelly_min_trades:
        return KellyEstimate(sleeve, as_of, False, n, reason=f"{n} closed trades < minimum {limits.kelly_min_trades}: flat % sizing")
    wins = [r for r in rs if r > 0]
    losses = [-r for r in rs if r <= 0]
    p = len(wins) / n
    if not losses:
        b = math.inf
    elif not wins:
        b = 0.0
    else:
        b = (sum(wins) / len(wins)) / (sum(losses) / len(losses))
    f = p if b == math.inf else (p - (1 - p) / b if b > 0 else -1.0)
    risk_pct = max(0.0, limits.kelly_fraction * f * 100)
    return KellyEstimate(sleeve, as_of, True, n, p, b, f, risk_pct,
                         f"f*={f:.3f} (p={p:.2f}, b={b:.2f}); {limits.kelly_fraction:g}x Kelly = {risk_pct:.2f}% of equity")


@dataclass(frozen=True)
class SizeResult:
    units: int
    risk_dollars_budget: float
    risk_pct_used: float
    notes: tuple[str, ...] = ()


def _effective_pct(flat_pct: float, kelly: KellyEstimate | None) -> tuple[float, list[str]]:
    notes = []
    if kelly is None:
        return flat_pct, notes
    if not kelly.active:
        notes.append(f"kelly inactive: {kelly.reason}")
        return flat_pct, notes
    eff = min(flat_pct, kelly.risk_pct or 0.0)
    notes.append(f"kelly {kelly.reason}; effective {eff:.2f}% (cap {flat_pct:g}%)")
    return eff, notes


def size_equity(entry: float, stop: float, conviction: float, account_equity: float, atr: float | None, limits: RiskLimits,
                size_factor: float = 1.0, kelly: KellyEstimate | None = None) -> SizeResult:
    if not account_equity > 0:
        raise ValueError("account equity must be positive")
    stop_distance = abs(entry - stop)
    if not stop_distance > 0:
        return SizeResult(0, 0.0, 0.0, ("no stop distance: cannot size",))
    conviction = min(max(conviction, 0.0), 1.0)
    pct, notes = _effective_pct(limits.risk_per_trade_pct, kelly)
    budget = account_equity * pct / 100 * conviction * size_factor
    shares = int(math.floor(budget / stop_distance + 1e-9))
    if atr and atr > 0:
        notes.append(f"stop distance {stop_distance / atr:.2f} ATR")
    return SizeResult(shares, budget, pct, tuple(notes))


def size_structure(max_loss_per_contract: float, conviction: float, account_equity: float, limits: RiskLimits,
                   structure_multiplier: float = 1.0, size_factor: float = 1.0, kelly: KellyEstimate | None = None) -> SizeResult:
    if not account_equity > 0:
        raise ValueError("account equity must be positive")
    if not (max_loss_per_contract > 0 and math.isfinite(max_loss_per_contract)):
        return SizeResult(0, 0.0, 0.0, ("max loss not finite/positive: undefined risk is never sized",))
    conviction = min(max(conviction, 0.0), 1.0)
    pct, notes = _effective_pct(limits.option_max_loss_pct, kelly)
    budget = account_equity * pct / 100 * conviction * min(max(structure_multiplier, 0.0), 1.0) * size_factor
    contracts = int(math.floor(budget / max_loss_per_contract + 1e-9))
    if contracts > limits.contracts_per_trade:
        notes.append(f"contracts {contracts} capped at {limits.contracts_per_trade} per trade")
        contracts = limits.contracts_per_trade
    return SizeResult(contracts, budget, pct, tuple(notes))
