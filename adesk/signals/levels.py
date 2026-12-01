"""Level validation (stop / target / R:R) and trailing-stop management.

Validation is the gate that makes "aggressive" survivable: a setup is
emitted only if its stop is on the losing side, its stop distance is sane,
and its reward-to-risk clears the configured minimum. Anything else is
rejected WITH a reason, no matter how good the signal looked.

Trailing management for an open long (mirrored for shorts), evaluated on
each run with bars dated <= today:
    R      = |entry - initial_stop|
    MFE_R  = (highest high since entry - entry) / R
    MFE_R >= breakeven_after_r  -> stop to entry (breakeven)
    MFE_R >= trail_after_r      -> stop to highest high - trail_atr * ATR(14)
    the stop only ever moves in the trade's favour (ratchet)
    close through the stop -> exit; close beyond target -> take profit or trail;
    holding days >= max_holding_days -> time exit
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import pandas as pd

from adesk.signals import indicators as ind


@dataclass(frozen=True)
class LevelRules:
    min_reward_to_risk: float = 2.0
    max_stop_pct: float = 15.0          # stop distance cap, % of entry
    min_stop_atr: float = 0.5           # stops tighter than this many ATRs are noise
    breakeven_after_r: float = 1.0
    trail_after_r: float = 1.5
    trail_atr: float = 2.0
    max_holding_days: int = 60


def reward_to_risk(entry: float, stop: float, target: float, direction: str = "long") -> float:
    sign = 1 if direction == "long" else -1
    risk = sign * (entry - stop)
    reward = sign * (target - entry)
    return reward / risk if risk > 0 else math.nan


def validate_levels(entry: float, stop: float, target: float, atr: float, direction: str, rules: LevelRules) -> list[str]:
    """All reasons a level set is unacceptable (empty list = acceptable)."""
    sign = 1 if direction == "long" else -1
    reasons = []
    if not all(math.isfinite(v) and v > 0 for v in (entry, stop, target, atr)):
        return ["non-finite or non-positive level"]
    if not sign * (entry - stop) > 0:
        reasons.append(f"stop {stop:.2f} not on the losing side of entry {entry:.2f}")
    if not sign * (target - entry) > 0:
        reasons.append(f"target {target:.2f} not on the winning side of entry {entry:.2f}")
    if reasons:
        return reasons
    stop_pct = abs(entry - stop) / entry * 100
    if stop_pct > rules.max_stop_pct:
        reasons.append(f"stop distance {stop_pct:.1f}% > max {rules.max_stop_pct:g}%")
    if abs(entry - stop) < rules.min_stop_atr * atr:
        reasons.append(f"stop {abs(entry - stop) / atr:.2f} ATR inside min {rules.min_stop_atr:g} ATR (noise)")
    rr = reward_to_risk(entry, stop, target, direction)
    if rr < rules.min_reward_to_risk:
        reasons.append(f"reward:risk {rr:.2f} < min {rules.min_reward_to_risk:g}")
    return reasons


# --------------------------------------------------------------------------
# trailing management
# --------------------------------------------------------------------------
@dataclass
class OpenPosition:
    symbol: str
    direction: Literal["long", "short"]
    entry: float
    initial_stop: float
    stop: float
    target: float
    entry_date: date
    recommendation_id: str = ""


@dataclass(frozen=True)
class ManagementRecommendation:
    symbol: str
    as_of: date
    action: Literal["hold", "raise_stop", "exit"]
    stop: float                       # the stop to use from now on
    previous_stop: float
    reason: str
    r_multiple: float                 # current open P&L in R
    mfe_r: float                      # max favourable excursion in R
    stage: Literal["initial", "breakeven", "trailing"]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def manage_position(pos: OpenPosition, bars: pd.DataFrame, as_of: date, rules: LevelRules = LevelRules()) -> ManagementRecommendation:
    """Advisory stop management for an open position, using bars dated <= as_of only."""
    b = bars[bars.index.date <= as_of]
    since = b[b.index.date >= pos.entry_date]
    if since.empty:
        raise ValueError("no bars since entry")
    sign = 1 if pos.direction == "long" else -1
    R = abs(pos.entry - pos.initial_stop)
    close = float(b["close"].iloc[-1])
    extreme = float(since["high"].max()) if sign > 0 else float(since["low"].min())
    mfe_r = sign * (extreme - pos.entry) / R
    r_now = sign * (close - pos.entry) / R
    a = ind.atr(b)
    new_stop, stage = pos.stop, "initial"
    better = (lambda x, y: max(x, y)) if sign > 0 else (lambda x, y: min(x, y))
    if mfe_r >= rules.breakeven_after_r:
        new_stop, stage = better(new_stop, pos.entry), "breakeven"
    if mfe_r >= rules.trail_after_r:
        new_stop, stage = better(new_stop, extreme - sign * rules.trail_atr * a), "trailing"
    held = len(since) - 1
    diag = {"atr": a, "extreme_since_entry": extreme, "holding_days": held, "close": close}
    if sign * (close - pos.stop) <= 0:
        return ManagementRecommendation(pos.symbol, as_of, "exit", pos.stop, pos.stop, f"close {close:.2f} through stop {pos.stop:.2f}", r_now, mfe_r, stage, diag)
    if sign * (close - pos.target) >= 0:
        return ManagementRecommendation(pos.symbol, as_of, "exit", new_stop, pos.stop, f"target {pos.target:.2f} reached (take profit, or keep trailing at {new_stop:.2f})", r_now, mfe_r, stage, diag)
    if held >= rules.max_holding_days:
        return ManagementRecommendation(pos.symbol, as_of, "exit", new_stop, pos.stop, f"time exit: held {held} >= {rules.max_holding_days} sessions", r_now, mfe_r, stage, diag)
    if sign * (new_stop - pos.stop) > 1e-12:
        why = "move stop to breakeven" if stage == "breakeven" else f"trail stop to {new_stop:.2f} ({rules.trail_atr:g} ATR under the high)"
        return ManagementRecommendation(pos.symbol, as_of, "raise_stop", new_stop, pos.stop, f"{why}; MFE {mfe_r:.2f}R", r_now, mfe_r, stage, diag)
    return ManagementRecommendation(pos.symbol, as_of, "hold", pos.stop, pos.stop, f"hold; MFE {mfe_r:.2f}R", r_now, mfe_r, stage, diag)
