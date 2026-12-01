"""Hard rules for option structures, and the exit plan attached at construction.

SAFETY FLOOR -- READ BEFORE EDITING
-----------------------------------
``OPEN_DTE_FLOOR`` (14 days) is checked in code for every leg of every
structure this system proposes. It is a module constant on purpose: there
is no settings key, environment variable or argument that lowers or removes
it, and ``tests/structures`` fails if one is added. Sub-14-DTE short premium
is where retail options accounts die (gamma explodes into expiration).

``MANAGE_DTE_FLOOR`` (14 days) is the separate management trigger: an OPEN
structure with any leg at or below it gets a mandatory-action
recommendation. For Sleeve 1 the 21-DTE time exit should have closed the
position first, so a hit there means a rule was already missed and is
alerted loudly. For Sleeve 2 and diagonals it is the routine failsafe.

Each hard rule has a distinct reason code so rejections are greppable in
the audit trail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

OPEN_DTE_FLOOR: int = 14          # hardcoded; do NOT make configurable
MANAGE_DTE_FLOOR: int = 14        # hardcoded management trigger

# rejection reason codes
R_DTE_FLOOR = "dte_floor"
R_DTE_WINDOW = "dte_window"
R_LEG_SPREAD = "leg_spread"
R_LEG_OI = "leg_open_interest"
R_LEG_UNPRICED = "leg_unpriced"
R_CREDIT_WIDTH = "credit_to_width"
R_DEBIT_RR = "debit_reward_to_risk"
R_EARNINGS = "earnings"
R_UNDEFINED_RISK = "undefined_risk"
R_NOT_ALLOWED = "structure_not_allowed"
R_SELECTION = "strike_selection"
R_IV_GATE = "iv_rank_gate"
R_REGIME = "regime"
R_NET_SIGN = "net_premium_sign"


@dataclass(frozen=True)
class LegRules:
    max_spread_pct_of_mid: float = 10.0
    min_open_interest: int = 500
    min_volume_proxy: float = 100.0      # used only when OI is unknown (historical chains)


@dataclass(frozen=True)
class Violation:
    code: str
    message: str


def check_dte_floor(legs_dte: list[int]) -> list[Violation]:
    """Every leg must have at least OPEN_DTE_FLOOR days to expiration at open."""
    bad = [d for d in legs_dte if d < OPEN_DTE_FLOOR]
    if bad:
        return [Violation(R_DTE_FLOOR, f"leg DTE {min(bad)} < hardcoded opening floor {OPEN_DTE_FLOOR} days")]
    return []


def check_leg_liquidity(rows: list[dict[str, Any]], rules: LegRules) -> list[Violation]:
    out = []
    for r in rows:
        tag = f"{r.get('right')} {r.get('strike'):g} {r.get('expiration')}"
        bid, ask, mid = r.get("bid"), r.get("ask"), r.get("mid")
        if not (isinstance(mid, (int, float)) and math.isfinite(mid) and mid > 0 and bid is not None and bid > 0 and ask >= bid):
            out.append(Violation(R_LEG_UNPRICED, f"{tag}: no two-sided quote"))
            continue
        sp = (ask - bid) / mid * 100
        if sp > rules.max_spread_pct_of_mid:
            out.append(Violation(R_LEG_SPREAD, f"{tag}: spread {sp:.1f}% of mid > {rules.max_spread_pct_of_mid:g}%"))
        oi = r.get("open_interest")
        if oi is not None and isinstance(oi, (int, float)) and math.isfinite(oi):
            if oi < rules.min_open_interest:
                out.append(Violation(R_LEG_OI, f"{tag}: open interest {oi:.0f} < {rules.min_open_interest}"))
        else:
            vol = r.get("volume") or 0.0
            if not (isinstance(vol, (int, float)) and vol >= rules.min_volume_proxy):
                out.append(Violation(R_LEG_OI, f"{tag}: open interest unknown and volume {vol} < proxy {rules.min_volume_proxy:g}"))
    return out


def check_earnings(mode: str, days_to_earnings: int | None, max_dte: int, is_single_stock: bool) -> tuple[list[Violation], list[str]]:
    """``avoid``: no earnings between now and the last expiration.
    ``after``: the trade may span earnings, but only on purpose (flagged).
    Unknown earnings for a single stock is flagged; an accidental straddle is never silent."""
    flags: list[str] = []
    if not is_single_stock:
        return [], flags
    if days_to_earnings is None:
        flags.append("earnings_date_unknown")
        return [], flags
    if 0 <= days_to_earnings <= max_dte:
        if mode == "avoid":
            return [Violation(R_EARNINGS, f"earnings in {days_to_earnings} days falls inside the structure's {max_dte}-day life")], flags
        flags.append("spans_earnings_by_design")
    return [], flags


@dataclass(frozen=True)
class ExitPlan:
    kind: str                         # credit | debit
    profit_target_value: float        # close when the cost to close (credit) / value (debit) reaches this, per share
    stop_value: float                 # close when cost to close >= (credit) / value <= (debit) this, per share
    time_exit_dte: int | None         # close when DTE (of the governing leg) <= this
    time_exit_leg: str                # "all" | "short" (diagonal: the short leg governs)
    manage_dte_floor: int = MANAGE_DTE_FLOOR
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def credit_exit_plan(credit: float, width: float, profit_pct: float, stop_multiple: float, time_exit_dte: int) -> ExitPlan:
    """Sleeve 1. Profit: buy back at (1 - profit_pct) x credit. Stop: loss of stop_multiple x credit
    (cost to close = credit x (1 + stop_multiple)), capped at the width. Time exit is MANDATORY."""
    tgt = credit * (1 - profit_pct / 100)
    stop = min(credit * (1 + stop_multiple), width)
    return ExitPlan("credit", tgt, stop, max(time_exit_dte, MANAGE_DTE_FLOOR), "all",
                    description=(f"take profit when the spread can be bought back for <= {tgt:.2f} ({profit_pct:g}% of the {credit:.2f} credit); "
                                 f"stop when it costs >= {stop:.2f} to close (loss {stop - credit:.2f} = {stop_multiple:g}x credit); "
                                 f"mandatory close at {max(time_exit_dte, MANAGE_DTE_FLOOR)} DTE (short gamma)"))


def debit_exit_plan(debit: float, max_profit: float, profit_pct: float, stop_pct: float, time_exit_dte: int, short_leg_governs: bool = False, short_time_exit: int = 21) -> ExitPlan:
    """Sleeve 2. Profit: value reaches debit + profit_pct of max profit. Stop: value <= (1 - stop_pct) x debit.
    Time exit is the sleeve's own setting; for diagonals the short leg's 21-DTE short-premium exit governs."""
    tgt = debit + max_profit * profit_pct / 100
    stop = debit * (1 - stop_pct / 100)
    te = max(short_time_exit, MANAGE_DTE_FLOOR) if short_leg_governs else time_exit_dte
    leg = "short" if short_leg_governs else "all"
    return ExitPlan("debit", tgt, stop, te, leg,
                    description=(f"take profit when the position is worth >= {tgt:.2f} ({profit_pct:g}% of max profit {max_profit:.2f} over the {debit:.2f} debit); "
                                 f"stop when worth <= {stop:.2f} ({stop_pct:g}% of debit lost); "
                                 + (f"mandatory close/roll at {te} DTE on the SHORT leg (short premium)" if short_leg_governs else f"time exit at {te} DTE or on thesis invalidation")))
