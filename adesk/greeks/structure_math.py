"""Multi-leg position math and selection helpers for the structure layer.

Conventions
-----------
* A :class:`Leg` is one option series held ``quantity`` contracts
  (+ long, - short) at ``premium`` per share (the mid or the assumed fill),
  ``multiplier`` shares per contract (100).
* Money is in DOLLARS for the whole position. ``net_premium`` > 0 means a
  debit paid; < 0 a credit received.
* Position Greeks (:func:`net_greeks`) are dollar/share-equivalent:
    delta  shares-equivalent (sum qty * delta * 100)
    gamma  change in share-delta per $1 underlying move
    theta  $ per calendar day     vega  $ per vol point     rho  $ per 1% rate
* Expiry P&L is piecewise linear in S_T with kinks at the strikes, so max
  profit/loss and breakevens are computed EXACTLY from the kink points and
  the slope beyond the highest strike (no grid search).
* Probability of profit integrates the risk-neutral lognormal over the
  profitable price intervals. One sigma is used for the whole position: by
  default the IV of the leg whose strike is nearest the breakeven that
  matters (for a vertical, the short strike), since that is where the
  outcome is decided.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from adesk.greeks.chain import GREEK_COLUMNS
from adesk.greeks.probability import prob_between


@dataclass(frozen=True)
class Leg:
    right: str               # "call" | "put"
    strike: float
    quantity: int            # + long, - short (contracts)
    premium: float           # per share, >= 0
    expiration: date | None = None
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    rho: float | None = None
    symbol: str | None = None
    multiplier: int = 100

    def __post_init__(self) -> None:
        if self.right not in ("call", "put"):
            raise ValueError(f"right must be call/put, got {self.right!r}")
        if self.quantity == 0:
            raise ValueError("quantity must be non-zero")
        if not (self.premium >= 0):
            raise ValueError("premium must be >= 0")

    @classmethod
    def from_row(cls, row: pd.Series | dict[str, Any], quantity: int, price_col: str = "mid") -> Leg:
        g = {k: (float(row[k]) if k in row and pd.notna(row[k]) else None) for k in ("iv", *GREEK_COLUMNS)}
        exp = row.get("expiration")
        return cls(
            right=str(row["right"]), strike=float(row["strike"]), quantity=int(quantity), premium=float(row[price_col]),
            expiration=pd.Timestamp(exp).date() if exp is not None else None, symbol=row.get("symbol"), **g,
        )

    @property
    def sign(self) -> int:
        return 1 if self.quantity > 0 else -1


# --------------------------------------------------------------------------
# P&L, Greeks
# --------------------------------------------------------------------------
def net_premium(legs: Sequence[Leg]) -> float:
    """Dollars paid (+) or received (-) to open."""
    return float(sum(l.quantity * l.premium * l.multiplier for l in legs))


def pnl_at_expiry(legs: Sequence[Leg], S_T) -> np.ndarray | float:
    """Position P&L in dollars at expiry for underlying price(s) ``S_T``."""
    x = np.asarray(S_T, dtype=float)
    total = np.zeros_like(x)
    for l in legs:
        payoff = np.maximum(x - l.strike, 0.0) if l.right == "call" else np.maximum(l.strike - x, 0.0)
        total = total + l.quantity * l.multiplier * (payoff - l.premium)
    return float(total) if total.ndim == 0 else total


def net_greeks(legs: Sequence[Leg]) -> dict[str, float]:
    """Position Greeks (units in module docstring). NaN if any leg lacks that Greek."""
    out = {}
    for k in GREEK_COLUMNS:
        vals = [getattr(l, k) for l in legs]
        out[k] = float("nan") if any(v is None for v in vals) else float(sum(l.quantity * l.multiplier * v for l, v in zip(legs, vals)))
    return out


def _kinks(legs: Sequence[Leg]) -> list[float]:
    return sorted({0.0, *[l.strike for l in legs]})


def _slope_above(legs: Sequence[Leg]) -> float:
    """dP&L/dS for S_T above the highest strike."""
    return float(sum(l.quantity * l.multiplier for l in legs if l.right == "call"))


def breakevens(legs: Sequence[Leg]) -> list[float]:
    """Exact expiry breakeven prices (roots of the piecewise-linear P&L)."""
    pts = _kinks(legs)
    vals = [pnl_at_expiry(legs, p) for p in pts]
    roots: list[float] = []
    for (x0, y0), (x1, y1) in zip(zip(pts, vals), zip(pts[1:], vals[1:])):
        if y0 == 0 and (not roots or roots[-1] != x0) and x0 > 0:
            roots.append(x0)
        if y0 * y1 < 0:
            roots.append(x0 + (x1 - x0) * (-y0) / (y1 - y0))
    last_x, last_y, slope = pts[-1], vals[-1], _slope_above(legs)
    if last_y == 0 and last_x > 0 and (not roots or roots[-1] != last_x):
        roots.append(last_x)
    if slope != 0 and last_y * slope < 0:
        roots.append(last_x - last_y / slope)
    return [float(r) for r in roots]


def _profitable_intervals(legs: Sequence[Leg]) -> list[tuple[float, float]]:
    edges = [0.0, *breakevens(legs), math.inf]
    out = []
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2 if math.isfinite(b) else (a + 1.0) * 2.0
        if pnl_at_expiry(legs, mid) > 0:
            out.append((a, b))
    return out


def _default_sigma(legs: Sequence[Leg]) -> float:
    be = breakevens(legs)
    with_iv = [l for l in legs if l.iv is not None and np.isfinite(l.iv)]
    if not with_iv:
        raise ValueError("pass sigma, or legs with iv")
    if not be:
        return float(np.mean([l.iv for l in with_iv]))
    shorts = [l for l in with_iv if l.quantity < 0] or with_iv
    anchor = be[0]
    return float(min(shorts, key=lambda l: abs(l.strike - anchor)).iv)


def prob_profit(legs: Sequence[Leg], S: float, T: float, r: float, q: float, sigma: float | None = None) -> float:
    """Risk-neutral P(P&L at expiry > 0)."""
    sig = _default_sigma(legs) if sigma is None else sigma
    return float(sum(prob_between(S, a, b, T, r, q, sig) for a, b in _profitable_intervals(legs)))


@dataclass(frozen=True)
class StructureEconomics:
    net_premium: float               # $ (+ debit, - credit)
    kind: str                        # "credit" | "debit" | "even"
    net_credit: float                # $ received (0 for debits)
    net_debit: float                 # $ paid (0 for credits)
    max_profit: float                # $ (inf if unbounded)
    max_loss: float                  # $ as a positive number (inf if unbounded)
    breakevens: tuple[float, ...]
    reward_to_risk: float            # max_profit / max_loss
    prob_profit: float
    sigma_used: float
    defined_risk: bool
    net_greeks: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        be = ", ".join(f"{b:.2f}" for b in self.breakevens)
        amt = self.net_credit if self.kind == "credit" else self.net_debit
        return (f"{self.kind} ${amt:,.2f} | max profit ${self.max_profit:,.2f} | max loss ${self.max_loss:,.2f} | "
                f"breakeven {be} | reward:risk {self.reward_to_risk:.2f} | POP {self.prob_profit:.1%}")


def structure_economics(legs: Sequence[Leg], S: float, T: float, r: float, q: float, sigma: float | None = None) -> StructureEconomics:
    """Everything a human needs to judge a structure, in dollars."""
    legs = list(legs)
    exps = {l.expiration for l in legs}
    if len(exps) > 1:
        raise ValueError("structure_economics handles single-expiration structures only")
    pts = _kinks(legs)
    vals = [float(pnl_at_expiry(legs, p)) for p in pts]
    slope = _slope_above(legs)
    max_profit = math.inf if slope > 0 else max(vals)
    max_loss = math.inf if slope < 0 else max(-min(vals), 0.0)
    prem = net_premium(legs)
    sig = _default_sigma(legs) if sigma is None else sigma
    return StructureEconomics(
        net_premium=prem,
        kind="debit" if prem > 0 else ("credit" if prem < 0 else "even"),
        net_credit=max(-prem, 0.0), net_debit=max(prem, 0.0),
        max_profit=max_profit, max_loss=max_loss,
        breakevens=tuple(breakevens(legs)),
        reward_to_risk=(max_profit / max_loss) if max_loss not in (0.0, math.inf) else (math.inf if max_loss == 0 else 0.0),
        prob_profit=prob_profit(legs, S, T, r, q, sig), sigma_used=sig,
        defined_risk=math.isfinite(max_loss), net_greeks=net_greeks(legs),
    )


# --------------------------------------------------------------------------
# selection helpers
# --------------------------------------------------------------------------
def _usable(chain: pd.DataFrame, tradeable_only: bool) -> pd.DataFrame:
    df = chain[chain["iv_ok"]] if "iv_ok" in chain.columns else chain
    if tradeable_only and "tradeable" in df.columns:
        df = df[df["tradeable"].astype(bool)]
    return df


def nearest_delta_strike(chain: pd.DataFrame, target_delta: float, right: str, expiration: date | None = None, tradeable_only: bool = True) -> pd.Series:
    """Row whose |delta| is closest to |target_delta| (0.18 and -0.18 mean the same for puts).

    Only enriched rows with a solved IV and, by default, ``tradeable`` rows are eligible.
    Ties go to the further-OTM strike (smaller |delta|).
    """
    df = _usable(chain, tradeable_only)
    df = df[df["right"] == right]
    if expiration is not None:
        df = df[pd.to_datetime(df["expiration"]).dt.date == expiration]
    if df.empty:
        raise LookupError(f"no eligible {right} rows" + (f" for {expiration}" if expiration else ""))
    dist = (df["delta"].abs() - abs(target_delta)).abs()
    return df.assign(_d=dist, _a=df["delta"].abs()).sort_values(["_d", "_a"]).iloc[0].drop(["_d", "_a"])


def nearest_strike(chain: pd.DataFrame, strike: float, right: str, expiration: date | None = None, tradeable_only: bool = True) -> pd.Series:
    df = _usable(chain, tradeable_only)
    df = df[df["right"] == right]
    if expiration is not None:
        df = df[pd.to_datetime(df["expiration"]).dt.date == expiration]
    if df.empty:
        raise LookupError(f"no eligible {right} rows")
    return df.assign(_d=(df["strike"] - strike).abs()).sort_values(["_d", "strike"]).iloc[0].drop("_d")


def nearest_dte_expiration(expirations: Iterable[date], target_dte: int, as_of: date, min_dte: int = 1) -> date:
    """Listed expiration with DTE closest to ``target_dte`` (ties -> later; ignores DTE < min_dte)."""
    cands = [(abs((e - as_of).days - target_dte), -(e - as_of).days, e) for e in expirations if (e - as_of).days >= min_dte]
    if not cands:
        raise LookupError(f"no expiration with dte >= {min_dte}")
    return min(cands)[2]
