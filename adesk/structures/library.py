"""Option structure library: every structure is defined-risk with a finite, known max loss.

``propose(underlying_bars, enriched_chain, context)`` selects real strikes and
expirations from an ENRICHED chain (adesk.greeks.chain.enrich_chain) using
the Greeks engine helpers, considering ONLY ``tradeable`` rows with a solved
IV, and returns a :class:`ProposedStructure` with its economics -- or None
when the chain cannot support the structure (the reason is recorded).

Quantities are per one unit of the structure (contract counts are a sizing
decision, made later). Prices are mids; the exit plan and the economics are
in per-share terms, dollars = x100.

Structures:
    put_credit_spread / call_credit_spread  sell ~target delta, buy the wing further OTM
    iron_condor                              both credit spreads, same expiration
    call_debit_spread / put_debit_spread     buy ~long delta, sell ~short delta further OTM
    diagonal                                 buy a longer-dated option, sell a shorter-dated
                                             one of the same right, long strike no worse than
                                             the short (max loss = debit + any adverse strike gap)
    defensive                                long put spread (or nothing)
    cash_secured_put                         ONLY if enabled AND allow-listed; max loss = full assignment
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from adesk.greeks.black_scholes import bs_price
from adesk.greeks.probability import prob_between
from adesk.greeks.structure_math import Leg, StructureEconomics, nearest_delta_strike, net_greeks, structure_economics

CREDIT_STRUCTURES = frozenset({"put_credit_spread", "call_credit_spread", "iron_condor", "cash_secured_put"})
DEBIT_STRUCTURES = frozenset({"call_debit_spread", "put_debit_spread", "diagonal", "defensive"})


@dataclass
class StructureContext:
    as_of: date
    underlying: str
    spot: float
    r: float
    q: float
    target_dte: int
    dte_min: int
    dte_max: int
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProposedStructure:
    name: str
    legs: list[Leg]
    rows: list[dict[str, Any]]                 # the chain rows behind each leg (bid/ask/OI/greeks)
    economics: StructureEconomics
    width: float | None                        # vertical/condor wing width (per share)
    expirations: tuple[date, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return self.economics.kind

    @property
    def credit_to_width(self) -> float | None:
        if self.width and self.economics.kind == "credit":
            return self.economics.net_credit / 100 / self.width
        return None

    def dtes(self, as_of: date) -> list[int]:
        return [(l.expiration - as_of).days for l in self.legs]


class SelectionError(LookupError):
    """The chain cannot support this structure (no expiration in window, no tradeable strike...)."""


# --------------------------------------------------------------------------
# selection helpers (only tradeable rows with solved IV)
# --------------------------------------------------------------------------
def _usable(chain: pd.DataFrame) -> pd.DataFrame:
    df = chain[chain["iv_ok"]] if "iv_ok" in chain else chain
    return df[df["tradeable"].astype(bool)] if "tradeable" in df else df


def _exp_dates(chain: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(chain["expiration"]).dt.date


def pick_expiration(chain: pd.DataFrame, as_of: date, target_dte: int, dte_min: int, dte_max: int) -> date:
    """Expiration with tradeable rows nearest ``target_dte`` inside [dte_min, dte_max] (ties -> later)."""
    exps = sorted({e for e in _exp_dates(_usable(chain)) if dte_min <= (e - as_of).days <= dte_max})
    if not exps:
        raise SelectionError(f"no tradeable expiration with {dte_min}-{dte_max} DTE")
    return min(exps, key=lambda e: (abs((e - as_of).days - target_dte), -(e - as_of).days))


def pick_delta(chain: pd.DataFrame, exp: date, right: str, target: float) -> pd.Series:
    try:
        return nearest_delta_strike(chain, abs(target), right, exp, tradeable_only=True)
    except LookupError as exc:
        raise SelectionError(f"no tradeable {right} near {abs(target):.2f} delta for {exp}") from exc


def pick_wing(chain: pd.DataFrame, exp: date, right: str, short_strike: float, width: float, max_width: float) -> pd.Series:
    """Tradeable strike strictly further OTM than the short, nearest short -/+ width, within max_width."""
    df = _usable(chain)
    df = df[(df["right"] == right) & (_exp_dates(df) == exp)]
    if right == "put":
        df = df[(df["strike"] < short_strike) & (df["strike"] >= short_strike - max_width)]
        goal = short_strike - width
    else:
        df = df[(df["strike"] > short_strike) & (df["strike"] <= short_strike + max_width)]
        goal = short_strike + width
    if df.empty:
        raise SelectionError(f"no tradeable {right} wing within ${max_width:g} of {short_strike:g} for {exp}")
    return df.iloc[(df["strike"] - goal).abs().argsort()].iloc[0]


def _leg(row: pd.Series, qty: int) -> Leg:
    return Leg.from_row(row, qty)


def _row_dict(row: pd.Series, qty: int, as_of: date) -> dict[str, Any]:
    keep = ("symbol", "right", "strike", "expiration", "bid", "ask", "mid", "iv", "delta", "gamma", "theta", "vega", "open_interest", "volume", "spread_pct_of_mid", "tradeable")
    d = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in keep if k in row}
    d["expiration"] = pd.Timestamp(row["expiration"]).date()
    d["dte"] = (d["expiration"] - as_of).days
    d["side"] = "long" if qty > 0 else "short"
    d["quantity"] = qty
    return d


def _single_exp(name: str, rows: list[tuple[pd.Series, int]], ctx: StructureContext, width: float | None, diag: dict[str, Any]) -> ProposedStructure:
    legs = [_leg(r, q) for r, q in rows]
    exp = legs[0].expiration
    T = float(rows[0][0]["T"])
    econ = structure_economics(legs, ctx.spot, T, ctx.r, ctx.q)
    return ProposedStructure(name, legs, [_row_dict(r, q, ctx.as_of) for r, q in rows], econ, width, (exp,), diag)


# --------------------------------------------------------------------------
# structures
# --------------------------------------------------------------------------
class BaseOptionStructure(ABC):
    name = "base"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.p = dict(params or {})

    @abstractmethod
    def propose(self, underlying_bars: pd.DataFrame | None, chain: pd.DataFrame, ctx: StructureContext) -> ProposedStructure:
        """Build the structure or raise SelectionError with the reason."""


class _CreditVertical(BaseOptionStructure):
    right = "put"

    def propose(self, underlying_bars, chain, ctx):
        p = {**ctx.params, **self.p}
        exp = pick_expiration(chain, ctx.as_of, ctx.target_dte, ctx.dte_min, ctx.dte_max)
        short = pick_delta(chain, exp, self.right, p.get("target_delta", 0.18))
        wing = pick_wing(chain, exp, self.right, float(short["strike"]), p.get("wing_width_dollars", 5.0), p.get("max_wing_width_dollars", 10.0))
        width = abs(float(short["strike"]) - float(wing["strike"]))
        return _single_exp(self.name, [(short, -1), (wing, +1)], ctx, width,
                           {"expiration": exp, "short_delta": float(short["delta"]), "wing_delta": float(wing["delta"])})


class PutCreditSpread(_CreditVertical):
    name, right = "put_credit_spread", "put"


class CallCreditSpread(_CreditVertical):
    name, right = "call_credit_spread", "call"


class IronCondor(BaseOptionStructure):
    name = "iron_condor"

    def propose(self, underlying_bars, chain, ctx):
        p = {**ctx.params, **self.p}
        exp = pick_expiration(chain, ctx.as_of, ctx.target_dte, ctx.dte_min, ctx.dte_max)
        td, ww, mw = p.get("target_delta", 0.18), p.get("wing_width_dollars", 5.0), p.get("max_wing_width_dollars", 10.0)
        sp = pick_delta(chain, exp, "put", td)
        lp = pick_wing(chain, exp, "put", float(sp["strike"]), ww, mw)
        sc = pick_delta(chain, exp, "call", td)
        lc = pick_wing(chain, exp, "call", float(sc["strike"]), ww, mw)
        if float(sp["strike"]) >= float(sc["strike"]):
            raise SelectionError("short put strike is not below the short call strike")
        width = max(float(sp["strike"]) - float(lp["strike"]), float(lc["strike"]) - float(sc["strike"]))
        return _single_exp(self.name, [(lp, +1), (sp, -1), (sc, -1), (lc, +1)], ctx, width,
                           {"expiration": exp, "short_put_delta": float(sp["delta"]), "short_call_delta": float(sc["delta"])})


class DebitVertical(BaseOptionStructure):
    """Buy ~long_delta, sell ~short_delta further OTM, same expiration."""

    def __init__(self, right: str = "call", params: dict[str, Any] | None = None, name: str | None = None) -> None:
        super().__init__(params)
        self.right = right
        self.name = name or f"{right}_debit_spread"

    def propose(self, underlying_bars, chain, ctx):
        p = {**ctx.params, **self.p}
        exp = pick_expiration(chain, ctx.as_of, ctx.target_dte, ctx.dte_min, ctx.dte_max)
        long = pick_delta(chain, exp, self.right, p.get("long_delta", 0.40))
        short = pick_delta(chain, exp, self.right, p.get("short_delta", 0.15))
        lk, sk = float(long["strike"]), float(short["strike"])
        if (self.right == "call" and not sk > lk) or (self.right == "put" and not sk < lk):
            raise SelectionError(f"short strike {sk:g} not further OTM than long strike {lk:g}")
        return _single_exp(self.name, [(long, +1), (short, -1)], ctx, abs(sk - lk),
                           {"expiration": exp, "long_delta": float(long["delta"]), "short_delta": float(short["delta"])})


class Defensive(DebitVertical):
    """Crash regimes: a long put spread (defined risk, profits from further decline) or nothing."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__("put", params, name="defensive")


class Diagonal(BaseOptionStructure):
    """Long longer-dated option, short shorter-dated option, same right.

    Defined risk requires the long strike to be no worse than the short
    (calls: long K <= short K; puts: long K >= short K); then max loss = net
    debit. Profit and POP are MODEL ESTIMATES at the short leg's expiry
    (long leg revalued with Black-Scholes at its current IV).
    """

    name = "diagonal"

    def __init__(self, right: str = "call", params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.right = right

    def propose(self, underlying_bars, chain, ctx):
        p = {**ctx.params, **self.p}
        short_exp = pick_expiration(chain, ctx.as_of, p.get("short_dte", 30), p.get("short_dte_min", 21), p.get("short_dte_max", 45))
        long_exp = pick_expiration(chain, ctx.as_of, p.get("long_dte", 75), max(ctx.dte_min, (short_exp - ctx.as_of).days + 21), ctx.dte_max)
        long = pick_delta(chain, long_exp, self.right, p.get("long_delta", 0.50))
        short = pick_delta(chain, short_exp, self.right, p.get("short_delta", 0.30))
        lk, sk = float(long["strike"]), float(short["strike"])
        if (self.right == "call" and lk > sk) or (self.right == "put" and lk < sk):
            raise SelectionError(f"diagonal long strike {lk:g} worse than short {sk:g}: not defined risk")
        legs = [_leg(long, +1), _leg(short, -1)]
        econ = diagonal_economics(legs, ctx.spot, ctx.as_of, ctx.r, ctx.q, float(short["T"]), float(long["T"]))
        return ProposedStructure(self.name, legs, [_row_dict(long, +1, ctx.as_of), _row_dict(short, -1, ctx.as_of)], econ, None,
                                 (short_exp, long_exp), {"short_expiration": short_exp, "long_expiration": long_exp, "estimated": True})


class CashSecuredPut(BaseOptionStructure):
    """Single short put, fully cash-secured: max loss = strike x 100 - credit (assignment to zero)."""

    name = "cash_secured_put"

    def propose(self, underlying_bars, chain, ctx):
        p = {**ctx.params, **self.p}
        exp = pick_expiration(chain, ctx.as_of, ctx.target_dte, ctx.dte_min, ctx.dte_max)
        short = pick_delta(chain, exp, "put", p.get("target_delta", 0.18))
        return _single_exp(self.name, [(short, -1)], ctx, None, {"expiration": exp, "assignment_cash": float(short["strike"]) * 100})


def diagonal_economics(legs: list[Leg], S: float, as_of: date, r: float, q: float, T_short: float, T_long: float) -> StructureEconomics:
    long = next(l for l in legs if l.quantity > 0)
    short = next(l for l in legs if l.quantity < 0)
    debit = long.premium - short.premium
    gap = max(0.0, (long.strike - short.strike) if long.right == "call" else (short.strike - long.strike))
    max_loss = (debit + gap) * 100
    tau = max(T_long - T_short, 1e-6)
    grid = np.linspace(S * 0.3, S * 2.5, 2001)
    sig = long.iv or 0.25
    long_val = bs_price(grid, long.strike, tau, r, q, sig, long.right)
    short_val = np.maximum(grid - short.strike, 0) if short.right == "call" else np.maximum(short.strike - grid, 0)
    pnl = (long_val - short_val - debit) * 100
    max_profit = float(pnl.max())
    sign = np.sign(pnl)
    bes = [float(grid[i] - pnl[i] * (grid[i + 1] - grid[i]) / (pnl[i + 1] - pnl[i])) for i in range(len(grid) - 1) if sign[i] != sign[i + 1] and sign[i] != 0]
    s_iv = short.iv or sig
    pop = 0.0
    edges = [0.0, *bes, math.inf]
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2 if math.isfinite(b) else a * 1.5
        if float(np.interp(mid, grid, pnl)) > 0:
            pop += prob_between(S, a, b, T_short, r, q, s_iv)
    return StructureEconomics(
        net_premium=debit * 100, kind="debit" if debit > 0 else "credit", net_credit=max(-debit * 100, 0.0), net_debit=max(debit * 100, 0.0),
        max_profit=max_profit, max_loss=max_loss, breakevens=tuple(bes), reward_to_risk=max_profit / max_loss if max_loss > 0 else math.inf,
        prob_profit=pop, sigma_used=s_iv, defined_risk=math.isfinite(max_loss), net_greeks=net_greeks(legs),
    )


def build_structure(name: str, params: dict[str, Any] | None = None) -> BaseOptionStructure:
    params = params or {}
    if name == "put_credit_spread":
        return PutCreditSpread(params)
    if name == "call_credit_spread":
        return CallCreditSpread(params)
    if name == "iron_condor":
        return IronCondor(params)
    if name == "call_debit_spread":
        return DebitVertical("call", params)
    if name == "put_debit_spread":
        return DebitVertical("put", params)
    if name == "diagonal":
        return Diagonal(params.get("right", "call"), params)
    if name == "defensive":
        return Defensive(params)
    if name == "cash_secured_put":
        return CashSecuredPut(params)
    raise ValueError(f"unknown structure {name!r}")


STRUCTURE_NAMES = ("put_credit_spread", "call_credit_spread", "iron_condor", "call_debit_spread", "put_debit_spread", "diagonal", "defensive", "cash_secured_put")
