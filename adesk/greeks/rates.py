"""Risk-free rate and dividend-yield sources.

v1 uses a CONSTANT continuously-compounded risk-free rate from settings
(``pricing.risk_free.rate``). It is behind the :class:`RateSource`
protocol so a real curve can replace it without touching pricing code:
:class:`CurveRate` already interpolates a term structure given tenor/rate
points (e.g. from Treasury bills, converted to continuous compounding).

Dividend yields are continuous per-underlying constants (``pricing.dividend_yields``).
Ignoring them biases put/call deltas (see adesk.greeks.black_scholes).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RateSource(Protocol):
    def rate(self, t_years: float) -> float:
        """Continuously compounded zero rate for maturity ``t_years``."""
        ...


@dataclass(frozen=True)
class ConstantRate:
    value: float = 0.04

    def rate(self, t_years: float) -> float:
        return self.value


@dataclass(frozen=True)
class CurveRate:
    """Linear interpolation of zero rates by tenor; flat extrapolation."""

    tenors: Sequence[float]
    rates: Sequence[float]

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.rates) or len(self.tenors) < 1:
            raise ValueError("tenors and rates must be non-empty and the same length")
        if any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("tenors must be strictly increasing")

    def rate(self, t_years: float) -> float:
        t, ts, rs = t_years, list(self.tenors), list(self.rates)
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        for (t0, r0), (t1, r1) in zip(zip(ts, rs), zip(ts[1:], rs[1:])):
            if t0 <= t <= t1:
                return r0 + (r1 - r0) * (t - t0) / (t1 - t0)
        return rs[-1]


def simple_to_continuous(simple_annual: float, t_years: float) -> float:
    """Convert a simple (money-market) annual rate over ``t_years`` to continuous compounding."""
    return math.log1p(simple_annual * t_years) / t_years


@dataclass(frozen=True)
class DividendYields:
    yields: Mapping[str, float] = field(default_factory=dict)
    default: float = 0.0

    def q(self, symbol: str) -> float:
        return float(self.yields.get(symbol.upper(), self.default))


def rate_source_from_settings(pricing: Mapping[str, Any]) -> RateSource:
    rf = pricing.get("risk_free", {})
    kind = rf.get("source", "constant")
    if kind == "constant":
        return ConstantRate(float(rf.get("rate", 0.04)))
    if kind == "curve":
        pts = sorted((float(k), float(v)) for k, v in rf["curve"].items())
        return CurveRate([p[0] for p in pts], [p[1] for p in pts])
    raise ValueError(f"unknown risk_free.source {kind!r}")


def dividend_yields_from_settings(pricing: Mapping[str, Any]) -> DividendYields:
    dy = dict(pricing.get("dividend_yields", {}))
    default = float(dy.pop("default", 0.0))
    return DividendYields({k.upper(): float(v) for k, v in dy.items()}, default)
