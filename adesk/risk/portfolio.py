"""Portfolio exposures: per-unit metrics, positions (open + pending), aggregates.

Per-unit metrics of a candidate or position:
    risk     $ lost at the stop (equity: |entry - stop| per share) or max loss (option, per structure)
    capital  $ committed: equity market value per share; option max loss per structure
    delta    beta-weighted $ delta (market-equivalent $ per 1x move): direction x price x beta (equity);
             net share-delta x spot x beta (option)
    vega     $ per 1 vol point (option net vega); 0 for stock
    gamma    change in $ delta for a 1% move: net share-gamma x spot x (0.01 x spot); 0 for stock
    theta    $ per day
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class UnitExposure:
    risk: float
    capital: float
    delta: float
    vega: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0


@dataclass(frozen=True)
class Position:
    recommendation_id: str
    symbol: str
    kind: str                 # equity | option
    sleeve: str
    units: int
    unit: UnitExposure
    sector: str = "unknown"
    source: str = "open"      # open | pending

    def total(self, field_name: str) -> float:
        return self.units * getattr(self.unit, field_name)


METRICS = ("risk", "capital", "delta", "vega", "gamma", "theta")


@dataclass
class PortfolioState:
    positions: list[Position] = field(default_factory=list)

    def copy(self) -> PortfolioState:
        return PortfolioState(list(self.positions))

    def add(self, p: Position) -> None:
        self.positions.append(p)

    def totals(self) -> dict[str, float]:
        return {m: sum(p.total(m) for p in self.positions) for m in METRICS}

    def option_max_loss(self) -> float:
        return sum(p.total("risk") for p in self.positions if p.kind == "option")

    def by(self, key) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for p in self.positions:
            out[key(p)] += p.total("capital")
        return dict(out)

    def capital_by_name(self) -> dict[str, float]:
        return self.by(lambda p: p.symbol)

    def capital_by_sector(self) -> dict[str, float]:
        return self.by(lambda p: p.sector)

    def capital_by_cluster(self, clusters: dict[str, int]) -> dict[str, float]:
        return self.by(lambda p: str(clusters.get(p.symbol, f"solo:{p.symbol}")))

    def risk_by_sleeve(self) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for p in self.positions:
            out[p.sleeve] += p.total("risk")
        return dict(out)

    @property
    def symbols(self) -> list[str]:
        return sorted({p.symbol for p in self.positions})


def equity_unit(price: float, stop: float, direction: int, beta: float) -> UnitExposure:
    return UnitExposure(risk=abs(price - stop), capital=price, delta=direction * price * beta)


def option_unit(max_loss: float, net_greeks: dict[str, float], spot: float, beta: float) -> UnitExposure:
    d, g = float(net_greeks.get("delta", 0.0)), float(net_greeks.get("gamma", 0.0))
    return UnitExposure(risk=max_loss, capital=max_loss, delta=d * spot * beta, vega=float(net_greeks.get("vega", 0.0)),
                        gamma=g * spot * 0.01 * spot, theta=float(net_greeks.get("theta", 0.0)))
