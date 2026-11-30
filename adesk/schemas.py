"""Shared, logic-free data containers passed between pipeline stages.

These dataclasses define the contract between modules so that stub
signatures can be precisely typed today and implemented later without
changing interfaces. Nothing in here computes anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Literal


class Sleeve(str, Enum):
    """Risk-budget sleeves. Allocation percentages live in settings.yaml."""

    INCOME = "income"
    ASYMMETRIC = "asymmetric"
    EQUITY = "equity"


class StructureType(str, Enum):
    """Every structure the system is allowed to recommend.

    Options structures are defined-risk only: no naked short options, ever.
    """

    EQUITY_LONG = "equity_long"
    PUT_CREDIT_SPREAD = "put_credit_spread"
    CALL_CREDIT_SPREAD = "call_credit_spread"
    IRON_CONDOR = "iron_condor"
    CALL_DEBIT_SPREAD = "call_debit_spread"
    PUT_DEBIT_SPREAD = "put_debit_spread"


#: Structures whose maximum loss is known and bounded at entry.
DEFINED_RISK_STRUCTURES: frozenset[StructureType] = frozenset(
    {
        StructureType.PUT_CREDIT_SPREAD,
        StructureType.CALL_CREDIT_SPREAD,
        StructureType.IRON_CONDOR,
        StructureType.CALL_DEBIT_SPREAD,
        StructureType.PUT_DEBIT_SPREAD,
    }
)


@dataclass(frozen=True)
class RegimeState:
    """Output of the regime model for one as-of timestamp."""

    as_of: datetime
    label: str
    state_index: int
    confidence: float
    probabilities: dict[str, float]
    features: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class OptionContract:
    """A single listed option with a quote snapshot."""

    symbol: str
    underlying: str
    expiration: date
    strike: float
    right: Literal["call", "put"]
    bid: float
    ask: float
    open_interest: int | None = None
    volume: int | None = None
    implied_vol: float | None = None


@dataclass(frozen=True)
class Greeks:
    """Black-Scholes greeks for one contract (per 1 underlying share)."""

    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


@dataclass(frozen=True)
class OptionLeg:
    """One leg of a recommended structure. ``quantity`` > 0 is long."""

    contract: OptionContract
    quantity: int
    greeks: Greeks | None = None


@dataclass(frozen=True)
class TradeStructure:
    """A candidate structure (equity or defined-risk options)."""

    underlying: str
    structure_type: StructureType
    sleeve: Sleeve
    legs: tuple[OptionLeg, ...] = ()
    shares: int = 0
    entry_price: float | None = None  # net debit (+) / credit (-) or share price
    max_loss: float | None = None
    max_profit: float | None = None
    breakevens: tuple[float, ...] = ()


@dataclass(frozen=True)
class Candidate:
    """A structure plus the quantitative evidence behind it."""

    structure: TradeStructure
    signal_name: str
    quant_score: float
    features: dict[str, float] = field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class AnalystVerdict:
    """LLM analyst output. Veto-only: it can block, never create or resize."""

    decision: Literal["pass", "veto"]
    reason: str
    model: str
    confidence: float | None = None
    raw_output: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskVerdict:
    """Deterministic risk-engine output for one candidate."""

    approved: bool
    sized_quantity: int
    risk_dollars: float
    violations: tuple[str, ...] = ()
    checks: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Recommendation:
    """Final ranked recommendation shown to the human operator."""

    recommendation_id: str
    created_at: datetime
    rank: int
    candidate: Candidate
    regime: RegimeState
    risk: RiskVerdict
    analyst: AnalystVerdict | None = None
    exit_plan: dict[str, Any] = field(default_factory=dict)
