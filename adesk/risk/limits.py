"""Risk limits: hard ceilings in CODE, defaults in settings, config may only TIGHTEN.

Every limit has a module-level ceiling below. :meth:`RiskLimits.from_settings`
rejects (raises :class:`RiskConfigError`) any configured value that is looser
than its ceiling, so a careless edit of settings.yaml cannot widen the
system's risk. Circuit-breaker thresholds work the same way: config may
lower them (stricter), never raise them.

Units (all "% of current account equity" unless noted):
    risk_per_trade_pct          $ lost at the stop, per equity trade (x conviction)
    option_max_loss_pct         max loss of one option trade (all contracts)
    premium_at_risk_pct         sum of max loss across ALL option structures
    per_name_pct                capital committed to one underlying:
                                equity market value + option max loss
    cluster_pct / sector_pct    the same capital measure, per correlated cluster / sector
    delta_pct                   |net beta-weighted $ delta|
    vega_pct                    |net $ vega| per 1 vol point
    gamma_pct                   |change in net $ delta for a 1% move in every underlying|
    gross_leverage              (equity market value + option max loss) / equity  [x]
    total_risk_budget_pct       $ at risk (to stops / max loss) across the book; split by
                                sleeve allocation (income 45 / asymmetric 35 / equity 20)
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

# --- hard ceilings (the loosest any configuration may ever be) -----------------
RISK_PER_TRADE_CEILING_PCT: float = 4.0
OPTION_MAX_LOSS_CEILING_PCT: float = 3.0
PREMIUM_AT_RISK_CEILING_PCT: float = 40.0
PER_NAME_CEILING_PCT: float = 25.0
CLUSTER_CEILING_PCT: float = 40.0
SECTOR_CEILING_PCT: float = 35.0
DELTA_CEILING_PCT: float = 150.0
VEGA_CEILING_PCT: float = 2.0
GAMMA_CEILING_PCT: float = 25.0
CASH_LEVERAGE_CEILING: float = 1.0
MARGIN_LEVERAGE_CEILING: float = 1.5
CONTRACTS_PER_TRADE_CEILING: int = 50
TOTAL_RISK_BUDGET_CEILING_PCT: float = 30.0
MAX_RECS_PER_DAY_CEILING: int = 20
KELLY_FRACTION_CEILING: float = 0.5

# --- circuit breakers (config may only make these STRICTER, i.e. smaller) -----
DAILY_HALVE_DRAWDOWN_PCT: float = 3.0      # day drawdown >= this: halve all new sizes
DAILY_HALT_DRAWDOWN_PCT: float = 5.0       # day drawdown >= this: no new entries today
PEAK_FULL_STOP_DRAWDOWN_PCT: float = 18.0  # drawdown from peak >= this: full stop, manual reset
HALVE_SIZE_FACTOR: float = 0.5


class RiskConfigError(ValueError):
    """A configured limit is looser than its hard ceiling (or otherwise invalid)."""


@dataclass(frozen=True)
class RiskLimits:
    risk_per_trade_pct: float = 2.0
    option_max_loss_pct: float = 1.5
    contracts_per_trade: int = 10
    premium_at_risk_pct: float = 25.0
    per_name_pct: float = 15.0
    cluster_pct: float = 30.0
    sector_pct: float = 25.0
    delta_pct: float = 100.0
    vega_pct: float = 0.5
    gamma_pct: float = 10.0
    account_type: str = "cash"                 # cash | margin
    gross_leverage: float = 1.0
    total_risk_budget_pct: float = 20.0
    sleeve_allocations: dict[str, float] = field(default_factory=lambda: {"income": 45.0, "asymmetric": 35.0, "equity": 20.0})
    max_recommendations_per_day: int = 5
    daily_halve_pct: float = DAILY_HALVE_DRAWDOWN_PCT
    daily_halt_pct: float = DAILY_HALT_DRAWDOWN_PCT
    peak_full_stop_pct: float = PEAK_FULL_STOP_DRAWDOWN_PCT
    kelly_enabled: bool = False
    kelly_fraction: float = 0.25
    kelly_min_trades: int = 30
    correlation_threshold: float = 0.70
    correlation_lookback_days: int = 60
    dte_warning_buffer_days: int = 3

    def __post_init__(self) -> None:
        problems = []
        ceil = {
            "risk_per_trade_pct": RISK_PER_TRADE_CEILING_PCT, "option_max_loss_pct": OPTION_MAX_LOSS_CEILING_PCT,
            "contracts_per_trade": CONTRACTS_PER_TRADE_CEILING, "premium_at_risk_pct": PREMIUM_AT_RISK_CEILING_PCT,
            "per_name_pct": PER_NAME_CEILING_PCT, "cluster_pct": CLUSTER_CEILING_PCT, "sector_pct": SECTOR_CEILING_PCT,
            "delta_pct": DELTA_CEILING_PCT, "vega_pct": VEGA_CEILING_PCT, "gamma_pct": GAMMA_CEILING_PCT,
            "total_risk_budget_pct": TOTAL_RISK_BUDGET_CEILING_PCT, "max_recommendations_per_day": MAX_RECS_PER_DAY_CEILING,
            "kelly_fraction": KELLY_FRACTION_CEILING,
            "daily_halve_pct": DAILY_HALVE_DRAWDOWN_PCT, "daily_halt_pct": DAILY_HALT_DRAWDOWN_PCT, "peak_full_stop_pct": PEAK_FULL_STOP_DRAWDOWN_PCT,
        }
        for name, c in ceil.items():
            v = getattr(self, name)
            if not v > 0:
                problems.append(f"risk.{name} must be > 0, got {v}")
            elif v > c:
                problems.append(f"risk.{name} = {v} is LOOSER than the hard ceiling {c} (config may only tighten)")
        if self.account_type not in ("cash", "margin"):
            problems.append("risk.account_type must be cash or margin")
        lev_ceiling = CASH_LEVERAGE_CEILING if self.account_type == "cash" else MARGIN_LEVERAGE_CEILING
        if not 0 < self.gross_leverage <= lev_ceiling:
            problems.append(f"risk.gross_leverage = {self.gross_leverage} exceeds the {self.account_type}-account ceiling {lev_ceiling}")
        if not self.daily_halve_pct < self.daily_halt_pct:
            problems.append("risk.circuit_breakers: daily_halve_pct must be below daily_halt_pct")
        if abs(sum(self.sleeve_allocations.values()) - 100.0) > 1e-6:
            problems.append("sleeve allocations must sum to 100")
        if problems:
            raise RiskConfigError("; ".join(problems))

    @property
    def leverage_ceiling(self) -> float:
        return CASH_LEVERAGE_CEILING if self.account_type == "cash" else MARGIN_LEVERAGE_CEILING

    def sleeve_budget_pct(self, sleeve: str) -> float:
        return self.total_risk_budget_pct * self.sleeve_allocations.get(sleeve, 0.0) / 100.0

    @classmethod
    def from_settings(cls, risk: dict[str, Any], sleeves: dict[str, Any] | None = None) -> RiskLimits:
        cb = risk.get("circuit_breakers", {}) or {}
        k = risk.get("kelly", {}) or {}
        alloc = {n: float(v["allocation_pct"]) for n, v in (sleeves or {}).items() if v.get("enabled", True)} or None
        kw: dict[str, Any] = {
            "risk_per_trade_pct": risk.get("per_trade_equity_risk_pct"), "option_max_loss_pct": risk.get("max_loss_per_option_structure_pct"),
            "contracts_per_trade": risk.get("max_contracts_per_trade"), "premium_at_risk_pct": risk.get("total_premium_at_risk_pct"),
            "per_name_pct": risk.get("per_name_cap_pct"), "cluster_pct": risk.get("correlated_cluster_cap_pct"), "sector_pct": risk.get("sector_cap_pct"),
            "delta_pct": risk.get("max_portfolio_delta_pct"), "vega_pct": risk.get("max_portfolio_vega_pct"), "gamma_pct": risk.get("max_portfolio_gamma_pct"),
            "account_type": risk.get("account_type"), "gross_leverage": risk.get("gross_leverage_cap"), "total_risk_budget_pct": risk.get("total_risk_budget_pct"),
            "max_recommendations_per_day": risk.get("max_recommendations_per_day"),
            "daily_halve_pct": cb.get("daily_halve_drawdown_pct"), "daily_halt_pct": cb.get("daily_halt_drawdown_pct"), "peak_full_stop_pct": cb.get("peak_full_stop_drawdown_pct"),
            "kelly_enabled": k.get("enabled"), "kelly_fraction": k.get("fraction"), "kelly_min_trades": k.get("min_closed_trades"),
            "correlation_threshold": risk.get("correlation_threshold"), "correlation_lookback_days": risk.get("correlation_lookback_days"),
            "dte_warning_buffer_days": risk.get("dte_warning_buffer_days"), "sleeve_allocations": alloc,
        }
        return cls(**{k2: v for k2, v in kw.items() if v is not None})
