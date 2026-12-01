"""Horizon and structure variants: transforms of the BASE strategy configuration (never of the tuned values)."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from adesk.backtest.strategy import StrategyConfig

DEBIT_VERTICAL = {"bull": "call_debit_spread", "euphoria": "call_debit_spread", "range": "call_debit_spread",
                  "bear": "put_debit_spread", "crash": "put_debit_spread"}


def _structures(cfg: StrategyConfig, fn) -> StrategyConfig:
    rs = {r: [fn(r, dict(e)) for e in es] for r, es in cfg.options.regime_structures.items()}
    return replace(cfg, options=replace(cfg.options, regime_structures=rs))


# ---- horizons (equity holding period + matching option DTE bands)
def swing(cfg: StrategyConfig) -> StrategyConfig:
    """5-30 trading-day equity setups; income 30-45 DTE, asymmetric 30-60 DTE."""
    def f(r, e):
        if e["sleeve"] == "asymmetric":
            e.update(target_dte=45, dte_min=30, dte_max=60)
        else:
            e.update(target_dte=35, dte_min=30, dte_max=45)
        return e
    return replace(_structures(cfg, f), equity_horizons=("swing",), label=cfg.label + "|swing")


def position(cfg: StrategyConfig) -> StrategyConfig:
    """1-6 month equity trades; income 45-75 DTE, asymmetric 75-150 DTE."""
    def f(r, e):
        if e["sleeve"] == "asymmetric":
            e.update(target_dte=105, dte_min=75, dte_max=150)
        else:
            e.update(target_dte=55, dte_min=45, dte_max=75)
        return e
    return replace(_structures(cfg, f), equity_horizons=("position",), max_dte=max(cfg.max_dte, 160), label=cfg.label + "|position")


def blended(cfg: StrategyConfig) -> StrategyConfig:
    return replace(cfg, label=cfg.label + "|blended")


# ---- Sleeve 1 structures
def bullish_credit_only(cfg: StrategyConfig) -> StrategyConfig:
    """Every income entry becomes a put credit spread (no alternatives) -- including in bear regimes, by design of the test."""
    def f(r, e):
        if e["sleeve"] == "income":
            e.update(structure="put_credit_spread", alternatives=[])
        return e
    return replace(_structures(cfg, f), label=cfg.label + "|s1:put_credit")


def iron_condor_only(cfg: StrategyConfig) -> StrategyConfig:
    def f(r, e):
        if e["sleeve"] == "income":
            e.update(structure="iron_condor", alternatives=[])
        return e
    return replace(_structures(cfg, f), label=cfg.label + "|s1:condor")


# ---- Sleeve 2 structures
def debit_verticals_only(cfg: StrategyConfig) -> StrategyConfig:
    def f(r, e):
        if e["sleeve"] == "asymmetric":
            e.update(structure=DEBIT_VERTICAL.get(r, "call_debit_spread"), alternatives=[])
        if e.get("debit_alternative"):
            e["debit_alternative"] = DEBIT_VERTICAL.get(r, "call_debit_spread")
        return e
    return replace(_structures(cfg, f), label=cfg.label + "|s2:verticals")


def diagonals_only(cfg: StrategyConfig) -> StrategyConfig:
    def f(r, e):
        if e["sleeve"] == "asymmetric":
            e.update(structure="diagonal", alternatives=[])
        if e.get("debit_alternative"):
            e["debit_alternative"] = "diagonal"
        return e
    return replace(_structures(cfg, f), label=cfg.label + "|s2:diagonals")


def regime_selected(cfg: StrategyConfig) -> StrategyConfig:
    return cfg


HORIZON_VARIANTS: dict[str, Callable[[StrategyConfig], StrategyConfig]] = {"swing": swing, "position": position, "blended": blended}
S1_VARIANTS: dict[str, Callable[[StrategyConfig], StrategyConfig]] = {"put_credit_only": bullish_credit_only, "iron_condor_only": iron_condor_only,
                                                                     "s1_regime_selected": regime_selected}
S2_VARIANTS: dict[str, Callable[[StrategyConfig], StrategyConfig]] = {"debit_verticals_only": debit_verticals_only, "diagonals_only": diagonals_only,
                                                                     "s2_regime_selected": regime_selected}
