"""Scripted strategies and a cached 5-year equity backtest for backtest tests."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

from adesk.backtest.engine import Decision
from backtest_sim import BTMarket, build, make_screener


@dataclass
class Scripted:
    """Orders keyed by decision date (a callable may build them from the context)."""

    script: dict = field(default_factory=dict)
    regime: str = "bull"
    seen: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    def decide(self, ctx):
        self.seen.append(ctx.as_of)
        o = self.script.get(ctx.as_of, [])
        return Decision(o(ctx) if callable(o) else list(o), self.regime, {self.regime: 1.0})

    def fingerprint(self):
        return repr(sorted(self.params.items()))


CHECK1 = (date(2021, 1, 4), date(2025, 12, 31))


@lru_cache(maxsize=1)
def equity_backtest():
    """Checkpoint 1: equity sleeve only, 5 years of daily bars, full pipeline (rolling HMM, screener, engine, slate, risk)."""
    from adesk.backtest.strategy import RollingRegime, StrategyConfig, SystemStrategy
    from adesk.logging_setup import setup_logging
    from adesk.regime.hmm_regime import RegimeConfig

    setup_logging(log_dir=tempfile.mkdtemp(), console=False)
    m = BTMarket(n_per_kind=3)
    rc = RegimeConfig(retrain_frequency="quarterly", n_fit_restarts=2, train_lookback_days=756, min_train_days=504)
    fac = lambda g: SystemStrategy(make_screener(g, m), RollingRegime(rc), StrategyConfig(sleeves=("equity",), rebalance_every=5))
    bt = build(m, *CHECK1, fac)
    return bt, bt.run(*CHECK1)


WF_RANGE = (date(2019, 1, 2), date(2021, 6, 30))


@lru_cache(maxsize=1)
def small_walkforward():
    """Checkpoint 3 (test-sized): all three sleeves, 2 configurations, 252-session IS / 126-session OOS folds."""
    from adesk.backtest.strategy import StrategyConfig, StrategyParams, SystemStrategy
    from adesk.backtest.walkforward import WalkForward, WalkForwardConfig
    from adesk.logging_setup import setup_logging
    from adesk.regime.hmm_regime import RegimeConfig

    setup_logging(log_dir=tempfile.mkdtemp(), console=False)
    m = BTMarket(n_per_kind=1)
    rc = RegimeConfig(n_fit_restarts=2, train_lookback_days=756, min_train_days=378)
    grid = (StrategyParams(0.20, 0.25, 0.50), StrategyParams(0.35, 0.40, 0.65))
    mk = lambda params, regime: build(m, *WF_RANGE, lambda g: SystemStrategy(make_screener(g, m), regime, StrategyConfig(rebalance_every=10), params))
    wf = WalkForward(mk, m.bars("SPY"), WalkForwardConfig(252, 126, grid, rc))
    return m, wf.run(*WF_RANGE)
