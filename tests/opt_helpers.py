"""Optimizer context over the synthetic market (offline)."""

from __future__ import annotations

import tempfile
from datetime import date

from adesk.backtest.costs import CostModel
from adesk.backtest.data import Clock, GuardedProvider, MarketData
from adesk.backtest.engine import Backtester, EngineSettings
from adesk.backtest.optimize import Context, Objective, SearchSpace, make_context_folds, prewarm_factor_cache
from adesk.backtest.strategy import CachedScreener, StrategyConfig, SystemStrategy, rebalance_day
from adesk.data import calendar as mcal
from adesk.regime.hmm_regime import RegimeConfig
from backtest_sim import BTMarket, BTProvider, make_screener

RC = RegimeConfig(n_fit_restarts=2, train_lookback_days=756, min_train_days=378)


def sim_context(start: date, end: date, is_days: int = 252, oos_days: int = 126, n_per_kind: int = 1, rebalance_every: int = 5,
                processes: int = 4, objective: Objective = Objective(), market: BTMarket | None = None) -> tuple[Context, BTMarket]:
    m = market or BTMarket(n_per_kind=n_per_kind)
    md = MarketData(BTProvider(m), start, end, history_days=2600, chain_cache=20000)
    factor_cache: dict = {}
    chain_cache: dict = {}
    base = StrategyConfig(rebalance_every=rebalance_every, max_dte=160)

    def make(base_cfg, params, regime):
        guarded = GuardedProvider(md, Clock())
        s = SystemStrategy(CachedScreener(make_screener(guarded, m), factor_cache), regime, base_cfg, params, state_dir=tempfile.mkdtemp(prefix="opt-"))
        s.chain_cache = chain_cache
        return Backtester(md, s, CostModel(), 100_000.0, EngineSettings(rate=m.rate), guarded=guarded)

    folds = make_context_folds(start, end, is_days, oos_days)
    clock = Clock()
    warm_dates = [d for d in mcal.trading_days(start, end) if rebalance_day(d, rebalance_every)]
    prewarm_factor_cache(make_screener(GuardedProvider(md, clock), m), clock, warm_dates, factor_cache, processes)
    return Context(make, m.bars("SPY"), RC, folds, base, objective), m
