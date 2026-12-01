"""Walk-forward harness. Only the out-of-sample curve is reported as the result.

For each fold:
    in-sample  [is_start, is_end]   fit the HMM on bars <= is_end; run EVERY grid
                                    configuration on the in-sample window; pick the
                                    best by in-sample Sharpe (this is where overfitting lives)
    out-of-sample [oos_start, oos_end] (the sessions right after is_end)
                                    run the chosen configuration with the fitted HMM,
                                    FROZEN: the strategy fingerprint is checked at every
                                    bar and any change raises ParameterFreezeError
The out-of-sample segments run on ONE continuous book (positions carry across fold
boundaries, as they would live) and are stitched into one curve. In-sample results
are kept only to measure the in-sample -> out-of-sample degradation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from adesk.backtest.engine import Backtester, BacktestResult
from adesk.backtest.metrics import daily_returns, sharpe
from adesk.backtest.strategy import FrozenRegime, StrategyParams
from adesk.data import calendar as mcal
from adesk.logging_setup import get_logger
from adesk.regime.engine import prepare
from adesk.regime.hmm_regime import RegimeConfig, fit_regime_model

log = get_logger(__name__)


@dataclass(frozen=True)
class Fold:
    k: int
    is_start: date
    is_end: date
    oos_start: date
    oos_end: date


def make_folds(start: date, end: date, is_days: int, oos_days: int, min_oos_days: int = 21) -> list[Fold]:
    """Rolling windows on trading sessions; out-of-sample windows are contiguous and never overlap.
    A trailing remnant shorter than ``min_oos_days`` is dropped (too short to say anything)."""
    days = mcal.trading_days(start, end)
    folds, i = [], is_days
    while i < len(days) and len(days) - i >= min(min_oos_days, oos_days):
        j = min(i + oos_days, len(days)) - 1
        folds.append(Fold(len(folds), days[i - is_days], days[i - 1], days[i], days[j]))
        i = j + 1
    return folds


@dataclass(frozen=True)
class WalkForwardConfig:
    is_days: int = 504
    oos_days: int = 126
    grid: tuple[StrategyParams, ...] = (StrategyParams(),)
    regime: RegimeConfig = RegimeConfig()


@dataclass
class FoldResult:
    fold: Fold
    chosen: StrategyParams
    is_sharpes: dict[str, float]
    is_sharpe_chosen: float
    oos: BacktestResult
    oos_sharpe: float
    model_id: str
    fingerprint: str


@dataclass
class WalkForwardResult:
    folds: list[FoldResult]
    curve: pd.DataFrame
    trades: pd.DataFrame
    fills: pd.DataFrame
    start_equity: float
    is_returns: pd.Series
    n_trials: int
    n_tunable: int
    risk_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    flags: dict[str, int] = field(default_factory=dict)

    @property
    def oos_returns(self) -> pd.Series:
        return daily_returns(self.curve, self.start_equity)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{"fold": f.fold.k, "is": f"{f.fold.is_start}..{f.fold.is_end}", "oos": f"{f.fold.oos_start}..{f.fold.oos_end}",
                              "chosen": f.chosen.as_dict(), "is_sharpe": f.is_sharpe_chosen, "oos_sharpe": f.oos_sharpe,
                              "oos_return": f.oos.equity_curve["equity"].iloc[-1] / f.oos.initial_equity - 1, "model": f.model_id} for f in self.folds])


def fit_hmm(bars: pd.DataFrame, cfg: RegimeConfig, is_end: date):
    """Fit on usable feature rows dated <= is_end only (the last train_lookback_days of them)."""
    past = bars[bars.index.date <= is_end]
    feats, rets = prepare(past, cfg)
    train = feats.iloc[-cfg.train_lookback_days:]
    if len(train) < cfg.min_train_days:
        raise ValueError(f"only {len(train)} usable rows before {is_end} (< min_train_days {cfg.min_train_days})")
    return fit_regime_model(train, rets.loc[train.index], cfg)


class WalkForward:
    """``make_backtester(params, regime) -> Backtester`` builds a FRESH backtester (own book, strategy, guarded
    provider) -- used for in-sample runs and, once, for the continuous out-of-sample run."""

    def __init__(self, make_backtester: Callable[[StrategyParams, Any], Backtester], proxy_bars: pd.DataFrame, config: WalkForwardConfig,
                 progress: Callable[[str], None] | None = None) -> None:
        self.make = make_backtester
        self.proxy_bars = proxy_bars
        self.cfg = config
        self.progress = progress or (lambda s: None)

    def run(self, start: date, end: date) -> WalkForwardResult:
        cfg = self.cfg
        folds = make_folds(start, end, cfg.is_days, cfg.oos_days)
        if not folds:
            raise ValueError("history too short for one in-sample + out-of-sample window")
        oos_bt: Backtester | None = None
        results: list[FoldResult] = []
        is_rets: list[pd.Series] = []
        for f in folds:
            model = fit_hmm(self.proxy_bars, cfg.regime, f.is_end)
            assert model.train_end.date() <= f.is_end < f.oos_start, "HMM saw out-of-sample data"
            is_sh: dict[str, float] = {}
            best, best_sh, best_r = None, -math.inf, None
            for params in cfg.grid:
                bt = self.make(params, FrozenRegime(model))
                res = bt.run(f.is_start, f.is_end, label=f"IS{f.k}")
                r = daily_returns(res.equity_curve, res.initial_equity)
                s = sharpe(r)
                is_sh[repr(params.as_dict())] = s
                score = s if math.isfinite(s) else -1e9
                if best is None or score > best_sh:
                    best, best_sh, best_r = params, score, r
            is_rets.append(best_r)
            if oos_bt is None:
                oos_bt = self.make(best, FrozenRegime(model))
            else:                                                   # parameters change ONLY here, between segments
                oos_bt.strategy.apply(best)
                oos_bt.strategy.set_regime(FrozenRegime(model))
            fp = oos_bt.strategy.fingerprint()
            res = oos_bt.run(f.oos_start, f.oos_end, freeze=True, label=f"OOS{f.k}")
            oos_sh = sharpe(daily_returns(res.equity_curve, res.initial_equity))
            results.append(FoldResult(f, best, is_sh, best_sh, res, oos_sh, model.model_id, fp))
            self.progress(f"fold {f.k}: IS {f.is_start}..{f.is_end} -> OOS {f.oos_start}..{f.oos_end}  chosen {best.as_dict()}  "
                          f"IS Sharpe {best_sh:.2f}  OOS Sharpe {oos_sh:.2f}  equity {res.equity_curve['equity'].iloc[-1]:,.0f}")
        curve = pd.concat([r.oos.equity_curve for r in results])
        assert curve.index.is_unique and curve.index.is_monotonic_increasing
        book = oos_bt.book
        strat = oos_bt.strategy
        return WalkForwardResult(results, curve, pd.DataFrame(book.trades), pd.DataFrame([x.__dict__ for x in book.fills]), book.initial,
                                 pd.concat(is_rets), len(cfg.grid), StrategyParams.n_tunable(),
                                 pd.DataFrame(getattr(strat, "risk_log", [])), dict(oos_bt.flags))
