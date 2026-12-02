"""`python main.py backtest`: wire the real (Polygon, point-in-time) data layer into the walk-forward harness."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from adesk.backtest.costs import CostModel
from adesk.backtest.data import Clock, GuardedProvider, MarketData
from adesk.backtest.engine import Backtester, EngineSettings
from adesk.backtest.report import Report, build_report
from adesk.backtest.strategy import FixtureAnalyst, StrategyConfig, StrategyParams, SystemStrategy
from adesk.backtest.walkforward import WalkForward, WalkForwardConfig, WalkForwardResult
from adesk.logging_setup import get_logger

log = get_logger(__name__)


def _components(config: Any) -> dict[str, Any]:
    from adesk.greeks.rates import dividend_yields_from_settings, rate_source_from_settings
    from adesk.rank.slate import RankerConfig
    from adesk.regime.hmm_regime import RegimeConfig
    from adesk.risk.limits import RiskLimits
    from adesk.signals.equity import EquityConfig
    from adesk.structures.engine import OptionsConfig

    bt = config.section("backtest")
    pricing = config.section("pricing")
    return {
        "regime": RegimeConfig.from_settings(dict(config.section("regime"))),
        "strategy": StrategyConfig(tuple(bt.get("sleeves", ("income", "asymmetric", "equity"))), EquityConfig.from_config(config), OptionsConfig.from_config(config),
                                   RankerConfig.from_config(config), RiskLimits.from_settings(dict(config.section("risk")), dict(config.section("sleeves"))),
                                   int(bt.get("rebalance_every", 1)), market_proxy=config.get("regime.proxy", "SPY")),
        "grid": tuple(StrategyParams(**g) for g in (bt.get("walk_forward", {}).get("grid") or [{}])),
        "costs": CostModel.from_settings(bt.get("costs", {})),
        "engine": EngineSettings(rate_source_from_settings(pricing).rate(0.1), {**dividend_yields_from_settings(pricing).yields},
                                 bt.get("missing_chain_policy", "skip"), bt.get("residual_shares", "next_open")),
        "wf": bt.get("walk_forward", {}),
        "analyst": FixtureAnalyst.from_jsonl(config.root / bt["analyst_fixture"]) if bt.get("analyst", "disabled") == "fixture" else None,
    }


def run_backtest(config: Any, start: date, end: date, initial_equity: float, provider: Any | None = None, out_dir: Path | None = None,
                 progress: Any = print) -> tuple[WalkForwardResult, Report]:
    from adesk.universe.screener import ScreenConfig, Screener
    from adesk.universe.universe import UniverseBuilder

    c = _components(config)
    if provider is None:
        from adesk.data.polygon import PolygonHistorical
        from adesk.data.provider import PolygonProvider

        provider = PolygonProvider(PolygonHistorical.from_config(config))
    hist_days = int(c["regime"].train_lookback_days * 1.6) + 800
    md = MarketData(provider, start, end, history_days=hist_days)

    def make(params: StrategyParams, regime: Any) -> Backtester:
        guarded = GuardedProvider(md, Clock())
        builder = UniverseBuilder.from_config(config, guarded)
        builder.today = end
        iv = _iv_source(config, guarded)
        screener = Screener(builder, ScreenConfig.from_config(config), iv)
        strat = SystemStrategy(screener, regime, c["strategy"], params, c["analyst"], builder.sectors, iv)
        return Backtester(md, strat, c["costs"], initial_equity, c["engine"], guarded=guarded)

    wfc = WalkForwardConfig(int(c["wf"].get("in_sample_days", 504)), int(c["wf"].get("out_of_sample_days", 126)), c["grid"], c["regime"])
    proxy = md.bars(c["regime"].proxy)
    wf = WalkForward(make, proxy, wfc, progress).run(start, end)
    report = build_report(wf, proxy["close"], c["strategy"].risk)
    out = Path(out_dir or config.root / "reports") / f"backtest_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(report.text())
    wf.curve.to_csv(out / "oos_equity_curve.csv")
    wf.trades.to_csv(out / "trades.csv", index=False)
    wf.fills.to_csv(out / "fills.csv", index=False)
    wf.table().to_csv(out / "folds.csv", index=False)
    from adesk.track.analysis import performance_summary          # what live tracking compares itself against

    (out / "summary.json").write_text(json.dumps(performance_summary(report.performance, c["costs"]), default=str, indent=2))
    progress(report.text())
    progress(f"written to {out}")
    return wf, report


def _iv_source(config: Any, provider: Any) -> Any:
    from adesk.greeks.rates import dividend_yields_from_settings, rate_source_from_settings
    from adesk.universe.iv_history import ChainIVSource, IVHistoryStore

    pricing = config.section("pricing")
    store = IVHistoryStore(config.root / "cache" / "iv_history.duckdb")
    return ChainIVSource(provider, store, rate_source_from_settings(pricing), dividend_yields_from_settings(pricing))


def run_optimize(config: Any, start: date, end: date, initial_equity: float, write: bool = False, provider: Any | None = None,
                 out_dir: Path | None = None, processes: int = 4, progress: Any = print) -> dict[str, Any]:
    """Nested walk-forward optimization on the real (Polygon, point-in-time) data layer. Writes settings.yaml only with ``write``."""
    from adesk.backtest.opt_study import objective_from_settings, run_study
    from adesk.backtest.optimize import Context, make_context_folds, prewarm_factor_cache
    from adesk.backtest.strategy import CachedScreener, rebalance_day
    from adesk.data import calendar as mcal
    from adesk.universe.screener import ScreenConfig, Screener
    from adesk.universe.universe import UniverseBuilder

    c = _components(config)
    o = dict(config.section("optimize"))
    if provider is None:
        from adesk.data.polygon import PolygonHistorical
        from adesk.data.provider import PolygonProvider

        provider = PolygonProvider(PolygonHistorical.from_config(config))
    md = MarketData(provider, start, end, history_days=int(c["regime"].train_lookback_days * 1.6) + 800)
    factor_cache: dict = {}
    chain_cache: dict = {}

    def screener_for(guarded: GuardedProvider) -> Screener:
        builder = UniverseBuilder.from_config(config, guarded)
        builder.today = end
        return Screener(builder, ScreenConfig.from_config(config), _iv_source(config, guarded))

    def make(base_cfg: StrategyConfig, params: Any, regime: Any) -> Backtester:
        guarded = GuardedProvider(md, Clock())
        sc = screener_for(guarded)
        strat = SystemStrategy(CachedScreener(sc, factor_cache), regime, base_cfg, params, c["analyst"], sc.builder.sectors, sc.iv_source)
        strat.chain_cache = chain_cache
        return Backtester(md, strat, c["costs"], initial_equity, c["engine"], guarded=guarded)

    folds = make_context_folds(start, end, int(o.get("in_sample_days", 504)), int(o.get("out_of_sample_days", 126)))
    clock = Clock()
    dates = [d for d in mcal.trading_days(start, end) if rebalance_day(d, c["strategy"].rebalance_every)]
    progress(f"warming {len(dates)} screener factor tables ...")
    prewarm_factor_cache(screener_for(GuardedProvider(md, clock)), clock, dates, factor_cache, processes)
    proxy = md.bars(c["regime"].proxy)
    ctx = Context(make, proxy, c["regime"], folds, c["strategy"], objective_from_settings(o))
    out = Path(out_dir or config.root / "reports") / f"optimize_{datetime.now():%Y%m%d_%H%M%S}"
    live = Path(config.source_path)
    target = live if write else out / "settings.optimized.yaml"
    return run_study(ctx, proxy["close"], o, out, int(o.get("budget", 12)), 4, c["strategy"], target, live, synthetic=False,
                     data_label=f"{getattr(provider, 'name', 'provider')} historical data", processes=processes, emit=progress)
