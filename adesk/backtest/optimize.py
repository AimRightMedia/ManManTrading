"""Parameter optimization that tries to tune as little as possible and reports how much of the gain is noise.

* Objective: CAGR / max(max drawdown, floor) (Calmar-style). A configuration whose evaluated drawdown reaches the
  18% full-stop ceiling, or that trades too little to measure, is INVALID -- excluded, not ranked low.
* Search space: a few named dimensions from settings (``optimize.search_space``), capped at ``max_dimensions``
  (itself capped by HARD_MAX_DIMENSIONS in code). The harness refuses to run a larger space.
* Nested walk-forward: for every fold the candidates are scored on the IN-SAMPLE window only; the winner trades the
  next out-of-sample window frozen. Reported result = the stitched out-of-sample curve.
* Baselines over the identical out-of-sample sessions: fixed defaults (never optimized) and the LEAKY global
  optimum (chosen on the same out-of-sample data it is scored on). leaky - nested = the overfit premium.
* Every evaluation (fold, window, configuration, metrics) is appended to a JSONL log.
"""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing as mp
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adesk.backtest import metrics as M
from adesk.backtest.strategy import FrozenRegime, StrategyConfig, StrategyParams
from adesk.backtest.walkforward import Fold, fit_hmm, make_folds
from adesk.logging_setup import get_logger
from adesk.risk.limits import PEAK_FULL_STOP_DRAWDOWN_PCT
from adesk.structures import rules as R

log = get_logger(__name__)
HARD_MAX_DIMENSIONS = 8
DIMENSION_KINDS = ("income_short_delta", "income_target_dte", "asym_target_dte", "profit_target_pct", "atr_stop_scale",
                   "regime_confidence_threshold", "sleeve_allocation")


class SearchSpaceError(ValueError):
    pass


# --------------------------------------------------------------------------- objective
@dataclass(frozen=True)
class Objective:
    dd_floor: float = 0.05                      # drawdowns below 5% are not rewarded further (avoids dividing by ~0)
    dd_ceiling: float = PEAK_FULL_STOP_DRAWDOWN_PCT / 100
    min_trades: int = 5

    def score(self, curve: pd.DataFrame, trades: pd.DataFrame, start_equity: float) -> dict[str, Any]:
        p = M.performance(curve, trades, start_equity)
        out = {k: p[k] for k in ("total_return", "cagr", "sharpe", "max_drawdown", "trades", "win_rate", "profit_factor", "exposure")}
        # the ratio before the validity gate: never used to SELECT a valid config, only for diagnostics (sensitivity shape,
        # the leaky baseline when nothing is valid)
        out["raw_score"] = float(p["cagr"] / max(p["max_drawdown"], self.dd_floor))
        if p["max_drawdown"] >= self.dd_ceiling:
            return {**out, "valid": False, "score": None, "reason": f"drawdown {p['max_drawdown']:.1%} >= {self.dd_ceiling:.0%} full-stop ceiling"}
        if p["trades"] < self.min_trades:
            return {**out, "valid": False, "score": None, "reason": f"{p['trades']} trades < {self.min_trades}: not measurable"}
        return {**out, "valid": True, "score": float(p["cagr"] / max(p["max_drawdown"], self.dd_floor)), "reason": ""}


# --------------------------------------------------------------------------- search space
@dataclass(frozen=True)
class Dimension:
    name: str
    kind: str
    values: tuple
    default: Any
    regimes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in DIMENSION_KINDS:
            raise SearchSpaceError(f"unknown dimension kind {self.kind!r}; known: {DIMENSION_KINDS}")
        if self.default not in self.values:
            raise SearchSpaceError(f"{self.name}: default {self.default!r} must be one of its values {self.values}")
        if len(self.values) < 2:
            raise SearchSpaceError(f"{self.name}: a dimension needs at least 2 values")


@dataclass(frozen=True)
class ParamSet:
    values: tuple[tuple[str, Any], ...]
    dims: tuple[Dimension, ...] = field(compare=False, repr=False, default=())

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)

    def label(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.values)

    def with_value(self, name: str, value: Any) -> ParamSet:
        return ParamSet(tuple((k, value if k == name else v) for k, v in self.values), self.dims)

    def configure(self, base: StrategyConfig) -> tuple[StrategyConfig, StrategyParams]:
        """Apply the values to a COPY of the base configuration (the base is never mutated)."""
        eq, oc, risk, ranker = base.equity, base.options, base.risk, base.ranker
        structures = {r: [dict(e) for e in es] for r, es in oc.regime_structures.items()}
        sp = StrategyParams()
        kinds = {d.name: d for d in self.dims}
        for name, v in self.values:
            d = kinds[name]
            regimes = d.regimes or tuple(structures)
            if d.kind in ("income_short_delta", "income_target_dte", "asym_target_dte"):
                sleeve = "asymmetric" if d.kind == "asym_target_dte" else "income"
                band = oc.asymmetric if sleeve == "asymmetric" else oc.income
                for r in regimes:
                    for e in structures.get(r, []):
                        if e.get("sleeve") != sleeve:
                            continue
                        if d.kind == "income_short_delta":
                            e["target_delta"] = float(v)
                        else:
                            e["target_dte"] = int(v)
                            e["dte_min"] = max(R.OPEN_DTE_FLOOR + 1, min(band.dte_min, int(v) - 5))
                            e["dte_max"] = max(band.dte_max, int(v) + 5)
            elif d.kind == "profit_target_pct":
                oc = replace(oc, income=replace(oc.income, profit_target_pct=float(v)))
            elif d.kind == "atr_stop_scale":
                from adesk.signals.strategies import STRATEGIES, BaseEquityStrategy

                params = {}
                for sname in set(eq.regime_strategies.values()):
                    p = {**BaseEquityStrategy.DEFAULTS, **STRATEGIES[sname].DEFAULTS, **dict(eq.strategy_params.get(sname, {}))}
                    q = dict(eq.strategy_params.get(sname, {}))
                    for k in ("stop_atr", "position_stop_atr"):
                        if k in p:
                            q[k] = round(float(p[k]) * float(v), 4)
                    params[sname] = q
                eq = replace(eq, strategy_params={**dict(eq.strategy_params), **params})
            elif d.kind == "regime_confidence_threshold":
                sp = replace(sp, regime_confidence_threshold=float(v))
            elif d.kind == "sleeve_allocation":
                parts = [float(x) for x in str(v).split("/")]
                alloc = dict(zip(("income", "asymmetric", "equity"), parts))
                risk = replace(risk, sleeve_allocations=alloc)
                ranker = replace(ranker, diversify=replace(ranker.diversify, sleeve_allocations=alloc))
        oc = replace(oc, regime_structures=structures)
        return replace(base, equity=eq, options=oc, risk=risk, ranker=ranker), sp


@dataclass(frozen=True)
class SearchSpace:
    dims: tuple[Dimension, ...]
    max_dimensions: int = 7

    def __post_init__(self) -> None:
        if self.max_dimensions > HARD_MAX_DIMENSIONS:
            raise SearchSpaceError(f"max_dimensions {self.max_dimensions} exceeds the hard cap {HARD_MAX_DIMENSIONS}")
        if len(self.dims) > self.max_dimensions:
            raise SearchSpaceError(f"search space has {len(self.dims)} dimensions > cap {self.max_dimensions}: refusing to run "
                                   f"(each extra dimension multiplies the multiple-testing problem)")
        names = [d.name for d in self.dims]
        if len(set(names)) != len(names):
            raise SearchSpaceError("duplicate dimension names")

    @classmethod
    def from_settings(cls, opt: Mapping[str, Any]) -> SearchSpace:
        dims = tuple(Dimension(d["name"], d["kind"], tuple(d["values"]), d["default"], tuple(d.get("regimes") or ()))
                     for d in opt.get("search_space", []))
        return cls(dims, int(opt.get("max_dimensions", 7)))

    @property
    def cardinality(self) -> int:
        return int(np.prod([len(d.values) for d in self.dims])) if self.dims else 1

    def default(self) -> ParamSet:
        return ParamSet(tuple((d.name, d.default) for d in self.dims), self.dims)

    def all(self) -> Iterable[ParamSet]:
        for combo in itertools.product(*[d.values for d in self.dims]):
            yield ParamSet(tuple(zip([d.name for d in self.dims], combo)), self.dims)

    def sample(self, n: int, seed: int = 7) -> list[ParamSet]:
        """``n`` distinct configurations (default always included), drawn ONCE so every fold scores the same set
        and the multiple-testing count is exactly ``n``."""
        default = self.default()
        if n >= self.cardinality:
            return [default] + [p for p in self.all() if p != default]
        rng = random.Random(seed)
        out, seen = [default], {default}
        while len(out) < n:
            p = ParamSet(tuple((d.name, rng.choice(d.values)) for d in self.dims), self.dims)
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    def describe(self) -> str:
        L = [f"{'dimension':<28}{'kind':<30}{'regimes':<18}{'values':<38}default"]
        for d in self.dims:
            L.append(f"{d.name:<28}{d.kind:<30}{','.join(d.regimes) or 'all':<18}{str(list(d.values)):<38}{d.default}")
        L.append(f"{len(self.dims)} dimensions (cap {self.max_dimensions}, hard cap {HARD_MAX_DIMENSIONS}); full grid cardinality {self.cardinality:,}")
        return "\n".join(L)


# --------------------------------------------------------------------------- evaluation (parallel)
@dataclass
class Evaluation:
    params: ParamSet
    variant: str
    window: str
    start: date
    end: date
    curve: pd.DataFrame
    trades: pd.DataFrame
    start_equity: float
    metrics: dict[str, Any]
    seconds: float

    @property
    def returns(self) -> pd.Series:
        return M.daily_returns(self.curve, self.start_equity)


class Context:
    """What workers need: ``make(base_cfg, params, regime) -> Backtester`` and the per-fold HMMs."""

    def __init__(self, make: Callable[..., Any], proxy_bars: pd.DataFrame, regime_cfg: Any, folds: list[Fold], base_cfg: StrategyConfig,
                 objective: Objective = Objective(), warm: Callable[[list[date]], None] | None = None) -> None:
        self.make, self.proxy_bars, self.regime_cfg, self.folds, self.base_cfg, self.objective = make, proxy_bars, regime_cfg, folds, base_cfg, objective
        self.models = [fit_hmm(proxy_bars, regime_cfg, f.is_end) for f in folds]
        for f, m in zip(folds, self.models):
            assert m.train_end.date() <= f.is_end < f.oos_start
        self.warm = warm

    def run_segments(self, params: Any, segments: Sequence[tuple[date, date, int]], base_cfg: StrategyConfig | None = None,
                     variant: str = "default", window: str = "") -> Evaluation:
        """One continuous book over consecutive segments; params FROZEN throughout; the fold's HMM swaps at boundaries."""
        t0 = time.time()
        bt = None
        for start, end, k in segments:
            regime = FrozenRegime(self.models[k])
            if bt is None:
                bt = self.make(base_cfg or self.base_cfg, params, regime)
            else:
                bt.strategy.set_regime(regime)
            bt.run(start, end, freeze=True, label=window)
        curve = pd.DataFrame(bt.rows).set_index("date")
        trades = pd.DataFrame(bt.book.trades)
        m = self.objective.score(curve, trades, bt.book.initial)
        return Evaluation(params, variant, window, segments[0][0], segments[-1][1], curve, trades, bt.book.initial, m, time.time() - t0)


_CTX: Context | None = None


def _job(args: tuple) -> Evaluation:
    params, segments, base_cfg, variant, window = args
    return _CTX.run_segments(params, segments, base_cfg, variant, window)


def _worker_init() -> None:
    """Forked workers must not share the parent's RotatingFileHandler: concurrent rollovers race on the rename and
    raise. Workers keep console/other handlers; the optimizer's own JSONL log is written by the parent."""
    import logging

    for name in ("adesk", ""):
        lg = logging.getLogger(name)
        for h in [h for h in lg.handlers if isinstance(h, logging.FileHandler)]:
            lg.removeHandler(h)


def run_parallel(ctx: Context, jobs: list[tuple], processes: int) -> list[Evaluation]:
    global _CTX
    _CTX = ctx
    if processes <= 1 or len(jobs) <= 1:
        return [_job(j) for j in jobs]
    with mp.get_context("fork").Pool(min(processes, len(jobs)), initializer=_worker_init) as pool:
        return pool.map(_job, jobs, chunksize=1)


# --------------------------------------------------------------------------- the harness
@dataclass
class NestedResult:
    variant: str
    choices: list[dict[str, Any]]                 # per fold: chosen params, IS score, n valid
    oos: Evaluation
    is_evaluations: list[Evaluation]

    @property
    def final_params(self) -> ParamSet:
        return self.choices[-1]["params"]


class Optimizer:
    def __init__(self, ctx: Context, space: SearchSpace, budget: int = 12, seed: int = 7, processes: int = 4, log_path: Path | None = None,
                 progress: Callable[[str], None] | None = None) -> None:
        self.ctx, self.space, self.budget, self.seed, self.processes = ctx, space, budget, seed, processes
        self.log_path = Path(log_path) if log_path else None
        self.progress = progress or (lambda s: None)
        self.evaluations: list[dict[str, Any]] = []

    def candidates(self, budget: int | None = None) -> list[ParamSet]:
        return self.space.sample(budget or self.budget, self.seed)

    def _log(self, ev: Evaluation, kind: str, fold: int | None) -> None:
        rec = {"at": datetime.now(timezone.utc).isoformat(), "kind": kind, "variant": ev.variant, "fold": fold, "window": ev.window,
               "start": ev.start.isoformat(), "end": ev.end.isoformat(), "params": ev.params.as_dict() if hasattr(ev.params, "as_dict") else repr(ev.params),
               **{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in ev.metrics.items()}, "seconds": round(ev.seconds, 2)}
        self.evaluations.append(rec)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    @property
    def oos_segments(self) -> list[tuple[date, date, int]]:
        return [(f.oos_start, f.oos_end, f.k) for f in self.ctx.folds]

    # ---- nested walk-forward
    def nested(self, candidates: Sequence[ParamSet] | None = None, base_cfg: StrategyConfig | None = None, variant: str = "default") -> NestedResult:
        cands = list(candidates or self.candidates())
        choices, is_evals = [], []
        for f in self.ctx.folds:
            jobs = [(p, [(f.is_start, f.is_end, f.k)], base_cfg, variant, f"IS{f.k}") for p in cands]
            evs = run_parallel(self.ctx, jobs, self.processes)
            for ev in evs:
                self._log(ev, "in_sample", f.k)
            is_evals += evs
            valid = [e for e in evs if e.metrics["valid"]]
            if valid:
                best = max(valid, key=lambda e: e.metrics["score"])          # ties: first = default (listed first)
                chosen, why = best.params, f"best of {len(valid)} valid in-sample"
            else:
                chosen, why = cands[0], "no valid in-sample configuration: defaults kept"
                best = evs[0]
            choices.append({"fold": f.k, "is": f"{f.is_start}..{f.is_end}", "oos": f"{f.oos_start}..{f.oos_end}", "params": chosen,
                            "is_score": best.metrics["score"], "is_sharpe": best.metrics["sharpe"], "valid": len(valid), "of": len(evs), "why": why})
            self.progress(f"[{variant}] fold {f.k}: {len(valid)}/{len(evs)} valid in-sample; chose {chosen.label()} (IS score {best.metrics['score']})")
        oos = self._nested_oos(choices, base_cfg, variant)
        self._log(oos, "nested_oos", None)
        return NestedResult(variant, choices, oos, is_evals)

    def _nested_oos(self, choices: list[dict[str, Any]], base_cfg: StrategyConfig | None, variant: str) -> Evaluation:
        t0 = time.time()
        ctx = self.ctx
        bt = None
        for c, f in zip(choices, ctx.folds):
            regime = FrozenRegime(ctx.models[f.k])
            if bt is None:
                bt = ctx.make(base_cfg or ctx.base_cfg, c["params"], regime)
            else:                                       # parameters change ONLY between out-of-sample segments
                bt.strategy.apply(c["params"])
                bt.strategy.set_regime(regime)
            bt.run(f.oos_start, f.oos_end, freeze=True, label=f"OOS{f.k}")
        curve = pd.DataFrame(bt.rows).set_index("date")
        trades = pd.DataFrame(bt.book.trades)
        return Evaluation(choices[-1]["params"], variant, "nested_oos", ctx.folds[0].oos_start, ctx.folds[-1].oos_end, curve, trades,
                          bt.book.initial, ctx.objective.score(curve, trades, bt.book.initial), time.time() - t0)

    # ---- baselines on the identical out-of-sample sessions
    def fixed(self, params: ParamSet | None = None, base_cfg: StrategyConfig | None = None, variant: str = "default") -> Evaluation:
        ev = self.ctx.run_segments(params or self.space.default(), self.oos_segments, base_cfg, variant, "fixed_default")
        self._log(ev, "fixed_default", None)
        return ev

    def full_span(self, params_list: Sequence[ParamSet], base_cfg: StrategyConfig | None = None, variant: str = "default", kind: str = "full_span") -> list[Evaluation]:
        evs = run_parallel(self.ctx, [(p, self.oos_segments, base_cfg, variant, kind) for p in params_list], self.processes)
        for ev in evs:
            self._log(ev, kind, None)
        return evs

    def leaky_global(self, candidates: Sequence[ParamSet] | None = None) -> tuple[Evaluation, list[Evaluation]]:
        """THE LEAK, on purpose: pick the configuration with the best score on the very out-of-sample data it is reported on."""
        evs = self.full_span(list(candidates or self.candidates()), kind="leaky_global")
        valid = [e for e in evs if e.metrics["valid"]]
        if valid:
            return max(valid, key=lambda e: e.metrics["score"]), evs
        # nothing survives the ceiling on the full span: the leak still picks the best-looking curve (raw ratio),
        # otherwise the "biased" baseline would silently collapse into the fixed default and hide the premium
        return max(evs, key=lambda e: e.metrics.get("raw_score", -1e9)), evs


def make_context_folds(start: date, end: date, is_days: int, oos_days: int) -> list[Fold]:
    return make_folds(start, end, is_days, oos_days)


# --------------------------------------------------------------------------- cache warm-up
_WARM: tuple | None = None


def _warm_one(d: date) -> tuple[date, Any]:
    screener, clock = _WARM
    clock.now = d
    try:
        return d, screener.factor_table(d)
    finally:
        clock.now = None


def prewarm_factor_cache(screener: Any, clock: Any, dates: Sequence[date], cache: dict, processes: int = 4) -> int:
    """Compute the (parameter-independent) screener factor tables for every rebalance date once, in parallel."""
    global _WARM
    todo = [d for d in dates if d not in cache]
    _WARM = (screener, clock)
    if processes > 1 and len(todo) > 1:
        with mp.get_context("fork").Pool(processes, initializer=_worker_init) as pool:
            for d, tab in pool.imap_unordered(_warm_one, todo, chunksize=4):
                cache[d] = tab
    else:
        for d in todo:
            cache[d] = _warm_one(d)[1]
    return len(todo)


def estimate_runtime(space: SearchSpace, budget: int, n_folds: int, sec_is_eval: float, sec_full_span: float, processes: int,
                     n_variants: int = 4, variant_budget: int = 4) -> dict[str, float]:
    """Wall-clock estimate (seconds) for each stage, from measured per-evaluation times."""
    par = lambda n, s: math.ceil(n / max(processes, 1)) * s
    nested = n_folds * par(budget, sec_is_eval) + sec_full_span
    out = {"nested": nested, "fixed_default": sec_full_span, "leaky_global": par(budget, sec_full_span),
           "variants": n_variants * (n_folds * par(variant_budget, sec_is_eval) + sec_full_span),
           "sensitivity": par(sum(len(d.values) - 1 for d in space.dims), sec_full_span)}
    out["total"] = sum(out.values())
    out["full_grid_nested_instead"] = n_folds * par(space.cardinality, sec_is_eval)
    return out
