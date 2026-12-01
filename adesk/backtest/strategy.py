"""The live recommendation pipeline, replayed inside the backtester.

``SystemStrategy.decide`` runs, at the close of each bar, exactly what the live
system would run -- in this order:

    regime (forward-filtered, past only) -> management of open positions (every bar)
    -> screener (point-in-time universe) -> equity + option engines
    -> analyst (cached point-in-time FIXTURE, or disabled; never live)
    -> slate (ranking, conflicts, diversification) -> risk layer (sizing, limits, breakers)
    -> orders that fill at the NEXT session.

Open option structures are managed with the structure engine's own
``evaluate_open_structure`` and exit plans rebuilt from the ACTUAL fill prices
with the live sleeve parameters (income: 50% of credit / 2x credit stop /
21-DTE time exit; asymmetric: its own time_exit) -- the backtest trades the
rules the live system recommends.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adesk.backtest.engine import Decision, DecisionContext, EquityEntry, EquityExit, OptionEntry, OptionExit, StopUpdate
from adesk.greeks.chain import enrich_chain, iv_rank as iv_rank_fn
from adesk.greeks.structure_math import Leg
from adesk.logging_setup import get_logger
from adesk.rank.slate import RankerConfig, SlateBuilder
from adesk.regime.engine import prepare
from adesk.regime.hmm_regime import FittedRegimeModel, RegimeConfig, fit_regime_model
from adesk.risk.engine import RiskEngine
from adesk.risk.limits import RiskLimits
from adesk.risk.portfolio import PortfolioState, Position, equity_unit, option_unit
from adesk.signals.equity import EquityConfig, EquityEngine
from adesk.signals.levels import OpenPosition, manage_position
from adesk.state import StateStore
from adesk.structures import rules as R
from adesk.structures.engine import OpenStructure, OptionsConfig, OptionsEngine, evaluate_open_structure
from adesk.data import calendar as mcal

log = get_logger(__name__)
SLEEVES = ("income", "asymmetric", "equity")


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=repr).encode()).hexdigest()[:16]


_EPOCH = date(2000, 1, 3)


def rebalance_day(d: date, every: int) -> bool:
    """A FIXED calendar schedule (business days since 2000-01-03), so every configuration and every
    window screens on the same dates -- comparable runs, shareable caches."""
    return every <= 1 or int(np.busday_count(_EPOCH, d)) % every == 0


class CachedScreener:
    """Wraps a Screener; memoizes its factor table per date (it depends only on point-in-time data, never on
    tuned parameters). Selection (hysteresis, regime blend) still runs every call. ``cache`` may be shared."""

    def __init__(self, screener: Any, cache: dict | None = None) -> None:
        self.inner, self.cache = screener, cache if cache is not None else {}
        self.builder, self.iv_source, self.config = screener.builder, screener.iv_source, screener.config
        orig = screener.factor_table

        def factor_table(as_of, uni=None):
            if uni is not None:
                return orig(as_of, uni)
            if as_of not in self.cache:
                self.cache[as_of] = orig(as_of)
            return self.cache[as_of]
        screener.factor_table = factor_table

    def screen(self, *a: Any, **k: Any) -> Any:
        return self.inner.screen(*a, **k)


# --------------------------------------------------------------------------- regime sources
class IncrementalFilter:
    """Forward filter continued bar by bar: the exact recursion of ``hmm_regime.forward_filter``,
    so p(state_t | x_1..x_t) is identical to refiltering from the start, at O(1) per bar."""

    def __init__(self, model: FittedRegimeModel) -> None:
        from adesk.regime.hmm_regime import emission_log_likelihood

        self.model, self._emit = model, emission_log_likelihood
        with np.errstate(divide="ignore"):
            self.log_trans = np.log(model.transmat.to_numpy())
        self.la: np.ndarray | None = None
        self.last: pd.Timestamp | None = None

    def update(self, feats: pd.DataFrame) -> dict[str, float]:
        from scipy.special import logsumexp

        m = self.model
        new = feats.loc[feats.index >= m.train_start] if self.last is None else feats.loc[feats.index > self.last]
        if len(new):
            X = m.standardizer.transform(new[list(m.config.features)]).to_numpy()
            log_b = self._emit(X, m.means, m.covars)
            la = self.la
            for t in range(len(log_b)):
                if la is None:
                    with np.errstate(divide="ignore"):
                        la = np.log(m.startprob) + log_b[t]
                else:
                    la = logsumexp(la[:, None] + self.log_trans, axis=0) + log_b[t]
                la = la - logsumexp(la)
            self.la, self.last = la, new.index[-1]
        p = np.exp(self.la)
        return {k: float(v) for k, v in zip(m.labels, p)}



class FixedRegime:
    """Tests: a constant regime."""

    def __init__(self, label: str = "bull") -> None:
        self.label = label

    def at(self, provider: Any, d: date) -> tuple[str, dict[str, float]]:
        return self.label, {self.label: 1.0}

    def fingerprint(self) -> str:
        return f"fixed:{self.label}"


class FrozenRegime:
    """A fitted HMM used WITHOUT refitting (walk-forward out-of-sample). Forward-filtered on bars <= d."""

    def __init__(self, model: FittedRegimeModel) -> None:
        self.model = model
        self._inc = IncrementalFilter(model)
        self._fp = _sha({"id": model.model_id, "means": np.round(model.means, 10).tolist(), "covars": np.round(model.covars, 10).tolist(),
                         "trans": np.round(model.transmat.to_numpy(), 10).tolist(), "order": list(model.state_order)})

    def at(self, provider: Any, d: date) -> tuple[str, dict[str, float]]:
        cfg = self.model.config
        bars = provider.bars(cfg.proxy, self.model.train_start.date() - timedelta(days=500), d)
        feats, _ = prepare(bars, cfg)
        probs = self._inc.update(feats)
        return max(probs, key=probs.get), probs

    def fingerprint(self) -> str:
        return self._fp


class RollingRegime:
    """Plain (non-walk-forward) runs: refit on the configured schedule using bars <= d only."""

    def __init__(self, config: RegimeConfig) -> None:
        self.config = config
        self.model: FittedRegimeModel | None = None
        self._period: tuple | None = None
        self.refits: list[date] = []

    def _key(self, d: date) -> tuple:
        f = self.config.retrain_frequency
        return {"daily": (d,), "weekly": tuple(d.isocalendar()[:2]), "monthly": (d.year, d.month), "quarterly": (d.year, (d.month - 1) // 3)}[f]

    def at(self, provider: Any, d: date) -> tuple[str, dict[str, float]]:
        cfg = self.config
        bars = provider.bars(cfg.proxy, d - timedelta(days=int(cfg.train_lookback_days * 1.6) + 500), d)
        feats, rets = prepare(bars, cfg)
        if len(feats) < cfg.min_train_days:
            return "unknown", {}
        if self.model is None or self._key(d) != self._period:
            train = feats.iloc[-cfg.train_lookback_days:]
            self.model = fit_regime_model(train, rets.loc[train.index], cfg)
            self._inc = IncrementalFilter(self.model)
            self._period = self._key(d)
            self.refits.append(d)
        probs = self._inc.update(feats)
        return max(probs, key=probs.get), probs

    def fingerprint(self) -> str:
        return "rolling:" + (self.model.model_id if self.model else "none")


# --------------------------------------------------------------------------- analyst
class FixtureAnalyst:
    """Cached, point-in-time analyst decisions. Only records dated ON the decision day are used;
    a record dated later is never read. There is no network client in here, by construction."""

    def __init__(self, records: Iterable[Mapping[str, Any]]) -> None:
        self.by_day: dict[tuple[date, str, str], dict[str, Any]] = {}
        for r in records:
            d = r["as_of"] if isinstance(r["as_of"], date) else date.fromisoformat(str(r["as_of"])[:10])
            self.by_day[(d, str(r["symbol"]).upper(), str(r.get("strategy", "*")))] = dict(r)

    @classmethod
    def from_jsonl(cls, path: Path | str) -> FixtureAnalyst:
        return cls(json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())

    def decisions(self, recs: Iterable[Any], d: date) -> dict[str, Any]:
        from adesk.analyst.contract import Decision as AD

        out = {}
        for rec in recs:
            sym = (getattr(rec, "symbol", None) or rec.underlying).upper()
            strat = getattr(rec, "strategy", None) or getattr(rec, "structure", "")
            r = self.by_day.get((d, sym, strat)) or self.by_day.get((d, sym, "*"))
            if r is None:
                continue
            q = float(min(rec.conviction, 1.0))
            mult = min(1.0, float(r.get("multiplier", 1.0)))                      # veto/downgrade only
            veto = r.get("status") == "vetoed"
            out[rec.recommendation_id] = AD(rec.recommendation_id, sym, r.get("status", "kept"), not veto, q, 0.0 if veto else q * mult,
                                            0.0 if veto else mult, veto, r.get("veto_reason"), r.get("thesis"), tuple(r.get("key_risks", ())), {})
        return out


# --------------------------------------------------------------------------- tunables
@dataclass(frozen=True)
class StrategyParams:
    """Everything walk-forward may tune. Frozen; the fingerprint covers it."""

    equity_min_conviction: float = 0.20
    option_min_conviction: float = 0.25
    regime_confidence_threshold: float = 0.50

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    @staticmethod
    def n_tunable() -> int:
        return len(StrategyParams.__dataclass_fields__)


@dataclass
class StrategyConfig:
    sleeves: tuple[str, ...] = SLEEVES
    equity: EquityConfig = field(default_factory=EquityConfig)
    options: OptionsConfig = field(default_factory=OptionsConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    risk: RiskLimits = field(default_factory=RiskLimits)
    rebalance_every: int = 1             # screen/propose every n bars (management runs EVERY bar)
    max_option_candidates: int = 6       # top screened names to build option structures on
    max_dte: int = 100
    market_proxy: str = "SPY"
    no_pyramiding: bool = True           # skip new entries on a name already held in the same sleeve
    equity_horizons: tuple[str, ...] | None = None   # None = all; ("swing",) / ("position",) for horizon variants
    label: str = "default"               # variant name (structure/horizon), part of the fingerprint


class SystemStrategy:
    def __init__(self, screener: Any, regime: Any, config: StrategyConfig = StrategyConfig(), params: StrategyParams = StrategyParams(),
                 analyst: FixtureAnalyst | None = None, sectors: Mapping[str, str] | None = None, iv_source: Any | None = None,
                 state_dir: Path | None = None) -> None:
        if analyst is not None and not isinstance(analyst, FixtureAnalyst):
            raise TypeError("backtests may only use the cached point-in-time FixtureAnalyst (or none); a live analyst would leak present-day information")
        bad = set(config.sleeves) - set(SLEEVES)
        if bad:
            raise ValueError(f"unknown sleeves {bad}")
        self.screener, self.regime, self.base_cfg, self.cfg, self.analyst = screener, regime, config, config, analyst
        self.chain_cache: dict | None = None             # optional shared cache of enriched chains (parameter-independent)
        self.sectors = {k.upper(): v for k, v in (sectors or getattr(getattr(screener, "builder", None), "sectors", {}) or {}).items()}
        self.iv_source = iv_source if iv_source is not None else getattr(screener, "iv_source", None)
        self.state_dir = Path(state_dir or tempfile.mkdtemp(prefix="adesk-bt-"))
        self.bar_count = 0
        self.risk_log: list[dict[str, Any]] = []
        self.apply(params)

    # ---- parameters -------------------------------------------------------
    def apply(self, params: Any) -> None:
        """Install tunables. Only called BETWEEN segments; a call during a frozen segment trips the freeze check.
        ``params`` is a :class:`StrategyParams` or anything with ``configure(base_cfg) -> (StrategyConfig, StrategyParams)``
        (the optimizer's ParamSet)."""
        self.params = params
        if hasattr(params, "configure"):
            self.cfg, params = params.configure(self.base_cfg)
        else:
            self.cfg = self.base_cfg
        c = self.cfg
        self.eq_engine = EquityEngine(replace(c.equity, min_conviction=params.equity_min_conviction,
                                              confidence_threshold=max(params.regime_confidence_threshold, c.equity.confidence_floor)))
        self.opt_engine = OptionsEngine(replace(c.options, min_conviction=params.option_min_conviction,
                                                confidence_threshold=max(params.regime_confidence_threshold, c.options.confidence_floor)))
        self.risk = RiskEngine(c.risk, StateStore(self.state_dir / "state.json", self.state_dir / "history.duckdb"))

    def set_regime(self, regime: Any) -> None:
        self.regime = regime

    def fingerprint(self) -> str:
        return _sha({"params": self.params.as_dict(), "regime": self.regime.fingerprint(), "equity": repr(self.eq_engine.config),
                     "options": repr(self.opt_engine.config), "risk": repr(self.risk.limits), "ranker": repr(self.cfg.ranker),
                     "sleeves": list(self.cfg.sleeves), "horizons": self.cfg.equity_horizons, "label": self.cfg.label})

    # ---- helpers ----------------------------------------------------------
    def _bars(self, provider: Any, sym: str, d: date, days: int = 800) -> pd.DataFrame:
        return provider.bars(sym, d - timedelta(days=days), d)

    def exit_plan(self, p: Any) -> R.ExitPlan:
        """The live exit plan, rebuilt from the actual FILL prices."""
        oc = self.opt_engine.config
        if p.kind == "credit":
            width = (p.max_loss / 100 + p.entry_net) if math.isfinite(p.max_loss) else p.entry_net * 3
            return R.credit_exit_plan(p.entry_net, width, oc.income.profit_target_pct, oc.income.stop_value, oc.income.time_exit_dte)
        mp = p.max_profit / 100 if math.isfinite(p.max_profit) else p.entry_net * 3
        return R.debit_exit_plan(p.entry_net, mp, oc.asymmetric.profit_target_pct, oc.asymmetric.stop_value, oc.asymmetric.time_exit_dte,
                                 short_leg_governs=p.structure == "diagonal", short_time_exit=oc.income.time_exit_dte)

    def _portfolio(self, book: Any) -> PortfolioState:
        P = PortfolioState()
        for p in book.equities.values():
            if "assignment_residual" in p.flags:
                continue
            P.add(Position(p.id, p.symbol, "equity", p.sleeve, p.shares, equity_unit(p.mark, p.stop, 1 if p.direction == "long" else -1, p.beta), p.sector, "open"))
        for p in book.options.values():
            n = max(p.contracts, 1)
            g = {k: v / n / 1.0 for k, v in p.greeks.items()}
            g["delta"] = p.greeks.get("delta", 0.0) / n        # share-equivalent per structure (x100 included)
            P.add(Position(p.id, p.underlying, "option", p.sleeve, p.contracts, option_unit(p.max_loss if math.isfinite(p.max_loss) else 1e9, g, p.spot, p.beta),
                           p.sector, "open"))
        return P

    # ---- management (every bar) -------------------------------------------
    def manage(self, ctx: DecisionContext, regime: str) -> list[Any]:
        d, prov, book = ctx.as_of, ctx.provider, ctx.book
        out: list[Any] = []
        for p in list(book.equities.values()):
            if "assignment_residual" in p.flags:
                continue
            pos = OpenPosition(p.symbol, p.direction, p.entry_price, p.initial_stop, p.stop, p.target, p.entry_date, p.id)
            try:
                m = manage_position(pos, self._bars(prov, p.symbol, d, 120), d, self.eq_engine.config.rules)
            except ValueError:
                continue
            if m.action == "exit":
                out.append(EquityExit(p.id, m.reason))
            elif m.action == "raise_stop":
                out.append(StopUpdate(p.id, m.stop, m.reason))
        for p in list(book.options.values()):
            exps = sorted({l.expiration for l in p.open_legs()})
            parts = []
            for e in exps:
                try:
                    parts.append(prov.chain(p.underlying, e, d))
                except KeyError:
                    pass
            chain = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["right", "strike", "expiration", "mid"])
            # A leg without a quote today is managed on the engine's model mark (Black-Scholes at its last IV, FLAGGED by the
            # engine as mark_repriced_missing_quote). Skipping management instead would let a position ride to expiry unmanaged.
            exp_col = pd.to_datetime(chain["expiration"]).dt.date if len(chain) else pd.Series(dtype=object)
            extra = []
            for l in p.open_legs():
                have = len(chain) and ((chain["right"] == l.right) & np.isclose(chain["strike"].astype(float), l.strike) & (exp_col == l.expiration)).any()
                if not have and math.isfinite(l.mark):
                    extra.append({"right": l.right, "strike": l.strike, "expiration": l.expiration, "mid": float(l.mark)})
            if extra:
                chain = pd.concat([chain, pd.DataFrame(extra)], ignore_index=True)
                if "managed_on_model_mark" not in p.flags:
                    p.flags.append("managed_on_model_mark")
            os_ = OpenStructure(p.id, p.underlying, p.structure, p.sleeve,
                                [Leg(l.right, l.strike, l.quantity, l.entry_price, l.expiration) for l in p.open_legs()], p.entry_date, self.exit_plan(p), p.regime)
            m = evaluate_open_structure(os_, chain, d, regime, self.opt_engine)
            if m.action in ("hold", "review"):
                continue
            label = {"close_profit": "profit_target", "close_stop": "stop", "close_time": "time_exit", "roll": "time_exit",
                     "close_dte_floor": "dte_floor", "close_thesis": "thesis"}.get(m.action, m.action)
            if m.action in ("roll", "close_time") and p.kind == "credit":
                label = f"time_exit_{self.opt_engine.config.income.time_exit_dte}dte"
            out.append(OptionExit(p.id, f"{label}: {m.reason}", m.action))
        return out

    def _enriched(self, prov: Any, sym: str, d: date) -> tuple[pd.DataFrame, float] | None:
        """All expirations >= the open floor out to max_dte on session d, with IV/Greeks (cached; parameter-independent)."""
        key = (sym, d, self.cfg.max_dte)
        if self.chain_cache is not None and key in self.chain_cache:
            return self.chain_cache[key]
        oc = self.opt_engine.config
        try:
            exps = [e for e in prov.expirations(sym, d, self.cfg.max_dte) if (e - d).days >= R.OPEN_DTE_FLOOR]
            raw = pd.concat([prov.chain(sym, e, d) for e in exps], ignore_index=True) if exps else None
        except KeyError:
            raw = None
        out = None
        if raw is not None and not raw.empty:
            spot = float(raw["underlying_price"].dropna().iloc[0])
            q = float(oc.dividend_yields.get(sym, oc.dividend_yields.get("__default__", 0.0)))
            out = (enrich_chain(raw, spot, oc.r, q, valuation_time=mcal.snapshot_time(d)), spot)
        if self.chain_cache is not None:
            self.chain_cache[key] = out
        return out

    # ---- the decision -----------------------------------------------------
    def decide(self, ctx: DecisionContext) -> Decision:
        d, prov, book = ctx.as_of, ctx.provider, ctx.book
        regime, probs = self.regime.at(prov, d)
        orders = self.manage(ctx, regime)
        info: dict[str, Any] = {}
        self.bar_count += 1
        if regime == "unknown" or not rebalance_day(d, self.cfg.rebalance_every):
            return Decision(orders, regime, probs, info)
        closing = {o.position_id for o in orders if isinstance(o, (EquityExit, OptionExit))}
        held = {(p.sleeve, p.symbol) for p in book.equities.values() if p.id not in closing} | \
               {(p.sleeve, p.underlying) for p in book.options.values() if p.id not in closing}
        screen = self.screener.screen(d, regime, probs, held=[s for _, s in held])
        market = self._bars(prov, self.cfg.market_proxy, d)
        eq_recs, op_recs = [], []
        if "equity" in self.cfg.sleeves:
            for c in screen.candidates:
                if self.cfg.no_pyramiding and ("equity", c.symbol) in held:
                    continue
                r = self.eq_engine.recommend_equity(c, self._bars(prov, c.symbol, d), regime, probs, as_of=d, market_bars=market)
                if r is not None and (self.cfg.equity_horizons is None or r.horizon in self.cfg.equity_horizons):
                    eq_recs.append(r)
        opt_sleeves = {"income", "asymmetric"} & set(self.cfg.sleeves)
        if opt_sleeves:
            oc = self.opt_engine.config
            for c in [c for c in screen.candidates if c.options_eligible][: self.cfg.max_option_candidates]:
                got = self._enriched(prov, c.symbol, d)
                if got is None:
                    continue
                chain, spot = got
                ivr = c.iv_rank if c.iv_rank is not None and math.isfinite(c.iv_rank) else None
                for r in self.opt_engine.propose_structure(c.symbol, self._bars(prov, c.symbol, d), chain, regime, probs, ivr, as_of=d, spot=spot,
                                                           days_to_earnings=c.days_to_earnings):
                    if r.sleeve in opt_sleeves and not (self.cfg.no_pyramiding and (r.sleeve, r.underlying) in held):
                        op_recs.append(r)
        info.update({"screened": len(screen.candidates), "equity_recs": len(eq_recs), "option_recs": len(op_recs)})
        if not eq_recs and not op_recs:
            return Decision(orders, regime, probs, info)
        decisions = self.analyst.decisions(eq_recs + op_recs, d) if self.analyst is not None else None
        builder = SlateBuilder(self.cfg.ranker, lambda s: self._bars(prov, s, d, 200), self.cfg.market_proxy, self.sectors)
        slate = builder.build_slate(d, eq_recs, op_recs, decisions, ())
        self.risk.clusters = {e.symbol: e.cluster for e in slate.entries}
        verdicts, report, _ = self.risk.approve_slate(slate.entries, self._portfolio(book), ctx.equity, d)
        by_id = {r.recommendation_id: r for r in eq_recs + op_recs}
        entries = {e.recommendation_id: e for e in slate.entries}
        for v in verdicts:
            self.risk_log.append({"date": d, "symbol": v.symbol, "sleeve": v.sleeve, "verdict": v.verdict, "reason": v.reason})
            if v.verdict == "rejected":
                continue
            rec, e = by_id[v.recommendation_id], entries[v.recommendation_id]
            why = f"{e.strategy} ({regime}, conviction {e.conviction:.2f}, rank {e.rank}); risk: {v.verdict} -- {v.reason}"
            if v.kind == "equity":
                orders.append(EquityEntry(rec.symbol, rec.direction, v.units, rec.stop, rec.target, "equity", rec.strategy, why, regime, e.beta, e.sector, rec.recommendation_id))
            else:
                orders.append(OptionEntry(rec.underlying, rec.structure, rec.sleeve, v.units,
                                          [{"right": l["right"], "strike": l["strike"], "expiration": l["expiration"], "quantity": l["quantity"],
                                            "iv": l.get("iv"), "bid": l.get("bid"), "ask": l.get("ask"), "symbol": l.get("symbol")} for l in rec.legs],
                                          rec.economics["kind"], rec.exit_plan, why, regime, e.beta, e.sector, rec.recommendation_id))
        info.update({"approved": sum(v.verdict != "rejected" for v in verdicts), "rejected": sum(v.verdict == "rejected" for v in verdicts),
                     "breaker": report.breaker["level"]})
        return Decision(orders, regime, probs, info)
