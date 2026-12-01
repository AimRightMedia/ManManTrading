"""Equity recommendation engine (Sleeve 3). Produces INTENT, never orders, never size.

``EquityEngine.recommend_equity(candidate, bars, regime, regime_probs)`` is the
single entry point. For one screened candidate it:

1. slices bars (and the market proxy) to dates <= as_of        (point-in-time)
2. evaluates each strategy mapped to a regime (settings: equity.regime_strategies)
3. blends conviction across regimes: sum_r P(r) * conviction_r(strategy of r)
   (a regime whose strategy has no setup contributes 0). The strategy with
   the largest P x conviction supplies the levels; the top regime's strategy
   is reported as ``primary_strategy``.
4. uncertainty mode: if max P(r) < confidence_threshold, conviction is scaled
   by max P / threshold; below confidence_floor nothing is emitted. Below
   min_conviction nothing is emitted.
5. converts levels to as-of share terms (bars are split-adjusted)
6. validates levels: stop on the losing side, sane stop distance, and
   reward:risk >= min_reward_to_risk -- else REJECTED with reasons
7. earnings guard: if the expected holding period spans the next earnings
   date, swing setups are rejected (or flagged) and position trades -- which
   by construction hold through earnings -- are flagged (configurable)
8. audits the recommendation or the rejection with the full input snapshot

Every emitted recommendation therefore carries entry, stop and target.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from adesk.audit import AuditLog, AuditRecord
from adesk.data import calendar as mcal
from adesk.logging_setup import get_logger
from adesk.signals import indicators as ind
from adesk.signals.levels import LevelRules, reward_to_risk, validate_levels
from adesk.signals.strategies import HORIZONS, STRATEGIES, BaseEquityStrategy, Signal, StrategyContext

log = get_logger(__name__)

DEFAULT_REGIME_STRATEGIES = {"crash": "defensive", "bear": "defensive", "range": "mean_reversion", "bull": "trend", "euphoria": "momentum"}


@dataclass(frozen=True)
class EquityConfig:
    regime_strategies: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_REGIME_STRATEGIES))
    strategy_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    confidence_threshold: float = 0.5
    confidence_floor: float = 0.35
    min_conviction: float = 0.20
    rules: LevelRules = LevelRules()
    earnings_mode: str = "reject"            # reject | flag  (swing horizons)
    position_earnings_mode: str = "flag"     # position trades (1-6 months) always span earnings; reject would ban them
    entry_valid_days: int = 3                # limit/stop entries expire after this many sessions
    hedge_symbols: tuple[str, ...] = ()
    long_only: bool = True
    market_proxy: str = "SPY"

    def __post_init__(self) -> None:
        bad = {s for s in self.regime_strategies.values() if s not in STRATEGIES}
        if bad:
            raise ValueError(f"unknown equity strategies {sorted(bad)}; known: {sorted(STRATEGIES)}")
        if not 0 <= self.confidence_floor <= self.confidence_threshold <= 1:
            raise ValueError("need 0 <= confidence_floor <= confidence_threshold <= 1")
        if self.earnings_mode not in ("reject", "flag") or self.position_earnings_mode not in ("reject", "flag"):
            raise ValueError("earnings_mode must be reject or flag")

    @classmethod
    def from_config(cls, cfg: Any) -> EquityConfig:
        e = cfg.section("equity")
        t = e.get("trailing_stop", {})
        rules = LevelRules(
            min_reward_to_risk=float(e.get("min_reward_to_risk", 2.0)), max_stop_pct=float(e.get("max_stop_pct", 15.0)),
            min_stop_atr=float(e.get("min_stop_atr", 0.5)), breakeven_after_r=float(t.get("breakeven_after_r", 1.0)),
            trail_after_r=float(t.get("trail_after_r", 1.5)), trail_atr=float(t.get("trail_atr_multiple", 2.0)),
            max_holding_days=int(e.get("max_holding_days", 60)),
        )
        params = {k: dict(v or {}) for k, v in (e.get("strategy_params") or {}).items()}
        for name in STRATEGIES:
            params.setdefault(name, {}).setdefault("stop_atr", float(e.get("atr_stop_multiple", 1.75)))
            params[name].setdefault("atr_period", int(e.get("atr_period", 14)))
        return cls(
            regime_strategies=e.get("regime_strategies", DEFAULT_REGIME_STRATEGIES), strategy_params=params,
            confidence_threshold=float(e.get("confidence_threshold", 0.5)), confidence_floor=float(e.get("confidence_floor", 0.35)),
            min_conviction=float(e.get("min_conviction", 0.2)), rules=rules,
            earnings_mode=e.get("earnings_guard", {}).get("mode", "reject"),
            position_earnings_mode=e.get("earnings_guard", {}).get("position_mode", "flag"), entry_valid_days=int(e.get("entry_valid_days", 3)),
            hedge_symbols=tuple(e.get("hedge_symbols", ())), long_only=bool(e.get("long_only", True)),
            market_proxy=cfg.get("regime.proxy", "SPY"),
        )


@dataclass(frozen=True)
class EquityRecommendation:
    recommendation_id: str
    symbol: str
    as_of: date
    direction: str
    conviction: float                 # after regime blending and uncertainty scaling
    conviction_blended: float         # before uncertainty scaling
    entry_type: str                   # market_on_open | limit | stop
    entry: float
    entry_valid_until: date
    stop: float
    target: float
    target_method: str
    reward_to_risk: float
    risk_per_share: float
    atr: float
    stop_distance_pct: float
    stop_distance_atr: float
    horizon: str
    horizon_days: tuple[int, int]     # trading days (min, max)
    strategy: str                     # the strategy whose levels were used
    primary_strategy: str             # strategy mapped to the top regime
    regime: str
    regime_probs: dict[str, float]
    regime_contributions: dict[str, float]
    days_to_earnings: int | None
    flags: tuple[str, ...]
    management: dict[str, float]      # trailing rules that apply after entry
    entry_reason: str
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class Rejection:
    symbol: str
    as_of: date
    stage: str                        # no_setup | uncertain_regime | low_conviction | direction | levels | earnings | data
    reasons: tuple[str, ...]
    strategy: str | None = None
    conviction: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _bars_hash(bars: pd.DataFrame) -> str:
    tail = bars.iloc[-260:][["open", "high", "low", "close", "volume"]].round(8)
    return hashlib.sha256(pd.util.hash_pandas_object(tail, index=True).values.tobytes()).hexdigest()[:16]


def _plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {k: _plain(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if hasattr(x, "item") and not isinstance(x, (list, tuple, str)):
        try:
            return x.item()
        except (ValueError, AttributeError):
            return x
    return x


class EquityEngine:
    def __init__(self, config: EquityConfig = EquityConfig(), audit: AuditLog | None = None) -> None:
        self.config = config
        self.audit = audit
        self.strategies: dict[str, BaseEquityStrategy] = {
            name: STRATEGIES[name](config.strategy_params.get(name)) for name in set(config.regime_strategies.values())
        }
        self.rejections: list[Rejection] = []

    def primary_strategy(self, regime: str) -> str:
        return self.config.regime_strategies[regime]

    # ------------------------------------------------------------------
    def evaluate_strategies(self, candidate: Any, bars: pd.DataFrame, ctx: StrategyContext) -> dict[str, Signal | None]:
        return {name: s.evaluate(candidate, bars, ctx) for name, s in self.strategies.items()}

    def blend(self, signals: Mapping[str, Signal | None], probs: Mapping[str, float]) -> tuple[float, dict[str, float]]:
        """Signed sum_r P(r) * conviction of r's strategy (+ long, - short)."""
        contrib: dict[str, float] = {}
        for regime, p in probs.items():
            sig = signals.get(self.config.regime_strategies.get(regime, ""))
            contrib[regime] = 0.0 if sig is None else float(p) * sig.conviction * (1 if sig.direction == "long" else -1)
        return sum(contrib.values()), contrib

    def recommend_equity(
        self,
        candidate: Any,
        bars: pd.DataFrame,
        regime: str,
        regime_probs: Mapping[str, float],
        as_of: date | None = None,
        market_bars: pd.DataFrame | None = None,
        hard_switch: bool = False,
    ) -> EquityRecommendation | None:
        """The one entry point. Returns a recommendation, or None (the rejection is logged and audited)."""
        cfg = self.config
        symbol = getattr(candidate, "symbol", None) or candidate["symbol"]
        as_of = as_of or getattr(candidate, "as_of", None) or bars.index[-1].date()
        bars = bars[bars.index.date <= as_of]
        market = market_bars[market_bars.index.date <= as_of] if market_bars is not None else None
        probs = {k: float(v) for k, v in regime_probs.items()}
        if hard_switch:
            probs = {k: (1.0 if k == regime else 0.0) for k in probs}
        snapshot = {"candidate": _plain(candidate) if candidate is not None else None, "bars_hash": _bars_hash(bars) if len(bars) else None,
                    "last_bars": [{"t": str(ix), **{k: float(v) for k, v in row.items()}} for ix, row in bars.iloc[-5:].iterrows()] if len(bars) else [],
                    "regime": regime, "regime_probs": probs}
        if bars.empty or bars.index[-1].date() < (mcal.previous_trading_day(as_of) if mcal.is_trading_day(as_of) else as_of):
            return self._reject(symbol, as_of, "data", ["no bar on or just before as_of"], snapshot=snapshot)

        ctx = StrategyContext(as_of, symbol, market, cfg.hedge_symbols)
        signals = self.evaluate_strategies(candidate, bars, ctx)
        blended, contrib = self.blend(signals, probs)
        primary = cfg.regime_strategies.get(regime, "?")
        snapshot["signals"] = {k: (None if v is None else _plain(v)) for k, v in signals.items()}
        snapshot["contributions"] = contrib

        by_strategy: dict[str, float] = {}
        for r, c in contrib.items():
            by_strategy[cfg.regime_strategies[r]] = by_strategy.get(cfg.regime_strategies[r], 0.0) + abs(c)
        firing = max(by_strategy, key=by_strategy.get) if by_strategy and max(by_strategy.values()) > 0 else None
        if firing is None:
            return self._reject(symbol, as_of, "no_setup", [f"no strategy has a setup (primary for {regime}: {primary})"], snapshot=snapshot)
        sig = signals[firing]
        max_p = max(probs.values()) if probs else 0.0
        if max_p < cfg.confidence_floor:
            return self._reject(symbol, as_of, "uncertain_regime", [f"max regime probability {max_p:.2f} < floor {cfg.confidence_floor:g}"], firing, abs(blended), snapshot)
        scale = min(1.0, max_p / cfg.confidence_threshold) if cfg.confidence_threshold > 0 else 1.0
        conviction = abs(blended) * scale
        if conviction < cfg.min_conviction:
            return self._reject(symbol, as_of, "low_conviction", [f"conviction {conviction:.3f} < min {cfg.min_conviction:g} (blended {abs(blended):.3f} x regime-confidence scale {scale:.2f})"], firing, conviction, snapshot)
        direction = "long" if blended > 0 else "short"
        if direction != sig.direction or (cfg.long_only and direction == "short"):
            return self._reject(symbol, as_of, "direction", [f"blended direction {direction} not allowed / conflicts with {firing}"], firing, conviction, snapshot)

        f = 1.0
        price = getattr(candidate, "price", None)
        if price and math.isfinite(price) and price > 0:
            f = float(price) / float(bars["close"].iloc[-1])     # split-adjusted -> as_of share terms
        entry, stop, target, a = sig.entry * f, sig.stop * f, sig.target * f, sig.atr * f
        problems = validate_levels(entry, stop, target, a, direction, cfg.rules)
        if problems:
            return self._reject(symbol, as_of, "levels", problems, firing, conviction, {**snapshot, "levels": {"entry": entry, "stop": stop, "target": target, "atr": a}})

        hmin, hmax = HORIZONS[sig.horizon]
        dte = getattr(candidate, "days_to_earnings", None)
        flags = []
        horizon_cal = int(math.ceil(hmax * 7 / 5))
        if dte is None:
            flags.append("earnings_date_unknown")
        elif 0 <= dte <= horizon_cal:
            msg = f"next earnings in {dte} days, inside the {sig.horizon} holding window (~{horizon_cal} calendar days)"
            mode = cfg.position_earnings_mode if sig.horizon == "position" else cfg.earnings_mode
            if mode == "reject":
                return self._reject(symbol, as_of, "earnings", [msg], firing, conviction, snapshot)
            flags.append("spans_earnings")
        if scale < 1.0:
            flags.append(f"regime_uncertain_scaled_{scale:.2f}")

        sessions = mcal.trading_days(as_of + timedelta(days=1), as_of + timedelta(days=cfg.entry_valid_days * 2 + 7))
        valid_until = sessions[0] if sig.entry_type == "market_on_open" else sessions[min(cfg.entry_valid_days, len(sessions)) - 1]
        risk = abs(entry - stop)
        rec = EquityRecommendation(
            recommendation_id=uuid.uuid4().hex, symbol=symbol, as_of=as_of, direction=direction,
            conviction=round(conviction, 6), conviction_blended=round(abs(blended), 6),
            entry_type=sig.entry_type, entry=entry, entry_valid_until=valid_until, stop=stop, target=target,
            target_method=sig.target_method, reward_to_risk=reward_to_risk(entry, stop, target, direction), risk_per_share=risk,
            atr=a, stop_distance_pct=risk / entry * 100, stop_distance_atr=risk / a, horizon=sig.horizon, horizon_days=(hmin, hmax),
            strategy=firing, primary_strategy=primary, regime=regime, regime_probs=probs, regime_contributions=contrib,
            days_to_earnings=dte, flags=tuple(flags),
            management={"breakeven_after_r": cfg.rules.breakeven_after_r, "trail_after_r": cfg.rules.trail_after_r,
                        "trail_atr": cfg.rules.trail_atr, "max_holding_days": cfg.rules.max_holding_days},
            entry_reason=sig.entry_reason, diagnostics={**sig.diagnostics, "price_factor": f, "max_regime_prob": max_p, "uncertainty_scale": scale},
        )
        self._audit_rec(rec, snapshot, candidate)
        log.info("equity recommendation", extra={"ctx": {"symbol": symbol, "strategy": firing, "entry": round(entry, 2), "stop": round(stop, 2), "target": round(target, 2), "rr": round(rec.reward_to_risk, 2), "conviction": round(conviction, 3)}})
        return rec

    # ------------------------------------------------------------------
    def _reject(self, symbol, as_of, stage, reasons, strategy=None, conviction=None, snapshot=None) -> None:
        rej = Rejection(symbol, as_of, stage, tuple(reasons), strategy, conviction, snapshot or {})
        self.rejections.append(rej)
        log.info("equity setup rejected", extra={"ctx": {"symbol": symbol, "stage": stage, "reason": "; ".join(reasons)}})
        if self.audit is not None:
            self.audit.append(AuditRecord(
                recommendation_id=f"rej-{uuid.uuid4().hex}", symbol=symbol, sleeve="equity", structure={"strategy": strategy},
                regime={"label": (snapshot or {}).get("regime"), "probabilities": (snapshot or {}).get("regime_probs")},
                features=(snapshot or {}).get("candidate") or {}, quant_score=conviction, llm_input=None, llm_output=None,
                risk_verdict={}, final_status=f"rejected:{stage}", extra={"reasons": list(reasons), "snapshot": snapshot or {}, "as_of": as_of},
            ))
        return None

    def _audit_rec(self, rec: EquityRecommendation, snapshot: dict[str, Any], candidate: Any) -> None:
        if self.audit is None:
            return
        self.audit.append(AuditRecord(
            recommendation_id=rec.recommendation_id, symbol=rec.symbol, sleeve="equity",
            structure={k: _plain(getattr(rec, k)) for k in ("direction", "entry_type", "entry", "entry_valid_until", "stop", "target", "target_method", "reward_to_risk", "horizon", "strategy")},
            regime={"label": rec.regime, "probabilities": rec.regime_probs, "contributions": rec.regime_contributions},
            features=snapshot.get("candidate") or {}, quant_score=rec.conviction, llm_input=None, llm_output=None,
            risk_verdict={}, final_status="recommended", extra={"recommendation": _plain(rec), "snapshot": snapshot},
        ))


def recommend_equity(candidate: Any, bars: pd.DataFrame, regime: str, regime_probs: Mapping[str, float], engine: EquityEngine | None = None, **kw: Any) -> EquityRecommendation | None:
    """Module-level convenience wrapper around :meth:`EquityEngine.recommend_equity`."""
    return (engine or EquityEngine()).recommend_equity(candidate, bars, regime, regime_probs, **kw)
