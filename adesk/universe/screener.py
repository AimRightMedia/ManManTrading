"""Regime-conditional multi-factor screener with hysteresis.

Pipeline for one date:

    build_universe(as_of)            hard gates (adesk.universe.universe)
    -> factor ranks                  point-in-time, cross-sectional 0..100
    -> per-regime scores             weighted mean of factor ranks per regime
    -> composite                     sum_r p(regime r) * score_r   (probability blend,
                                     so the list moves smoothly at regime boundaries)
    -> selection                     hysteresis + sector cap + top N
    -> ScreenCandidate per name      with the full factor breakdown
    -> audit                         every symbol, selected or not, with the reason

Missing evidence. A symbol without a score for some probable regime gets
the neutral 50 for it (see :func:`blend`), so names lacking options data
cannot outrank on their strongest regime alone.

Scores. For regime r with factor weights w_f: oriented rank = rank, or
100 - rank for a negative weight; score_r = sum |w_f| * oriented_rank_f /
sum |w_f| over factors the symbol HAS (0..100). If the available weight
is below ``min_factor_coverage`` of the total, the score is NaN (not
enough evidence). Because the composite is a probability-weighted average
of per-regime scores, a 60/40 bull/range blend always lands between the
pure-bull and pure-range scores.

Crash. When p(crash) >= ``crash_gate_probability`` the policy applies:
``empty`` returns no candidates; ``defensive`` ranks on crash weights only
and returns at most ``crash_max_candidates``.

Hysteresis. Thresholds apply to the composite's cross-sectional percentile:
a new name enters only at >= ``enter_rank``; a name already recommended or
held stays while >= ``exit_rank`` (lower) and still passes the hard gates.
This stops recommend-exit-reenter cycles on noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from adesk.audit import AuditLog
from adesk.logging_setup import get_logger
from adesk.universe.factors import FACTORS, FactorInputs, compute_raw, rank_factors, slice_to
from adesk.universe.universe import UniverseBuilder, UniverseResult

log = get_logger(__name__)


@dataclass(frozen=True)
class ScreenConfig:
    regime_weights: Mapping[str, Mapping[str, float]]
    top_n: int = 15
    min_factor_coverage: float = 0.7
    enter_rank: float = 80.0
    exit_rank: float = 60.0
    max_names_per_sector: int = 3
    crash_label: str = "crash"
    crash_policy: str = "defensive"          # defensive | empty
    crash_gate_probability: float = 0.5
    crash_max_candidates: int = 3
    market_proxy: str = "SPY"
    sector_etfs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = {f for w in self.regime_weights.values() for f in w} - set(FACTORS)
        if unknown:
            raise ValueError(f"unknown factors in screener.regime_weights: {sorted(unknown)}")
        if self.exit_rank > self.enter_rank:
            raise ValueError("exit_rank must be <= enter_rank (hysteresis)")
        if self.crash_policy not in ("defensive", "empty"):
            raise ValueError("crash_policy must be defensive or empty")

    @classmethod
    def from_config(cls, cfg: Any) -> ScreenConfig:
        s = cfg.section("screener")
        h = s.get("hysteresis", {})
        return cls(
            regime_weights=s["regime_weights"], top_n=int(s.get("top_n", 15)),
            min_factor_coverage=float(s.get("min_factor_coverage", 0.7)),
            enter_rank=float(h.get("enter_rank", 80)), exit_rank=float(h.get("exit_rank", 60)),
            max_names_per_sector=int(cfg.get("universe.max_names_per_sector", 3)),
            crash_label=cfg.get("regime.labels", ["crash"])[0], crash_policy=s.get("crash_policy", "defensive"),
            crash_gate_probability=float(s.get("crash_gate_probability", 0.5)),
            crash_max_candidates=int(s.get("crash_max_candidates", 3)),
            market_proxy=cfg.get("regime.proxy", "SPY"), sector_etfs=cfg.get("universe.sector_etfs") or {},
        )


@dataclass
class ScreenCandidate:
    """One short-listed symbol with everything needed to explain it."""

    symbol: str
    as_of: date
    composite_score: float
    composite_rank: float
    status: str                               # "new" | "held"
    factor_ranks: dict[str, float]
    factor_raw: dict[str, float]
    regime_scores: dict[str, float]
    price: float
    atr: float                                # 14d ATR in as_of share terms ($)
    atr_pct: float
    iv30: float
    iv_rank: float
    days_to_earnings: int | None
    earnings_soon: bool
    sector: str | None
    options_eligible: bool
    regime: str
    regime_probs: dict[str, float]
    liquidity: dict[str, Any]


@dataclass
class ScreenResult:
    as_of: date
    candidates: list[ScreenCandidate]
    table: pd.DataFrame                       # every base symbol: gates, scores, status, reason
    universe: UniverseResult
    regime: str
    regime_probs: dict[str, float]

    @property
    def symbols(self) -> list[str]:
        return [c.symbol for c in self.candidates]


def regime_scores(ranks: pd.DataFrame, weights: Mapping[str, Mapping[str, float]], min_coverage: float) -> pd.DataFrame:
    """symbol x regime score (0..100), NaN when factor coverage is insufficient."""
    out = {}
    for regime, w in weights.items():
        num = pd.Series(0.0, index=ranks.index)
        avail = pd.Series(0.0, index=ranks.index)
        total = sum(abs(v) for v in w.values())
        for f, wt in w.items():
            if wt == 0 or f not in ranks:
                continue
            r = ranks[f]
            oriented = r if wt > 0 else 100.0 - r
            has = r.notna()
            num = num + np.where(has, abs(wt) * oriented.fillna(0.0), 0.0)
            avail = avail + np.where(has, abs(wt), 0.0)
        cov = avail / total if total else avail * 0
        out[regime] = (num / avail.replace(0, np.nan)).where(cov >= min_coverage)
    return pd.DataFrame(out, index=ranks.index)


NEUTRAL_SCORE = 50.0


def blend(scores: pd.DataFrame, probs: Mapping[str, float]) -> pd.Series:
    """Probability-weighted composite of per-regime scores.

    A symbol with no score for a regime (insufficient factor coverage, e.g.
    no options so no IV factors) gets the NEUTRAL score (50) for that regime,
    not a free pass: dropping the regime would let it rank on its strongest
    regime alone. A symbol with no score in ANY probable regime is NaN.
    """
    p = pd.Series({k: float(v) for k, v in probs.items() if k in scores.columns and v > 0})
    if p.sum() <= 0:
        raise ValueError("regime probabilities sum to zero")
    sub = scores[p.index]
    composite = sub.fillna(NEUTRAL_SCORE).mul(p, axis=1).sum(axis=1) / p.sum()
    return composite.where(sub.notna().any(axis=1)).rename("composite")


class Screener:
    def __init__(self, builder: UniverseBuilder, config: ScreenConfig, iv_source: Any | None = None, audit: AuditLog | None = None) -> None:
        self.builder = builder
        self.config = config
        self.iv_source = iv_source
        self.audit = audit

    def _inputs(self, uni: UniverseResult, as_of: date) -> dict[str, FactorInputs]:
        prov, cfg = self.builder.provider, self.config
        market = uni.bars.get(cfg.market_proxy)
        if market is None:
            try:
                market = self.builder.history(cfg.market_proxy, as_of)
            except Exception:
                market = None
        sector_bars: dict[str, pd.DataFrame | None] = {}
        out = {}
        for sym in uni.equity:
            sector = self.builder.sectors.get(sym)
            etf = cfg.sector_etfs.get(sector) if sector else None
            if etf and etf not in sector_bars:
                try:
                    sector_bars[etf] = uni.bars.get(etf) if etf in uni.bars else self.builder.history(etf, as_of)
                except Exception:
                    sector_bars[etf] = None
            iv = None
            if self.iv_source is not None and sym in uni.options:
                try:
                    iv = slice_to(self.iv_source.iv_series(sym, as_of), as_of)
                except Exception as exc:
                    log.debug("iv series unavailable", extra={"ctx": {"symbol": sym, "error": exc}})
            out[sym] = FactorInputs(
                bars=uni.bars[sym],
                market=None if sym == cfg.market_proxy else market,
                sector=sector_bars.get(etf) if etf and etf != sym else None,
                iv=iv,
            )
        return out

    def factor_table(self, as_of: date, uni: UniverseResult | None = None) -> tuple[pd.DataFrame, pd.DataFrame, UniverseResult]:
        uni = uni or self.builder.build_universe(as_of)
        raw = compute_raw(self._inputs(uni, as_of))
        return raw, rank_factors(raw), uni

    def screen(self, as_of: date, regime: str, regime_probs: Mapping[str, float], held: Iterable[str] = (), hysteresis: bool = True) -> ScreenResult:
        cfg = self.config
        held = {h.upper() for h in held} if hysteresis else set()
        raw, ranks, uni = self.factor_table(as_of)
        probs = dict(regime_probs)
        crash_mode = probs.get(cfg.crash_label, 0.0) >= cfg.crash_gate_probability
        per_regime = regime_scores(ranks, cfg.regime_weights, cfg.min_factor_coverage)
        if crash_mode and cfg.crash_policy == "defensive":
            composite = per_regime[cfg.crash_label].rename("composite")
        else:
            composite = blend(per_regime, probs)
        comp_rank = (composite.rank(method="average") - 0.5) / composite.notna().sum() * 100.0

        table = uni.table.set_index("symbol").copy()
        table["composite"] = composite
        table["composite_rank"] = comp_rank
        table["held"] = table.index.isin(held)
        status = pd.Series("", index=table.index, dtype=object)
        reason = table["reason"].fillna("").astype(str).copy()
        gated = table["failed_gate"].notna() & ~table["failed_gate"].isin(["option_oi", "option_spread"])
        status[gated] = "gated_" + table.loc[gated, "failed_gate"].astype(str)
        scored = ~gated
        status[scored & composite.reindex(table.index).isna()] = "insufficient_factor_data"

        limit = cfg.crash_max_candidates if crash_mode and cfg.crash_policy == "defensive" else cfg.top_n
        if crash_mode and cfg.crash_policy == "empty":
            status[scored & (status == "")] = "crash_policy_empty"
            ordered = []
        else:
            cr = table["composite_rank"]
            keep_held = [s for s in table.index if s in held and status[s] == "" and cr[s] >= cfg.exit_rank]
            for s in table.index:
                if status[s] == "" and s in held and s not in keep_held:
                    status[s], reason[s] = "dropped_below_exit", f"rank {cr[s]:.1f} < exit {cfg.exit_rank:g}"
            entrants = [s for s in table.index if status[s] == "" and s not in held and cr[s] >= cfg.enter_rank]
            for s in table.index:
                if status[s] == "" and s not in held and s not in entrants:
                    status[s], reason[s] = "below_enter", f"rank {cr[s]:.1f} < enter {cfg.enter_rank:g}"
            ordered = sorted(keep_held, key=lambda s: -table.at[s, "composite"]) + sorted(entrants, key=lambda s: -table.at[s, "composite"])
        selected, per_sector = [], {}
        for s in ordered:
            sec = table.at[s, "sector"] or s
            if per_sector.get(sec, 0) >= cfg.max_names_per_sector:
                status[s], reason[s] = "sector_cap", f"{sec} already has {cfg.max_names_per_sector}"
                continue
            if len(selected) >= limit:
                status[s], reason[s] = "top_n_cap", f"beyond top {limit}"
                continue
            selected.append(s)
            per_sector[sec] = per_sector.get(sec, 0) + 1
            status[s] = "selected_held" if s in held else "selected_new"
        table["status"], table["reason"] = status, reason

        cands = [self._candidate(s, as_of, table, raw, ranks, per_regime, uni, regime, probs) for s in selected]
        res = ScreenResult(as_of, cands, table.reset_index(), uni, regime, probs)
        if self.audit is not None:
            self.audit.append(self._audit_record(res, crash_mode), kind="screen")
        log.info("screen complete", extra={"ctx": {"as_of": as_of, "regime": regime, "selected": len(cands), "universe": len(uni.equity), "crash_mode": crash_mode}})
        return res

    def _candidate(self, s, as_of, table, raw, ranks, per_regime, uni, regime, probs) -> ScreenCandidate:
        bars = uni.bars[s]
        tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - bars["close"].shift()).abs(), (bars["low"] - bars["close"].shift()).abs()], axis=1).max(axis=1)
        atr_adj = float(tr.iloc[-14:].mean())
        f = float(table.at[s, "adj_factor"]) if pd.notna(table.at[s, "adj_factor"]) else 1.0
        price = float(table.at[s, "price"])
        ivs = raw.loc[s].get("iv_rank", math.nan)
        iv30 = math.nan
        if self.iv_source is not None and s in uni.options:
            try:
                ser = slice_to(self.iv_source.iv_series(s, as_of), as_of).dropna()
                iv30 = float(ser.iloc[-1]) if len(ser) else math.nan
            except Exception:
                pass
        t = table.loc[s]
        def clean(d):
            out = {}
            for k, v in d.items():
                v = v.item() if isinstance(v, np.generic) else v
                out[k] = None if isinstance(v, float) and math.isnan(v) else v
            return out
        return ScreenCandidate(
            symbol=s, as_of=as_of, composite_score=float(t["composite"]), composite_rank=float(t["composite_rank"]),
            status="held" if t["held"] else "new",
            factor_ranks=clean(ranks.loc[s].to_dict()), factor_raw=clean(raw.loc[s].to_dict()),
            regime_scores=clean(per_regime.loc[s].to_dict()),
            price=price, atr=atr_adj * f, atr_pct=atr_adj / float(bars["close"].iloc[-1]),
            iv30=iv30, iv_rank=float(ivs), days_to_earnings=None if pd.isna(t["days_to_earnings"]) else int(t["days_to_earnings"]),
            earnings_soon=bool(t["earnings_soon"]), sector=t["sector"], options_eligible=bool(t["options_eligible"]),
            regime=regime, regime_probs=probs,
            liquidity=clean({k: (t[k].isoformat() if hasattr(t[k], "isoformat") else t[k]) for k in
                             ("avg_dollar_volume", "equity_spread_pct", "option_expiration", "option_oi_median", "option_volume_atm", "option_spread_pct", "oi_proxy")}),
        )

    def _audit_record(self, res: ScreenResult, crash_mode: bool) -> dict[str, Any]:
        cols = ["symbol", "status", "reason", "failed_gate", "composite", "composite_rank", "held", "sector", "price",
                "avg_dollar_volume", "equity_spread_pct", "option_oi_median", "option_spread_pct", "oi_proxy", "days_to_earnings"]
        rows = res.table[[c for c in cols if c in res.table]].replace({np.nan: None}).to_dict(orient="records")
        return {
            "as_of": res.as_of, "regime": res.regime, "regime_probs": res.regime_probs, "crash_mode": crash_mode,
            "funnel": res.universe.funnel, "point_in_time": res.universe.point_in_time, "warnings": res.universe.warnings,
            "selected": res.symbols, "candidates": [asdict(c) for c in res.candidates], "symbols": rows,
        }


# --------------------------------------------------------------------------
# churn
# --------------------------------------------------------------------------
def run_window(screener: Screener, dates: list[date], regime_fn: Callable[[date], tuple[str, Mapping[str, float]]], hysteresis: bool = True) -> pd.DataFrame:
    """Screen consecutive dates, feeding each day's list in as 'held' for the next."""
    prev: list[str] = []
    rows = []
    for d in dates:
        regime, probs = regime_fn(d)
        res = screener.screen(d, regime, probs, held=prev if hysteresis else (), hysteresis=hysteresis)
        cur = res.symbols
        added, removed = set(cur) - set(prev), set(prev) - set(cur)
        rows.append({"date": d, "size": len(cur), "added": len(added), "removed": len(removed),
                     "turnover": (len(added) + len(removed)) / max(len(prev) + len(cur), 1) if prev else np.nan,
                     "symbols": ",".join(cur)})
        prev = cur
    return pd.DataFrame(rows)
