"""Deduplication and conflict resolution.

Event types (each logged and returned with the dropped item):
    contradiction            same underlying, opposite directions (bullish vs bearish).
                             BOTH are dropped and the event is logged at ERROR level:
                             two strategies disagree, so neither is trusted on that name.
    same_name_equity_option  same underlying as an equity recommendation and an option
                             structure in the same direction: keep the higher score,
                             or both when ranker.allow_equity_and_option_same_name is
                             true AND their combined intended risk fits risk.per_name_cap_pct
    overlapping_structures   two option structures on one underlying whose strike ranges
                             overlap: keep the higher score
    per_underlying_cap       more than ranker.max_per_underlying survivors on one name
    correlated_duplicate     two different underlyings whose trailing return correlation
                             exceeds ranker.near_duplicate_correlation: keep the higher score
Neutral structures (direction 0, e.g. iron condors) never contradict anything.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from adesk.logging_setup import get_logger
from adesk.rank.normalize import NormalizationConfig, ScoredRecommendation

log = get_logger(__name__)


@dataclass(frozen=True)
class ConflictConfig:
    allow_equity_and_option_same_name: bool = False
    equity_intended_risk_pct: float = 0.5        # risk.per_trade_equity_risk_pct
    option_intended_risk_pct: float = 1.0        # risk.max_loss_per_option_structure_pct
    per_name_cap_pct: float = 2.0                # risk.per_name_cap_pct
    max_per_underlying: int = 2
    near_duplicate_correlation: float = 0.90


@dataclass(frozen=True)
class ConflictEvent:
    event: str
    symbols: tuple[str, ...]
    kept: tuple[str, ...]          # recommendation ids kept
    dropped: tuple[str, ...]       # recommendation ids dropped
    detail: str


def strike_range(r: ScoredRecommendation) -> tuple[float, float] | None:
    legs = r.trade.get("legs") or []
    ks = [float(l["strike"]) for l in legs if "strike" in l]
    return (min(ks), max(ks)) if ks else None


def resolve_conflicts(recs: list[ScoredRecommendation], cfg: ConflictConfig, ncfg: NormalizationConfig,
                      correlation: pd.DataFrame | None = None) -> tuple[list[ScoredRecommendation], list[ConflictEvent]]:
    score = lambda r: r.score(ncfg)
    alive = {r.recommendation_id: r for r in recs}
    events: list[ConflictEvent] = []

    def drop(ev: str, keep: list[ScoredRecommendation], gone: list[ScoredRecommendation], detail: str, level: str = "info") -> None:
        for g in gone:
            alive.pop(g.recommendation_id, None)
        e = ConflictEvent(ev, tuple(sorted({r.symbol for r in keep + gone})), tuple(k.recommendation_id for k in keep), tuple(g.recommendation_id for g in gone), detail)
        events.append(e)
        getattr(log, level)("slate conflict" if level != "error" else "SLATE CONTRADICTION", extra={"ctx": {"event": ev, "symbols": ",".join(e.symbols), "detail": detail}})

    by_sym: dict[str, list[ScoredRecommendation]] = {}
    for r in recs:
        by_sym.setdefault(r.symbol, []).append(r)

    for sym, group in sorted(by_sym.items()):
        # 1. contradictions: any bullish and any bearish on the same name -> drop every directional one
        bulls = [r for r in group if r.direction > 0]
        bears = [r for r in group if r.direction < 0]
        if bulls and bears:
            drop("contradiction", [], bulls + bears,
                 f"{sym}: {', '.join(f'{r.kind}/{r.strategy} {'+' if r.direction > 0 else '-'}' for r in bulls + bears)} disagree -- all dropped", level="error")
        group = [r for r in group if r.recommendation_id in alive]
        # 2. equity + option on the same name, same direction
        eq = [r for r in group if r.kind == "equity"]
        op = [r for r in group if r.kind == "option" and r.direction != 0 and any(r.direction == e.direction for e in eq)]
        if eq and op:
            combined = cfg.equity_intended_risk_pct + cfg.option_intended_risk_pct
            if cfg.allow_equity_and_option_same_name and combined <= cfg.per_name_cap_pct:
                events.append(ConflictEvent("same_name_equity_option", (sym,), tuple(r.recommendation_id for r in eq + op), (),
                                            f"{sym}: equity and option kept (combined intended risk {combined:g}% <= per-name cap {cfg.per_name_cap_pct:g}%)"))
            else:
                best = max(eq + op, key=score)
                why = "same-name pairs disabled" if not cfg.allow_equity_and_option_same_name else f"combined intended risk {combined:g}% > per-name cap {cfg.per_name_cap_pct:g}%"
                drop("same_name_equity_option", [best], [r for r in eq + op if r is not best], f"{sym}: kept {best.kind}/{best.strategy} (higher score); {why}")
        group = [r for r in group if r.recommendation_id in alive]
        # 3. overlapping option structures
        opts = sorted([r for r in group if r.kind == "option"], key=score, reverse=True)
        kept_opts: list[ScoredRecommendation] = []
        for r in opts:
            rr = strike_range(r)
            clash = next((k for k in kept_opts if rr and strike_range(k) and not (rr[1] < strike_range(k)[0] or rr[0] > strike_range(k)[1])), None)
            if clash:
                drop("overlapping_structures", [clash], [r], f"{sym}: {r.strategy} strikes {rr} overlap {clash.strategy} strikes {strike_range(clash)}")
            else:
                kept_opts.append(r)
        group = sorted([r for r in group if r.recommendation_id in alive], key=score, reverse=True)
        # 4. per-underlying cap
        if len(group) > cfg.max_per_underlying:
            drop("per_underlying_cap", group[: cfg.max_per_underlying], group[cfg.max_per_underlying:], f"{sym}: more than {cfg.max_per_underlying} recommendations")

    # 5. correlated near-duplicates across underlyings
    if correlation is not None and not correlation.empty:
        ranked = sorted(alive.values(), key=score, reverse=True)
        kept_syms: list[str] = []
        for r in ranked:
            if r.recommendation_id not in alive:
                continue
            twin = next((s for s in kept_syms if s != r.symbol and s in correlation.index and r.symbol in correlation.columns
                         and correlation.at[s, r.symbol] > cfg.near_duplicate_correlation), None)
            if twin:
                keeper = next(k for k in alive.values() if k.symbol == twin)
                drop("correlated_duplicate", [keeper], [x for x in list(alive.values()) if x.symbol == r.symbol],
                     f"{r.symbol} correlates {correlation.at[twin, r.symbol]:.2f} with {twin} (> {cfg.near_duplicate_correlation:g}); kept {twin}")
            elif r.symbol not in kept_syms:
                kept_syms.append(r.symbol)
    return [r for r in recs if r.recommendation_id in alive], events
