"""Context assembly: everything the analyst may read about one candidate.

The context is a deterministic, structured document (same inputs -> same
bytes -> same hash -> cache hit). It contains:
    * the candidate's immutable trade snapshot (structure/levels -- read-only)
    * price action described in words (computed from bars dated <= as_of)
    * the quant factor breakdown, regime context, days to earnings, IV rank
    * qualitative material from a NewsProvider, published <= the cutoff
It is capped at ``max_tokens`` (estimated); when over, the OLDEST qualitative
items are dropped first and the drop count is recorded, never silently.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any

import numpy as np
import pandas as pd

from adesk.analyst.news import NewsItem, NewsProvider, PointInTimeGuard, cutoff_for

CHARS_PER_TOKEN = 4.0   # conservative estimate used for capping offline; real counts come from API usage


@dataclass(frozen=True)
class AnalystCandidate:
    """What the analyst reviews: one quant-approved candidate, read-only."""

    candidate_id: str
    symbol: str
    kind: str                                  # equity | option
    quant_conviction: float                    # [0, 1], from the deterministic engine
    trade: dict[str, Any]                      # immutable snapshot of levels / legs / sizing intent
    factor_ranks: dict[str, float] = field(default_factory=dict)
    iv_rank: float | None = None
    days_to_earnings: int | None = None
    sector: str | None = None
    source: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.quant_conviction <= 1.0:
            raise ValueError("quant_conviction must be in [0, 1]")

    @classmethod
    def from_equity(cls, rec: Any, screen: Any | None = None) -> AnalystCandidate:
        trade = {k: _plain(getattr(rec, k)) for k in ("direction", "entry_type", "entry", "stop", "target", "reward_to_risk", "horizon", "strategy", "entry_valid_until")}
        return cls(rec.recommendation_id, rec.symbol, "equity", float(rec.conviction), trade,
                   dict(getattr(screen, "factor_ranks", {}) or {}), getattr(screen, "iv_rank", None),
                   rec.days_to_earnings, getattr(screen, "sector", None), rec)

    @classmethod
    def from_option(cls, rec: Any, screen: Any | None = None) -> AnalystCandidate:
        trade = {"structure": rec.structure, "sleeve": rec.sleeve, "size_multiplier": rec.size_multiplier,
                 "legs": [{k: _plain(l.get(k)) for k in ("right", "strike", "expiration", "quantity", "mid", "delta")} for l in rec.legs],
                 "max_loss": rec.economics["max_loss"], "max_profit": rec.economics["max_profit"], "prob_profit": rec.prob_profit}
        return cls(rec.recommendation_id, rec.underlying, "option", float(min(rec.conviction, 1.0)), trade,
                   dict(getattr(screen, "factor_ranks", {}) or {}), rec.iv_rank, getattr(screen, "days_to_earnings", None),
                   getattr(screen, "sector", None), rec)


def _plain(v: Any) -> Any:
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def describe_price_action(bars: pd.DataFrame) -> str:
    """Plain-English summary of the last year of bars (dated <= as_of)."""
    c, v = bars["close"], bars["volume"]
    if len(c) < 30:
        return f"Only {len(c)} sessions of history."
    last = float(c.iloc[-1])
    ret = lambda n: (last / float(c.iloc[-(n + 1)]) - 1) * 100 if len(c) > n else math.nan
    s50 = float(c.iloc[-50:].mean()) if len(c) >= 50 else math.nan
    s200 = float(c.iloc[-200:].mean()) if len(c) >= 200 else math.nan
    hi, lo = float(c.iloc[-252:].max()), float(c.iloc[-252:].min())
    rv = float(np.log(c.iloc[-21:]).diff().std() * math.sqrt(252) * 100)
    rvol = float(v.iloc[-5:].mean() / v.iloc[-55:-5].mean()) if len(v) >= 55 else math.nan
    def pos(x, name):
        return "n/a" if math.isnan(x) else f"{'above' if last > x else 'below'} its {name} ({(last / x - 1) * 100:+.1f}%)"
    parts = [
        f"Last close {last:.2f}. Returns: 1 day {ret(1):+.1f}%, 1 week {ret(5):+.1f}%, 1 month {ret(21):+.1f}%, 3 months {ret(63):+.1f}%.",
        f"Price is {pos(s50, '50-day average')} and {pos(s200, '200-day average')}.",
        f"It is {(last / hi - 1) * 100:+.1f}% from its 52-week high and {(last / lo - 1) * 100:+.1f}% above its 52-week low.",
        f"20-day realized volatility {rv:.0f}% annualized; recent volume is {rvol:.2f}x its 50-day average.",
    ]
    return " ".join(parts)


@dataclass(frozen=True)
class AnalystContext:
    candidate_id: str
    symbol: str
    as_of: date
    cutoff: datetime
    document: dict[str, Any]
    estimated_tokens: int
    dropped_items: int
    items: tuple[NewsItem, ...]

    @property
    def hash(self) -> str:
        return context_hash(self.document)

    def render(self) -> str:
        return json.dumps(self.document, indent=1, sort_keys=True, default=str)


def context_hash(document: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def estimate_tokens(text: str) -> int:
    return int(math.ceil(len(text) / CHARS_PER_TOKEN))


def assemble_context(
    candidate: AnalystCandidate,
    as_of: date,
    bars: pd.DataFrame,
    regime: str,
    regime_probs: dict[str, float],
    news: NewsProvider,
    *,
    lookback_days: int = 14,
    max_items: int = 15,
    max_tokens: int = 6000,
    cutoff_time: time = time(16, 0),
) -> AnalystContext:
    cutoff = cutoff_for(as_of, cutoff_time)
    guard = news if isinstance(news, PointInTimeGuard) else PointInTimeGuard(news)
    items = guard.items(candidate.symbol, cutoff, lookback_days)[:max_items]
    b = bars[bars.index <= pd.Timestamp(cutoff)]
    base = {
        "candidate_id": candidate.candidate_id,
        "symbol": candidate.symbol,
        "as_of": as_of.isoformat(),
        "kind": candidate.kind,
        "quant_conviction": round(candidate.quant_conviction, 6),
        "proposed_trade_READ_ONLY": candidate.trade,
        "price_action": describe_price_action(b),
        "quant_factor_ranks_0_to_100": {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 1)) for k, v in sorted(candidate.factor_ranks.items())},
        "regime": {"label": regime, "probabilities": {k: round(float(v), 4) for k, v in sorted(regime_probs.items())}},
        "days_to_earnings": candidate.days_to_earnings,
        "iv_rank": None if candidate.iv_rank is None or (isinstance(candidate.iv_rank, float) and math.isnan(candidate.iv_rank)) else round(float(candidate.iv_rank), 1),
        "sector": candidate.sector,
    }
    kept = list(items)
    dropped = 0
    while True:
        doc = {**base, "qualitative_material": [
            {"kind": i.kind, "published": i.published_at.isoformat(), "headline": i.headline, "summary": i.summary[:600], "source": i.source,
             **({"event_date": i.event_date.isoformat()} if i.event_date else {}), **({"data": i.data} if i.data else {})} for i in kept],
            "qualitative_material_note": "none available" if not kept else f"{len(kept)} items published on or before {cutoff.isoformat()}"}
        tokens = estimate_tokens(json.dumps(doc, sort_keys=True, default=str))
        if tokens <= max_tokens or not kept:
            break
        kept = kept[:-1]          # list is newest-first: drop the oldest
        dropped += 1
    if dropped:
        doc["qualitative_material_note"] += f"; {dropped} older items omitted for length"
    return AnalystContext(candidate.candidate_id, candidate.symbol, as_of, cutoff, doc, tokens, dropped, tuple(kept))
