"""Normalization of heterogeneous recommendations to one comparable score.

THIS IS A MODELLING CHOICE. It is written out here so it can be argued with.

Inputs
------
    c      conviction AFTER the analyst (quant conviction carried alongside)
    RR     reward-to-risk: equities = (target - entry) / (entry - stop);
           options = max profit / max loss
    risk   $ at risk per unit: equities = entry - stop (per share);
           options = max loss (per structure)

Fair win probability p (no edge assumed)
    equities  p = 1 / (1 + RR). For a driftless random walk the chance of
              hitting the target (distance RR x risk) before the stop
              (distance 1 x risk) is exactly risk / (risk + reward). This is
              the zero-edge baseline: p x RR - (1 - p) = 0.
    options   p = probability of profit at expiry from the Greeks engine
              (risk-neutral, the same measure that prices the option).
    Both say "the market is fair". Any edge must come from conviction.

normalized_score (the specified formula)
    score = c x RR x p
    Shown for every row. CAUTION: it is not an expected value -- it never
    subtracts the loss side -- so it systematically favours convex payoffs
    (a debit spread with RR 2.8 / POP 0.29 scores ~5x a credit spread with
    RR 0.19 / POP 0.81 at equal conviction, though both are fair bets).

ev_per_risk (the default ranking axis; ranker.rank_by)
    Edge model "relative" (default): conviction tilts the win probability
    proportionally, p' = p x (1 + k x c), k = ranker.edge_per_conviction.
    Expected value per $1 at risk, binary outcome (win RR, lose 1), with the
    fair-bet baseline removed (fair quotes have zero EV; the residual of the
    binary approximation is model error, not edge):
        ev_per_risk = k x c x p x (1 + RR)
    For equities p (1 + RR) = 1, so ev_per_risk = k x c. For options it is
    k x c scaled by how far POP x (1 + RR) departs from 1 (typically
    0.9-1.15). A small high-probability credit spread and a large
    low-probability debit spread therefore sit on the same axis, ordered
    mainly by conviction, as they should be absent a real-world model.
    Edge model "absolute": p' = p + k x c, giving
        ev_per_risk = k x c x (1 + RR)  -- favours convexity; available, not default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

OPTION_DIRECTION = {
    "put_credit_spread": 1, "call_credit_spread": -1, "iron_condor": 0, "call_debit_spread": 1,
    "put_debit_spread": -1, "defensive": -1, "cash_secured_put": 1,
}


@dataclass(frozen=True)
class NormalizationConfig:
    edge_per_conviction: float = 0.10
    edge_model: Literal["relative", "absolute"] = "relative"
    rank_by: Literal["ev_per_risk", "normalized_score"] = "ev_per_risk"
    max_win_probability: float = 0.95


@dataclass(frozen=True)
class ScoredRecommendation:
    recommendation_id: str
    symbol: str                       # underlying
    kind: str                         # equity | option
    sleeve: str                       # income | asymmetric | equity
    strategy: str                     # equity strategy or option structure name
    direction: int                    # +1 bullish, -1 bearish, 0 neutral
    conviction: float                 # post-analyst
    quant_conviction: float
    reward_to_risk: float
    p_win: float                      # fair (no-edge) probability
    p_win_adjusted: float             # with the conviction edge
    risk_per_unit: float              # $ per share (equity) / per structure (option)
    normalized_score: float
    ev_per_risk: float
    trade: dict[str, Any]             # full trade details (JSON-native)
    thesis: str | None = None
    key_risks: tuple[str, ...] = ()
    analyst_status: str = "not_reviewed"
    multiplier: float = 1.0
    net_delta_per_unit: float = 0.0   # share-equivalent delta of one unit (equity: 1 share)
    spot: float = math.nan
    flags: tuple[str, ...] = ()

    def score(self, cfg: NormalizationConfig) -> float:
        return self.ev_per_risk if cfg.rank_by == "ev_per_risk" else self.normalized_score


def fair_probability_equity(rr: float) -> float:
    return 1.0 / (1.0 + rr)


def _scores(c: float, rr: float, p: float, cfg: NormalizationConfig) -> tuple[float, float, float]:
    k = cfg.edge_per_conviction
    if cfg.edge_model == "relative":
        p_adj = min(p * (1 + k * c), cfg.max_win_probability)
        ev = k * c * p * (1 + rr)
    else:
        p_adj = min(p + k * c, cfg.max_win_probability)
        ev = k * c * (1 + rr)
    return c * rr * p, ev, p_adj


def _plain(v: Any) -> Any:
    from datetime import date, datetime

    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, str):
        try:
            return v.item()
        except (ValueError, AttributeError):
            return v
    if hasattr(v, "__dataclass_fields__"):
        import dataclasses

        return _plain(dataclasses.asdict(v))
    return v


def normalize_equity(rec: Any, cfg: NormalizationConfig = NormalizationConfig(), decision: Any | None = None) -> ScoredRecommendation:
    q = float(rec.conviction)
    c = float(decision.final_conviction) if decision is not None else q
    rr = float(rec.reward_to_risk)
    p = fair_probability_equity(rr)
    score, ev, p_adj = _scores(c, rr, p, cfg)
    trade = _plain({k: getattr(rec, k) for k in ("direction", "entry_type", "entry", "entry_valid_until", "stop", "target", "target_method", "reward_to_risk",
                                                 "risk_per_share", "atr", "stop_distance_pct", "horizon", "horizon_days", "strategy", "management", "entry_reason")})
    return ScoredRecommendation(
        rec.recommendation_id, rec.symbol, "equity", "equity", rec.strategy, 1 if rec.direction == "long" else -1, c, q, rr, p, p_adj,
        float(rec.risk_per_share), score, ev, trade, getattr(decision, "thesis", None), tuple(getattr(decision, "key_risks", ()) or ()),
        getattr(decision, "status", "not_reviewed"), float(getattr(decision, "multiplier", 1.0)), 1.0 if rec.direction == "long" else -1.0,
        float(rec.entry), tuple(rec.flags),
    )


def normalize_option(rec: Any, cfg: NormalizationConfig = NormalizationConfig(), decision: Any | None = None) -> ScoredRecommendation:
    q = float(min(rec.conviction, 1.0))
    c = float(decision.final_conviction) if decision is not None else q
    e = rec.economics
    rr = float(e["max_profit"]) / float(e["max_loss"])
    p = float(rec.prob_profit)
    score, ev, p_adj = _scores(c, rr, p, cfg)
    delta = float(rec.net_greeks.get("delta", 0.0))          # $-per-$1 move of one structure (x100 multiplier included)
    direction = OPTION_DIRECTION.get(rec.structure, int(math.copysign(1, delta)) if abs(delta) > 1e-9 else 0)
    trade = _plain({"structure": rec.structure, "legs": rec.legs, "economics": e, "net_greeks": rec.net_greeks, "prob_profit": rec.prob_profit,
                    "credit_to_width": rec.credit_to_width, "size_multiplier": rec.size_multiplier, "exit_plan": rec.exit_plan, "iv_rank": rec.iv_rank,
                    "substitutions": list(rec.substitutions)})
    spot = float(rec.diagnostics.get("spot", math.nan)) if isinstance(rec.diagnostics, dict) else math.nan
    return ScoredRecommendation(
        rec.recommendation_id, rec.underlying, "option", rec.sleeve, rec.structure, direction, c, q, rr, p, p_adj, float(e["max_loss"]),
        score, ev, trade, getattr(decision, "thesis", None), tuple(getattr(decision, "key_risks", ()) or ()),
        getattr(decision, "status", "not_reviewed"), float(getattr(decision, "multiplier", 1.0)), delta, spot, tuple(rec.flags),
    )
