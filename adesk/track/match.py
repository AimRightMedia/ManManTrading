"""Fuzzy matching of real positions to the recommendations that (probably) produced them.

You may have taken a recommendation at a different strike, a different size, or a few days late. The matcher
scores every candidate recommendation on symbol, direction, structure shape, strike proximity, expiration
proximity and timing, returns the best one above a confidence threshold -- or ``None`` (a manual trade) -- and
records the DEVIATION: what you did versus what was said.

Hard gates (score 0, never matched): different symbol, opposite direction, position opened before the
recommendation existed or more than ``max_delay_days`` after it. Size similarity is a small extra component: it
does not reject a different size (that is a deviation), it only breaks ties between near-identical recommendations.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from adesk.track.positions import EquityHolding, OptionStructure
from adesk.track.recs import RecRecord
from adesk.track.store import TrackStore

VERTICALS = {"put_credit_spread", "call_credit_spread", "put_debit_spread", "call_debit_spread", "defensive"}
CREDIT = {"put_credit_spread", "call_credit_spread", "iron_condor", "cash_secured_put"}


@dataclass(frozen=True)
class MatchConfig:
    threshold: float = 0.55
    max_delay_days: int = 10          # a fill this long after the recommendation is not "taking it"
    early_tolerance_days: int = 0     # a fill cannot precede the recommendation (same session is delay 0)
    strike_tolerance_pct: float = 5.0 # mean strike distance (% of strike) that scores zero
    expiration_tolerance_days: int = 30
    entry_tolerance_pct: float = 10.0 # equity entry distance that scores zero
    act_window_days: int = 5          # a recommendation with no match after this many days is 'skipped'
    size_weight: float = 0.10         # size similarity: a tie-breaker between near-identical recommendations (taken from the rest pro rata)
    weights_option: tuple[float, float, float, float] = (0.30, 0.25, 0.15, 0.30)   # structure, strike, expiration, timing
    weights_equity: tuple[float, float] = (0.60, 0.40)                             # timing, entry price

    @classmethod
    def from_settings(cls, s: dict[str, Any] | None) -> MatchConfig:
        s = s or {}
        keys = {f for f in cls.__dataclass_fields__ if not f.startswith("weights")}
        return cls(**{k: type(getattr(cls, k))(v) for k, v in s.items() if k in keys})


@dataclass
class Match:
    recommendation_id: str
    holding_key: str
    confidence: float
    components: dict[str, float]
    deviation: dict[str, Any]
    classification: str               # exact | deviated

    def summary(self) -> str:
        d = self.deviation
        bits = [f"delay {d['delay_days']}d", f"size {d['actual_quantity']} vs {d['recommended_quantity']} ({d['size_diff']:+d})"]
        if d.get("strike_diff") is not None:
            bits.append(f"strike diff {d['strike_diff']:+g}")
        if d.get("expiration_diff_days"):
            bits.append(f"expiration {d['expiration_diff_days']:+d}d")
        bits.append(f"entry {d['entry_price']:+.2f} vs modeled {d['modeled_entry_price']:+.2f} (adverse {d['entry_slippage']:+.2f}/unit)")
        return f"{self.classification} match {self.recommendation_id} conf {self.confidence:.2f}: " + ", ".join(bits)


def _opened(h: Any) -> date | None:
    o = getattr(h, "opened_at", None)
    if o is None:
        return None
    return o.date() if isinstance(o, datetime) else o


def _structure_score(held: str, rec: str) -> float:
    if held == rec:
        return 1.0
    pair = {held, rec}
    if pair <= VERTICALS and (held in CREDIT) == (rec in CREDIT) and held.split("_")[0] == rec.split("_")[0]:
        return 0.9                                     # defensive vs put_debit_spread
    if "iron_condor" in pair and pair & {"put_credit_spread", "call_credit_spread"}:
        return 0.5                                     # took one side of a condor / added a side
    if pair == {"diagonal", "calendar"}:
        return 0.9
    if held.startswith("unpaired_short") or held == "cash_secured_put":
        return 0.3 if (held.endswith("put") or held == "cash_secured_put") and rec in {"put_credit_spread", "cash_secured_put"} else 0.0
    return 0.0


def _leg_pairs(h: OptionStructure, r: RecRecord) -> list[tuple[dict[str, Any], Any]]:
    out = []
    for rl in r.legs:
        cands = [l for l in h.legs if l.right == rl["right"] and (l.ratio > 0) == (int(rl["quantity"]) > 0)]
        if cands:
            out.append((rl, min(cands, key=lambda l: abs(l.strike - float(rl["strike"])))))
    return out


def _deviation(h: Any, r: RecRecord, delay: int | None, pairs: Sequence[tuple[dict, Any]] = ()) -> dict[str, Any]:
    qty = abs(h.quantity)
    if isinstance(h, EquityHolding):
        entry, model = h.avg_price, r.entry_price
        adverse = (entry - model) * (1 if h.quantity > 0 else -1)          # paid more on a long / sold lower on a short
        mult = 1
    else:
        entry, model = h.entry_net, r.entry_price
        adverse = entry - model                                            # + debit paid more, or less credit received (credit is negative)
        mult = 100
    short_pairs = [(rl, l) for rl, l in pairs if int(rl["quantity"]) < 0] or list(pairs)
    sd = None
    if short_pairs:
        sd = round(float(short_pairs[0][1].strike - float(short_pairs[0][0]["strike"])), 4)
    ed = None
    if pairs:
        ed = int(round(sum((l.expiration - rl["expiration"]).days for rl, l in pairs) / len(pairs)))
    return {
        "delay_days": delay, "actual_quantity": qty, "recommended_quantity": r.sized_quantity, "size_diff": qty - r.sized_quantity,
        "size_ratio": round(qty / r.sized_quantity, 3) if r.sized_quantity else None,
        "strike_diff": sd, "strike_diffs": [round(float(l.strike - float(rl["strike"])), 4) for rl, l in pairs] or None,
        "expiration_diff_days": ed, "entry_price": round(float(entry), 4), "modeled_entry_price": round(float(model), 4),
        "entry_price_diff": round(float(entry - model), 4),
        "entry_price_diff_pct": round(100 * (entry - model) / abs(model), 2) if model else None,
        "entry_slippage": round(float(adverse), 4), "entry_slippage_dollars": round(float(adverse) * mult * qty, 2),
        "structure_held": getattr(h, "structure", "equity_long" if h.quantity > 0 else "equity_short"), "structure_recommended": r.structure,
    }


def _size_score(h: Any, r: RecRecord) -> float:
    a, b = abs(h.quantity), r.sized_quantity
    return min(a, b) / max(a, b) if a and b else 0.0


def score(h: EquityHolding | OptionStructure, r: RecRecord, cfg: MatchConfig = MatchConfig(), opened: date | None = None) -> tuple[float, dict[str, float], dict[str, Any] | None]:
    """(confidence 0..1, component scores, deviation). Confidence 0 means a hard gate failed."""
    if h.symbol.upper() != r.symbol.upper() or r.kind != h.kind:
        return 0.0, {"symbol": 0.0}, None
    opened = opened or _opened(h)
    delay = None if opened is None else (opened - r.as_of).days
    if delay is not None and (delay < -cfg.early_tolerance_days or delay > cfg.max_delay_days):
        return 0.0, {"timing": 0.0}, None
    t = 0.5 if delay is None else 1.0 - max(delay, 0) / (cfg.max_delay_days + 1)
    if isinstance(h, EquityHolding):
        if h.direction != (r.direction or 1):
            return 0.0, {"direction": 0.0}, None
        pct = abs(h.avg_price - r.entry_price) / r.entry_price * 100 if r.entry_price else 100
        p = max(0.0, 1 - pct / cfg.entry_tolerance_pct)
        z = _size_score(h, r)
        comps = {"symbol": 1.0, "direction": 1.0, "timing": t, "entry_price": p, "size": z}
        w = cfg.weights_equity
        return (1 - cfg.size_weight) * (w[0] * t + w[1] * p) + cfg.size_weight * z, comps, _deviation(h, r, delay)
    hd, rd = h.direction, r.direction
    if hd and rd and hd != rd:
        return 0.0, {"direction": 0.0}, None
    s = _structure_score(h.structure, r.structure)
    if s == 0.0:
        return 0.0, {"structure": 0.0}, None
    pairs = _leg_pairs(h, r)
    if pairs:
        pct = sum(abs(l.strike - float(rl["strike"])) / float(rl["strike"]) * 100 for rl, l in pairs) / len(pairs)
        k = max(0.0, 1 - pct / cfg.strike_tolerance_pct)
        dd = sum(abs((l.expiration - rl["expiration"]).days) for rl, l in pairs) / len(pairs)
        e = max(0.0, 1 - dd / cfg.expiration_tolerance_days)
    else:
        k = e = 0.0
    w = cfg.weights_option
    z = _size_score(h, r)
    comps = {"symbol": 1.0, "direction": 1.0, "structure": s, "strike": k, "expiration": e, "timing": t, "size": z}
    return (1 - cfg.size_weight) * (w[0] * s + w[1] * k + w[2] * e + w[3] * t) + cfg.size_weight * z, comps, _deviation(h, r, delay, pairs)


def _classify(comps: dict[str, float], dev: dict[str, Any]) -> str:
    exact = (comps.get("structure", 1.0) == 1.0 and not dev.get("strike_diff") and not dev.get("expiration_diff_days")
             and (dev.get("delay_days") or 0) <= 1 and dev["size_diff"] == 0)
    return "exact" if exact else "deviated"


def match_position_to_recommendation(position: EquityHolding | OptionStructure, recommendation_history: Iterable[RecRecord],
                                     cfg: MatchConfig = MatchConfig(), opened: date | None = None, exclude: set[str] = frozenset()) -> Match | None:
    """Best recommendation for one position above the confidence threshold, or ``None`` (manual / unmatched).
    Vetoed candidates are never matched: the system did not recommend them."""
    best: Match | None = None
    for r in recommendation_history:
        if r.status != "recommended" or r.recommendation_id in exclude:
            continue
        c, comps, dev = score(position, r, cfg, opened)
        if dev is None or c < cfg.threshold:
            continue
        if best is None or c > best.confidence or (c == best.confidence and r.as_of > _asof(best)):
            best = Match(r.recommendation_id, position.key, round(c, 4), {k: round(v, 4) for k, v in comps.items()}, dev, _classify(comps, dev))
            best.deviation["_as_of"] = r.as_of
    if best is not None:
        best.deviation.pop("_as_of", None)
    return best


def _asof(m: Match) -> date:
    return m.deviation.get("_as_of", date.min)


@dataclass
class MatchReport:
    matches: list[Match]
    manual: list[Any]                                  # holdings with no recommendation
    skipped: list[RecRecord]                           # recommended, never acted on -> shadow-tracked
    pending: list[RecRecord]                           # still inside the act window
    taken: dict[str, str] = field(default_factory=dict)   # rec id -> holding key


def opened_from_fills(store: TrackStore | None, h: Any) -> date | None:
    """Earliest opening fill date for the holding's symbols (the broker's position timestamp is the fallback)."""
    if store is None:
        return None
    syms = [l.symbol for l in h.legs] if isinstance(h, OptionStructure) else [h.symbol]
    q = f"SELECT min(filled_at) FROM fills WHERE symbol IN ({', '.join('?' for _ in syms)}) AND coalesce(open_close, 'open') = 'open'"
    r = store.con.execute(q, syms).fetchone()
    return None if r is None or r[0] is None else r[0].date()


def match_all(holdings: Sequence[Any], history: Sequence[RecRecord], as_of: date, cfg: MatchConfig = MatchConfig(),
              store: TrackStore | None = None) -> MatchReport:
    """Assign holdings to recommendations one-to-one (highest confidence first); classify the rest.

    Previously persisted matches are kept (a position does not change parentage between syncs)."""
    prior: dict[str, str] = {}
    if store is not None:
        for k, rid in store.con.execute("SELECT holding_key, recommendation_id FROM rec_status WHERE status = 'taken'").fetchall():
            prior[k] = rid
    recs = {r.recommendation_id: r for r in history}
    scored = []
    for h in holdings:
        op = opened_from_fills(store, h) or _opened(h)
        for r in history:
            if r.status != "recommended":
                continue
            if h.key in prior and prior[h.key] != r.recommendation_id:
                continue
            c, comps, dev = score(h, r, cfg, op)
            if dev is not None and c >= cfg.threshold:
                scored.append((c, h, r, comps, dev))
    scored.sort(key=lambda x: (-x[0], -x[2].as_of.toordinal()))
    used_h, used_r, matches = set(), set(), []
    for c, h, r, comps, dev in scored:
        if h.key in used_h or r.recommendation_id in used_r:
            continue
        used_h.add(h.key)
        used_r.add(r.recommendation_id)
        matches.append(Match(r.recommendation_id, h.key, round(c, 4), {k: round(v, 4) for k, v in comps.items()}, dev, _classify(comps, dev)))
    taken = {m.recommendation_id: m.holding_key for m in matches}
    taken.update({rid: k for k, rid in prior.items() if rid not in taken})
    manual = [h for h in holdings if h.key not in used_h]
    skipped, pending = [], []
    for r in history:
        if r.status != "recommended" or r.recommendation_id in taken:
            continue
        (skipped if as_of - r.as_of > timedelta(days=cfg.act_window_days) else pending).append(r)
    if store is not None:
        from datetime import timezone

        now = datetime.now(timezone.utc)
        for m in matches:
            store.set_rec_status(m.recommendation_id, "taken", m.holding_key)
            store.insert("matches", [{"holding_key": m.holding_key, "recommendation_id": m.recommendation_id, "matched_at": now,
                                      "confidence": m.confidence, "components": m.components, "deviation": m.deviation}])
        for r in skipped:
            store.set_rec_status(r.recommendation_id, "skipped")
        for r in pending:
            store.set_rec_status(r.recommendation_id, "pending")
    return MatchReport(matches, manual, skipped, pending, taken)


def recs_by_id(history: Iterable[RecRecord]) -> dict[str, RecRecord]:
    return {r.recommendation_id: r for r in history}


__all__ = ["MatchConfig", "Match", "MatchReport", "match_position_to_recommendation", "match_all", "score", "math"]
