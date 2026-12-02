"""The recommendation ledger: every recommendation (and every analyst-vetoed candidate) in one normalized form.

Rows come from slate entries plus the risk layer's sizing. Vetoed candidates are kept too (``status='vetoed'``):
the quant-only track needs them, with the size the risk layer WOULD have given them (``quant_sized_quantity``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from adesk.track.store import TrackStore


@dataclass
class RecRecord:
    recommendation_id: str
    as_of: date
    symbol: str
    kind: str                         # equity | option
    sleeve: str
    strategy: str
    structure: str                    # equity_long | equity_short | put_credit_spread | ...
    direction: int
    status: str = "recommended"       # recommended | vetoed
    conviction: float = math.nan      # post-analyst
    quant_conviction: float = math.nan
    analyst_status: str = "not_reviewed"
    analyst_multiplier: float = 1.0
    sized_quantity: int = 0           # risk-layer units (shares / structures) for the recommended track
    quant_sized_quantity: int = 0     # units the risk layer gives at quant conviction (multiplier 1.0, veto reversed)
    entry_price: float = math.nan     # equity: share price; option: net per share, + debit / - credit, at modeled (mid) prices
    stop: float = math.nan
    target: float = math.nan
    horizon_days: int | None = None
    regime: str = ""
    legs: list[dict[str, Any]] = field(default_factory=list)
    exit_plan: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def credit(self) -> bool:
        return self.kind == "option" and self.entry_price < 0

    def half_spread(self) -> float:
        """Sum of leg half-spreads per share (options) -- what the backtest's fill model charges a fraction of."""
        hs = 0.0
        for l in self.legs:
            b, a = l.get("bid"), l.get("ask")
            if b is not None and a is not None and math.isfinite(float(b)) and math.isfinite(float(a)):
                hs += abs(int(l.get("quantity", 1))) * (float(a) - float(b)) / 2
        return hs

    def to_row(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}

    @classmethod
    def from_row(cls, r: Mapping[str, Any]) -> RecRecord:
        import json

        names = {f.name for f in dataclasses.fields(cls)}
        d = {k: v for k, v in dict(r).items() if k in names}
        for k in ("legs", "exit_plan", "payload"):
            if isinstance(d.get(k), str):
                d[k] = json.loads(d[k])
        for l in d.get("legs") or []:
            if isinstance(l.get("expiration"), str):
                l["expiration"] = date.fromisoformat(l["expiration"][:10])
        for k in ("conviction", "quant_conviction", "analyst_multiplier", "entry_price", "stop", "target"):
            if d.get(k) is None or (isinstance(d.get(k), float) and math.isnan(d[k])):
                d[k] = math.nan if k != "analyst_multiplier" else 1.0
        if isinstance(d.get("as_of"), pd.Timestamp):
            d["as_of"] = d["as_of"].date()
        if d.get("horizon_days") is not None and not pd.isna(d["horizon_days"]):
            d["horizon_days"] = int(d["horizon_days"])
        else:
            d["horizon_days"] = None
        for k in ("sized_quantity", "quant_sized_quantity", "direction"):
            d[k] = int(d.get(k) or 0)
        return cls(**d)


def _g(x: Any, k: str, default: Any = None) -> Any:
    return x.get(k, default) if isinstance(x, Mapping) else getattr(x, k, default)


def _horizon(h: Any) -> int | None:
    """Equity recommendations carry a (min, max) holding range; the time exit uses the upper bound."""
    if h is None:
        return None
    if isinstance(h, (list, tuple)):
        return int(max(h)) if h else None
    return int(h)


def option_entry_net(legs: Iterable[Mapping[str, Any]]) -> float:
    """+ debit / - credit per share from leg mids (quantity per structure: +1 long / -1 short)."""
    return float(sum(int(l["quantity"]) * float(l["mid"]) for l in legs))


def from_slate_entry(entry: Any, as_of: date, units: int, regime: str = "", status: str = "recommended", quant_units: int | None = None) -> RecRecord:
    """A slate entry (``SlateEntry`` or its dict) plus the risk layer's units -> a ledger record.

    ``quant_units`` is the size at quant conviction. If not given it is approximated as ``units / multiplier``
    (sizing is linear in conviction below the caps), flagged in the payload."""
    t = dict(_g(entry, "trade") or {})
    kind = _g(entry, "kind")
    m = float(_g(entry, "analyst_multiplier", 1.0) or 1.0)
    payload: dict[str, Any] = {"flags": list(_g(entry, "flags", []) or [])}
    if quant_units is None:
        quant_units = int(units if m >= 1.0 or m <= 0 else math.floor(units / m))
        if 0 < m < 1.0:
            payload["quant_units_approx"] = True
    common = dict(recommendation_id=_g(entry, "recommendation_id"), as_of=as_of, symbol=_g(entry, "symbol"), kind=kind, sleeve=_g(entry, "sleeve"),
                  strategy=_g(entry, "strategy"), direction=int(_g(entry, "direction", 0) or 0), status=status,
                  conviction=float(_g(entry, "conviction", math.nan)), quant_conviction=float(_g(entry, "quant_conviction", math.nan)),
                  analyst_status=str(_g(entry, "analyst_status", "not_reviewed")), analyst_multiplier=m, sized_quantity=int(units),
                  quant_sized_quantity=int(quant_units), regime=regime, payload=payload)
    if kind == "equity":
        return RecRecord(**common, structure="equity_long" if t.get("direction", "long") == "long" else "equity_short",
                         entry_price=float(t["entry"]), stop=float(t["stop"]), target=float(t["target"]), horizon_days=_horizon(t.get("horizon_days")))
    legs = []
    for l in t.get("legs", []):
        exp = l["expiration"]
        legs.append({**{k: l.get(k) for k in ("symbol", "right", "strike", "bid", "ask", "mid", "iv", "delta")},
                     "expiration": exp if isinstance(exp, date) else pd.Timestamp(exp).date(), "quantity": int(l["quantity"])})
    econ = t.get("economics") or {}
    if econ.get("max_loss") is not None:
        payload["max_loss"] = float(econ["max_loss"])          # $ per structure
    plan = t.get("exit_plan") or {}
    plan = dataclasses.asdict(plan) if dataclasses.is_dataclass(plan) else dict(plan)
    return RecRecord(**common, structure=t.get("structure", _g(entry, "strategy")), entry_price=option_entry_net(legs), legs=legs, exit_plan=plan)


def ingest_slate(store: TrackStore, slate: Any, decisions: Iterable[Any], regime: str = "", vetoed: Iterable[tuple[Any, int]] = ()) -> int:
    """Record a slate's entries with their risk sizing, plus (candidate, quant_units) pairs the analyst vetoed."""
    as_of = pd.Timestamp(_g(slate, "as_of")).date()
    units = {_g(d, "recommendation_id"): int(_g(d, "units", 0) or 0) for d in decisions}
    rows = [from_slate_entry(e, as_of, units.get(_g(e, "recommendation_id"), 0), regime).to_row() for e in _g(slate, "entries")]
    rows += [from_slate_entry(e, as_of, 0, regime, status="vetoed", quant_units=q).to_row() for e, q in vetoed]
    return store.upsert_recommendations(rows)


def load_history(store: TrackStore, since: date | None = None) -> list[RecRecord]:
    df = store.frame("SELECT * FROM rec_ledger" + (" WHERE as_of >= ?" if since else "") + " ORDER BY as_of, recommendation_id", [since] if since else [])
    return [RecRecord.from_row(r) for r in df.to_dict("records")]
