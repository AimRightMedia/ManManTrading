"""Three performance tracks, built from the same recommendation ledger, marked with the same prices.

* recommended -- every recommendation the system made, entered at the MODELED (mid) price on its date with the
  risk layer's size, managed by the same exit rules the live system uses (``evaluate_open_structure`` /
  ``manage_position``) at mid marks. Skipped recommendations stay in this track as SHADOW positions.
* actual      -- your real fills: real prices, real sizes, real commissions, real slippage, manual trades
  included. Built purely from the fills table (FIFO lots per instrument), never from the recommendations.
* quant_only  -- the recommended track with every analyst veto reversed and every conviction multiplier 1.0
  (the quant size). The gap between this and ``recommended`` is what the LLM layer is worth.

Same costs everywhere: commissions from the backtest's :class:`CostModel`; the actual track pays its real ones.
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Protocol

import numpy as np
import pandas as pd

from adesk.backtest import metrics as M
from adesk.backtest.costs import CostModel
from adesk.greeks.structure_math import Leg
from adesk.signals.levels import LevelRules, OpenPosition, manage_position
from adesk.structures import rules as R
from adesk.structures.engine import OpenStructure, evaluate_open_structure
from adesk.track.match import MatchConfig, match_position_to_recommendation
from adesk.track.positions import BrokerLeg, EquityHolding, reassemble
from adesk.track.recs import RecRecord

TRACKS = ("recommended", "actual", "quant_only")


class Marker(Protocol):
    """Price source for marking. ``ProviderMarker`` adapts any data provider (Polygon, the backtest simulator)."""

    def sessions(self, start: date, end: date) -> list[date]: ...
    def bars(self, symbol: str, start: date, end: date) -> pd.DataFrame: ...
    def chain(self, underlying: str, d: date, expirations: Sequence[date]) -> pd.DataFrame: ...


class ProviderMarker:
    def __init__(self, provider: Any, calendar_symbol: str = "SPY") -> None:
        self.p = provider
        self.cal = calendar_symbol
        self._bars: dict[str, pd.DataFrame] = {}
        self._chains: dict[tuple, pd.DataFrame] = {}

    def bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        b = self._bars.get(symbol)
        if b is None:
            try:
                b = self.p.bars(symbol, date(1990, 1, 1), date(2100, 1, 1))
            except Exception:                      # no history for this symbol: marks stay unknown instead of crashing
                b = pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex([], tz="America/New_York"))
            self._bars[symbol] = b
        return b[(b.index.date >= start) & (b.index.date <= end)]

    def sessions(self, start: date, end: date) -> list[date]:
        return [ts.date() for ts in self.bars(self.cal, start, end).index]

    def close(self, symbol: str, d: date) -> float:
        b = self.bars(symbol, d - timedelta(days=10), d)
        return float(b["close"].iloc[-1]) if len(b) else math.nan

    def chain(self, underlying: str, d: date, expirations: Sequence[date]) -> pd.DataFrame:
        parts = []
        for e in sorted(set(expirations)):
            if e < d:
                continue
            k = (underlying, e, d)
            if k not in self._chains:
                try:
                    self._chains[k] = self.p.chain(underlying, e, d)
                except Exception:
                    self._chains[k] = pd.DataFrame(columns=["right", "strike", "expiration", "bid", "ask", "mid"])
            parts.append(self._chains[k])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["right", "strike", "expiration", "bid", "ask", "mid"])

    def option_quote(self, underlying: str, right: str, strike: float, expiration: date, d: date) -> dict[str, float] | None:
        c = self.chain(underlying, d, [expiration])
        if c.empty:
            return None
        m = c[(c["right"] == right) & (np.isclose(c["strike"], strike)) & (pd.to_datetime(c["expiration"]).dt.date == expiration)]
        return None if m.empty else {k: float(m.iloc[0][k]) for k in ("bid", "ask", "mid")}


# --------------------------------------------------------------------------- one recommendation, simulated
@dataclass
class TrackTrade:
    trade_id: str
    recommendation_id: str | None
    symbol: str
    kind: str
    sleeve: str
    strategy: str
    structure: str
    regime: str
    conviction: float
    quant_conviction: float
    quantity: int
    entry_date: date
    entry_price: float            # equity: per share; option: net per share (+ debit / - credit)
    modeled_entry_price: float
    exit_date: date | None
    exit_price: float | None
    exit_reason: str
    pnl: float                    # $ after costs (realized; for open trades, marked)
    costs: float
    risk: float                   # $ at risk at entry (max loss / stop distance x size) -- for return-on-risk
    manual: bool = False
    shadow: bool = False
    slippage: float = 0.0         # $ realized slippage vs the reference mid (actual track)
    assumed_slippage: float = 0.0 # $ the backtest's fill model would have charged on the same fills
    marks: dict[date, float] = field(default_factory=dict, repr=False)   # date -> unrealized P&L $ (gross of exit costs)

    @property
    def open(self) -> bool:
        return self.exit_date is None

    def row(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("marks")
        return d


def _plan(d: dict[str, Any]) -> R.ExitPlan:
    names = {f.name for f in dataclasses.fields(R.ExitPlan)}
    return R.ExitPlan(**{k: v for k, v in d.items() if k in names})


def _option_costs(rec: RecRecord, units: int, costs: CostModel, sides: int) -> float:
    return costs.option_per_contract * sum(abs(int(l["quantity"])) for l in rec.legs) * units * sides


def _equity_costs(shares: int, costs: CostModel, sides: int) -> float:
    return max(costs.equity_min_per_order, costs.equity_per_share * abs(shares)) * sides


def _intrinsic(right: str, strike: float, spot: float) -> float:
    return max(spot - strike, 0.0) if right == "call" else max(strike - spot, 0.0)


def simulate_recommendation(rec: RecRecord, units: int, marker: Marker, end: date, costs: CostModel = CostModel(),
                            entry_date: date | None = None, entry_price: float | None = None) -> TrackTrade | None:
    """Enter ``units`` at the modeled price on the recommendation date; manage with the live exit rules at mid marks."""
    if units <= 0:
        return None
    d0 = entry_date or rec.as_of
    sessions = [d for d in marker.sessions(d0, end) if d > d0]
    base = dict(trade_id=f"{rec.recommendation_id}", recommendation_id=rec.recommendation_id, symbol=rec.symbol, kind=rec.kind, sleeve=rec.sleeve,
                strategy=rec.strategy, structure=rec.structure, regime=rec.regime, conviction=rec.conviction, quant_conviction=rec.quant_conviction,
                quantity=units, entry_date=d0, modeled_entry_price=rec.entry_price)
    if rec.kind == "equity":
        e = rec.entry_price if entry_price is None else entry_price
        sign = 1 if rec.direction >= 0 else -1
        pos = OpenPosition(rec.symbol, "long" if sign > 0 else "short", e, rec.stop, rec.stop, rec.target, d0, rec.recommendation_id)
        rules = LevelRules(max_holding_days=int(rec.horizon_days or LevelRules.max_holding_days))
        bars = marker.bars(rec.symbol, d0 - timedelta(days=120), end)
        cost = _equity_costs(units, costs, 1)
        marks: dict[date, float] = {}
        risk = abs(e - rec.stop) * units
        for d in sessions:
            b = bars[bars.index.date <= d]
            close = float(b["close"].iloc[-1])
            marks[d] = sign * (close - e) * units
            m = manage_position(pos, b, d, rules)
            if m.action == "exit":
                cost += _equity_costs(units, costs, 1)
                return TrackTrade(**base, entry_price=e, exit_date=d, exit_price=close, exit_reason=m.reason.split(":")[0][:60],
                                  pnl=sign * (close - e) * units - cost, costs=cost, risk=risk, marks=marks)
            if m.action == "raise_stop":
                pos = dataclasses.replace(pos, stop=m.stop)
        return TrackTrade(**base, entry_price=e, exit_date=None, exit_price=None, exit_reason="open", pnl=(marks[sessions[-1]] if sessions else 0.0) - cost,
                          costs=cost, risk=risk, marks=marks)
    # options
    e = rec.entry_price if entry_price is None else entry_price
    legs = [Leg(l["right"], float(l["strike"]), int(l["quantity"]), abs(float(l["mid"])), l["expiration"], symbol=l.get("symbol")) for l in rec.legs]
    os_ = OpenStructure(rec.recommendation_id, rec.symbol, rec.structure, rec.sleeve, legs, d0, _plan(rec.exit_plan), rec.regime)
    exps = sorted({l.expiration for l in legs})
    cost = _option_costs(rec, units, costs, 1)
    width_risk = rec.payload.get("max_loss")
    risk = float(width_risk) * units if width_risk else (abs(e) * 100 * units if e > 0 else _credit_risk(rec) * units)
    marks = {}
    last_value = e
    for d in sessions:
        if d > exps[0]:
            # never closed on a quote (missing chains): settle at intrinsic on the first expiration (a later long
            # leg is valued at intrinsic too -- conservative)
            spot = marker.bars(rec.symbol, d - timedelta(days=10), exps[0])["close"].iloc[-1]
            value = sum(l.quantity * _intrinsic(l.right, l.strike, float(spot)) for l in legs)
            cost += _option_costs(rec, units, costs, 1)
            pnl = (value - e) * 100 * units
            marks[d] = pnl
            return TrackTrade(**base, entry_price=e, exit_date=d, exit_price=value, exit_reason="expired (no quote to close)", pnl=pnl - cost, costs=cost,
                              risk=risk, marks=marks)
        chain = marker.chain(rec.symbol, d, exps)
        m = evaluate_open_structure(os_, chain, d)
        if m.action == "review":                     # no quote today: carry the last mark
            marks[d] = (last_value - e) * 100 * units
            continue
        value = -m.mark if os_.exit_plan.kind == "credit" else m.mark
        last_value = value
        marks[d] = (value - e) * 100 * units
        if m.action != "hold":
            cost += _option_costs(rec, units, costs, 1)
            return TrackTrade(**base, entry_price=e, exit_date=d, exit_price=value, exit_reason=m.action, pnl=marks[d] - cost, costs=cost,
                              risk=risk, marks=marks)
    return TrackTrade(**base, entry_price=e, exit_date=None, exit_price=None, exit_reason="open",
                      pnl=(marks[sessions[-1]] if sessions and marks else 0.0) - cost, costs=cost, risk=risk, marks=marks)


def _credit_risk(rec: RecRecord) -> float:
    """Max loss per structure for a credit spread/condor: (widest wing - credit) x 100."""
    by_right: dict[str, list[float]] = defaultdict(list)
    for l in rec.legs:
        by_right[l["right"]].append(float(l["strike"]))
    width = max((max(v) - min(v) for v in by_right.values() if len(v) > 1), default=0.0)
    return max(width + rec.entry_price, 0.0) * 100     # entry_price is negative (credit)


def recommended_track(history: Iterable[RecRecord], marker: Marker, end: date, costs: CostModel = CostModel(),
                      status: dict[str, str] | None = None, quant_only: bool = False) -> list[TrackTrade]:
    """Simulate every recommendation (``quant_only``: vetoes reversed, quant size)."""
    out = []
    status = status or {}
    for r in history:
        if r.as_of > end:
            continue
        if quant_only:
            units = r.quant_sized_quantity if r.status in ("recommended", "vetoed") else 0
        else:
            units = r.sized_quantity if r.status == "recommended" else 0
        t = simulate_recommendation(r, units, marker, end, costs)
        if t is None:
            continue
        t.shadow = (not quant_only) and status.get(r.recommendation_id) == "skipped"
        out.append(t)
    return out


# --------------------------------------------------------------------------- actual track from fills
@dataclass
class _Lot:
    group: str
    symbol: str
    underlying: str
    kind: str
    right: str | None
    strike: float | None
    expiration: date | None
    qty: int                      # signed open quantity remaining
    orig_qty: int
    price: float
    opened: date
    closes: list[tuple[date, int, float]] = field(default_factory=list)   # (date, signed qty closed, price)

    @property
    def mult(self) -> int:
        return 100 if self.kind == "option" else 1


def _ref_mid(marker: Any, lot_like: Any, d: date) -> float | None:
    if lot_like.kind == "option":
        q = marker.option_quote(lot_like.underlying, lot_like.right, lot_like.strike, lot_like.expiration, d) if hasattr(marker, "option_quote") else None
        return None if q is None or not math.isfinite(q["mid"]) else q["mid"]
    c = marker.close(lot_like.symbol, d) if hasattr(marker, "close") else math.nan
    return c if math.isfinite(c) else None


def _assumed_slip(marker: Any, lot_like: Any, d: date, qty: int, price: float, costs: CostModel) -> float:
    if lot_like.kind == "option":
        q = marker.option_quote(lot_like.underlying, lot_like.right, lot_like.strike, lot_like.expiration, d) if hasattr(marker, "option_quote") else None
        if q is None or not math.isfinite(q["mid"]) or q["mid"] <= 0:
            return 0.0
        half = (q["ask"] - q["bid"]) / 2
        frac = costs.wide_spread_fraction if (q["ask"] - q["bid"]) / q["mid"] * 100 > costs.wide_spread_pct else costs.option_spread_fraction
        return frac * half * abs(qty) * 100
    return costs.equity_slippage_bps / 1e4 * price * abs(qty)


def actual_track(fills: pd.DataFrame, history: Sequence[RecRecord], marker: Any, end: date, costs: CostModel = CostModel(),
                 cfg: MatchConfig = MatchConfig()) -> list[TrackTrade]:
    """Real trades from the fills table: opening orders form trades; closing fills consume FIFO lots per instrument."""
    if fills is None or fills.empty:
        return []
    f = fills.copy()
    f["d"] = pd.to_datetime(f["filled_at"], utc=True).dt.tz_convert("America/New_York").dt.date
    f = f[f["d"] <= end].sort_values(["filled_at", "order_id", "leg_index"])
    lots: dict[str, list[_Lot]] = defaultdict(list)
    groups: dict[str, list[_Lot]] = defaultdict(list)
    gcost: dict[str, float] = defaultdict(float)
    gslip: dict[str, float] = defaultdict(float)
    gassumed: dict[str, float] = defaultdict(float)
    for r in f.itertuples():
        q = int(r.side) * int(r.quantity)
        exp = None if r.expiration is None or pd.isna(r.expiration) else pd.Timestamp(r.expiration).date()
        like = _Lot("", r.symbol, r.underlying, r.asset_type, r.opt_right, None if pd.isna(r.strike) else float(r.strike), exp, q, q, float(r.price), r.d)
        oc = (r.open_close or "").lower() if isinstance(r.open_close, str) else ""
        # an explicit opening fill always starts a new lot; closing (or unlabeled) fills consume opposite lots FIFO
        open_lots = [] if oc == "open" else [l for l in lots[r.symbol] if l.qty != 0 and np.sign(l.qty) != np.sign(q)]
        remaining = q
        touched = None
        for l in open_lots:                               # closing fill: FIFO against opposite-signed lots
            if remaining == 0:
                break
            c = -int(np.sign(l.qty)) * min(abs(l.qty), abs(remaining))
            l.closes.append((r.d, -c, float(r.price)))     # store the lot-signed closed quantity
            l.qty += c
            remaining -= c
            touched = l.group
        if remaining:
            g = str(r.order_id)
            lot = dataclasses.replace(like, group=g, qty=remaining, orig_qty=remaining)
            lots[r.symbol].append(lot)
            groups[g].append(lot)
            touched = g
        ref = _ref_mid(marker, like, r.d)
        if touched is not None:
            gcost[touched] += float(r.commission or 0.0)
            if ref is not None:
                gslip[touched] += int(r.side) * (float(r.price) - ref) * abs(q) * like.mult
            gassumed[touched] += _assumed_slip(marker, like, r.d, q, float(r.price), costs)
    sessions = marker.sessions(min(f["d"]), end)
    out = []
    used: set[str] = set()                        # one recommendation -> at most one real trade
    for g, gl in groups.items():
        # expirations with nothing closing them settle at intrinsic
        for l in gl:
            if l.kind == "option" and l.qty != 0 and l.expiration is not None and l.expiration <= end:
                b = marker.bars(l.underlying, l.expiration - timedelta(days=10), l.expiration)
                if len(b):
                    l.closes.append((l.expiration, l.qty, _intrinsic(l.right, l.strike, float(b["close"].iloc[-1]))))
                    l.qty = 0
        opened = min(l.opened for l in gl)
        realized_by_day: dict[date, float] = defaultdict(float)
        for l in gl:
            for d, cq, px in l.closes:
                realized_by_day[d] += (px - l.price) * cq * l.mult
        closed = all(l.qty == 0 for l in gl)
        exit_d = max((d for l in gl for d, _, _ in l.closes), default=None) if closed else None
        marks: dict[date, float] = {}
        for d in sessions:
            if d < opened or (exit_d is not None and d > exit_d):
                continue
            unreal = 0.0
            for l in gl:
                rem = l.orig_qty - sum(cq for cd, cq, _ in l.closes if cd <= d)
                if rem:
                    ref = _ref_mid(marker, l, d)
                    unreal += 0.0 if ref is None else (ref - l.price) * rem * l.mult
            marks[d] = unreal + sum(v for dd, v in realized_by_day.items() if dd <= d)
        pnl_gross = sum(realized_by_day.values()) + (0.0 if closed else (list(marks.values())[-1] - sum(realized_by_day.values()) if marks else 0.0))
        holding, structure, entry, qty = _group_holding(gl)
        rec = match_position_to_recommendation(holding, history, cfg, opened=opened, exclude=used) if holding is not None else None
        if rec is not None:
            used.add(rec.recommendation_id)
        r = next((x for x in history if rec and x.recommendation_id == rec.recommendation_id), None)
        risk = _actual_risk(gl, r, qty)
        out.append(TrackTrade(
            trade_id=g, recommendation_id=r.recommendation_id if r else None, symbol=gl[0].underlying, kind=gl[0].kind,
            sleeve=r.sleeve if r else "manual", strategy=r.strategy if r else "manual", structure=structure, regime=r.regime if r else _regime_hint(history, opened),
            conviction=r.conviction if r else math.nan, quant_conviction=r.quant_conviction if r else math.nan, quantity=qty, entry_date=opened,
            entry_price=entry, modeled_entry_price=r.entry_price if r else math.nan, exit_date=exit_d,
            exit_price=None, exit_reason="closed" if closed else "open", pnl=pnl_gross - gcost[g], costs=gcost[g], risk=risk,
            manual=r is None, slippage=gslip[g], assumed_slippage=gassumed[g], marks=marks))
    return out


def _regime_hint(history: Sequence[RecRecord], d: date) -> str:
    prior = [r for r in history if r.as_of <= d and r.regime]
    return max(prior, key=lambda r: r.as_of).regime if prior else "unknown"


def _group_holding(gl: list[_Lot]) -> tuple[Any, str, float, int]:
    first = gl[0]
    if first.kind != "option":
        q = sum(l.orig_qty for l in gl)
        px = sum(l.price * l.orig_qty for l in gl) / q if q else first.price
        return EquityHolding(first.underlying, q, px, px, math.nan, math.nan), "equity_long" if q > 0 else "equity_short", px, abs(q)
    bl = [BrokerLeg(l.symbol, l.underlying, l.expiration, l.right, l.strike, l.orig_qty, l.price, l.price) for l in gl]
    st = reassemble(bl)
    s = max(st, key=lambda x: (not x.naked, len(x.legs) * x.quantity))
    if len(st) > 1:
        s.flags.append({"severity": "info", "code": "mixed_order", "message": f"order contained {len(st)} structures"})
    return s, s.structure, s.entry_net, s.quantity


def _actual_risk(gl: list[_Lot], r: RecRecord | None, qty: int) -> float:
    if gl[0].kind != "option":
        q = abs(sum(l.orig_qty for l in gl))
        px = gl[0].price
        return abs(px - r.stop) * q if r is not None and math.isfinite(r.stop) else 0.10 * px * q
    net = sum(l.orig_qty * l.price for l in gl) / max(qty, 1)
    if net > 0:
        return net * 100 * qty
    strikes = defaultdict(list)
    for l in gl:
        strikes[l.right].append(l.strike)
    width = max((max(v) - min(v) for v in strikes.values() if len(v) > 1), default=max(l.strike for l in gl))
    return max(width + net, 0.0) * 100 * qty


# --------------------------------------------------------------------------- curves + metrics
def equity_curve(trades: Sequence[TrackTrade], sessions: Sequence[date], start_equity: float) -> pd.DataFrame:
    """Daily equity = start + realized (net of costs, on exit) + open marks (net of entry costs)."""
    rows = []
    for d in sessions:
        realized = sum(t.pnl for t in trades if t.exit_date is not None and t.exit_date <= d)
        unreal, n_eq, n_op = 0.0, 0, 0
        for t in trades:
            if t.entry_date <= d and (t.exit_date is None or d < t.exit_date):
                prior = [v for k, v in t.marks.items() if k <= d]
                entry_cost = t.costs if t.exit_date is None else t.costs / 2
                unreal += (prior[-1] if prior else 0.0) - entry_cost
                n_eq += t.kind == "equity"
                n_op += t.kind == "option"
        rows.append({"d": d, "equity": start_equity + realized + unreal, "realized": realized, "unrealized": unreal,
                     "open_positions": n_eq + n_op, "n_equity": n_eq, "n_options": n_op})
    return pd.DataFrame(rows).set_index("d")


def trades_frame(trades: Sequence[TrackTrade]) -> pd.DataFrame:
    return pd.DataFrame([t.row() for t in trades]) if trades else pd.DataFrame(columns=[f.name for f in dataclasses.fields(TrackTrade) if f.name != "marks"])


@dataclass
class TrackSet:
    curves: dict[str, pd.DataFrame]
    trades: dict[str, list[TrackTrade]]
    start_equity: float

    def metrics(self) -> pd.DataFrame:
        rows = {}
        for k, c in self.curves.items():
            closed = trades_frame([t for t in self.trades[k] if not t.open])
            p = M.performance(c, closed, self.start_equity) if len(c) else {}
            p["open_trades"] = sum(t.open for t in self.trades[k])
            rows[k] = p
        cols = ["total_return", "cagr", "sharpe", "sortino", "max_drawdown", "trades", "open_trades", "win_rate", "avg_win", "avg_loss", "profit_factor",
                "exposure", "costs"]
        return pd.DataFrame(rows).T[cols]


def build_tracks(history: Sequence[RecRecord], fills: pd.DataFrame, marker: Any, start: date, end: date, start_equity: float,
                 costs: CostModel = CostModel(), status: dict[str, str] | None = None, cfg: MatchConfig = MatchConfig(),
                 store: Any | None = None) -> TrackSet:
    sessions = marker.sessions(start, end)
    actual = actual_track(fills, history, marker, end, costs, cfg)
    if status is None:
        status = rec_status_from_trades(history, actual, end, cfg)
    trades = {
        "recommended": recommended_track(history, marker, end, costs, status),
        "actual": actual,
        "quant_only": recommended_track(history, marker, end, costs, status, quant_only=True),
    }
    curves = {k: equity_curve(v, sessions, start_equity) for k, v in trades.items()}
    ts = TrackSet(curves, trades, start_equity)
    if store is not None:
        for k in TRACKS:
            store.replace_track(k, curves[k], trades_frame(trades[k]))
    return ts


def rec_status_from_trades(history: Sequence[RecRecord], actual: Sequence[TrackTrade], as_of: date, cfg: MatchConfig = MatchConfig()) -> dict[str, str]:
    """taken (some real trade matched it) | skipped (never acted on within the act window: shadow-tracked) | pending | vetoed."""
    taken = {t.recommendation_id for t in actual if t.recommendation_id}
    out = {}
    for r in history:
        if r.status != "recommended":
            out[r.recommendation_id] = r.status
        elif r.recommendation_id in taken:
            out[r.recommendation_id] = "taken"
        else:
            out[r.recommendation_id] = "skipped" if (as_of - r.as_of).days > cfg.act_window_days else "pending"
    return out


def plot_tracks(ts: TrackSet, path: Any, title: str = "Three tracks") -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    style = {"recommended": ("#1f77b4", "-"), "actual": ("#d62728", "-"), "quant_only": ("#7f7f7f", "--")}
    for k, c in ts.curves.items():
        ax.plot(pd.to_datetime(c.index), c["equity"], label=k.replace("_", "-"), color=style[k][0], linestyle=style[k][1], linewidth=1.6)
    ax.axhline(ts.start_equity, color="black", linewidth=0.6)
    ax.set_title(title)
    ax.set_ylabel("equity ($)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
