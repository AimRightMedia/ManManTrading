"""Synthetic recommendation history + a simulated human who executes it imperfectly, emitting TradeStation-shaped
filled orders. Offline only; used when live history is too thin (checkpoint 3) and by the tests.

The human: takes ~75% of recommendations, 0-2 sessions late, sometimes at a different size or one strike away,
fills options at 40% of the half-spread (the backtest assumes 25%), equities at 8 bps (backtest: 5), exits on the
same management rules 0-1 sessions late, and adds a few manual trades of their own.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from adesk.structures.rules import credit_exit_plan
from adesk.track.recs import RecRecord, from_slate_entry, option_entry_net
from adesk.track.tracks import ProviderMarker, simulate_recommendation
from backtest_sim import BTMarket, BTProvider

OPT_SLIP, EQ_SLIP_BPS, COMM = 0.40, 8.0, 0.65


def _atr(b: pd.DataFrame, n: int = 14) -> float:
    pc = b["close"].shift()
    tr = pd.concat([b["high"] - b["low"], (b["high"] - pc).abs(), (b["low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def _leg(row: pd.Series, q: int) -> dict[str, Any]:
    return {"symbol": row["symbol"], "right": row["right"], "strike": float(row["strike"]), "expiration": row["expiration"],
            "bid": float(row["bid"]), "ask": float(row["ask"]), "mid": float(row["mid"]), "quantity": q}


def _put_spread(prov: BTProvider, sym: str, d: date, shift: int = 0) -> list[dict[str, Any]] | None:
    exps = [e for e in prov.expirations(sym, d, 60) if 30 <= (e - d).days <= 46]
    if not exps:
        return None
    exp = min(exps, key=lambda e: abs((e - d).days - 38))
    c = prov.chain(sym, exp, d)
    puts = c[(c["right"] == "put") & c["tradeable"]].sort_values("strike").reset_index(drop=True)
    if len(puts) < 6:
        return None
    spot = float(puts["underlying_price"].iloc[0])
    i = int((puts["strike"] - spot * 0.95).abs().idxmin()) + shift
    j = int((puts["strike"] - (puts["strike"].iloc[i] - spot * 0.03)).abs().idxmin())
    if not (0 <= j < i < len(puts)):
        return None
    return [_leg(puts.iloc[i], -1), _leg(puts.iloc[j], 1)]


def _requote(prov: BTProvider, sym: str, d: date, legs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    out = []
    for l in legs:
        c = prov.chain(sym, l["expiration"], d)
        m = c[(c["right"] == l["right"]) & np.isclose(c["strike"], l["strike"]) & c["tradeable"]]
        if m.empty:
            return None
        out.append(_leg(m.iloc[0], l["quantity"]))
    return out


@dataclasses.dataclass
class SynthHistory:
    market: BTMarket
    provider: BTProvider
    marker: ProviderMarker
    recs: list[RecRecord]
    orders: list[dict[str, Any]]
    behaviour: dict[str, dict[str, Any]]          # rec id -> what the human did (taken/delay/size/strike shift)
    start: date
    end: date
    equity: float


def synth_history(start: date = date(2024, 1, 2), end: date = date(2026, 11, 27), seed: int = 11, equity: float = 100_000.0,
                  rec_prob: float = 0.35, market: BTMarket | None = None) -> SynthHistory:
    rng = np.random.default_rng(seed)
    m = market or BTMarket(seed=7, n_per_kind=2)
    prov = BTProvider(m)
    mk = ProviderMarker(prov)
    sessions = mk.sessions(start, end)
    names = [s for s in m.symbols if s != "SPY"]
    regime = {ts.date(): v for ts, v in m.true_regime.items()}
    recs: list[RecRecord] = []
    n = 0
    for i, d in enumerate(sessions[:-25]):
        if rng.random() > rec_prob:
            continue
        sym = str(rng.choice(names))
        quant = float(rng.uniform(0.2, 1.0))
        veto = rng.random() < 0.15
        mult = 1.0 if rng.random() < 0.5 else float(rng.uniform(0.6, 1.0))
        conv = 0.0 if veto else quant * mult
        n += 1
        rid = f"R{n:04d}-{sym}-{d:%Y%m%d}"
        base = {"recommendation_id": rid, "symbol": sym, "conviction": conv, "quant_conviction": quant, "analyst_status": "vetoed" if veto else "pass",
                "analyst_multiplier": 0.0 if veto else mult, "flags": []}
        if rng.random() < 0.5:
            b = m.bars(sym)
            b = b[b.index.date <= d]
            close, atr = float(b["close"].iloc[-1]), _atr(b)
            stop, target = close - 2 * atr, close + 3 * atr
            size = lambda c: int(math.floor(equity * 0.01 * c / (close - stop)))
            entry = {**base, "kind": "equity", "sleeve": "equity", "strategy": str(rng.choice(["trend_pullback", "breakout", "mean_reversion"])), "direction": 1,
                     "trade": {"direction": "long", "entry": close, "stop": stop, "target": target, "horizon_days": 20}}
        else:
            legs = _put_spread(prov, sym, d)
            if legs is None:
                continue
            credit = -option_entry_net(legs)
            width = legs[0]["strike"] - legs[1]["strike"]
            if credit < 0.10 or credit >= width:
                continue
            max_loss = (width - credit) * 100
            size = lambda c, ml=max_loss: int(math.floor(equity * 0.02 * c / ml))
            entry = {**base, "kind": "option", "sleeve": "income", "strategy": "put_credit_spread", "direction": 1,
                     "trade": {"structure": "put_credit_spread", "legs": legs, "economics": {"kind": "credit", "max_loss": max_loss},
                               "exit_plan": dataclasses.asdict(credit_exit_plan(credit, width, 50, 1.0, 21))}}
        units = 0 if veto else size(conv)
        qunits = size(quant)
        if qunits <= 0:
            continue
        recs.append(from_slate_entry(entry, d, units, regime.get(d, "unknown"), status="vetoed" if veto else "recommended", quant_units=qunits))
    orders, behaviour = _human(rng, prov, mk, recs, sessions, end)
    orders += _manual(rng, m, sessions, names, len(orders))
    return SynthHistory(m, prov, mk, recs, orders, behaviour, start, end, equity)


def _order(oid: str, d: date, legs: list[tuple[str, str, str, int, float]], equity: bool) -> dict[str, Any]:
    comm = 1.0 if equity else COMM * sum(q for _, _, _, q, _ in legs)
    return {"OrderID": oid, "Status": "FLL", "ClosedDateTime": f"{d:%Y-%m-%d}T19:55:00Z", "OrderType": "Limit", "CommissionFee": f"{comm:.2f}",
            "FilledPrice": f"{legs[0][4]:.2f}",
            "Legs": [{"Symbol": s, "BuyOrSell": side, "OpenOrClose": oc, "ExecQuantity": str(q), "ExecutionPrice": f"{px:.4f}"} for s, side, oc, q, px in legs]}


def _fill(l: dict[str, Any], buy: bool) -> float:
    half = (l["ask"] - l["bid"]) / 2
    return l["mid"] + OPT_SLIP * half if buy else max(l["mid"] - OPT_SLIP * half, 0.01)


def _human(rng: np.random.Generator, prov: BTProvider, mk: ProviderMarker, recs: list[RecRecord], sessions: list[date], end: date):
    orders, beh = [], {}
    idx = {d: i for i, d in enumerate(sessions)}
    for r in recs:
        if r.status != "recommended" or r.sized_quantity <= 0:
            continue
        if rng.random() < 0.25:
            beh[r.recommendation_id] = {"taken": False}
            continue
        delay = int(rng.choice([0, 0, 0, 1, 2]))
        ratio = float(rng.choice([1, 1, 1, 0.5, 1.5]))
        qty = max(1, int(round(r.sized_quantity * ratio)))
        d_in = sessions[idx[r.as_of] + delay]
        shift = 0
        if r.kind == "option":
            if rng.random() < 0.15:
                shift = 1
                legs = _put_spread(prov, r.symbol, r.as_of, shift=1)
                legs = legs and [dict(l, expiration=r.legs[0]["expiration"]) for l in legs]
                legs = legs and _requote(prov, r.symbol, d_in, legs)
            else:
                legs = _requote(prov, r.symbol, d_in, r.legs)
            if not legs:
                beh[r.recommendation_id] = {"taken": False}
                continue
            rv = dataclasses.replace(r, as_of=d_in, legs=legs, entry_price=option_entry_net(legs))
        else:
            px = mk.close(r.symbol, d_in)
            rv = dataclasses.replace(r, as_of=d_in, entry_price=px, stop=px - (r.entry_price - r.stop), target=px + (r.target - r.entry_price))
        t = simulate_recommendation(rv, qty, mk, end)
        oid = f"O{len(orders) + 1:05d}"
        beh[r.recommendation_id] = {"taken": True, "delay": delay, "quantity": qty, "strike_shift": shift, "open_order": oid}
        if r.kind == "option":
            orders.append(_order(oid, d_in, [(l["symbol"], "BuyToOpen" if l["quantity"] > 0 else "SellToOpen", "Open", qty, _fill(l, l["quantity"] > 0))
                                             for l in legs], False))
        else:
            orders.append(_order(oid, d_in, [(r.symbol, "Buy", "Open", qty, rv.entry_price * (1 + EQ_SLIP_BPS / 1e4))], True))
        if t is None or t.exit_date is None:
            continue
        lag = int(rng.choice([0, 0, 1]))
        d_out = sessions[min(idx[t.exit_date] + lag, len(sessions) - 1)]
        if r.kind == "option":
            q = _requote(prov, r.symbol, d_out, legs)
            if q is None:
                continue                                       # left to expire
            orders.append(_order(f"O{len(orders) + 1:05d}", d_out, [(l["symbol"], "SellToClose" if l["quantity"] > 0 else "BuyToClose", "Close", qty,
                                                                     _fill(l, l["quantity"] < 0)) for l in q], False))
        else:
            orders.append(_order(f"O{len(orders) + 1:05d}", d_out, [(r.symbol, "Sell", "Close", qty, mk.close(r.symbol, d_out) * (1 - EQ_SLIP_BPS / 1e4))], True))
    return orders, beh


def _manual(rng: np.random.Generator, m: BTMarket, sessions: list[date], names: list[str], n0: int) -> list[dict[str, Any]]:
    out = []
    for k in range(5):
        i = int(rng.integers(20, len(sessions) - 40))
        sym = str(rng.choice(names))
        qty = int(rng.integers(20, 80))
        d_in, d_out = sessions[i], sessions[i + int(rng.integers(5, 25))]
        out.append(_order(f"M{n0 + 2 * k + 1:05d}", d_in, [(sym, "Buy", "Open", qty, m.close(sym, d_in) * 1.0008)], True))
        out.append(_order(f"M{n0 + 2 * k + 2:05d}", d_out, [(sym, "Sell", "Close", qty, m.close(sym, d_out) * 0.9992)], True))
    return out


__all__ = ["synth_history", "SynthHistory", "timedelta"]
