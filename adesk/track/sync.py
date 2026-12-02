"""Read-only broker sync: positions, balances and filled-order history -> DuckDB, plus reconciliation.

Every broker call here goes through :class:`adesk.data.tradestation.TradeStationClient`, whose only request
primitive is ``GET`` against ``/v3/marketdata/`` and ``/v3/brokerage/accounts``. Nothing in this module can
place, modify or cancel an order, and :func:`verify_read_only` refuses to run against a token that carries a
trade-capable scope.

The broker's ``historicalorders`` endpoint reaches back only ~90 days. ``sync_fills`` persists every fill it
sees, and warns if the gap since the last fills sync means some fills can no longer be retrieved.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

from adesk.auth.tradestation_oauth import assert_read_only_scopes
from adesk.data.tradestation import HISTORICAL_ORDERS_MAX_DAYS
from adesk.logging_setup import get_logger
from adesk.track.osi import OSIParseError, parse_osi
from adesk.track.positions import (
    CRITICAL,
    AccountSnapshot,
    EquityHolding,
    OptionStructure,
    _f,
    parse_positions,
    reassemble,
)
from adesk.track.store import TrackStore

log = get_logger(__name__)

#: warn when the last fills sync is this close to falling out of the broker's window
FILLS_SYNC_WARN_DAYS = 60


def mask(account: str) -> str:
    return f"{account[:3]}***" if account else "?"


def verify_read_only(client: Any) -> list[str]:
    """Refuse to sync with a token that has a trade-capable scope (re-checks what the token manager already enforced)."""
    tm = getattr(client, "token_manager", None)
    tok = getattr(tm, "current", None) if tm is not None else None
    scope = getattr(tok, "scope", None) if tok is not None else None
    if scope:
        return assert_read_only_scopes(scope)
    return []                    # token not fetched yet: the token manager asserts scopes on its first refresh


def resolve_account(client: Any, account_id: str | None) -> str:
    if account_id:
        return account_id
    accts = client.get_accounts()
    if accts.empty:
        raise RuntimeError("no brokerage accounts returned")
    return str(accts.iloc[0]["AccountID"])


# --------------------------------------------------------------------------- positions
@dataclass
class PositionChange:
    event: str                  # new | closed | size_change | manual
    key: str
    symbol: str
    structure: str
    prev_qty: int
    new_qty: int
    recommendation_id: str | None = None
    detail: str = ""


@dataclass
class SyncResult:
    snapshot: AccountSnapshot
    snapshot_id: str
    changes: list[PositionChange] = field(default_factory=list)

    @property
    def alerts(self) -> list[dict[str, str]]:
        return self.snapshot.alerts()


def _holding_rows(snap: AccountSnapshot, sid: str) -> list[dict[str, Any]]:
    d = snap.as_of.date()
    rows = []
    for e in snap.equities:
        rows.append({"snapshot_id": sid, "ts": snap.as_of, "account": snap.account, "holding_key": e.key, "kind": "equity", "symbol": e.symbol,
                     "structure": "equity_long" if e.quantity > 0 else "equity_short", "quantity": e.quantity, "entry_price": e.avg_price,
                     "mark": e.last, "market_value": e.market_value, "unrealized_pnl": e.unrealized_pnl, "min_dte": None, "legs": [], "flags": []})
    for s in snap.structures:
        rows.append({"snapshot_id": sid, "ts": snap.as_of, "account": snap.account, "holding_key": s.key, "kind": "option", "symbol": s.underlying,
                     "structure": s.structure, "quantity": s.quantity, "entry_price": s.entry_net, "mark": s.mark_net, "market_value": s.market_value,
                     "unrealized_pnl": s.unrealized_pnl, "min_dte": s.min_dte(d),
                     "legs": [{"symbol": l.symbol, "right": l.right, "strike": l.strike, "expiration": l.expiration, "ratio": l.ratio,
                               "avg_price": l.avg_price, "mark": l.mark} for l in s.legs], "flags": s.flags})
    return rows


def reconcile(prev: pd.DataFrame, snap: AccountSnapshot, matcher: Callable[[Any], str | None] | None = None) -> list[PositionChange]:
    """Diff the new snapshot against the last persisted one: new / closed / size_change, plus manual (unmatched) new positions."""
    before = {r["holding_key"]: r for r in prev.to_dict("records")} if len(prev) else {}
    now = {h.key: h for h in snap.holdings}
    out: list[PositionChange] = []
    for k, h in now.items():
        name = getattr(h, "structure", "equity")
        if k not in before:
            rid = matcher(h) if matcher else None
            out.append(PositionChange("new", k, h.symbol, name, 0, h.quantity, rid))
            if matcher is not None and rid is None:
                out.append(PositionChange("manual", k, h.symbol, name, 0, h.quantity, None,
                                          "position appeared with no matching recommendation (manual trade)"))
        elif int(before[k]["quantity"]) != h.quantity:
            out.append(PositionChange("size_change", k, h.symbol, name, int(before[k]["quantity"]), h.quantity))
    for k, r in before.items():
        if k not in now:
            out.append(PositionChange("closed", k, r["symbol"], r["structure"], int(r["quantity"]), 0))
    return out


def sync_positions(client: Any, store: TrackStore, account_id: str | None = None, now: datetime | None = None,
                   matcher: Callable[[Any], str | None] | None = None) -> SyncResult:
    """Fetch balances + positions (GET only), reassemble option structures, persist, reconcile, log every change."""
    verify_read_only(client)
    acct = resolve_account(client, account_id)
    now = now or datetime.now(timezone.utc)
    bal = client.get_balances(acct)
    pos = client.get_positions(acct)
    equities, legs, bad = parse_positions(pos)
    cash = _f(bal.get("CashBalance"))
    structures = reassemble(legs, equities, cash)
    snap = AccountSnapshot(now, acct, _f(bal.get("Equity")), _f(bal.get("BuyingPower")), cash, equities, structures, legs, bad)
    sid = uuid.uuid4().hex
    prev = store.last_snapshot(acct)
    changes = reconcile(prev, snap, matcher)
    store.insert("balances", [{"snapshot_id": sid, "ts": now, "account": acct, "equity": snap.equity, "buying_power": snap.buying_power,
                               "cash": cash, "raw": {k: v for k, v in bal.items() if not isinstance(v, (list, dict))}}])
    store.insert("position_snapshots", _holding_rows(snap, sid))
    store.insert("position_events", [{"ts": now, "snapshot_id": sid, "event": c.event, "holding_key": c.key, "symbol": c.symbol, "structure": c.structure,
                                      "prev_qty": c.prev_qty, "new_qty": c.new_qty, "recommendation_id": c.recommendation_id, "detail": c.detail} for c in changes])
    store.log_run(sid, "positions", mask(acct), {"equities": len(equities), "structures": len(structures), "legs": len(legs), "unparsed": len(bad),
                                                 "changes": len(changes), "unpaired_short": len(snap.unpaired)})
    for c in changes:
        log.info("position change", extra={"ctx": {"event": c.event, "symbol": c.symbol, "structure": c.structure, "prev": c.prev_qty, "new": c.new_qty,
                                                   "recommendation_id": c.recommendation_id}})
    for a in snap.alerts():
        if a["severity"] == CRITICAL:
            log.critical(a["message"], extra={"ctx": {"code": a["code"], "position": a["position"]}})
    if bad:
        log.warning("unparseable position rows", extra={"ctx": {"symbols": [r.get("Symbol") for r in bad]}})
    return SyncResult(snap, sid, changes)


# --------------------------------------------------------------------------- fills
FILLED_STATUSES = {"FLL", "FPR"}          # filled, partially filled
_SIDE = {"buy": 1, "buytoopen": 1, "buytoclose": 1, "buytocover": 1, "sell": -1, "sellshort": -1, "selltoopen": -1, "selltoclose": -1}


def parse_fills(orders: pd.DataFrame | list[dict[str, Any]], account: str, seen_at: datetime | None = None) -> list[dict[str, Any]]:
    """Filled historical orders -> one row per executed leg (price, time, quantity, side, open/close, commission share)."""
    rows = orders.to_dict("records") if isinstance(orders, pd.DataFrame) else list(orders)
    seen_at = seen_at or datetime.now(timezone.utc)
    out = []
    for o in rows:
        status = str(o.get("Status", "")).upper()
        if status not in FILLED_STATUSES:
            continue
        legs = [l for l in (o.get("Legs") or []) if _f(l.get("ExecQuantity"), 0) > 0]
        if not legs:
            continue
        when = pd.Timestamp(o.get("ClosedDateTime") or o.get("OpenedDateTime"))
        when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
        total_q = sum(_f(l.get("ExecQuantity"), 0) for l in legs)
        comm = _f(o.get("CommissionFee"), 0.0)
        for i, l in enumerate(legs):
            sym = str(l.get("Symbol", "")).strip()
            q = int(round(_f(l.get("ExecQuantity"), 0)))
            try:
                osym = parse_osi(sym)
                und, at, right, strike, exp, key = osym.underlying, "option", osym.right, osym.strike, osym.expiration, osym.ts
            except OSIParseError:
                und, at, right, strike, exp, key = sym.upper(), "equity", None, None, None, sym.upper()
            side = _SIDE.get(str(l.get("BuyOrSell", "")).replace(" ", "").lower(), 0)
            if side == 0:
                continue
            price = _f(l.get("ExecutionPrice"))
            if not math.isfinite(price):
                price = _f(o.get("FilledPrice"))
            out.append({"order_id": str(o.get("OrderID")), "leg_index": i, "account": account, "filled_at": when.to_pydatetime(), "symbol": key,
                        "underlying": und, "asset_type": at, "opt_right": right, "strike": strike, "expiration": exp, "side": side,
                        "open_close": str(l.get("OpenOrClose", "")).lower() or None, "quantity": q, "price": price,
                        "commission": comm * q / total_q if total_q else 0.0, "order_type": o.get("OrderType"), "status": status,
                        "order_net_price": _f(o.get("FilledPrice")), "first_seen_at": seen_at, "raw": json.dumps(l, default=str)})
    return out


@dataclass
class FillsResult:
    fetched: int
    new: int
    since: date
    window_floor: date
    gap_warning: str | None


def sync_fills(client: Any, store: TrackStore, since: date | None = None, account_id: str | None = None, today: date | None = None) -> FillsResult:
    """Pull filled orders since ``since`` (default: last sync minus a 3-day overlap, else the full broker window) and persist the new ones."""
    verify_read_only(client)
    acct = resolve_account(client, account_id)
    today = today or datetime.now(timezone.utc).date()
    floor = today - timedelta(days=HISTORICAL_ORDERS_MAX_DAYS)
    last = store.last_run("fills")
    if since is None:
        since = max(floor, (last.date() - timedelta(days=3)) if last else floor)
    gap = None
    if last is not None and last.date() < floor:
        gap = (f"last fills sync was {last.date()}, before the broker's ~{HISTORICAL_ORDERS_MAX_DAYS}-day window ({floor}): "
               f"fills between {last.date()} and {floor} can no longer be retrieved -- sync at least every {FILLS_SYNC_WARN_DAYS} days")
        log.error(gap)
    elif last is not None and (today - last.date()).days > FILLS_SYNC_WARN_DAYS:
        gap = f"last fills sync {last.date()} is {(today - last.date()).days} days ago; the broker forgets fills after ~{HISTORICAL_ORDERS_MAX_DAYS} days"
        log.warning(gap)
    orders = client.get_historical_orders(acct, since=since, today=today)
    rows = parse_fills(orders, acct)
    new = store.upsert_fills(rows)
    store.log_run(uuid.uuid4().hex, "fills", mask(acct), {"since": since, "fetched": len(rows), "new": new, "gap_warning": gap})
    log.info("fills synced", extra={"ctx": {"since": since, "fetched": len(rows), "new": new}})
    return FillsResult(len(rows), new, since, floor, gap)


def holdings_table(snap: AccountSnapshot) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(equity positions, option structures with legs) for printing."""
    d = snap.as_of.date()
    eq = pd.DataFrame([{"symbol": e.symbol, "quantity": e.quantity, "avg_price": e.avg_price, "last": e.last, "market_value": e.market_value,
                        "unrealized_pnl": e.unrealized_pnl} for e in snap.equities])
    st = pd.DataFrame([{"underlying": s.underlying, "structure": s.structure, "qty": s.quantity, "legs": s.describe(d).split("[")[1].split("]")[0],
                        "dte": s.min_dte(d), "entry_net": round(s.entry_net, 2), "mark_net": round(s.mark_net, 2), "value": round(s.market_value, 2),
                        "unrealized_pnl": round(s.unrealized_pnl, 2), "flags": ",".join(f["code"] for f in s.flags)} for s in snap.structures])
    return eq, st


__all__ = ["sync_positions", "sync_fills", "reconcile", "parse_fills", "verify_read_only", "SyncResult", "FillsResult", "PositionChange",
           "EquityHolding", "OptionStructure", "holdings_table"]
