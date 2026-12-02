"""Broker positions -> equity holdings + reassembled multi-leg option structures.

TradeStation reports every option leg as its own position. To manage risk the legs must be put back together:

1. verticals: a short leg paired with a long leg of the same underlying, expiration and right (nearest strike);
2. iron condors: a put credit vertical + a call credit vertical on the same expiration, short put < short call;
3. diagonals / calendars: a remaining short leg covered by a long leg of the same right expiring LATER;
4. covered calls: a remaining short call covered by >= 100 x contracts long shares;
5. cash-secured puts: a remaining short put whose assignment cash is covered by the cash balance (still warned);
6. anything short that is left is an UNPAIRED SHORT LEG -- naked risk the system exists to prevent. CRITICAL.
   A long leg that is left is a plain long option (info).

Quantities are split where they do not line up (short 3 / long 2 -> a 2-lot vertical + 1 unpaired short).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from adesk.track.osi import OSIParseError, parse_osi

OPTION_ASSET_TYPES = {"STOCKOPTION", "INDEXOPTION", "OPTION", "FUTUREOPTION"}
CRITICAL, WARNING, INFO = "critical", "warning", "info"


def _f(x: Any, default: float = math.nan) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


@dataclass
class BrokerLeg:
    """One option position line as the broker reports it. ``quantity`` is signed (+ long, - short) in contracts."""

    symbol: str
    underlying: str
    expiration: date
    right: str
    strike: float
    quantity: int
    avg_price: float            # per share
    mark: float                 # per share (mid when bid/ask are present, else last)
    market_value: float = math.nan
    unrealized_pnl: float = math.nan
    opened_at: datetime | None = None
    position_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def dte(self, as_of: date) -> int:
        return (self.expiration - as_of).days

    def describe(self) -> str:
        return f"{'+' if self.quantity > 0 else ''}{self.quantity} {self.underlying} {self.right[0].upper()}{self.strike:g} {self.expiration}"


@dataclass
class EquityHolding:
    symbol: str
    quantity: int               # signed shares
    avg_price: float
    last: float
    market_value: float
    unrealized_pnl: float
    opened_at: datetime | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    kind = "equity"

    @property
    def key(self) -> str:
        return f"EQ:{self.symbol}:{'long' if self.quantity > 0 else 'short'}"

    @property
    def direction(self) -> int:
        return 1 if self.quantity > 0 else -1


@dataclass
class StructureLeg:
    symbol: str
    right: str
    strike: float
    expiration: date
    ratio: int                  # signed contracts PER STRUCTURE (+1 long / -1 short for a 1:1 spread)
    avg_price: float
    mark: float


@dataclass
class OptionStructure:
    """A reassembled position: ``quantity`` structures, each made of ``legs`` (ratio per structure)."""

    underlying: str
    structure: str              # put_credit_spread | ... | iron_condor | diagonal | calendar | covered_call | cash_secured_put | long_call | unpaired_short_put ...
    shape: str                  # vertical | condor | diagonal | covered | single
    quantity: int
    legs: list[StructureLeg]
    flags: list[dict[str, str]] = field(default_factory=list)
    opened_at: datetime | None = None

    kind = "option"

    @property
    def key(self) -> str:
        sig = "|".join(sorted(f"{l.symbol}:{l.ratio:+d}" for l in self.legs))
        return f"OP:{self.underlying}:{self.structure}:" + hashlib.sha1(sig.encode()).hexdigest()[:10]

    @property
    def symbol(self) -> str:
        return self.underlying

    @property
    def expirations(self) -> list[date]:
        return sorted({l.expiration for l in self.legs})

    def min_dte(self, as_of: date) -> int:
        return min((l.expiration - as_of).days for l in self.legs)

    @property
    def entry_net(self) -> float:
        """Per share per structure: + debit paid, - credit received."""
        return sum(l.ratio * l.avg_price for l in self.legs)

    @property
    def mark_net(self) -> float:
        """Per share per structure: current long-minus-short value (what closing would bring in; - = costs to close)."""
        return sum(l.ratio * l.mark for l in self.legs)

    @property
    def market_value(self) -> float:
        return self.mark_net * 100 * self.quantity

    @property
    def unrealized_pnl(self) -> float:
        return (self.mark_net - self.entry_net) * 100 * self.quantity

    @property
    def credit(self) -> bool:
        return self.entry_net < 0

    @property
    def direction(self) -> int:
        from adesk.rank.normalize import OPTION_DIRECTION

        return OPTION_DIRECTION.get(self.structure, 0)

    @property
    def naked(self) -> bool:
        return self.structure.startswith("unpaired_short")

    def describe(self, as_of: date | None = None) -> str:
        legs = " / ".join(f"{'+' if l.ratio > 0 else ''}{l.ratio} {l.right[0].upper()}{l.strike:g} {l.expiration}" for l in self.legs)
        dte = f", {self.min_dte(as_of)} DTE" if as_of else ""
        return f"{self.quantity}x {self.underlying} {self.structure} [{legs}]{dte}"


@dataclass
class AccountSnapshot:
    as_of: datetime
    account: str
    equity: float
    buying_power: float
    cash: float
    equities: list[EquityHolding]
    structures: list[OptionStructure]
    legs: list[BrokerLeg]
    unparsed: list[dict[str, Any]] = field(default_factory=list)

    @property
    def holdings(self) -> list[EquityHolding | OptionStructure]:
        return [*self.equities, *self.structures]

    @property
    def unpaired(self) -> list[OptionStructure]:
        return [s for s in self.structures if s.naked]

    def alerts(self) -> list[dict[str, str]]:
        return [{**f, "position": s.describe(self.as_of.date())} for s in self.structures for f in s.flags]


# --------------------------------------------------------------------------- parsing
def _signed_qty(row: dict[str, Any]) -> int:
    q = _f(row.get("Quantity"), 0.0)
    ls = str(row.get("LongShort", "")).lower()
    if ls == "short":
        q = -abs(q)
    elif ls == "long":
        q = abs(q)
    return int(round(q))


def _mark(row: dict[str, Any]) -> float:
    bid, ask, last = _f(row.get("Bid")), _f(row.get("Ask")), _f(row.get("Last"))
    if math.isfinite(bid) and math.isfinite(ask) and ask >= bid > 0:
        return (bid + ask) / 2
    return last


def _ts(x: Any) -> datetime | None:
    if not x:
        return None
    try:
        return pd.Timestamp(x).to_pydatetime()
    except (ValueError, TypeError):
        return None


def parse_positions(positions: pd.DataFrame | list[dict[str, Any]]) -> tuple[list[EquityHolding], list[BrokerLeg], list[dict[str, Any]]]:
    """Broker position rows -> (equities, option legs, rows that could not be parsed)."""
    rows = positions.to_dict("records") if isinstance(positions, pd.DataFrame) else list(positions)
    eq, legs, bad = [], [], []
    for r in rows:
        sym = str(r.get("Symbol", "")).strip()
        qty = _signed_qty(r)
        if not sym or qty == 0:
            continue
        at = str(r.get("AssetType", "")).upper()
        if at in OPTION_ASSET_TYPES or (not at and " " in sym):
            try:
                o = parse_osi(sym)
            except OSIParseError:
                bad.append(r)
                continue
            legs.append(BrokerLeg(o.ts, o.underlying, o.expiration, o.right, o.strike, qty, _f(r.get("AveragePrice")), _mark(r),
                                  _f(r.get("MarketValue")), _f(r.get("UnrealizedProfitLoss")), _ts(r.get("Timestamp")), str(r.get("PositionID", "")), r))
        else:
            eq.append(EquityHolding(sym.upper(), qty, _f(r.get("AveragePrice")), _f(r.get("Last")), _f(r.get("MarketValue")),
                                    _f(r.get("UnrealizedProfitLoss")), _ts(r.get("Timestamp")), r))
    return eq, legs, bad


# --------------------------------------------------------------------------- reassembly
@dataclass
class _Rem:
    leg: BrokerLeg
    left: int                   # remaining signed quantity


def _sl(r: _Rem, ratio: int) -> StructureLeg:
    l = r.leg
    return StructureLeg(l.symbol, l.right, l.strike, l.expiration, ratio, l.avg_price, l.mark)


def _vertical_name(right: str, short_k: float, long_k: float) -> str:
    if right == "put":
        return "put_credit_spread" if short_k > long_k else "put_debit_spread"
    return "call_credit_spread" if short_k < long_k else "call_debit_spread"


def _opened(*rs: _Rem) -> datetime | None:
    ts = [r.leg.opened_at for r in rs if r.leg.opened_at]
    return min(ts) if ts else None


def reassemble(legs: list[BrokerLeg], equities: list[EquityHolding] = (), cash: float = math.nan) -> list[OptionStructure]:
    """Group option legs into structures. Every leg ends up in exactly one structure (possibly a flagged single)."""
    out: list[OptionStructure] = []
    shares = {e.symbol: e.quantity for e in equities}
    cash_left = cash
    for und in sorted({l.underlying for l in legs}):
        rem = [_Rem(l, l.quantity) for l in sorted((l for l in legs if l.underlying == und), key=lambda l: (l.expiration, l.right, l.strike))]
        verticals: list[tuple[str, _Rem, _Rem, int]] = []
        # 1. verticals (same expiration + right), nearest-strike pairing
        for s in rem:
            while s.left < 0:
                cands = [x for x in rem if x.left > 0 and x.leg.expiration == s.leg.expiration and x.leg.right == s.leg.right]
                if not cands:
                    break
                lg = min(cands, key=lambda x: (abs(x.leg.strike - s.leg.strike), x.leg.strike))
                q = min(-s.left, lg.left)
                s.left += q
                lg.left -= q
                verticals.append((_vertical_name(s.leg.right, s.leg.strike, lg.leg.strike), s, lg, q))
        # 2. iron condors from a put credit + call credit vertical on one expiration
        used = [0] * len(verticals)
        for i, (ni, si, li, qi) in enumerate(verticals):
            if ni != "put_credit_spread":
                continue
            for j, (nj, sj, lj, qj) in enumerate(verticals):
                avail_i, avail_j = qi - used[i], qj - used[j]
                if nj == "call_credit_spread" and avail_i > 0 and avail_j > 0 and sj.leg.expiration == si.leg.expiration and si.leg.strike < sj.leg.strike:
                    q = min(avail_i, avail_j)
                    used[i] += q
                    used[j] += q
                    out.append(OptionStructure(und, "iron_condor", "condor", q, [_sl(li, 1), _sl(si, -1), _sl(sj, -1), _sl(lj, 1)], opened_at=_opened(si, li, sj, lj)))
        for k, (n, s, lg, q) in enumerate(verticals):
            if q - used[k] > 0:
                legs_ = [_sl(lg, 1), _sl(s, -1)] if "debit" in n else [_sl(s, -1), _sl(lg, 1)]
                out.append(OptionStructure(und, n, "vertical", q - used[k], legs_, opened_at=_opened(s, lg)))
        # 3. diagonals / calendars: a short covered by a long of the same right expiring later
        for s in rem:
            while s.left < 0:
                cands = [x for x in rem if x.left > 0 and x.leg.right == s.leg.right and x.leg.expiration > s.leg.expiration]
                if not cands:
                    break
                lg = min(cands, key=lambda x: (abs(x.leg.strike - s.leg.strike), x.leg.expiration))
                q = min(-s.left, lg.left)
                s.left += q
                lg.left -= q
                st = OptionStructure(und, "calendar" if lg.leg.strike == s.leg.strike else "diagonal", "diagonal", q, [_sl(lg, 1), _sl(s, -1)], opened_at=_opened(s, lg))
                worse = (lg.leg.strike > s.leg.strike) if s.leg.right == "call" else (lg.leg.strike < s.leg.strike)
                if worse:
                    st.flags.append({"severity": WARNING, "code": "diagonal_strike_gap",
                                     "message": f"long strike {lg.leg.strike:g} is worse than short {s.leg.strike:g}: risk is NOT fully defined after the short expires"})
                st.flags.append({"severity": INFO, "code": "long_leg_outlives_short",
                                 "message": f"short leg expires {s.leg.expiration}; long leg {lg.leg.expiration}"})
                out.append(st)
        # 4/5/6. leftovers
        for r in rem:
            if r.left == 0:
                continue
            l = r.leg
            if r.left > 0:
                out.append(OptionStructure(und, f"long_{l.right}", "single", r.left, [_sl(r, 1)], [{"severity": INFO, "code": "unpaired_long_leg",
                           "message": f"long {l.right} not part of a spread (risk limited to premium paid)"}], l.opened_at))
                continue
            n = -r.left
            if l.right == "call" and shares.get(und, 0) >= 100 * n:
                shares[und] -= 100 * n
                out.append(OptionStructure(und, "covered_call", "covered", n, [_sl(r, -1)], [{"severity": WARNING, "code": "covered_call",
                           "message": f"short call covered by {100 * n} long shares (not a system structure; shares must stay held)"}], l.opened_at))
                continue
            need = l.strike * 100 * n
            if l.right == "put" and math.isfinite(cash_left) and cash_left >= need:
                cash_left -= need
                out.append(OptionStructure(und, "cash_secured_put", "single", n, [_sl(r, -1)], [{"severity": WARNING, "code": "cash_secured_short_put",
                           "message": f"short put with no long leg; ${need:,.0f} of cash must stay reserved for assignment"}], l.opened_at))
                continue
            out.append(OptionStructure(und, f"unpaired_short_{l.right}", "single", n, [_sl(r, -1)], [{"severity": CRITICAL, "code": "UNPAIRED_SHORT_LEG",
                       "message": (f"NAKED SHORT {l.right.upper()}: {n}x {und} {l.strike:g} {l.expiration} has no protective long leg"
                                   + (" and is not covered by shares" if l.right == "call" else " and is not covered by cash")
                                   + " -- undefined risk; the system never recommends this. Close or hedge it now.")}], l.opened_at))
    return out
