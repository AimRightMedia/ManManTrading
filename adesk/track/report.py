"""Plain-text renderings of the tracking layer's outputs (used by the CLI and the checkpoint script)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

from adesk.track.analysis import Expectations, attribution, conviction_deciles, degradation_report
from adesk.track.match import MatchReport
from adesk.track.monitor import PositionReview, all_alerts
from adesk.track.positions import AccountSnapshot
from adesk.track.sync import SyncResult, holdings_table
from adesk.track.tracks import TrackSet

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 70)


def snapshot_text(snap: AccountSnapshot) -> str:
    d = snap.as_of.date()
    eq, st = holdings_table(snap)
    L = [f"account {snap.account[:3]}***  as of {snap.as_of:%Y-%m-%d %H:%M} UTC",
         f"  equity ${snap.equity:,.2f}   buying power ${snap.buying_power:,.2f}   cash ${snap.cash:,.2f}", "",
         f"EQUITY POSITIONS ({len(snap.equities)})", eq.to_string(index=False) if len(eq) else "  none", "",
         f"OPTION STRUCTURES ({len(snap.structures)}, reassembled from {len(snap.legs)} legs)"]
    for s in snap.structures:
        L.append(f"  {s.quantity}x {s.underlying} {s.structure:<20} {s.min_dte(d):>3} DTE  entry {s.entry_net:+.2f}  mark {s.mark_net:+.2f}"
                 f"  value ${s.market_value:+,.2f}  P&L ${s.unrealized_pnl:+,.2f}")
        for l in s.legs:
            L.append(f"        {'+' if l.ratio > 0 else ''}{l.ratio} {l.symbol:<20} {l.right:<4} {l.strike:>8g}  exp {l.expiration} ({(l.expiration - d).days} DTE)"
                     f"  avg {l.avg_price:.2f}  mark {l.mark:.2f}")
    if snap.unparsed:
        L.append(f"  UNPARSED position rows: {[r.get('Symbol') for r in snap.unparsed]}")
    crit = [a for a in snap.alerts() if a["severity"] == "critical"]
    L.append("")
    if crit:
        L.append("!" * 100)
        for a in crit:
            L.append(f"!!! {a['code']}: {a['message']}")
        L.append("!" * 100)
    else:
        L.append("no unpaired short legs")
    return "\n".join(L)


def changes_text(res: SyncResult) -> str:
    if not res.changes:
        return "no position changes since the last sync"
    return "\n".join(f"  {c.event:<12} {c.symbol:<6} {c.structure:<22} {c.prev_qty:>4} -> {c.new_qty:<4} {c.recommendation_id or ''} {c.detail}"
                     for c in res.changes)


def matches_text(rep: MatchReport) -> str:
    L = [f"MATCHED ({len(rep.matches)})"]
    L += [f"  {m.summary()}\n      components {m.components}" for m in rep.matches]
    L.append(f"MANUAL / UNMATCHED POSITIONS ({len(rep.manual)})")
    L += [f"  {getattr(h, 'describe', lambda *a: h.symbol)() if not hasattr(h, 'legs') else h.describe()}" for h in rep.manual]
    L.append(f"SKIPPED -> shadow-tracked in the recommended track ({len(rep.skipped)})")
    L += [f"  {r.recommendation_id} {r.symbol} {r.structure} recommended {r.as_of}, size {r.sized_quantity}" for r in rep.skipped]
    if rep.pending:
        L.append(f"PENDING (inside the act window) ({len(rep.pending)})")
        L += [f"  {r.recommendation_id} {r.symbol} {r.as_of}" for r in rep.pending]
    return "\n".join(L)


def _fmt(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:,.2f}" if isinstance(x, float) else str(x))


def tracks_text(ts: TrackSet, exp: Expectations | None) -> str:
    L = ["THREE TRACKS (same marks, same commission model; actual = real fills)", ts.metrics().to_string(float_format=lambda x: f"{x:,.4f}"), ""]
    if exp is not None:
        tab, findings = degradation_report(ts, exp)
        L += [f"DEGRADATION REPORT vs {exp.source}", f"  backtest fill model: options at {exp.option_spread_fraction:.0%} of the half-spread "
              f"({exp.wide_spread_fraction:.0%} when wide), equities {exp.equity_slippage_bps:g} bps",
              tab.to_string(float_format=lambda x: f"{x:,.3f}"), ""]
        L += [f"  * {f}" for f in findings]
    else:
        L.append("DEGRADATION REPORT: no backtest summary found (run `python main.py backtest ...` first) -- nothing to compare against")
    L.append("")
    for k, v in attribution(ts).items():
        L += [f"ACTUAL P&L BY {k.upper()}", v.to_string(float_format=lambda x: f"{x:,.2f}"), ""]
    tab, info = conviction_deciles(ts)
    L += ["ACTUAL P&L BY CONVICTION DECILE (manual trades excluded)", tab.to_string(float_format=lambda x: f"{x:,.3f}") if len(tab) else "  none", "",
          f"  VERDICT: {info['verdict']}"]
    return "\n".join(L)


def reviews_text(reviews: Sequence[PositionReview]) -> str:
    L = [r.line() for r in reviews]
    al = all_alerts(reviews)
    L += ["", f"ALERTS ({len(al)})"] + [f"  [{a['severity'].upper():<8}] {a['code']:<26} {a['symbol']:<6} {a['message']}" for a in al]
    return "\n".join(L)
