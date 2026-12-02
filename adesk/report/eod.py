"""End-of-day recap: what was recommended, what you took, P&L by position and sleeve, recommended-vs-actual
deviations, and the flags to address before tomorrow. Deterministic (no LLM): every line comes from the stores."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from adesk.report.html import to_html
from adesk.structures.rules import MANAGE_DTE_FLOOR


@dataclass
class Recap:
    day: date
    sections: dict[str, Any]
    markdown: str
    html: str
    paths: dict[str, Path] = field(default_factory=dict)
    deliveries: list[Any] = field(default_factory=list)


def _f(x: Any, money: bool = True) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return f"${v:+,.2f}" if money else f"{v:,.2f}"


def build_recap(day: date, data: Any, live: bool = False, health: Any | None = None) -> dict[str, Any]:
    slate = data.slate(day) or data.slate() or {}
    rep = data.risk_report(day) or data.risk_report() or {}
    sizes = {a["recommendation_id"]: int(a["units"]) for a in rep.get("approved", [])}
    recommended = [{"rank": e["rank"], "recommendation_id": e["recommendation_id"], "symbol": e["symbol"], "structure": e["trade"].get("structure") or
                    f"{e['trade'].get('direction', 'long')} equity", "sleeve": e["sleeve"], "conviction": e["conviction"], "size": sizes.get(e["recommendation_id"])}
                   for e in slate.get("entries", [])]
    hist = {r.recommendation_id: r for r in data.rec_history()}
    matches = data.matches()                                     # holding key -> rec id (taken)
    reviews = data.reviews(live, as_of=day)
    taken_ids = set(matches.values())
    for r in recommended:
        r["taken"] = r["recommendation_id"] in taken_ids
    dev = data.deviations()
    deviations = []
    if len(dev):
        for r in dev.to_dict("records"):
            r = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
            rec = hist.get(r["recommendation_id"])
            deviations.append({"recommendation_id": r["recommendation_id"], "symbol": rec.symbol if rec else "?", "structure_recommended": r.get("structure_recommended"),
                               "structure_held": r.get("structure_held"), "recommended_qty": r.get("recommended_quantity"), "actual_qty": r.get("actual_quantity"),
                               "size_diff": r.get("size_diff"), "strike_diff": r.get("strike_diff"), "expiration_diff_days": r.get("expiration_diff_days"),
                               "delay_days": r.get("delay_days"), "modeled_entry": r.get("modeled_entry_price"), "actual_entry": r.get("entry_price"),
                               "entry_slippage_dollars": r.get("entry_slippage_dollars"), "confidence": r.get("confidence"),
                               "taken_today": str(r.get("matched_at"))[:10] == day.isoformat()})
    by_pos = []
    by_sleeve: dict[str, float] = defaultdict(float)
    for r in reviews:
        rec = hist.get(r.recommendation_id) if r.recommendation_id else None
        sleeve = rec.sleeve if rec else "manual"
        pnl = r.unrealized_pnl if math.isfinite(r.unrealized_pnl) else 0.0
        by_pos.append({"symbol": r.symbol, "structure": r.structure, "quantity": r.quantity, "sleeve": sleeve, "unrealized_pnl": pnl, "action": r.action,
                       "recommendation_id": r.recommendation_id})
        by_sleeve[sleeve] += pnl
    closed = data.track_trades("actual")
    closed_today = []
    if len(closed):
        c = closed[closed["exit_date"].astype(str).str[:10] == day.isoformat()]
        closed_today = [{"symbol": x["symbol"], "structure": x["structure"], "sleeve": x["sleeve"], "pnl": x["pnl"]} for x in c.to_dict("records")]
        for x in closed_today:
            by_sleeve[f"{x['sleeve']} (realized)"] += float(x["pnl"])
    not_taken = [r for r in recommended if not r["taken"]]
    flags = []
    for r in reviews:
        if r.action != "hold":
            flags.append(f"{r.action} {r.quantity}x {r.symbol} {r.structure}: {r.reason}")
        elif r.dte is not None and r.dte <= MANAGE_DTE_FLOOR + 5:
            flags.append(f"{r.symbol} {r.structure} at {r.dte} DTE: within 5 days of the {MANAGE_DTE_FLOOR}-DTE floor")
        if not r.recommendation_id:
            flags.append(f"{r.symbol} {r.structure} has no matching recommendation (manual): set its exit plan")
    b = rep.get("breaker") or {}
    if b.get("level", "normal") != "normal":
        flags.append(f"breaker {b['level']}: {'; '.join(b.get('reasons') or [])}")
    if health is not None:
        flags += [f"health {c.name}: {c.value} -- {c.action}" for c in health.problems]
    return {"day": day.isoformat(), "recommended": recommended, "not_taken": not_taken, "deviations": deviations, "pnl_by_position": by_pos,
            "pnl_by_sleeve": dict(by_sleeve), "closed_today": closed_today, "flags": flags}


def render_recap(s: dict[str, Any]) -> str:
    L = [f"# End-of-day recap — {s['day']}", "", "## What was recommended"]
    if s["recommended"]:
        L += ["| rank | symbol | structure | sleeve | conviction | size | taken |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['rank']} | {r['symbol']} | {r['structure']} | {r['sleeve']} | {r['conviction']:.2f} | {r['size'] if r['size'] is not None else 'n/a'} | "
              f"{'yes' if r['taken'] else 'no'} |" for r in s["recommended"]]
    else:
        L.append("_no slate today_")
    L += ["", f"**Taken:** {sum(r['taken'] for r in s['recommended'])} of {len(s['recommended'])} · not taken (shadow-tracked): "
              + (", ".join(r["symbol"] for r in s["not_taken"]) or "none"), "", "## Recommended vs actual (deviations)"]
    if s["deviations"]:
        L += ["| symbol | rec | structure rec -> held | qty rec -> actual | strike diff | exp diff (d) | delay (d) | entry modeled -> actual | slippage $ |",
              "|---|---|---|---|---|---|---|---|---|"]
        for d in s["deviations"]:
            L.append(f"| {d['symbol']}{' (today)' if d['taken_today'] else ''} | {d['recommendation_id']} | {d['structure_recommended']} -> {d['structure_held']} | "
                     f"{d['recommended_qty']} -> {d['actual_qty']} ({d['size_diff']:+}) | {d['strike_diff'] if d['strike_diff'] is not None else '-'} | "
                     f"{d['expiration_diff_days'] if d['expiration_diff_days'] is not None else '-'} | {d['delay_days']} | "
                     f"{d['modeled_entry']} -> {d['actual_entry']} | {_f(d['entry_slippage_dollars'])} |")
    else:
        L.append("_no matched positions_")
    L += ["", "## P&L attribution", "### by position"]
    L += [f"- {p['symbol']} {p['structure']} x{p['quantity']} [{p['sleeve']}]: {_f(p['unrealized_pnl'])} open" for p in s["pnl_by_position"]] or ["- no open positions"]
    L += [f"- closed today: {c['symbol']} {c['structure']} [{c['sleeve']}]: {_f(c['pnl'])}" for c in s["closed_today"]]
    L += ["### by sleeve"] + [f"- {k}: {_f(v)}" for k, v in sorted(s["pnl_by_sleeve"].items())]
    L += ["", "## Flags to address before tomorrow"] + ([f"- {x}" for x in s["flags"]] or ["- none"])
    return "\n".join(L) + "\n"


def generate_recap(day: date, config: Any, data: Any | None = None, live: bool = False, health: Any | None = None) -> Recap:
    from adesk.monitor.data import DashboardData

    data = data or DashboardData(config)
    s = build_recap(day, data, live, health)
    md = render_recap(s)
    return Recap(day, s, md, to_html(md, f"EOD recap {day}"))


def publish_recap(day: date, config: Any, channels: Any, store: Any, data: Any | None = None, **kw: Any) -> Recap:
    from adesk.report.channels import Message

    r = generate_recap(day, config, data, **kw)
    out = config.root / config.get("delivery.reports_dir", "reports") / "recaps"
    out.mkdir(parents=True, exist_ok=True)
    r.paths = {"md": out / f"{day.isoformat()}_eod.md", "html": out / f"{day.isoformat()}_eod.html", "json": out / f"{day.isoformat()}_eod.json"}
    r.paths["md"].write_text(r.markdown, encoding="utf-8")
    r.paths["html"].write_text(r.html, encoding="utf-8")
    r.paths["json"].write_text(json.dumps(r.sections, default=str, indent=2), encoding="utf-8")
    store.archive(day.isoformat(), "eod_recap", r.paths["md"])
    url = config.get("delivery.dashboard_url", "")
    r.deliveries = channels.deliver(Message("recap", f"adesk EOD recap {day}: {len(r.sections['flags'])} flag(s) for tomorrow", r.markdown, "normal",
                                            f"{url.rstrip('/')}/?page=performance" if url else None, r.html))
    for d in r.deliveries:
        store.delivery("recap", d.channel, d.ok, d.detail)
    return r


def recap_due(now: datetime, config: Any, store: Any) -> date | None:
    from adesk.data import calendar as mcal

    local = now.astimezone(ZoneInfo(config.get("schedule.timezone", "America/New_York")))
    h, m = (int(x) for x in str(config.get("delivery.eod_recap_time", "16:40")).split(":"))
    if not mcal.is_trading_day(local.date()) or (local.hour, local.minute) < (h, m):
        return None
    idx = store.archive_index("eod_recap")
    return None if len(idx) and (idx["day"] == local.date().isoformat()).any() else local.date()


__all__ = ["generate_recap", "publish_recap", "recap_due", "build_recap", "timezone"]
