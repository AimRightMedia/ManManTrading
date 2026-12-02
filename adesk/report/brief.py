"""The pre-market brief: deterministic content, LLM prose, and a number check between them.

Every number in the brief comes from the engine. The structure is fixed and built in code:

    1. regime and what changed since yesterday
    2. portfolio status (net Greeks, risk utilization, breaker)
    3. MANAGEMENT ACTIONS REQUIRED TODAY (with deadlines) -- before anything new
    4. new recommendations in rank order, with full trade details and thesis
    5. risk flags and upcoming catalysts (earnings in the book, positions nearing the DTE floor)
    6. yesterday's results

The LLM analyst only writes a short narrative paragraph per section from the structured facts. It does not decide
content. :func:`validate_numbers` then checks EVERY number (and date) in that prose against the facts; a
narrative that mentions a number the engine did not produce is rejected (one retry with the offending tokens
named, then a deterministic narrative is used instead and the brief says so). An LLM inventing a strike price in
your morning brief is a real failure mode, so it is checked rather than trusted.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from adesk.logging_setup import get_logger
from adesk.report.html import to_html
from adesk.structures.rules import MANAGE_DTE_FLOOR, OPEN_DTE_FLOOR

log = get_logger(__name__)

SECTIONS = ("regime", "portfolio", "actions", "recommendations", "risk", "yesterday")
DEADLINES = {"close_naked": "at the open (09:30 ET) -- undefined risk", "close_stop": "at the open (09:30 ET)", "close_target": "today, any time",
             "close_dte_floor": "today, before the close", "close_time": "today, before the close", "roll": "today, before the close",
             "adjust_stop": "before the open (update the resting stop)", "review": "today"}
URGENCY = {"close_naked": 0, "close_stop": 1, "close_dte_floor": 2, "close_target": 3, "close_time": 4, "roll": 4, "adjust_stop": 5, "review": 6}


# ====================================================================================== facts
@dataclass
class BriefFacts:
    day: str
    generated_at: str
    regime: dict[str, Any]
    portfolio: dict[str, Any]
    actions: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    risk_flags: list[dict[str, Any]]
    catalysts: dict[str, list[dict[str, Any]]]
    yesterday: dict[str, Any]
    rules: dict[str, Any] = field(default_factory=lambda: {"manage_dte_floor": MANAGE_DTE_FLOOR, "open_dte_floor": OPEN_DTE_FLOOR})
    links: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _r(x: Any, n: int = 2) -> Any:
    try:
        f = float(x)
        return round(f, n) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _trade_details(e: dict[str, Any], sizes: dict[str, int]) -> dict[str, Any]:
    t = e["trade"]
    d: dict[str, Any] = {"rank": e["rank"], "recommendation_id": e["recommendation_id"], "symbol": e["symbol"], "kind": e["kind"], "sleeve": e["sleeve"],
                         "strategy": e["strategy"], "conviction": _r(e["conviction"], 3), "quant_conviction": _r(e["quant_conviction"], 3),
                         "analyst": e["analyst_status"], "size": sizes.get(e["recommendation_id"]), "thesis": e.get("thesis") or "",
                         "key_risks": list(e.get("key_risks") or []), "flags": list(e.get("flags") or []), "sector": e.get("sector")}
    if e["kind"] == "option":
        econ = t.get("economics", {})
        legs = [{"side": "long" if int(l["quantity"]) > 0 else "short", "right": l["right"], "strike": _r(l["strike"]), "expiration": str(l["expiration"])[:10],
                 "mid": _r(l.get("mid"))} for l in t.get("legs", [])]
        plan = t.get("exit_plan") or {}
        d.update(structure=t.get("structure"), legs=legs, expiration=", ".join(sorted({l["expiration"] for l in legs})),
                 net_credit=_r(econ.get("net_credit")), net_debit=_r(econ.get("net_debit")), max_loss=_r(econ.get("max_loss")), max_profit=_r(econ.get("max_profit")),
                 prob_profit=_r(e.get("p_win"), 3), reward_to_risk=_r(e.get("reward_to_risk"), 2),
                 exit_plan=plan.get("description") if isinstance(plan, dict) else str(plan))
    else:
        d.update(structure=f"{t.get('direction', 'long')} equity", direction=t.get("direction", "long"), entry=_r(t.get("entry")), entry_type=t.get("entry_type"),
                 stop=_r(t.get("stop")), target=_r(t.get("target")), reward_to_risk=_r(t.get("reward_to_risk"), 2), risk_per_share=_r(t.get("risk_per_share")),
                 horizon_days=t.get("horizon_days"), max_loss=_r((t.get("risk_per_share") or 0) * (sizes.get(e["recommendation_id"]) or 0)))
    return d


def build_facts(data: Any, day: date, earnings_fn: Callable[[str, date], date | None] | None = None, dashboard_url: str = "",
                live: bool = False) -> BriefFacts:
    """Everything the brief says, from the engine's persisted output (read-only)."""
    reg = data.regime_summary()
    regime = {"label": reg.get("label"), "confidence": _r(reg.get("confidence"), 3), "probabilities": {k: _r(v, 3) for k, v in (reg.get("probabilities") or {}).items()},
              "previous_label": reg.get("previous_label"), "changed": bool(reg.get("changed_today")), "run_days": reg.get("run_days"),
              "avg_run_days": _r(reg.get("avg_run_days"), 1)}
    reviews = data.reviews(live, as_of=day)
    g = data.net_greeks(reviews)
    rep = data.risk_report() or {}
    snap = data.snapshot(live)
    util = {k: _r(v["pct"], 1) for k, v in (rep.get("utilization") or {}).items()}
    portfolio = {"equity": _r(snap.equity if snap else None), "buying_power": _r(snap.buying_power if snap else None), "open_positions": len(reviews),
                 "net_delta": _r(g["delta"], 1), "net_gamma": _r(g["gamma"], 2), "net_theta": _r(g["theta"], 2), "net_vega": _r(g["vega"], 2),
                 "positions_without_greeks": g["positions_without_greeks"], "utilization_pct": util,
                 "breaker": (rep.get("breaker") or {}).get("level", "unknown"), "breaker_size_factor": (rep.get("breaker") or {}).get("size_factor"),
                 "unrealized_pnl": _r(sum(r.unrealized_pnl for r in reviews if math.isfinite(r.unrealized_pnl)))}
    actions = []
    for r in reviews:
        if r.action == "hold":
            continue
        actions.append({"symbol": r.symbol, "structure": r.structure, "quantity": r.quantity, "action": r.action, "severity": r.severity,
                        "deadline": DEADLINES.get(r.action, "today"), "reason": r.reason, "dte": r.dte, "unrealized_pnl": _r(r.unrealized_pnl),
                        "recommendation_id": r.recommendation_id})
    actions.sort(key=lambda a: (URGENCY.get(a["action"], 9), a["symbol"]))
    slate = data.slate() or {}
    sizes = {a["recommendation_id"]: int(a["units"]) for a in rep.get("approved", [])}
    recs = [_trade_details(e, sizes) for e in slate.get("entries", [])]
    flags = []
    b = rep.get("breaker") or {}
    if b and b.get("level") != "normal":
        flags.append({"kind": "breaker", "detail": f"circuit breaker {b['level']}: " + "; ".join(b.get("reasons") or [])})
    for k, v in util.items():
        if v is not None and v >= 80:
            flags.append({"kind": "utilization", "detail": f"{k} at {v}% of its limit"})
    for r in reviews:
        for a in r.alerts:
            if a["severity"] == "critical" or a["code"] in ("UNMATCHED_POSITION",):
                flags.append({"kind": a["code"], "detail": f"{r.symbol} {r.structure}: {a['message']}"})
    for d in rep.get("rejected", []):
        flags.append({"kind": "risk_rejection", "detail": f"{d['symbol']} rejected by risk: {d['reason']}"})
    earn, floor = [], []
    syms = sorted({r.symbol for r in reviews} | {x["symbol"] for x in recs})
    if earnings_fn is not None:
        for s in syms:
            try:
                e = earnings_fn(s, day)
            except Exception:
                e = None
            if e is not None:
                earn.append({"symbol": s, "date": e.isoformat(), "days": (e - day).days, "in_book": any(r.symbol == s for r in reviews)})
    for r in reviews:
        if r.dte is not None and MANAGE_DTE_FLOOR < r.dte <= MANAGE_DTE_FLOOR + 7:
            floor.append({"symbol": r.symbol, "structure": r.structure, "dte": r.dte, "floor_date": (day + timedelta(days=r.dte - MANAGE_DTE_FLOOR)).isoformat()})
    yesterday = _yesterday(data, day)
    links = {k: f"{dashboard_url.rstrip('/')}/?page={k}" for k in ("overview", "recommendations", "positions", "risk", "performance")} if dashboard_url else {}
    return BriefFacts(day.isoformat(), datetime.now(timezone.utc).isoformat(timespec="seconds"), regime, portfolio, actions, recs, flags,
                      {"earnings": earn, "dte_floor": floor}, yesterday, links=links)


def _yesterday(data: Any, day: date) -> dict[str, Any]:
    c = data.curves()
    out: dict[str, Any] = {"date": None}
    if len(c) >= 2:
        c = c[[d for d in c.columns]]
        idx = [d for d in c.index if (d.date() if hasattr(d, "date") else d) < day]
        if len(idx) >= 2:
            y, p = idx[-1], idx[-2]
            out["date"] = str(y)[:10]
            for k in c.columns:
                out[f"{k}_pnl"] = _r(c.loc[y, k] - c.loc[p, k])
            out["actual_equity"] = _r(c.loc[y, "actual"]) if "actual" in c else None
    t = data.track_trades("actual")
    if len(t) and out.get("date"):
        closed = t[t["exit_date"].astype(str).str[:10] == out["date"]]
        out["closed_trades"] = [{"symbol": r["symbol"], "structure": r["structure"], "pnl": _r(r["pnl"]), "exit_reason": r["exit_reason"]}
                                for r in closed.to_dict("records")]
    return out


# ====================================================================================== number validation
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_MON = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b")
_NUM = re.compile(r"(?<![A-Za-z0-9_.])[-+−]?\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%|x\b)?(?![A-Za-z0-9_])")
_MONTHS = {m: i + 1 for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"))}


@dataclass
class NumberIssue:
    token: str
    context: str
    reason: str


def _walk(x: Any, nums: list[float], strs: list[str]) -> None:
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        if math.isfinite(float(x)):
            nums.append(float(x))
    elif isinstance(x, str):
        strs.append(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            _walk(v, nums, strs)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _walk(v, nums, strs)


def allowed_values(facts: dict[str, Any]) -> tuple[list[float], set[date]]:
    """Every number the engine produced: numeric leaves plus numbers and dates inside engine-written strings."""
    nums: list[float] = []
    strs: list[str] = []
    _walk({k: v for k, v in facts.items() if k not in ("links", "generated_at")}, nums, strs)
    dates: set[date] = set()
    for s in strs:
        for m in _DATE_ISO.finditer(s):
            try:
                dates.add(date(int(m[1]), int(m[2]), int(m[3])))
            except ValueError:
                pass
        s2 = _DATE_ISO.sub(" ", s)
        for m in _NUM.finditer(s2):
            nums.append(float((m[1] + (m[2] or "")).replace(",", "")))
    return nums, dates


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def _matches(x: float, dec: int, pct: bool, allowed: Iterable[float]) -> bool:
    for v in allowed:
        for cand in ((abs(v), abs(v) * 100) if pct or dec >= 0 else (abs(v),)):
            if abs(round(cand, dec) - x) < 1e-9 or abs(cand - x) < 1e-9:
                return True
    return False


def validate_numbers(text: str, facts: dict[str, Any]) -> list[NumberIssue]:
    """Every number and date in ``text`` must come from ``facts`` (at the precision written)."""
    nums, dates = allowed_values(facts)
    year = int(facts["day"][:4]) if facts.get("day") else date.today().year
    issues: list[NumberIssue] = []
    ctx = lambda a, b: text[max(0, a - 30): b + 30].replace("\n", " ")
    for m in _DATE_ISO.finditer(text):
        try:
            d = date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            issues.append(NumberIssue(m[0], ctx(m.start(), m.end()), "not a valid date"))
            continue
        if d not in dates and d.isoformat() != facts.get("day"):
            issues.append(NumberIssue(m[0], ctx(m.start(), m.end()), "date not in the engine data"))
    rest = _DATE_ISO.sub(lambda m: " " * len(m[0]), text)
    for m in _DATE_MON.finditer(rest):
        y = int(m[3]) if m[3] else year
        try:
            d = date(y, _MONTHS[m[1][:3]], int(m[2]))
        except ValueError:
            issues.append(NumberIssue(m[0], ctx(m.start(), m.end()), "not a valid date"))
            continue
        cands = {d} | ({date(y + 1, d.month, d.day)} if not m[3] else set())
        if not (cands & (dates | {date.fromisoformat(facts["day"])})):
            issues.append(NumberIssue(m[0], ctx(m.start(), m.end()), "date not in the engine data"))
    rest = _DATE_MON.sub(lambda m: " " * len(m[0]), rest)
    for m in _NUM.finditer(rest):
        tok = m[0]
        x = float((m[1] + (m[2] or "")).replace(",", ""))
        if not _matches(x, _decimals(m[1] + (m[2] or "")), bool(m[3] == "%"), nums):
            issues.append(NumberIssue(tok, ctx(m.start(), m.end()), "number not in the engine data"))
    return issues


# ====================================================================================== narrative
NARRATIVE_SCHEMA = {"type": "object", "additionalProperties": False, "required": list(SECTIONS),
                    "properties": {k: {"type": "string"} for k in SECTIONS}}
SYSTEM = ("You write the narrative paragraphs of a trader's pre-market brief from STRUCTURED FACTS produced by a deterministic engine. "
          "Rules: (1) You do not decide content: describe only what the facts contain, in the order given; never add a trade, level, or opinion. "
          "(2) Every number or date you write must appear in the facts EXACTLY as given (same precision); never compute, round differently, "
          "convert, or estimate a number. When unsure, omit the number. (3) 1-3 sentences per section, plain and specific. "
          "(4) Management actions come before new ideas. Return JSON with one string per section.")


def deterministic_narrative(f: dict[str, Any]) -> dict[str, str]:
    """A plain narrative built directly from the facts (always passes validation). Used when the analyst is
    disabled, fails, or invents numbers."""
    rg, p, y = f["regime"], f["portfolio"], f["yesterday"]
    reg = f"Regime is {rg['label']} with confidence {rg['confidence']}."
    if rg.get("changed") and rg.get("previous_label"):
        reg += f" It changed from {rg['previous_label']}."
    elif rg.get("run_days") is not None:
        reg += f" It has held for {rg['run_days']} sessions" + (f" (average run {rg['avg_run_days']})." if rg.get("avg_run_days") is not None else ".")
    port = (f"{p['open_positions']} open positions; net delta {p['net_delta']}, theta {p['net_theta']}, vega {p['net_vega']}. "
            f"Breaker is {p['breaker']}.")
    acts = f["actions"]
    act = (f"{len(acts)} management actions today; the most urgent is {acts[0]['action']} on {acts[0]['symbol']} ({acts[0]['deadline']})."
           if acts else "No management action is required today.")
    recs = f["recommendations"]
    rec = (f"{len(recs)} new recommendations; the top-ranked is {recs[0]['symbol']} {recs[0]['structure']} at conviction {recs[0]['conviction']}."
           if recs else "No new recommendations today.")
    risk = f"{len(f['risk_flags'])} risk flags; {len(f['catalysts']['dte_floor'])} positions approach the DTE floor; {len(f['catalysts']['earnings'])} earnings dates in range."
    yd = (f"On {y['date']} the actual track moved {y.get('actual_pnl')} and the recommended track {y.get('recommended_pnl')}." if y.get("date") else "No prior session on record.")
    return {"regime": reg, "portfolio": port, "actions": act, "recommendations": rec, "risk": risk, "yesterday": yd}


@dataclass
class Narrative:
    sections: dict[str, str]
    source: str                    # analyst | deterministic
    issues: list[NumberIssue] = field(default_factory=list)       # issues found in the analyst's (rejected) draft(s)
    attempts: int = 0
    cost_usd: float = 0.0


def write_narrative(facts: dict[str, Any], llm: Any | None, model: str = "claude-opus-5-5", max_tokens: int = 1500, retries: int = 1,
                    effort: str | None = "low", price_in: float = 4.0, price_out: float = 20.0) -> Narrative:
    if llm is None:
        return Narrative(deterministic_narrative(facts), "deterministic")
    payload = json.dumps({k: v for k, v in facts.items() if k not in ("links", "generated_at")}, default=str)
    msgs: list[dict[str, Any]] = [{"role": "user", "content": f"FACTS (JSON):\n{payload}\n\nWrite the six narrative sections."}]
    all_issues: list[NumberIssue] = []
    cost = 0.0
    for attempt in range(retries + 1):
        try:
            r = llm.complete(model=model, system=SYSTEM, messages=msgs, schema=NARRATIVE_SCHEMA, max_tokens=max_tokens, effort=effort)
        except Exception as exc:
            log.error("brief narrative failed", extra={"ctx": {"error": f"{type(exc).__name__}: {exc}"}})
            return Narrative(deterministic_narrative(facts), "deterministic", all_issues, attempt + 1, cost)
        cost += (r.input_tokens * price_in + r.output_tokens * price_out) / 1e6
        try:
            sec = json.loads(r.text)
            sec = {k: str(sec.get(k, "")) for k in SECTIONS}
        except (json.JSONDecodeError, AttributeError):
            all_issues.append(NumberIssue("<json>", r.text[:80], "unparseable narrative"))
            continue
        issues = [i for k in SECTIONS for i in validate_numbers(sec[k], facts)]
        if not issues:
            return Narrative(sec, "analyst", all_issues, attempt + 1, cost)
        all_issues += issues
        log.warning("brief narrative contained numbers not in the engine data", extra={"ctx": {"tokens": [i.token for i in issues]}})
        msgs += [{"role": "assistant", "content": r.text},
                 {"role": "user", "content": "These numbers/dates are NOT in the facts; remove or correct them using only values from the facts: "
                                             + "; ".join(f"{i.token!r} in '...{i.context}...'" for i in issues)}]
    return Narrative(deterministic_narrative(facts), "deterministic", all_issues, retries + 1, cost)


# ====================================================================================== rendering
def _md_table(rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
    if not rows:
        return ""
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    fmt = lambda v: "" if v is None else (f"{v:,.2f}" if isinstance(v, float) else str(v)).replace("|", "/")
    return head + "\n".join("| " + " | ".join(fmt(r.get(k)) for k, _ in cols) + " |" for r in rows) + "\n"


def render_markdown(f: dict[str, Any], n: Narrative) -> str:
    rg, p, y = f["regime"], f["portfolio"], f["yesterday"]
    L = [f"# Pre-market brief — {f['day']}", ""]
    if n.source == "deterministic" and n.issues:
        L += [f"> **Narrative withheld:** the analyst's prose contained {len(n.issues)} number(s)/date(s) not in the engine data "
              f"({', '.join(sorted({i.token for i in n.issues})[:8])}); the plain engine summary is shown instead.", ""]
    # 1. regime
    L += ["## 1. Regime", n.sections["regime"], "",
          f"- **{rg['label']}**, confidence {rg['confidence']}" + (f" (changed from {rg['previous_label']})" if rg.get("changed") else "")
          + (f"; {rg['run_days']} sessions in regime, historical average {rg['avg_run_days']}" if rg.get("run_days") is not None else ""),
          "- probabilities: " + ", ".join(f"{k} {v}" for k, v in rg["probabilities"].items()), ""]
    # 2. portfolio
    L += ["## 2. Portfolio", n.sections["portfolio"], "",
          f"- equity {p['equity']} · buying power {p['buying_power']} · {p['open_positions']} open positions · unrealized P&L {p['unrealized_pnl']}",
          f"- net Greeks: delta {p['net_delta']} · gamma {p['net_gamma']} · theta {p['net_theta']}/day · vega {p['net_vega']}"
          + (f" ({p['positions_without_greeks']} positions without Greeks)" if p["positions_without_greeks"] else ""),
          f"- breaker: **{p['breaker']}**" + (f" (size x{p['breaker_size_factor']})" if p.get("breaker_size_factor") not in (None, 1, 1.0) else ""),
          "- risk utilization: " + ", ".join(f"{k} {v}%" for k, v in sorted(p["utilization_pct"].items(), key=lambda kv: -(kv[1] or 0))), ""]
    # 3. actions FIRST
    L += ["## 3. Management actions required today", n.sections["actions"], ""]
    L += [_md_table(f["actions"], [("action", "action"), ("symbol", "symbol"), ("structure", "structure"), ("quantity", "qty"), ("dte", "DTE"),
                                   ("unrealized_pnl", "P&L"), ("deadline", "deadline"), ("reason", "why")]) or "_none_", ""]
    # 4. new recommendations
    L += ["## 4. New recommendations (rank order)", n.sections["recommendations"], ""]
    for r in f["recommendations"]:
        L.append(f"### #{r['rank']} {r['symbol']} — {r['structure']} [{r['sleeve']}]")
        if r["kind"] == "option":
            legs = " / ".join(f"{l['side']} {l['right']} {l['strike']} exp {l['expiration']} (mid {l['mid']})" for l in r["legs"])
            prem = f"credit {r['net_credit']}" if r.get("net_credit") else f"debit {r['net_debit']}"
            L += [f"- legs: {legs}", f"- {prem} · max loss {r['max_loss']} · max profit {r['max_profit']} · POP {r['prob_profit']} · R:R {r['reward_to_risk']}",
                  f"- size: {r['size'] if r['size'] is not None else 'not approved by risk'} · exit plan: {r.get('exit_plan') or 'n/a'}"]
        else:
            L += [f"- {r['direction']} {r.get('entry_type') or ''} entry {r['entry']} · stop {r['stop']} · target {r['target']} · R:R {r['reward_to_risk']}",
                  f"- size: {r['size'] if r['size'] is not None else 'not approved by risk'} shares · risk/share {r['risk_per_share']} · horizon {r.get('horizon_days')}"]
        L += [f"- conviction {r['conviction']} (quant {r['quant_conviction']}, analyst {r['analyst']})",
              f"- thesis: {r['thesis'] or '—'}", f"- key risks: {', '.join(r['key_risks']) or '—'}", ""]
    if not f["recommendations"]:
        L += ["_no new recommendations_", ""]
    # 5. risk flags + catalysts
    L += ["## 5. Risk flags and catalysts", n.sections["risk"], ""]
    L += [f"- **{x['kind']}**: {x['detail']}" for x in f["risk_flags"]] or ["- no risk flags"]
    L += [f"- earnings: {e['symbol']} on {e['date']} ({e['days']} days){' — IN THE BOOK' if e['in_book'] else ''}" for e in f["catalysts"]["earnings"]]
    L += [f"- DTE floor: {d['symbol']} {d['structure']} at {d['dte']} DTE reaches the {f['rules']['manage_dte_floor']}-DTE floor on {d['floor_date']}"
          for d in f["catalysts"]["dte_floor"]]
    L.append("")
    # 6. yesterday
    L += ["## 6. Yesterday", n.sections["yesterday"], ""]
    if y.get("date"):
        L.append(f"- {y['date']}: actual {y.get('actual_pnl')} · recommended {y.get('recommended_pnl')} · quant-only {y.get('quant_only_pnl')} · actual equity {y.get('actual_equity')}")
        L += [f"- closed {t['symbol']} {t['structure']}: {t['pnl']} ({t['exit_reason']})" for t in y.get("closed_trades", [])]
    L.append("")
    if f.get("links"):
        L += ["---", " · ".join(f"[{k}]({v})" for k, v in f["links"].items())]
    L += ["", f"_generated {f['generated_at']} · narrative: {n.source} · every number above comes from the engine_"]
    return "\n".join(L)


@dataclass
class Brief:
    day: date
    facts: dict[str, Any]
    narrative: Narrative
    markdown: str
    html: str
    paths: dict[str, Path] = field(default_factory=dict)
    deliveries: list[Any] = field(default_factory=list)

    @property
    def validated(self) -> bool:
        return not any(validate_numbers(s, self.facts) for s in self.narrative.sections.values())


def generate_brief(day: date, config: Any, data: Any | None = None, llm: Any | None = None, earnings_fn: Any | None = None,
                   live: bool = False) -> Brief:
    """Facts -> narrative (validated) -> markdown + HTML. Does not archive or deliver (see :func:`publish_brief`)."""
    from adesk.monitor.data import DashboardData

    data = data or DashboardData(config)
    if earnings_fn is None:
        try:
            from adesk.universe.sources import earnings_from_config

            cal = earnings_from_config(config)
            earnings_fn = cal.next_earnings
        except Exception:
            earnings_fn = None
    facts = build_facts(data, day, earnings_fn, config.get("delivery.dashboard_url", ""), live).as_dict()
    a = config.section("analyst")
    nar = write_narrative(facts, llm, model=a.get("model", "claude-opus-5-5"), price_in=float(a.get("input_cost_per_mtok_usd", 4.0)),
                          price_out=float(a.get("output_cost_per_mtok_usd", 20.0)))
    md = render_markdown(facts, nar)
    return Brief(day, facts, nar, md, to_html(md, f"Pre-market brief {day}"))


def archive_brief(brief: Brief, config: Any, store: Any | None = None) -> dict[str, Path]:
    out = config.root / config.get("delivery.reports_dir", "reports") / "briefs"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{brief.day.isoformat()}_premarket"
    paths = {"md": out / f"{stem}.md", "html": out / f"{stem}.html", "facts": out / f"{stem}.facts.json"}
    paths["md"].write_text(brief.markdown, encoding="utf-8")
    paths["html"].write_text(brief.html, encoding="utf-8")
    paths["facts"].write_text(json.dumps({"facts": brief.facts, "narrative": asdict(brief.narrative)}, default=str, indent=2), encoding="utf-8")
    if store is not None:
        store.archive(brief.day.isoformat(), "premarket_brief", paths["md"], {"narrative": brief.narrative.source, "issues": len(brief.narrative.issues)})
    brief.paths = paths
    return paths


def publish_brief(day: date, config: Any, channels: Any, store: Any, data: Any | None = None, llm: Any | None = None, **kw: Any) -> Brief:
    """Generate, archive, deliver, record. The usual entry point (the scheduler and ``main.py brief`` call this)."""
    from adesk.report.channels import Message

    b = generate_brief(day, config, data, llm, **kw)
    archive_brief(b, config, store)
    link = b.facts.get("links", {}).get("overview")
    n_act = len(b.facts["actions"])
    title = f"adesk pre-market brief {day}: {n_act} action(s), {len(b.facts['recommendations'])} new idea(s)"
    b.deliveries = channels.deliver(Message("brief", title, b.markdown, "normal", link, b.html, {"path": str(b.paths['md'])}))
    for d in b.deliveries:
        store.delivery("brief", d.channel, d.ok, d.detail)
    if b.narrative.cost_usd:
        store.usage("analyst_usd", b.narrative.cost_usd)
    store.heartbeat("brief", True, {"day": day.isoformat(), "narrative": b.narrative.source})
    return b


def brief_due(now: datetime, config: Any, store: Any) -> date | None:
    """The trading day whose brief is due now (scheduled time passed, not yet archived), else None."""
    from adesk.data import calendar as mcal

    tz = ZoneInfo(config.get("schedule.timezone", "America/New_York"))
    local = now.astimezone(tz)
    h, m = (int(x) for x in str(config.get("delivery.premarket_brief_time", "08:45")).split(":"))
    if not mcal.is_trading_day(local.date()) or (local.hour, local.minute) < (h, m):
        return None
    idx = store.archive_index("premarket_brief")
    return None if len(idx) and (idx["day"] == local.date().isoformat()).any() else local.date()


# --------------------------------------------------------------------------- legacy names kept for callers
def render_brief(*a: Any, **k: Any) -> str:
    raise NotImplementedError("use generate_brief(day, config, ...)")


def write_brief(markdown: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"brief_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.md"
    p.write_text(markdown, encoding="utf-8")
    return p


def send_alert(message: str, delivery_cfg: dict[str, Any], severity: str = "info") -> None:
    """Thin compatibility wrapper: prefer :class:`adesk.monitor.alerts.Alerter`."""
    from adesk.report.channels import Channels, Message

    Channels(delivery_cfg, Path(delivery_cfg.get("reports_dir", "reports"))).deliver(Message("alert", message.split("\n")[0], message,
                                                                                            "urgent" if severity == "critical" else "normal"))
