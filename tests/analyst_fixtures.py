"""Shared fixtures for analyst tests: candidates, point-in-time news, a deterministic fake LLM."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta

from adesk.analyst.context import AnalystCandidate
from adesk.analyst.news import FixtureNewsProvider, NewsItem
from adesk.data import calendar as mcal

NY = mcal.MARKET_TZ
TODAY = date(2026, 11, 30)
HIST = date(2025, 11, 28)
SYMS = ["TRND1", "TRND3", "DIP5", "CALM0", "CHOP4"]


def ts(d: date, hh: int = 9, mm: int = 0) -> datetime:
    return datetime.combine(d, time(hh, mm), NY)


def candidates(n: int = 5, kind: str = "equity") -> list[AnalystCandidate]:
    out = []
    for i in range(n):
        sym = SYMS[i % len(SYMS)] if n <= len(SYMS) else f"SYM{i:02d}"
        trade = ({"direction": "long", "entry_type": "limit", "entry": 100.0 + i, "stop": 96.0 + i, "target": 110.0 + i, "reward_to_risk": 2.5, "horizon": "swing", "strategy": "trend"}
                 if kind == "equity" else
                 {"structure": "iron_condor", "sleeve": "income", "size_multiplier": 1.0, "max_loss": 341.5, "max_profit": 158.5, "prob_profit": 0.63,
                  "legs": [{"right": "put", "strike": 570.0, "expiration": "2026-12-24", "quantity": 1}, {"right": "put", "strike": 575.0, "expiration": "2026-12-24", "quantity": -1}]})
        out.append(AnalystCandidate(f"rec-{i:03d}", sym, kind, round(0.35 + 0.6 * ((i * 37) % 11) / 10, 4), trade,
                                    {"momentum": 80.0 - i, "ma_alignment": 70.0 + i, "low_vol": 40.0}, 45.0 + i, 20 + 3 * i, "technology"))
    return out


def news_items() -> list[NewsItem]:
    items = []
    for d in (TODAY, HIST):
        for i, sym in enumerate(SYMS):
            items.append(NewsItem(sym, "news", ts(d - timedelta(days=2 + i), 10), f"{sym} wins a large multi-year contract", "Company announced a contract expected to add revenue.", "Wire"))
            items.append(NewsItem(sym, "estimate_revision", ts(d - timedelta(days=5), 7), f"Analysts raise {sym} EPS estimates", "Consensus FY EPS up 3% over the month.", "Estimates",
                                  data={"eps_revision_pct": 3.0}))
        items.append(NewsItem("CHOP4", "catalyst", ts(d - timedelta(days=3), 8), "CHOP4 regulatory decision scheduled", "Agency decision on the company's lead product.", "Filing",
                              event_date=d + timedelta(days=9)))
        items.append(NewsItem("MACRO", "macro", ts(d - timedelta(days=1), 8, 30), "CPI in line; yields steady", "Inflation print matched expectations.", "Macro desk"))
        # material published AFTER the as-of cutoff: must never appear in that day's context
        items.append(NewsItem("TRND1", "news", ts(d, 18), f"TRND1 after-hours: guidance cut", "Published after the close.", "Wire"))
        items.append(NewsItem("TRND1", "earnings_result", ts(d + timedelta(days=20), 16, 30), "TRND1 misses earnings badly", "Future result.", "Wire",
                              data={"eps_actual": 1.0, "eps_estimate": 1.5}))
    return items


def news() -> FixtureNewsProvider:
    return FixtureNewsProvider(news_items())


def responder(messages) -> str:
    """Deterministic 'analyst': vetoes on a binary catalyst inside the window, downgrades mildly otherwise."""
    ctx = json.loads(messages[0]["content"].split("\n", 1)[1])
    q = ctx["qualitative_material"]
    binary = [i for i in q if i["kind"] == "catalyst"]
    neg = sum(("cut" in i["headline"].lower() or "miss" in i["headline"].lower()) for i in q)
    out = {
        "candidate_id": ctx["candidate_id"], "symbol": ctx["symbol"],
        "catalyst_score": 7.0 if binary else 4.0, "risk_score": 8.0 if binary else 3.0 + neg,
        "conviction_multiplier": 0.0 if binary else round(max(0.5, 1.0 - 0.1 * neg - 0.05 * (len(q) == 0)), 2),
        "veto": bool(binary), "veto_reason": f"binary regulatory event on {binary[0]['event_date']} inside the holding period" if binary else None,
        "thesis": f"{ctx['symbol']} screens well on momentum and trend. Recent news is constructive with estimates moving up.",
        "key_risks": ["broad market reversal"] + (["regulatory decision"] if binary else []),
        "confidence": 0.85 if binary else 0.6,
    }
    return json.dumps(out)
