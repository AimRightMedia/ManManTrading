"""Bulk cache warm-up for backtests: plan (dry run), execute, resume.

Work per symbol:
    1. split-adjusted daily bars          (features, returns)
    2. unadjusted daily bars              (option moneyness on each day)
    3. per trading day d (optionally every n-th):
       a. contracts listed as_of d with expirations in [d+dte_min, d+dte_max]
       b. snapshot quotes for the ``strikes_per_expiration`` strikes nearest
          spot (calls and puts) of each selected expiration
       c. optionally that day's traded volume per contract

Resumability is a property of the cache: every unit of work writes its rows
and its coverage in one transaction and every fetch is cache-first, so a
re-run after an interruption skips everything already stored and cannot
duplicate rows. The dry run estimates API calls from the same coverage
bookkeeping without touching the network.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from adesk.data import calendar as mcal
from adesk.data.polygon import PolygonHistorical, _select_strikes
from adesk.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class BackfillOptions:
    options: bool = True
    monthly_only: bool = True
    dte_min: int = 14
    dte_max: int = 75
    strikes_per_expiration: int = 20
    include_volume: bool = False
    every_n_days: int = 1
    contract_calls_per_listing: int = 2  # expired=false + expired=true

    @classmethod
    def from_config(cls, config: Any) -> BackfillOptions:
        d = (config.section("backtest") or {}).get("data", {})
        both = bool(config.get("data.polygon.query_both_expired_flags", True))
        return cls(
            options=bool(d.get("options", True)), monthly_only=bool(d.get("monthly_only", True)),
            dte_min=int(d.get("expiration_dte_min", 14)), dte_max=int(d.get("expiration_dte_max", 75)),
            strikes_per_expiration=int(d.get("strikes_per_expiration", 20)), include_volume=bool(d.get("include_volume", False)),
            every_n_days=int(d.get("every_n_days", 1)), contract_calls_per_listing=2 if both else 1,
        )


@dataclass
class SymbolPlan:
    symbol: str
    trading_days: int = 0
    equity_calls: int = 0
    contract_calls: int = 0
    quote_calls: int = 0
    volume_calls: int = 0

    @property
    def total(self) -> int:
        return self.equity_calls + self.contract_calls + self.quote_calls + self.volume_calls


@dataclass
class BackfillReport:
    plans: list[SymbolPlan] = field(default_factory=list)
    calls_made: int = 0
    completed_symbols: list[str] = field(default_factory=list)
    interrupted: bool = False
    elapsed_seconds: float = 0.0

    @property
    def estimated_calls(self) -> int:
        return sum(p.total for p in self.plans)


def _option_days(start: date, end: date, opts: BackfillOptions) -> list[date]:
    return mcal.trading_days(start, end)[:: max(opts.every_n_days, 1)]


def _expirations_for(d: date, opts: BackfillOptions, listed: list[date] | None = None) -> list[date]:
    lo, hi = d + timedelta(days=opts.dte_min), d + timedelta(days=opts.dte_max)
    if listed is not None:
        exps = [e for e in listed if lo <= e <= hi]
        return [e for e in exps if mcal.is_monthly_expiration(e)] if opts.monthly_only else exps
    # estimate: standard monthlies (weeklies ~ 4.3x more when monthly_only is off)
    monthly = mcal.monthly_expirations(lo, hi)
    return monthly if opts.monthly_only else [lo + timedelta(days=7 * i) for i in range(max((hi - lo).days // 7, 1))]


def plan_backfill(hist: PolygonHistorical, symbols: list[str], start: date, end: date, opts: BackfillOptions) -> list[SymbolPlan]:
    """Estimate API calls still needed, using cache coverage. No network."""
    plans = []
    cache = hist.cache
    for sym in symbols:
        sym = sym.upper()
        p = SymbolPlan(sym, trading_days=len(mcal.trading_days(start, end)))
        for adj in (1, 0):
            p.equity_calls += len(cache.missing("equity_bars", f"{sym}|day|adj={adj}", start, end))
        if opts.options:
            for d in _option_days(start, end, opts):
                key = f"{sym}|{d.isoformat()}"
                lo, hi = d + timedelta(days=opts.dte_min), d + timedelta(days=opts.dte_max)
                gaps = cache.missing("option_contracts", key, lo, hi)
                p.contract_calls += len(gaps) * opts.contract_calls_per_listing
                n_exp = len(_expirations_for(d, opts))
                per_day = n_exp * opts.strikes_per_expiration * 2
                if not gaps:  # listing cached: subtract quotes we already have for that day
                    have = cache.query(
                        """SELECT COUNT(*) AS n FROM option_quotes q JOIN option_contracts c
                           ON c.ticker = q.ticker AND c.as_of = q.session WHERE c.underlying = ? AND c.as_of = ?""",
                        [sym, d],
                    )["n"].iloc[0]
                    per_day = max(per_day - int(have), 0)
                p.quote_calls += per_day
                if opts.include_volume:
                    p.volume_calls += per_day
        plans.append(p)
    return plans


def format_plan(plans: list[SymbolPlan], start: date, end: date, opts: BackfillOptions) -> str:
    lines = [f"backfill plan {start} -> {end}  (options={opts.options}, monthly_only={opts.monthly_only}, "
             f"dte {opts.dte_min}-{opts.dte_max}, {opts.strikes_per_expiration} strikes/exp x 2 rights, every {opts.every_n_days} day(s))",
             f"{'symbol':<8}{'days':>6}{'equity':>8}{'contracts':>11}{'quotes':>10}{'volume':>9}{'total':>10}"]
    for p in plans:
        lines.append(f"{p.symbol:<8}{p.trading_days:>6}{p.equity_calls:>8}{p.contract_calls:>11}{p.quote_calls:>10}{p.volume_calls:>9}{p.total:>10,}")
    total = sum(p.total for p in plans)
    lines.append(f"{'TOTAL':<8}{'':>6}{sum(p.equity_calls for p in plans):>8}{sum(p.contract_calls for p in plans):>11}"
                 f"{sum(p.quote_calls for p in plans):>10}{sum(p.volume_calls for p in plans):>9}{total:>10,}")
    return "\n".join(lines)


def backfill(
    hist: PolygonHistorical,
    symbols: list[str],
    start: date,
    end: date,
    opts: BackfillOptions = BackfillOptions(),
    *,
    dry_run: bool = False,
    progress: Callable[[str], None] = print,
    progress_every: int = 20,
) -> BackfillReport:
    """Warm the cache for ``symbols`` over [start, end]. Safe to re-run; resumes."""
    report = BackfillReport(plans=plan_backfill(hist, symbols, start, end, opts))
    progress(format_plan(report.plans, start, end, opts))
    if dry_run:
        progress("dry run: no API calls made")
        return report

    t0 = time.monotonic()
    calls0 = hist.http.request_count
    end_final = min(end, hist.final_through)
    try:
        for i, sym in enumerate(s.upper() for s in symbols):
            progress(f"[{i + 1}/{len(symbols)}] {sym}: equity bars")
            hist.get_historical_bars(sym, start, end, "day", adjusted=True)
            unadj = hist.get_historical_bars(sym, start, end, "day", adjusted=False)
            closes = {ts.date(): c for ts, c in zip(unadj.index, unadj["close"])}
            if opts.options:
                days = _option_days(start, end_final, opts)
                for j, d in enumerate(days):
                    spot = closes.get(d)
                    if spot is None:
                        continue
                    lo, hi = d + timedelta(days=opts.dte_min), d + timedelta(days=opts.dte_max)
                    listing = hist.list_contracts(sym, d, lo, hi)
                    for e in _expirations_for(d, opts, sorted(set(listing["expiration"]))):
                        sel = _select_strikes(listing[listing["expiration"] == e], spot, opts.strikes_per_expiration, None)
                        hist.quotes_on(list(sel["ticker"]), d)
                        if opts.include_volume:
                            for t in sel["ticker"]:
                                hist.option_daily_aggs(t, d, d)
                    if (j + 1) % progress_every == 0 or j + 1 == len(days):
                        made = hist.http.request_count - calls0
                        rate = made / max(time.monotonic() - t0, 1e-9)
                        progress(f"  {sym} {d}  day {j + 1}/{len(days)}  calls so far {made:,}  ({rate:.1f}/s)")
            report.completed_symbols.append(sym)
    except KeyboardInterrupt:
        report.interrupted = True
        progress("interrupted: everything fetched so far is cached; re-run the same command to resume")
    finally:
        report.calls_made = hist.http.request_count - calls0
        report.elapsed_seconds = time.monotonic() - t0
    progress(f"done: {report.calls_made:,} API calls in {report.elapsed_seconds:.1f}s; completed {report.completed_symbols}")
    return report
