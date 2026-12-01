"""Universe construction: hard tradeability gates before any scoring.

Liquidity screening is risk management, not housekeeping: a strong signal on
a name with a 12% option spread is a losing trade before entry. So every
symbol must pass these gates, in this order, using ONLY data available on
``as_of`` (bars dated <= as_of, the as_of quote, the as_of contract listing):

    exclusion      config ``universe.exclude``
    data           a bar on (or, live intraday, the session before) as_of
    liquidity      trailing average dollar volume >= min_avg_dollar_volume
    price          UNADJUSTED close on as_of >= min_price (split-adjusted
                   history is rescaled after later splits, so using it here
                   would leak the future)
    equity_spread  equity NBBO spread % of mid <= max_equity_spread_pct
    -> equity universe
    option_oi      ATM contracts of the expiration nearest the target DTE:
                   median open interest >= min_option_open_interest.
                   Historical chains have no OI (Polygon); then the gate uses
                   total ATM daily volume >= min_option_volume_proxy and the
                   row is flagged ``oi_proxy``.
    option_spread  median ATM spread % of mid <= max_bid_ask_spread_pct_of_mid
    -> options universe (strictly stricter than equity)

Point-in-time: the base list comes from a :class:`MembershipSource`. With a
dated membership file, a historical build includes names that were members
then and have since left or been delisted; their bars and as-of contract
listings exist for that date, so they are evaluated, not silently dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.logging_setup import get_logger
from adesk.universe.sources import EarningsCalendar, MembershipSource, NoEarnings, days_to_earnings

log = get_logger(__name__)

GATES: tuple[str, ...] = ("exclusion", "data", "liquidity", "price", "equity_spread", "option_oi", "option_spread")
EQUITY_GATES = GATES[:5]


@dataclass(frozen=True)
class GateConfig:
    min_avg_dollar_volume: float = 50e6
    avg_volume_lookback_days: int = 20
    min_price: float = 20.0
    max_equity_spread_pct: float = 0.10
    min_option_open_interest: int = 500
    max_option_spread_pct: float = 10.0
    option_gate_target_dte: int = 35
    option_gate_strikes: int = 2              # strikes on each side of spot, both rights
    min_option_volume_proxy: float = 100.0
    earnings_flag_within_days: int = 7
    history_calendar_days: int = 420           # bars fetched per symbol (>= ~260 sessions for factors)

    @classmethod
    def from_config(cls, cfg: Any) -> GateConfig:
        u = cfg.section("universe")
        return cls(
            min_avg_dollar_volume=float(u.get("min_avg_dollar_volume", 50e6)),
            avg_volume_lookback_days=int(u.get("avg_volume_lookback_days", 20)),
            min_price=float(u.get("min_price", 20.0)),
            max_equity_spread_pct=float(u.get("max_equity_spread_pct", 0.10)),
            min_option_open_interest=int(u.get("min_option_open_interest", 500)),
            max_option_spread_pct=float(u.get("max_bid_ask_spread_pct_of_mid", 10.0)),
            option_gate_target_dte=int(u.get("option_gate_target_dte", 35)),
            option_gate_strikes=int(u.get("option_gate_strikes", 2)),
            min_option_volume_proxy=float(u.get("min_option_volume_proxy", 100)),
            earnings_flag_within_days=int(u.get("earnings_flag_within_days", 7)),
        )


@dataclass
class UniverseResult:
    as_of: date
    equity: list[str]
    options: list[str]
    table: pd.DataFrame                       # one row per base symbol, metrics + gate outcome
    funnel: dict[str, int]
    point_in_time: bool
    bars: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    warnings: list[str] = field(default_factory=list)

    def funnel_str(self) -> str:
        return "  ->  ".join(f"{k} {v}" for k, v in self.funnel.items())


class UniverseBuilder:
    def __init__(
        self,
        provider: Any,
        membership: MembershipSource,
        gates: GateConfig = GateConfig(),
        exclude: tuple[str, ...] = (),
        earnings: EarningsCalendar | None = None,
        sectors: dict[str, str] | None = None,
        today: date | None = None,
    ) -> None:
        self.provider = provider
        self.membership = membership
        self.gates = gates
        self.exclude = {s.upper() for s in exclude}
        self.earnings = earnings or NoEarnings()
        self.sectors = {k.upper(): v for k, v in (sectors or {}).items()}
        self.today = today or datetime.now(mcal.MARKET_TZ).date()

    @classmethod
    def from_config(cls, cfg: Any, provider: Any) -> UniverseBuilder:
        from adesk.universe.sources import earnings_from_config, membership_from_config, sector_map_from_config

        m = membership_from_config(cfg)
        return cls(provider, m, GateConfig.from_config(cfg), tuple(cfg.get("universe.exclude") or ()),
                   earnings_from_config(cfg), sector_map_from_config(cfg, m))

    # ------------------------------------------------------------------
    def history(self, symbol: str, as_of: date) -> pd.DataFrame:
        """Split-adjusted daily bars dated <= as_of (point-in-time slice)."""
        bars = self.provider.bars(symbol, as_of - timedelta(days=self.gates.history_calendar_days), as_of)
        return bars[bars.index.date <= as_of]

    def build_universe(self, as_of: date) -> UniverseResult:
        g = self.gates
        base = self.membership.members(as_of)
        warnings = []
        if not self.membership.point_in_time and as_of < self.today - timedelta(days=30):
            warnings.append("membership is a static ticker list: historical universes are survivorship-biased "
                            "(use universe.source: membership_file for backtests)")
        prev_session = mcal.previous_trading_day(as_of) if mcal.is_trading_day(as_of) else as_of
        rows, bars_by_symbol = [], {}
        for sym in base:
            row: dict[str, Any] = {"symbol": sym, "sector": self.sectors.get(sym), "failed_gate": None, "reason": ""}
            dte_e = days_to_earnings(self.earnings, sym, as_of)
            row["days_to_earnings"] = dte_e
            row["earnings_soon"] = dte_e is not None and dte_e <= g.earnings_flag_within_days
            rows.append(row)

            def fail(gate: str, reason: str) -> None:
                row["failed_gate"], row["reason"] = gate, reason

            if sym in self.exclude:
                fail("exclusion", "in universe.exclude")
                continue
            try:
                bars = self.history(sym, as_of)
            except Exception as exc:  # provider errors -> fail closed for this symbol
                fail("data", f"bars unavailable: {type(exc).__name__}")
                continue
            if bars.empty or bars.index[-1].date() < prev_session:
                fail("data", "no bar on as_of (not listed yet, delisted, or halted)")
                continue
            bars_by_symbol[sym] = bars
            n = g.avg_volume_lookback_days
            dv = float((bars["close"] * bars["volume"]).iloc[-n:].mean()) if len(bars) >= n else math.nan
            row["avg_dollar_volume"] = dv
            row["history_bars"] = len(bars)
            if not dv >= g.min_avg_dollar_volume:
                fail("liquidity", f"avg ${dv / 1e6:,.1f}M < ${g.min_avg_dollar_volume / 1e6:,.0f}M" if math.isfinite(dv) else f"< {n} bars of history")
                continue
            try:
                price = float(self.provider.spot(sym, as_of))
            except Exception as exc:
                fail("price", f"no as_of price: {type(exc).__name__}")
                continue
            row["price"] = price
            # converts split-adjusted levels (e.g. ATR) into as_of share terms
            row["adj_factor"] = price / float(bars["close"].iloc[-1]) if bars["close"].iloc[-1] > 0 else math.nan
            if not price >= g.min_price:
                fail("price", f"${price:.2f} < ${g.min_price:.2f}")
                continue
            q = self._safe_quote(sym, as_of)
            row["equity_spread_pct"] = q.get("spread_pct", math.nan)
            if not row["equity_spread_pct"] <= g.max_equity_spread_pct:
                fail("equity_spread", f"spread {row['equity_spread_pct']:.3f}% > {g.max_equity_spread_pct}%" if math.isfinite(row["equity_spread_pct"]) else "no two-sided quote")
                continue
            self._option_gates(sym, as_of, price, row, fail)

        table = pd.DataFrame(rows)
        for col in ("avg_dollar_volume", "price", "equity_spread_pct", "option_expiration", "option_oi_median", "option_volume_atm", "option_spread_pct", "oi_proxy", "adj_factor", "history_bars"):
            if col not in table:
                table[col] = np.nan
        failed = table["failed_gate"]
        equity = sorted(table.loc[failed.isna() | failed.isin(["option_oi", "option_spread"]), "symbol"])
        options = sorted(table.loc[failed.isna(), "symbol"])
        table["equity_eligible"] = table["symbol"].isin(equity)
        table["options_eligible"] = table["symbol"].isin(options)
        funnel = {"start": len(base)}
        remaining = len(base)
        for gate in GATES:
            remaining -= int((failed == gate).sum())
            funnel[f"after_{gate}"] = remaining
        res = UniverseResult(as_of, equity, options, table, funnel, self.membership.point_in_time, bars_by_symbol, warnings)
        log.info("universe built", extra={"ctx": {"as_of": as_of, **funnel}})
        for w in warnings:
            log.warning(w)
        return res

    def _safe_quote(self, sym: str, as_of: date) -> dict[str, float]:
        try:
            return self.provider.quote(sym, as_of)
        except Exception:
            return {"spread_pct": math.nan}

    def _option_gates(self, sym: str, as_of: date, spot: float, row: dict[str, Any], fail) -> None:
        g = self.gates
        try:
            exps = [e for e in self.provider.expirations(sym, as_of, max_dte=g.option_gate_target_dte * 3) if (e - as_of).days >= 1]
        except Exception:
            exps = []
        if not exps:
            fail("option_oi", "no listed options as of this date")
            return
        exp = min(exps, key=lambda e: (abs((e - as_of).days - g.option_gate_target_dte), -(e - as_of).days))
        row["option_expiration"] = exp
        try:
            chain = self.provider.chain(sym, exp, as_of)
        except Exception as exc:
            fail("option_oi", f"chain unavailable: {type(exc).__name__}")
            return
        if chain.empty:
            fail("option_oi", "empty chain")
            return
        strikes = sorted(chain["strike"].unique(), key=lambda k: (abs(k - spot), k))[: 2 * g.option_gate_strikes]
        atm = chain[chain["strike"].isin(strikes)]
        oi = atm["open_interest"].astype(float)
        if oi.notna().any():
            row["oi_proxy"] = False
            row["option_oi_median"] = float(oi.median())
            if not row["option_oi_median"] >= g.min_option_open_interest:
                fail("option_oi", f"ATM median OI {row['option_oi_median']:.0f} < {g.min_option_open_interest}")
                return
        else:
            row["oi_proxy"] = True
            vol = float(atm["volume"].astype(float).fillna(0).sum())
            row["option_volume_atm"] = vol
            if not vol >= g.min_option_volume_proxy:
                fail("option_oi", f"no OI history; ATM volume proxy {vol:.0f} < {g.min_option_volume_proxy:.0f}")
                return
        spreads = atm["spread_pct_of_mid"].astype(float).dropna()
        row["option_spread_pct"] = float(spreads.median()) if len(spreads) else math.nan
        if not row["option_spread_pct"] <= g.max_option_spread_pct:
            fail("option_spread", f"ATM median spread {row['option_spread_pct']:.1f}% > {g.max_option_spread_pct:g}%" if len(spreads) else "no two-sided ATM quotes")
