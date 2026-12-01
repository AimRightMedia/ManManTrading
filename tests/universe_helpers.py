"""Shared helpers for universe/screener tests and checkpoint scripts."""

from __future__ import annotations

from datetime import date

from adesk.universe.screener import ScreenConfig, Screener
from adesk.universe.universe import GateConfig, UniverseBuilder
from universe_sim import SECTORS, SimIV, SimMarket, SimProvider

TODAY = date(2026, 11, 30)
WEIGHTS = {
    "crash": {"low_vol": 1.0, "drawdown_resilience": 1.0, "rs_market": 0.5},
    "bear": {"low_vol": 1.0, "drawdown_resilience": 1.0, "rs_market": 0.6, "iv_rank": 0.5, "iv_rv_spread": 0.4},
    "range": {"oversold_z": 1.0, "oversold_rsi": 0.8, "iv_rank": 0.8, "iv_rv_spread": 0.8, "drawdown_resilience": 0.3},
    "bull": {"ma_alignment": 1.0, "adx_trend": 0.6, "momentum": 1.0, "rs_market": 0.7, "rs_sector": 0.4, "obv_slope": 0.3, "rel_volume": 0.2},
    "euphoria": {"momentum": 1.0, "ma_alignment": 0.7, "rs_market": 0.5, "obv_slope": 0.3, "low_vol": 0.3, "iv_rv_spread": 0.2},
}


def make_screener(provider, market, **kw):
    b = UniverseBuilder(provider, market.membership(), GateConfig(), exclude=kw.pop("exclude", ()), sectors=market.sectors, today=TODAY)
    cfg = ScreenConfig(WEIGHTS, top_n=kw.pop("top_n", 8), sector_etfs=SECTORS, max_names_per_sector=kw.pop("max_names_per_sector", 8), **kw)
    return Screener(b, cfg, SimIV(market))

