"""An offline 'live' world for the run loop: the synthetic market served like a live feed (nothing after the last
completed session is visible), a fake GET-only broker, a real regime engine, screener, engines, slate and risk.

    world = build_world(tmp_path, now)
    rep = world.pipeline.run_cycle("premarket")
"""

from __future__ import annotations

import dataclasses
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from adesk.config import load_config
from adesk.data import calendar as mcal
from adesk.pipeline import Pipeline
from adesk.regime.engine import RegimeEngine, RegimeModelStore
from adesk.regime.hmm_regime import RegimeConfig
from adesk.report.channels import Channels
from backtest_sim import BTMarket, BTProvider, make_screener
from conftest import DUMMY_ENV
from track_fakes import FakeBroker

ROOT = Path(__file__).resolve().parent.parent
#: Wednesday 2026-11-25, 08:30 ET (pre-market). The last completed session is Tuesday 11-24.
PREMARKET = datetime(2026, 11, 25, 13, 30, tzinfo=timezone.utc)


class SimLive:
    """BTProvider behind a live-feed facade: the clock decides what exists. Bars/quotes/chains come from the last
    COMPLETED session (pre-market) or today's session (intraday); nothing later is ever returned."""

    name = "simlive"

    def __init__(self, market: BTMarket, now: Any) -> None:
        self.m = market
        self.p = BTProvider(market)
        self.now = now
        self.fail: dict[str, Exception] = {}          # symbol -> exception to raise (failure injection)
        self.fail_once: dict[str, Exception] = {}
        self.fail_quote: dict[str, Exception] = {}     # symbol -> exception raised by expirations() only (candidate stage)
        self.stale_quote: set[str] = set()
        self.malformed_chain: set[str] = set()
        self.calls = 0

    def session(self) -> date:
        n = self.now()
        d = n.astimezone(mcal.MARKET_TZ).date()
        last = max(x for x in self.m.days if x <= d)
        if last == d and n < mcal.session_open(d):
            last = max(x for x in self.m.days if x < d)
        return last

    def _check(self, symbol: str) -> None:
        self.calls += 1
        if symbol in self.fail_once:
            raise self.fail_once.pop(symbol)
        if symbol in self.fail:
            raise self.fail[symbol]

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        self._check(symbol)
        return self.p.bars(symbol, start, min(end, self.session()))

    def spot(self, symbol: str, as_of: date) -> float:
        self._check(symbol)
        return self.p.spot(symbol, self.session())

    def quote(self, symbol: str, as_of: date) -> dict[str, float]:
        self._check(symbol)
        q = dict(self.p.quote(symbol, self.session()))
        close = mcal.session_close(self.session())
        q["ts"] = close - (timedelta(days=3) if symbol in self.stale_quote else timedelta(minutes=1))
        return q

    def expirations(self, underlying: str, as_of: date, max_dte: int = 120) -> list[date]:
        self._check(underlying)
        if underlying in self.fail_quote:
            raise self.fail_quote[underlying]
        return self.p.expirations(underlying, self.session(), max_dte)

    def chain(self, underlying: str, expiration: date, as_of: date) -> pd.DataFrame:
        self._check(underlying)
        c = self.p.chain(underlying, expiration, self.session())
        if underlying in self.malformed_chain:
            c = c[c["right"] == "call"].drop(columns=["bid"])         # half a chain, a column missing
        return c


class RawSim(SimLive):
    """Like SimLive, but bars are NOT clipped by the clock: the provider returns whatever history exists up to the
    requested ``end`` -- including the future, if the market object has it. Only the PIPELINE can prevent a leak."""

    def bars(self, symbol: str, start: date, end: date, timespan: str = "day") -> pd.DataFrame:
        self._check(symbol)
        return self.p.bars(symbol, start, end)


def future_variants(session: date, seed: int = 99) -> tuple[BTMarket, BTMarket]:
    """(truncated, garbage): the same market up to ``session``; one has nothing after it, the other has garbage after it."""
    import copy

    import numpy as np

    base = BTMarket(seed=7, n_per_kind=1)
    trunc, junk = copy.deepcopy(base), copy.deepcopy(base)
    rng = np.random.default_rng(seed)
    for m in (trunc, junk):
        for sym in list(m._bars):
            b = m._bars[sym]
            fut = b.index.date > session
            if m is trunc:
                m._bars[sym] = b[~fut]
                m._iv[sym] = m._iv[sym][~fut]
            else:
                g = b.copy()
                g.loc[fut, ["open", "high", "low", "close"]] *= rng.lognormal(0.4, 0.8, (int(fut.sum()), 1))
                g.loc[fut, "volume"] *= 50
                m._bars[sym] = g
                iv = m._iv[sym].copy()
                iv[fut] = rng.uniform(0.05, 3.0, int(fut.sum()))
                m._iv[sym] = iv
    trunc.days = [d for d in trunc.days if d <= session]
    trunc.index = trunc.index[trunc.index.date <= session]
    return trunc, junk


@dataclasses.dataclass
class World:
    root: Path
    config: Any
    pipeline: Pipeline
    broker: FakeBroker
    provider: SimLive
    market: BTMarket
    clock: dict[str, datetime]
    sent: list[Any]

    def set_now(self, t: datetime) -> None:
        self.clock["now"] = t


def build_world(root: Path, now: datetime = PREMARKET, market: BTMarket | None = None, settings_patch: dict | None = None,
                naked: bool = False, raw: bool = False) -> World:
    logging.getLogger("adesk").setLevel(logging.CRITICAL)
    root.mkdir(parents=True, exist_ok=True)
    s = yaml.safe_load((ROOT / "settings.yaml").read_text())
    s["analyst"]["enabled"] = False
    s["loop"] = {**(s.get("loop") or {}), "retry_backoff_seconds": 0.0, "max_option_candidates": 4}
    for k, v in (settings_patch or {}).items():
        s.setdefault(k, {}).update(v)
    (root / "settings.yaml").write_text(yaml.safe_dump(s))
    (root / ".env").write_text("".join(f"{k}={v}\n" for k, v in DUMMY_ENV.items()))
    cfg = load_config(root / "settings.yaml", root / ".env", environ={**DUMMY_ENV, "TS_ACCOUNT_ID": "SIM1234567"})
    m = market or BTMarket(seed=7, n_per_kind=1)
    clock = {"now": now}
    nowf = lambda: clock["now"]
    prov = (RawSim if raw else SimLive)(m, nowf)
    from track_fakes import default_positions

    b = FakeBroker(positions=[p for p in default_positions() if naked or not p["Symbol"].startswith("TSLA")])
    from adesk.pipeline import RetryingProvider

    screener = make_screener(RetryingProvider(prov, 3, 0.0, lambda s: None), m, top_n=6)
    eng = RegimeEngine(RegimeConfig(n_fit_restarts=2, train_lookback_days=756, min_train_days=378, proxy="SPY", retrain_frequency="quarterly"),
                       RegimeModelStore(cfg.path("paths.model_dir") / "regime"))
    sent: list[Any] = []

    class Sink(Channels):
        def deliver(self, msg):  # noqa: D401 -- record instead of printing
            from adesk.report.channels import DeliveryResult

            sent.append(msg)
            return [DeliveryResult("test", True, "")]

    ch = Sink({"channels": {}}, root / "reports")
    p = Pipeline(cfg, b.client, prov, screener=screener, channels=ch, sectors=m.sectors, now=nowf, sleep=lambda s: None, regime_engine=eng)
    from adesk.track.tracks import ProviderMarker

    p.marker = ProviderMarker(BTProvider(m))
    return World(root, cfg, p, b, prov, m, clock, sent)
