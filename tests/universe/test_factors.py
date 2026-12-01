"""Checkpoint 2: factor library, cross-sectional ranks, and the point-in-time proof."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.universe.factors import FACTORS, rank_factors
from universe_helpers import TODAY, make_screener
from universe_sim import SimProvider

D = date(2026, 6, 15)


class TruncatedProvider(SimProvider):
    """Data after ``cutoff`` does not exist."""

    def __init__(self, market, cutoff):
        super().__init__(market)
        self.cutoff = cutoff

    def bars(self, symbol, start, end, timespan="day"):
        return super().bars(symbol, start, min(end, self.cutoff), timespan)


class GarbageFutureProvider(SimProvider):
    """Every bar after ``cutoff`` is replaced with random garbage."""

    def __init__(self, market, cutoff):
        super().__init__(market)
        self.cutoff = cutoff

    def bars(self, symbol, start, end, timespan="day"):
        b = super().bars(symbol, start, end, timespan).copy()
        after = b.index.date > self.cutoff
        rng = np.random.default_rng(abs(hash(symbol)) % 2**32)
        b.loc[after, ["open", "high", "low", "close"]] *= rng.uniform(0.3, 3.0, size=(after.sum(), 1))
        b.loc[after, "volume"] *= 100
        return b


def test_every_factor_computed_and_ranked(screener):
    raw, ranks, uni = screener.factor_table(TODAY)
    assert set(raw.columns) == set(FACTORS) and set(raw.index) == set(uni.equity)
    core = [f for f in FACTORS if FACTORS[f].group != "options" and f != "rs_sector"]
    assert raw[core].notna().mean().min() > 0.9
    vals = ranks.to_numpy().ravel()
    vals = vals[np.isfinite(vals)]
    assert ((vals > 0) & (vals < 100)).all()
    for f in ranks:                                  # ranks are uniform percentiles
        r = ranks[f].dropna()
        if len(r) > 3:
            assert r.mean() == pytest.approx(50.0, abs=1e-9)
    grp = lambda p, f: ranks.loc[[s for s in ranks.index if s.startswith(p)], f].mean()
    assert grp("TRND", "momentum") > grp("FALL", "momentum") + 30            # archetypes order as constructed
    assert grp("TRND", "ma_alignment") > grp("FALL", "ma_alignment") + 30
    assert grp("CALM", "low_vol") > 75 and grp("CHOP", "low_vol") < 40
    assert grp("DIP", "oversold_z") > 75 and grp("DIP", "oversold_rsi") > 70


def test_point_in_time_truncated_vs_full(market):
    full = make_screener(SimProvider(market), market)
    trunc = make_screener(TruncatedProvider(market, D), market)
    raw_f, rank_f, _ = full.factor_table(D)
    raw_t, rank_t, _ = trunc.factor_table(D)
    pd.testing.assert_frame_equal(raw_t, raw_f, check_exact=True)
    pd.testing.assert_frame_equal(rank_t, rank_f, check_exact=True)


def test_point_in_time_garbage_future(market):
    full = make_screener(SimProvider(market), market)
    poisoned = make_screener(GarbageFutureProvider(market, D), market)
    pd.testing.assert_frame_equal(poisoned.factor_table(D)[0], full.factor_table(D)[0], check_exact=True)
    pd.testing.assert_frame_equal(poisoned.builder.build_universe(D).table, full.builder.build_universe(D).table, check_exact=True)


def test_factors_scale_invariant_under_split_readjustment(market):
    """A later split rescales all earlier adjusted prices; factor values must not move."""
    class Rescaled(SimProvider):
        def bars(self, symbol, start, end, timespan="day"):
            b = super().bars(symbol, start, end, timespan).copy()
            if symbol == "TRND0":
                b[["open", "high", "low", "close"]] *= 0.1
                b["volume"] *= 10
            return b
    a = make_screener(SimProvider(market), market).factor_table(D)
    b = make_screener(Rescaled(market), market).factor_table(D)
    np.testing.assert_allclose(b[0].loc["TRND0"].to_numpy(dtype=float), a[0].loc["TRND0"].to_numpy(dtype=float), rtol=1e-9, equal_nan=True)
    pd.testing.assert_frame_equal(b[1], a[1])


def test_rank_factors():
    raw = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [5.0, 5.0, 1.0, 2.0]}, index=list("wxyz"))
    r = rank_factors(raw)
    assert list(r["a"].iloc[:3].round(4)) == [round(100 / 6, 4), 50.0, round(500 / 6, 4)] and np.isnan(r["a"]["z"])
    assert r["b"]["w"] == r["b"]["x"]                                   # ties averaged
    assert rank_factors(pd.DataFrame({"a": [7.0]}))["a"].iloc[0] == 50.0
