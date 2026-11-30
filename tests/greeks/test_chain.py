"""Checkpoint 3: enrichment, smile, probabilities, IV rank (incl. look-ahead)."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from adesk.data import calendar as mcal
from adesk.greeks.black_scholes import bs_greeks
from adesk.greeks.chain import (
    atm_iv, constant_maturity_iv, enrich_chain, iv_percentile, iv_percentile_series, iv_rank, iv_rank_series, otm_smile, year_fraction,
)
from adesk.greeks.probability import prob_above, prob_itm, prob_touch
from adesk.greeks.rates import ConstantRate, CurveRate, DividendYields, rate_source_from_settings, simple_to_continuous
from chain_sim import AS_OF, Q, R, S0, VALUATION, make_chain

NY = mcal.MARKET_TZ


@pytest.fixture(scope="module")
def enriched():
    return enrich_chain(make_chain(), S0, ConstantRate(R), Q, valuation_time=VALUATION)


def test_time_convention():
    assert year_fraction(datetime(2026, 12, 18, 15, 45, tzinfo=NY), date(2026, 12, 18)) == pytest.approx(15 * 60 / (365 * 86400))
    assert year_fraction(datetime(2026, 12, 17, 16, 0, tzinfo=NY), date(2026, 12, 18)) == pytest.approx(1 / 365)
    assert year_fraction(datetime(2026, 12, 19, 9, 0, tzinfo=NY), date(2026, 12, 18)) == 0.0
    with pytest.raises(ValueError):
        year_fraction(datetime(2026, 12, 1), date(2026, 12, 18))


def test_enrich_recovers_true_iv_and_flags_failures(enriched):
    e = enriched
    for col in ("T", "mid", "iv", "iv_ok", "iv_reason", "delta", "gamma", "theta", "vega", "rho", "prob_itm"):
        assert col in e
    ok = e[e["iv_ok"]]
    # OTM quotes (the clean read of the smile) recover the true IV to within cent-rounding noise
    sm = otm_smile(e).merge(e[["expiration", "strike", "right", "true_iv", "iv"]], on=["expiration", "strike", "iv"])
    near = sm[sm["moneyness"].abs() < 0.10]
    assert (near["iv"] - near["true_iv"]).abs().max() < 0.005
    # deep ITM: vega is tiny, so a 1-cent rounding moves IV a lot -- still bounded, never NaN-silently
    assert (ok["iv"] - ok["true_iv"]).abs().median() < 0.002
    assert ok["iv"].between(0.01, 5.0).all() and ok[["delta", "gamma", "theta", "vega"]].notna().all().all()
    bad = e[~e["iv_ok"]]
    # crossed quote -> no_price; deep-ITM mids rounded to cents below the forward-intrinsic bound,
    # and the stale ATM quote -> below_intrinsic. Flagged, never forced.
    assert {"below_intrinsic", "no_price"} <= set(bad["iv_reason"])
    stale = e[(e["strike"] == 600.0) & (e["right"] == "call") & (e["bid"] == 0.10)]
    assert len(stale) == 1 and stale["iv_reason"].iloc[0] == "below_intrinsic"
    assert bad[["delta", "gamma"]].isna().all().all() and not bad["tradeable"].any()
    assert bad["untradeable_reason"].str.contains("iv_").all()


def test_deltas_monotone_and_smooth(enriched):
    e = enriched[enriched["iv_ok"]]
    exp = sorted(set(e["expiration"]))[1]
    calls = e[(e["expiration"] == exp) & (e["right"] == "call")].sort_values("strike")
    d = calls["delta"].to_numpy()
    assert d[0] > 0.95 and d[-1] < 0.05
    assert np.all(np.diff(d) < 1e-3)                    # non-increasing (deep-ITM IV noise wiggles < 1e-3)
    per_dollar = np.abs(np.diff(d)) / np.diff(calls["strike"].to_numpy())   # flagged strikes leave gaps
    assert per_dollar.max() * 5 < 0.12                                              # no jumps (per $5 of strike)
    puts = e[(e["expiration"] == exp) & (e["right"] == "put")].sort_values("strike")
    assert np.all(np.diff(puts["delta"].to_numpy()) < 1e-3) and puts["delta"].between(-1, 0).all()


def test_smile_has_put_skew(enriched):
    sm = otm_smile(enriched)
    exp = sorted(set(sm["expiration"]))[1]
    s = sm[sm["expiration"] == exp].set_index("strike")["iv"]
    f = sm[sm["expiration"] == exp]["forward"].iloc[0]
    atm_k = min(s.index, key=lambda k: abs(k - f))
    assert s.loc[540.0] > s.loc[atm_k] + 0.02                                     # downside puts richer
    assert s.loc[atm_k] < s.loc[s.index.max()] or s.loc[660.0] < s.loc[540.0]        # smile/skew shape
    atm = atm_iv(enriched)
    assert len(atm) >= 3 and atm["atm_iv"].between(0.12, 0.2).all()
    cm = constant_maturity_iv(atm, 30)
    assert atm["atm_iv"].min() <= cm <= atm["atm_iv"].max()


def test_prob_itm_for_020_delta_put_is_near_20pct(enriched):
    e = enriched[enriched["iv_ok"] & (enriched["right"] == "put") & (enriched["dte"].between(25, 50))]
    row = e.iloc[(e["delta"].abs() - 0.20).abs().argmin()]
    assert abs(row["delta"] + 0.20) < 0.02
    assert row["prob_itm"] == pytest.approx(0.20, abs=0.03)
    assert row["prob_itm"] > abs(row["delta"])          # N(-d2) > e^{-qT} N(-d1): slightly above |delta|


def test_probabilities_consistent():
    S, K, T, r, q, s = 100.0, 95.0, 0.25, 0.04, 0.01, 0.25
    pc, pp = prob_itm(S, K, T, r, q, s, "call"), prob_itm(S, K, T, r, q, s, "put")
    assert pc + pp == pytest.approx(1.0) and pc == pytest.approx(prob_above(S, K, T, r, q, s))
    assert prob_touch(S, 110, T, r, q, s, "call") == pytest.approx(min(2 * prob_itm(S, 110, T, r, q, s, "call"), 1.0))
    exact = prob_touch(S, 110, T, 0.0, 0.0, s, "call", method="exact")
    assert exact == pytest.approx(2 * prob_itm(S, 110, T, 0.0, 0.0, s, "call"), abs=0.02)   # ~2x with small drift
    assert prob_touch(S, 90, T, r, q, s, "put", method="exact") > prob_itm(S, 90, T, r, q, s, "put")
    # Monte-Carlo check of the exact barrier formula
    rng = np.random.default_rng(0)
    n, steps = 20000, 400
    dt = T / steps
    z = rng.standard_normal((n, steps))
    paths = S * np.exp(np.cumsum((r - q - 0.5 * s * s) * dt + s * np.sqrt(dt) * z, axis=1))
    # Brownian-bridge correction: probability of crossing BETWEEN monitoring steps (continuous touch)
    B, logp = 110.0, np.log(np.concatenate([np.full((n, 1), S), paths], axis=1))
    a, b = np.log(B) - logp[:, :-1], np.log(B) - logp[:, 1:]
    p_cross = np.where((a > 0) & (b > 0), np.exp(-2 * a * b / (s * s * dt)), 1.0)
    mc = (1 - np.prod(1 - p_cross, axis=1)).mean()
    assert prob_touch(S, 110, T, r, q, s, "call", method="exact") == pytest.approx(mc, abs=0.02)
    assert prob_itm(100, 100, 0.0, r, q, s, "call") == 0.0 and prob_itm(101, 100, 0.0, r, q, s, "call") == 1.0


def test_rate_sources():
    assert ConstantRate(0.05).rate(2.0) == 0.05
    c = CurveRate([0.25, 1.0], [0.04, 0.03])
    assert c.rate(0.1) == 0.04 and c.rate(0.625) == pytest.approx(0.035) and c.rate(5) == 0.03
    assert simple_to_continuous(0.05, 1.0) == pytest.approx(math.log(1.05))
    assert rate_source_from_settings({"risk_free": {"source": "curve", "curve": {1.0: 0.03, 0.25: 0.04}}}).rate(0.25) == 0.04
    assert DividendYields({"SPY": 0.013}).q("spy") == 0.013 and DividendYields().q("XYZ") == 0.0


# -- IV rank -------------------------------------------------------------------------
def _iv_series(n=600, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n, tz=NY)
    x = 0.18 + np.cumsum(rng.normal(0, 0.004, n))
    return pd.Series(np.clip(x, 0.08, 0.8), index=idx)


def test_iv_rank_extremes():
    s = _iv_series(300)
    hi = pd.concat([s, pd.Series([s.max() + 0.05], index=[s.index[-1] + pd.Timedelta(days=1)])])
    lo = pd.concat([s, pd.Series([s.min() - 0.02], index=[s.index[-1] + pd.Timedelta(days=1)])])
    assert iv_rank(hi, 252) == 100.0 and iv_rank(lo, 252) == 0.0
    assert iv_percentile(hi, 252) == 100.0 and iv_percentile(lo, 252) == 0.0
    flat = pd.Series(0.2, index=s.index)
    assert math.isnan(iv_rank(flat, 252))                       # undefined -> NaN, never a fake 0/100
    assert math.isnan(iv_rank(s.iloc[:100], 252))               # too little history -> NaN


def test_iv_rank_no_lookahead():
    s = _iv_series(700)
    full_rank, full_pct = iv_rank_series(s, 252), iv_percentile_series(s, 252)
    for d in (s.index[300], s.index[450], s.index[-1]):
        assert iv_rank(s.loc[:d], 252) == full_rank.loc[d]
        assert iv_percentile(s.loc[:d], 252) == full_pct.loc[d]
    # future spikes cannot change a past rank
    d = s.index[400]
    spiked = s.copy(); spiked.loc[spiked.index > d] = 5.0
    assert iv_rank_series(spiked, 252).loc[d] == full_rank.loc[d]
