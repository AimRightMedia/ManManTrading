"""Phase 1: causal features, warm-up, train-only standardization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adesk.regime.features import DEFAULT_FEATURES, Standardizer, compute_features, warmup_bars


def test_no_nans_after_warmup(sim):
    bars, _ = sim
    f = compute_features(bars)
    w = warmup_bars()
    assert w == 252
    assert f.iloc[w - 1:].notna().all().all()
    assert f.iloc[: w - 1].isna().any(axis=1).all()
    assert list(f.columns) == list(DEFAULT_FEATURES)


def test_features_are_causal_truncation(sim):
    bars, _ = sim
    full = compute_features(bars)
    for cut in (300, 700, 1000):
        part = compute_features(bars.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=True)


def test_features_ignore_future_garbage(sim):
    bars, _ = sim
    cut = 800
    garbage = bars.copy()
    rng = np.random.default_rng(0)
    garbage.iloc[cut:] = garbage.iloc[cut:] * rng.uniform(0.2, 5.0, size=garbage.iloc[cut:].shape)
    pd.testing.assert_frame_equal(compute_features(garbage).iloc[:cut], compute_features(bars).iloc[:cut], check_exact=True)


def test_vix_term_is_optional_and_past_aligned(sim):
    bars, _ = sim
    with pytest.raises(ValueError, match="optional"):
        compute_features(bars, ["vix_term"])
    vix = pd.Series(np.linspace(15, 30, len(bars)), index=bars.index)
    vix3m = pd.Series(20.0, index=bars.index)
    # the external series is stamped at midnight: only the SAME day's or earlier value may be used
    vix_mid = vix.copy(); vix_mid.index = vix.index.normalize()
    f = compute_features(bars, ["vix_term"], vix_mid, vix3m.set_axis(vix3m.index.normalize()))
    assert np.allclose(f["vix_term"].to_numpy(), np.log(vix / 20.0).to_numpy())


def test_standardizer_uses_train_stats_only(sim):
    bars, _ = sim
    f = compute_features(bars).dropna()
    train, test = f.iloc[:400], f.iloc[400:]
    st = Standardizer.fit(train)
    z_train = st.transform(train)
    assert np.allclose(z_train.mean(), 0, atol=1e-9) and np.allclose(z_train.std(ddof=0), 1, atol=1e-9)
    pd.testing.assert_series_equal(st.mean, train.mean())
    assert not np.allclose(st.transform(test).mean(), 0, atol=1e-3)   # NOT re-centered on test data
    with pytest.raises(ValueError):
        Standardizer.fit(compute_features(bars).iloc[:300])  # warm-up NaNs rejected
