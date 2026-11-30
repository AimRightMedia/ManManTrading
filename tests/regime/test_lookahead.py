"""Checkpoint 3: the filtered regime for a date is independent of any later data.

(a) series computed on data truncated at D, (b) full series read at D,
(c) full series with everything after D replaced by garbage -- all must be
IDENTICAL at D (exact equality, not approximate). A negative control shows
the same comparison catches the leak when smoothing is used instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adesk.regime.engine import prepare, realtime_regime_series, retrain_dates


@pytest.fixture(scope="module")
def full_run(sim, fast_config):
    bars, _ = sim
    return realtime_regime_series(bars, fast_config)


def _probe_dates(run, fast_config, sim):
    bars, _ = sim
    usable, _ = prepare(bars, fast_config)
    rd = retrain_dates(usable.index, "monthly", fast_config.min_train_days)
    s = run.series.index
    on_retrain = rd[5]
    just_before_retrain = s[s.get_loc(rd[8]) - 1]
    mid_segment = s[s.get_loc(rd[12]) + 9]
    late = s[-40]
    return [on_retrain, just_before_retrain, mid_segment, late]


def _row(run, d):
    r = run.series.loc[d]
    return r["label"], r["model_id"], r.filter(like="p_").to_numpy(dtype=float)


def test_regime_at_date_identical_truncated_vs_full(sim, fast_config, full_run):
    bars, _ = sim
    for d in _probe_dates(full_run, fast_config, sim):
        trunc = realtime_regime_series(bars.loc[:d], fast_config)
        assert trunc.series.index[-1] == d
        la, ma, pa = _row(trunc, d)
        lb, mb, pb = _row(full_run, d)
        assert (la, ma) == (lb, mb), d
        assert np.array_equal(pa, pb), (d, pa, pb)        # exact, bit-for-bit


def test_regime_at_date_ignores_garbage_future(sim, fast_config, full_run):
    bars, _ = sim
    d = _probe_dates(full_run, fast_config, sim)[2]
    rng = np.random.default_rng(1)
    poisoned = bars.copy()
    after = poisoned.index > d
    poisoned.loc[after, ["open", "high", "low", "close"]] *= rng.lognormal(0, 0.3, size=(after.sum(), 1))
    poisoned.loc[after, "volume"] *= 50
    run_p = realtime_regime_series(poisoned, fast_config)
    for day in full_run.series.loc[:d].index[-30:]:
        assert _row(run_p, day)[0] == _row(full_run, day)[0]
        assert np.array_equal(_row(run_p, day)[2], _row(full_run, day)[2])
    assert not run_p.series.loc[run_p.series.index > d, "label"].equals(full_run.series.loc[full_run.series.index > d, "label"])


def test_negative_control_smoothing_leaks(sim, fast_config, full_run):
    """The same comparison DETECTS look-ahead when smoothed posteriors are used."""
    bars, _ = sim
    usable, _ = prepare(bars, fast_config)
    model = full_run.models[10]
    start = model.train_start
    d = usable.index[usable.index.get_loc(model.train_end) + 5]
    X_until_d = model.standardizer.transform(usable.loc[start:d][list(model.config.features)]).to_numpy()
    X_more = model.standardizer.transform(usable.loc[start:][list(model.config.features)]).to_numpy()
    smoothed_trunc = model.hmm.predict_proba(X_until_d)[-1]
    smoothed_full = model.hmm.predict_proba(X_more)[len(X_until_d) - 1]
    assert not np.allclose(smoothed_trunc, smoothed_full, atol=1e-6), "smoothing should depend on the future"
    filt_trunc = model.filter(usable.loc[start:d]).to_numpy()[-1]
    filt_full = model.filter(usable.loc[start:]).to_numpy()[len(X_until_d) - 1]
    assert np.array_equal(filt_trunc, filt_full)
