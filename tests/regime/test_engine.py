"""Checkpoint 4: rolling retrain, label stability, persistence, diagnostics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from adesk.regime.engine import (
    RegimeEngine, RegimeModelStore, current_run_length, needs_retrain, plot_regimes, prepare,
    realtime_regime_series, retrain_dates, transition_diagnostics,
)


@pytest.fixture(scope="module")
def run(sim, fast_config):
    return realtime_regime_series(sim[0], fast_config)


def test_retrain_schedule_monthly(sim, fast_config):
    usable, _ = prepare(sim[0], fast_config)
    rd = retrain_dates(usable.index, "monthly", 250)
    assert rd[0] == usable.index[249]
    assert all(a.month != b.month or a.year != b.year for a, b in zip(rd, rd[1:]))
    for r in rd[1:]:
        prev = usable.index[usable.index.get_loc(r) - 1]
        assert (prev.year, prev.month) != (r.year, r.month)      # first bar of its month
    assert retrain_dates(usable.index, "quarterly", 250)[1].month in (1, 4, 7, 10)


def test_rolling_retrain_on_schedule_and_no_gaps(sim, fast_config, run):
    usable, _ = prepare(sim[0], fast_config)
    rd = retrain_dates(usable.index, "monthly", fast_config.min_train_days)
    assert [m.train_end for m in run.models] == rd
    assert all(len(usable.loc[m.train_start:m.train_end]) <= fast_config.train_lookback_days for m in run.models)
    expected_index = usable.index[usable.index.get_loc(rd[0]):]
    assert run.series.index.equals(expected_index)                  # no gaps, no duplicates
    assert run.series["label"].notna().all()
    probs = run.series.filter(like="p_")
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_labels_stay_consistent_across_refits(run):
    lc = run.label_consistency()
    assert lc["monotone_returns"].all()
    assert (lc["crash_ann_ret"] < lc["euphoria_ann_ret"]).all()
    # Where the worst state really is a crash, it is also the most volatile.
    earned = lc[~lc["semantic_warning"]]
    assert len(earned) >= 10
    vols = earned[[c for c in earned if c.endswith("_ann_vol")]]
    calm = vols[["range_ann_vol", "bull_ann_vol", "euphoria_ann_vol"]].max(axis=1)
    assert (vols["crash_ann_vol"] > calm).all()           # crash is a stress state (top 2 with bear)
    # Where the window had no stress episode, the model says so instead of pretending.
    benign = lc[lc["semantic_warning"]]
    bv = benign[[c for c in benign if c.endswith("_ann_vol")]]
    weak_vol = bv["crash_ann_vol"] < 1.25 * bv.drop(columns="crash_ann_vol").median(axis=1)
    assert ((benign["crash_ann_ret"] > -0.15) | weak_vol).all()


def test_crash_regime_aligns_with_drawdowns(sim, run):
    bars, truth = sim
    close = bars["close"].reindex(run.series.index)
    dd = close / close.cummax() - 1
    lab = run.series["label"]
    assert dd[lab == "crash"].mean() < dd.mean() - 0.05
    fwd = np.log(close).diff()
    assert fwd[lab == "crash"].mean() < 0 < fwd[lab.isin(["bull", "euphoria"])].mean()
    t = truth.reindex(lab.index)
    stressed = t.isin(["crash", "bear"])
    assert lab[stressed].isin(["crash", "bear"]).mean() > 0.5


def test_engine_live_refit_on_schedule_and_persistence(sim, fast_config, tmp_path):
    bars, _ = sim
    store = RegimeModelStore(tmp_path / "models")
    eng = RegimeEngine(replace(fast_config, proxy="SPY"), store)
    upto = bars.loc[:"2022-06-15"]
    state, diag = eng.update(upto)
    assert len(store.history("SPY")) == 1 and state.label in eng.config.labels
    assert state.as_of.date().isoformat() == "2022-06-15" and 0 < state.confidence <= 1
    assert abs(sum(state.probabilities.values()) - 1) < 1e-9 and diag["transmat"].shape == (5, 5)
    eng.update(bars.loc[:"2022-06-24"])                                  # same month: no refit
    assert len(store.history("SPY")) == 1
    s3, d3 = eng.update(bars.loc[:"2022-07-05"])                         # new month: refit + persist
    assert len(store.history("SPY")) == 2 and d3["model_id"] == "SPY@2022-07-05"
    assert store.load_latest("SPY").model_id == "SPY@2022-07-05"
    with pytest.raises(ValueError):
        eng.update(bars.loc[:"2022-06-30"])                                # model newer than data


def test_needs_retrain(run):
    m = run.models[3]
    assert not needs_retrain(m, m.train_end + pd.Timedelta(days=3)) or m.train_end.day > 25
    assert needs_retrain(m, m.train_end + pd.Timedelta(days=40))
    assert needs_retrain(None, m.train_end)


def test_over_persistence_warning(run):
    m = run.models[-1]
    exp = m.expected_duration()
    lab = exp.idxmin()
    series = pd.Series([lab] * int(exp[lab] * m.config.duration_warning_multiple * 5 + 50))
    d = transition_diagnostics(m, series)
    assert d["warning"] and d["current_run_bars"] == len(series)
    assert transition_diagnostics(m, pd.Series([lab]))["warning"] is None
    assert current_run_length(pd.Series(["a", "b", "b"])) == 2


def test_plot(sim, run, tmp_path):
    p = plot_regimes(sim[0], run, tmp_path / "r.png", truth=sim[1])
    assert p.exists() and p.stat().st_size > 10_000
