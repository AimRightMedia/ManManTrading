"""Phase 2: fit, label ordering, prediction, filter correctness, no smoothing in signals."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from adesk.regime.engine import prepare
from adesk.regime.hmm_regime import FittedRegimeModel, RegimeConfig, fit_regime_model


@pytest.fixture(scope="module")
def fitted(sim, fast_config):
    bars, truth = sim
    usable, rets = prepare(bars, fast_config)
    train = usable.iloc[:800]
    return fit_regime_model(train, rets.loc[train.index], fast_config), usable, rets, truth


def test_labels_ordered_by_mean_return(fitted):
    m, *_ = fitted
    st = m.state_stats
    assert list(st.index) == ["crash", "bear", "range", "bull", "euphoria"]
    assert np.all(np.diff(st["mean_daily_return"].to_numpy()) >= 0)
    assert st.loc["crash", "ann_vol"] > st.loc["bull", "ann_vol"]
    for col in ("ann_return", "ann_vol", "avg_duration_bars", "expected_duration_bars", "occupancy"):
        assert col in st
    assert m.transmat.shape == (5, 5) and np.allclose(m.transmat.sum(axis=1), 1)


def test_predict_regime(fitted):
    m, usable, *_ = fitted
    p = m.predict_regime(usable.iloc[:900])
    assert p.label in m.labels and abs(sum(p.probabilities.values()) - 1) < 1e-9
    assert p.confidence == max(p.probabilities.values()) and p.label == max(p.probabilities, key=p.probabilities.get)
    assert p.actionable == (p.confidence >= m.config.min_confidence)
    assert p.as_of == usable.index[899]


def test_forward_filter_matches_hmmlearn_at_sequence_end(fitted):
    """Filtered p(z_t|x_1..t) equals the smoothed posterior of the prefix ending at t."""
    m, usable, *_ = fitted
    X = m.standardizer.transform(usable.iloc[:600][list(m.config.features)]).to_numpy()
    ours = m.filter(usable.iloc[:600]).to_numpy()
    for t in (0, 10, 250, 599):
        ref = m.hmm.predict_proba(X[: t + 1])[-1][m.state_order]
        np.testing.assert_allclose(ours[t], ref, atol=1e-8)


def test_persistence_roundtrip(fitted, tmp_path):
    m, usable, *_ = fitted
    path = m.save(tmp_path / "m.pkl")
    assert path.with_suffix(".json").exists()
    m2 = FittedRegimeModel.load(path)
    np.testing.assert_array_equal(m.filter(usable.iloc[:700]).to_numpy(), m2.filter(usable.iloc[:700]).to_numpy())


def test_label_count_must_match_states():
    with pytest.raises(ValueError):
        RegimeConfig(n_states=4)
    RegimeConfig(n_states=3, labels=("bear", "range", "bull"))


def test_no_smoothing_used_outside_visualization():
    """Viterbi / forward-backward must never feed signals."""
    regime_dir = Path(__file__).resolve().parents[2] / "adesk" / "regime"
    banned = {"predict", "predict_proba", "decode", "score_samples"}
    offenders = []
    for path in regime_dir.glob("*.py"):
        tree = ast.parse(path.read_text())
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name != "smoothed_path_for_visualization":
                for node in ast.walk(fn):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                        offenders.append(f"{path.name}:{fn.name}:{node.func.attr}")
    assert not offenders, offenders
