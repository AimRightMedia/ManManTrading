"""Trust anchor #1 -- the pipeline-wide look-ahead invariant.

The same pre-market cycle is run against two markets that are identical up to the last completed session: one has
NOTHING after it, the other has GARBAGE after it, served by a provider that does not clip history. Features,
regimes, factors (the screen) and the final slate must be identical. Any difference is a leak.
"""

from __future__ import annotations

import numpy as np
import pytest

from loop_sim import PREMARKET, build_world, future_variants

SESSION = PREMARKET.date().replace(day=24)          # pre-market Wed 2026-11-25 -> last completed session Tue 2026-11-24


def _fingerprint(rep):
    slate = rep.outputs.get("slate")
    entries = [(e.rank, e.symbol, e.kind, e.sleeve, e.strategy, round(e.conviction, 9), round(e.quant_conviction, 9),
                tuple((l["right"], l["strike"], str(l["expiration"]), l["quantity"]) for l in e.trade.get("legs", [])),
                round(float(e.trade.get("entry", 0) or 0), 9), round(float(e.trade.get("stop", 0) or 0), 9)) for e in (slate.entries if slate else [])]
    regime = rep.outputs.get("regime") or {"label": None, "probabilities": {}}
    decisions = [{k: v for k, v in d.items() if k not in ("cycle_id", "recommendation_id")} for d in rep.decisions]
    return {"regime": (regime["label"], {k: round(v, 9) for k, v in regime["probabilities"].items()}),
            "decisions": decisions, "slate": entries, "dropped": [(d["symbol"], d["stage"]) for d in (slate.dropped if slate else [])]}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    trunc, junk = future_variants(SESSION)
    out = {}
    for name, m in (("truncated", trunc), ("garbage_future", junk)):
        w = build_world(tmp_path_factory.mktemp(name), market=m, raw=True)
        out[name] = (w, w.pipeline.run_cycle("premarket"))
    return out


def test_garbage_future_really_is_there(runs):
    w, _ = runs["garbage_future"]
    b = w.market.bars("SPY")
    assert (b.index.date > SESSION).sum() > 0                                       # the provider COULD serve future bars


def test_slate_identical_regardless_of_future_data(runs):
    a, b = (_fingerprint(r) for _, r in runs.values())
    assert runs["truncated"][1].ok and runs["garbage_future"][1].ok
    assert a["slate"], "need a non-empty slate for the invariant to mean anything"
    assert a["regime"] == b["regime"]                                               # regime + probabilities
    assert a["decisions"] == b["decisions"]                                         # every per-symbol decision (factors / screen)
    assert a["slate"] == b["slate"] and a["dropped"] == b["dropped"]                # the final slate


def test_features_identical(runs):
    from adesk.pipeline import CycleReport
    from adesk.regime.engine import prepare

    feats = []
    for w, _ in runs.values():
        end = w.pipeline._data_end(CycleReport("premarket", "x", PREMARKET.date(), PREMARKET))
        bars = w.pipeline.provider.bars("SPY", SESSION.replace(year=2020), end)
        usable, _ = prepare(bars, w.pipeline.regime_engine().config)
        feats.append(usable)
    assert feats[0].index.equals(feats[1].index) and np.allclose(feats[0].to_numpy(), feats[1].to_numpy(), equal_nan=True)


def test_negative_control_requesting_todays_bar_leaks(tmp_path):
    """Prove the test can fail: with the old behaviour (bars requested up to TODAY at 08:30) the garbage leaks."""
    trunc, junk = future_variants(SESSION)
    fps = []
    for name, m in (("t", trunc), ("g", junk)):
        w = build_world(tmp_path / name, market=m, raw=True)
        w.pipeline._data_end = lambda rep: rep.as_of
        fps.append(_fingerprint(w.pipeline.run_cycle("premarket")))
    assert fps[0] != fps[1]
