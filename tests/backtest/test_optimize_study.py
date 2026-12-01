"""Checkpoints 1-4 of the optimizer at test scale (2 folds, 3 configurations, one variant)."""

import json
import tempfile
from datetime import date
from pathlib import Path

import pytest

from adesk.backtest.opt_report import PROVENANCE_BEGIN
from adesk.backtest.opt_study import objective_from_settings, run_study
from adesk.backtest.runner import _components
from adesk.config import load_config
from conftest import DUMMY_ENV, SETTINGS_PATH
from opt_helpers import sim_context


@pytest.fixture(scope="module")
def study():
    from adesk.logging_setup import setup_logging
    setup_logging(log_dir=Path(tempfile.mkdtemp()), console=False)
    cfg = load_config(SETTINGS_PATH, Path("/nonexistent.env"), environ=DUMMY_ENV)
    o = cfg.section("optimize")
    ctx, m = sim_context(date(2019, 1, 2), date(2021, 1, 29), 252, 126, n_per_kind=1, objective=objective_from_settings(o))
    out = Path(tempfile.mkdtemp(prefix="optstudy-"))
    lines = []
    res = run_study(ctx, m.bars("SPY")["close"], o, out, 3, 2, _components(cfg)["strategy"], out / "settings.optimized.yaml", SETTINGS_PATH,
                    synthetic=True, data_label="SYNTHETIC test data", environ=DUMMY_ENV, emit=lines.append, variant_names=["swing"])
    print("\n".join(lines))
    return res, out, ctx


def test_check1_objective_and_invalid(study):
    res, _, _ = study
    assert res["crash_eval"]["valid"] is False and "full-stop ceiling" in res["crash_eval"]["reason"]
    valid = [e.metrics["score"] for e in res["hand"] if e.metrics["valid"]]
    assert len(valid) >= 2 and res["runtime"]["total"] > 0 and res["runtime"]["full_grid_nested_instead"] > res["runtime"]["nested"]


def test_check2_nested_fixed_leaky_on_identical_windows(study):
    res, out, ctx = study
    n, f, lk = res["nested"].oos, res["fixed"], res["leaky"]
    assert list(n.curve.index) == list(f.curve.index) == list(lk.curve.index)
    for c, fold in zip(res["nested"].choices, ctx.folds):                     # choices made from in-sample data only
        assert c["is"] == f"{fold.is_start}..{fold.is_end}" and fold.is_end < fold.oos_start
    assert lk.metrics["score"] >= n.metrics["score"]                           # the leak flatters: the measured overfit premium
    assert res["compare"]["overfit_premium_score"] >= 0 and res["compare"]["verdict"]
    log = [json.loads(l) for l in (out / "evaluations.jsonl").read_text().splitlines()]
    kinds = {r["kind"] for r in log}
    assert {"in_sample", "nested_oos", "fixed_default", "leaky_global", "sensitivity"} <= kinds
    assert sum(r["kind"] == "in_sample" and r["variant"] == "default" for r in log) == 3 * len(ctx.folds)


def test_check3_variant_matrix_with_confidence(study):
    res, _, _ = study
    vt, sig = res["variant_table"], res["variant_sig"]
    assert {"swing", "blended / regime-selected (reference)"} <= set(vt.index)
    assert {"trades", "trades_per_year", "avg_holding_days", "sharpe"} <= set(vt.columns)
    assert "distinguishable" in sig.columns and len(res["variant_regimes"]) == len(vt)


def test_check4_robustness_and_written_settings(study):
    res, out, _ = study
    dims = {d.name for d in res["space"].dims}
    assert set(res["flags"]) == dims and set(res["sensitivity"]["dimension"]) == dims
    mc = res["monte_carlo"]
    if "max_dd_p5" in mc:
        assert mc["max_dd_p5"] <= mc["max_dd_p50"] <= mc["max_dd_p95"] and mc["final_return_p5"] <= mc["final_return_p95"]
    assert len(res["stress"]) >= 3
    text = (out / "settings.optimized.yaml").read_text()
    assert text.startswith(PROVENANCE_BEGIN) and "monte_carlo_max_dd" in text and "out_of_sample_span" in text
    load_config(out / "settings.optimized.yaml", Path("/nonexistent.env"), environ=DUMMY_ENV)    # the system loads it cleanly
    assert PROVENANCE_BEGIN not in SETTINGS_PATH.read_text()                                     # live settings untouched


def test_final_config_follows_the_checkpoint2_verdict(study):
    res, _, _ = study
    if res["compare"]["prefer_defaults"]:
        assert res["final"] == res["space"].default()      # never adopt a search result the verdict rejected
    else:
        assert res["final"] == res["nested"].final_params
    assert "raw_score" in res["sensitivity"].columns
