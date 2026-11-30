"""Checkpoints for the HMM regime engine.

    python scripts/regime_checkpoints.py all                 # SPY from Polygon (cache-first; needs POLYGON_API_KEY)
    python scripts/regime_checkpoints.py all --synthetic     # offline synthetic market with KNOWN regimes

Uses the regime settings from settings.yaml (production configuration).
Writes the regime-vs-price chart to reports/.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from adesk.regime.engine import plot_regimes, prepare, realtime_regime_series, retrain_dates, transition_diagnostics  # noqa: E402
from adesk.regime.features import compute_features, warmup_bars  # noqa: E402
from adesk.regime.hmm_regime import RegimeConfig, fit_regime_model  # noqa: E402

pd.set_option("display.width", 200)


def load(synthetic: bool):
    settings = yaml.safe_load((ROOT / "settings.yaml").read_text())
    cfg = RegimeConfig.from_settings(settings["regime"])
    if synthetic:
        from market_sim import simulate

        bars, truth = simulate()
        return bars, truth, cfg, "synthetic"
    from adesk.config import load_config
    from adesk.data.polygon import PolygonHistorical
    from adesk.logging_setup import setup_from_config

    c = load_config()
    setup_from_config(c)
    hist = PolygonHistorical.from_config(c)
    end = date.today() - timedelta(days=1)
    # 5y of regime output needs warm-up (252) + min_train (504) bars before it
    bars = hist.get_historical_bars(cfg.proxy, end - timedelta(days=int(365.25 * 8.2)), end)
    return bars, None, cfg, cfg.proxy


def cp1(bars, cfg):
    print("\n=== Checkpoint 1: features ===")
    five = bars.iloc[-1260 - warmup_bars(cfg.features):]
    f = compute_features(five, cfg.features)
    post = f.iloc[warmup_bars(cfg.features) - 1:]
    print(f"{len(five)} bars in, warm-up {warmup_bars(cfg.features)} bars, {len(post)} usable rows, NaNs after warm-up: {int(post.isna().sum().sum())}")
    assert not post.isna().any().any()
    print(post.describe().T[["mean", "std", "min", "50%", "max"]].round(4).to_string())


def cp2(bars, cfg):
    print("\n=== Checkpoint 2: fit + labels ===")
    usable, rets = prepare(bars, cfg)
    train = usable.iloc[-cfg.train_lookback_days:]
    t = time.time()
    m = fit_regime_model(train, rets.loc[train.index], cfg)
    print(f"fit on {len(train)} rows ({train.index[0].date()}..{train.index[-1].date()}) in {time.time() - t:.1f}s, loglik {m.log_likelihood:.1f}")
    p = m.predict_regime(train)
    print(f"last bar {p.as_of.date()}: regime={p.label} confidence={p.confidence:.3f} actionable={p.actionable}")
    print("probabilities:", {k: round(v, 4) for k, v in p.probabilities.items()})
    print(m.state_stats.round(4).to_string())
    assert list(m.state_stats.index) == list(cfg.labels)
    assert np.all(np.diff(m.state_stats["mean_daily_return"].to_numpy()) >= 0)
    for w in m.semantic_warnings:
        print("SEMANTIC WARNING:", w)
    d = transition_diagnostics(m, m.filter(train).idxmax(axis=1))
    print("transition matrix:\n" + d["transmat"].round(3).to_string())
    print("current run:", d.get("current_regime"), d.get("current_run_bars"), "bars; warning:", d["warning"])


def cp3(bars, cfg):
    print("\n=== Checkpoint 3: no look-ahead ===")
    usable, _ = prepare(bars, cfg)
    rd = retrain_dates(usable.index, cfg.retrain_frequency, cfg.min_train_days)
    D = usable.index[usable.index.get_loc(rd[len(rd) // 2]) + 7]      # mid-segment date, years of future after it
    print(f"fixed date D = {D.date()}  ({len(usable.loc[D:]) - 1} bars of future data exist beyond it)")
    full = realtime_regime_series(bars, cfg)
    trunc = realtime_regime_series(bars.loc[:D], cfg)
    rng = np.random.default_rng(3)
    poisoned = bars.copy()
    after = poisoned.index > D
    poisoned.loc[after, ["open", "high", "low", "close"]] *= rng.lognormal(0, 0.3, size=(after.sum(), 1))
    garbage = realtime_regime_series(poisoned, cfg)
    rows = {"(a) data only up to D": trunc.series.loc[D], "(b) full series at D": full.series.loc[D], "(c) future replaced by garbage": garbage.series.loc[D]}
    for name, r in rows.items():
        print(f"  {name:<32} label={r['label']:<9} model={r['model_id']}  p={np.round(r.filter(like='p_').to_numpy(dtype=float), 6)}")
    pa, pb, pc = (r.filter(like="p_").to_numpy(dtype=float) for r in rows.values())
    assert rows["(a) data only up to D"]["label"] == rows["(b) full series at D"]["label"] == rows["(c) future replaced by garbage"]["label"]
    assert np.array_equal(pa, pb) and np.array_equal(pa, pc), "LOOK-AHEAD DETECTED"
    print("identical bit-for-bit: the filtered regime at D does not depend on any data after D")
    return full


def cp4(bars, truth, cfg, full, tag):
    print("\n=== Checkpoint 4: rolling retrain ===")
    run = full or realtime_regime_series(bars, cfg)
    s = run.series
    usable, _ = prepare(bars, cfg)
    rd = retrain_dates(usable.index, cfg.retrain_frequency, cfg.min_train_days)
    assert [m.train_end for m in run.models] == rd
    assert s.index.equals(usable.index[usable.index.get_loc(rd[0]):]) and s["label"].notna().all()
    years = (s.index[-1] - s.index[0]).days / 365.25
    print(f"{len(run.models)} refits ({cfg.retrain_frequency}) over {years:.1f} years; series {s.index[0].date()}..{s.index[-1].date()}, {len(s)} bars, no gaps")
    lc = run.label_consistency()
    print(f"labels ordered by mean return in every refit: {bool(lc['monotone_returns'].all())}; refits with semantic warnings: {int(lc['semantic_warning'].sum())}/{len(lc)}")
    close = bars["close"].reindex(s.index)
    dd = close / close.cummax() - 1
    summary = pd.DataFrame({"share": s["label"].value_counts(normalize=True), "mean_drawdown": dd.groupby(s["label"]).mean(),
                            "ann_ret": np.log(close).diff().groupby(s["label"]).mean() * 252, "avg_conf": s.groupby("label")["confidence"].mean()}).reindex(run.labels)
    print(summary.round(3).to_string())
    if truth is not None:
        print("filtered label vs TRUE synthetic regime (row = truth):")
        print(pd.crosstab(truth.reindex(s.index), s["label"]).reindex(index=run.labels, columns=run.labels, fill_value=0).to_string())
    out = plot_regimes(bars, run, ROOT / "reports" / f"regimes_{tag}.png", title=f"Real-time (filtered) regimes, {tag}", truth=truth)
    print(f"chart: {out}")
    assert summary.loc["crash", "mean_drawdown"] < dd.mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["1", "2", "3", "4", "all"])
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    bars, truth, cfg, tag = load(a.synthetic)
    print(f"data: {tag}, {len(bars)} daily bars {bars.index[0].date()}..{bars.index[-1].date()}; config: {cfg}")
    full = None
    if a.which in ("1", "all"):
        cp1(bars, cfg)
    if a.which in ("2", "all"):
        cp2(bars, cfg)
    if a.which in ("3", "all"):
        full = cp3(bars, cfg)
    if a.which in ("4", "all"):
        cp4(bars, truth, cfg, full, tag)
    print("\nALL CHECKPOINTS PASSED")
