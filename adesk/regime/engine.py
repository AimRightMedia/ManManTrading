"""Rolling, look-ahead-safe regime engine.

:func:`realtime_regime_series` reproduces what the system would have known
on each day:

    for each retrain date R (schedule depends only on dates <= R):
        fit on usable feature rows in (R - lookback, R]           <- past only
        for each bar t in [R, next R):
            regime_t = forward-filtered p(state_t | x_start..x_t)  <- past only

so the regime for bar t never depends on bars after t. ``tests/regime``
proves it: the value for a fixed date is identical whether the input stops
at that date, runs to today, or has its future replaced with garbage.

:class:`RegimeEngine` wraps the same logic for the live loop: it loads the
latest persisted model, refits when the schedule says so, and returns the
current :class:`~adesk.schemas.RegimeState` plus transition diagnostics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from adesk.logging_setup import get_logger
from adesk.regime.features import compute_features, daily_log_returns
from adesk.regime.hmm_regime import FittedRegimeModel, RegimeConfig, fit_regime_model
from adesk.schemas import RegimeState

log = get_logger(__name__)


# --------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------
def _period(ts: pd.Timestamp, frequency: str) -> tuple:
    if frequency == "daily":
        return (ts.date(),)
    if frequency == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    if frequency == "monthly":
        return (ts.year, ts.month)
    return (ts.year, (ts.month - 1) // 3)


def retrain_dates(index: pd.DatetimeIndex, frequency: str, min_train: int) -> list[pd.Timestamp]:
    """First eligible bar (min_train usable rows), then the first bar of each new period.

    Each date depends only on the index up to that date.
    """
    if len(index) < min_train:
        return []
    out = [index[min_train - 1]]
    last = _period(out[0], frequency)
    for ts in index[min_train:]:
        p = _period(ts, frequency)
        if p != last:
            out.append(ts)
            last = p
    return out


def needs_retrain(model: FittedRegimeModel | None, latest_bar: pd.Timestamp) -> bool:
    if model is None:
        return True
    return _period(latest_bar, model.config.retrain_frequency) != _period(model.train_end, model.config.retrain_frequency)


# --------------------------------------------------------------------------
# real-time series
# --------------------------------------------------------------------------
@dataclass
class RegimeRun:
    series: pd.DataFrame                      # label, confidence, actionable, model_id, P(label)...
    models: list[FittedRegimeModel] = field(default_factory=list)

    @property
    def labels(self) -> list[str]:
        return list(self.models[-1].labels) if self.models else []

    def label_consistency(self) -> pd.DataFrame:
        """Per refit: each label's mean return / vol, and whether return order is monotone."""
        rows = []
        for m in self.models:
            st = m.state_stats
            rows.append({
                "model_id": m.model_id,
                **{f"{lab}_ann_ret": st.loc[lab, "ann_return"] for lab in m.labels},
                **{f"{lab}_ann_vol": st.loc[lab, "ann_vol"] for lab in m.labels},
                "monotone_returns": bool(np.all(np.diff(st["mean_daily_return"].to_numpy()) >= 0)),
                "semantic_warning": bool(m.semantic_warnings),
            })
        return pd.DataFrame(rows)


def prepare(bars: pd.DataFrame, config: RegimeConfig, vix: pd.Series | None = None, vix3m: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Usable (post-warm-up) raw features and aligned daily log returns."""
    feats = compute_features(bars, config.features, vix, vix3m)
    usable = feats.dropna()
    first = usable.index[0] if len(usable) else None
    if first is not None and feats.loc[first:].isna().any().any():
        bad = feats.loc[first:][feats.loc[first:].isna().any(axis=1)].index[:5]
        raise ValueError(f"NaN features after warm-up at {list(bad)}; input bars have holes")
    return usable, daily_log_returns(bars).reindex(usable.index)


def realtime_regime_series(
    bars: pd.DataFrame,
    config: RegimeConfig,
    vix: pd.Series | None = None,
    vix3m: pd.Series | None = None,
    progress: Callable[[str], None] | None = None,
) -> RegimeRun:
    """The regime time series exactly as it would have been known in real time."""
    usable, rets = prepare(bars, config, vix, vix3m)
    dates = retrain_dates(usable.index, config.retrain_frequency, config.min_train_days)
    if not dates:
        raise ValueError(f"need >= {config.min_train_days} usable bars after warm-up, have {len(usable)}")
    pos = {ts: i for i, ts in enumerate(usable.index)}
    frames, models = [], []
    for k, R in enumerate(dates):
        i_r = pos[R]
        train = usable.iloc[max(0, i_r + 1 - config.train_lookback_days): i_r + 1]
        model = fit_regime_model(train, rets.loc[train.index], config)
        models.append(model)
        i_next = pos[dates[k + 1]] if k + 1 < len(dates) else len(usable)
        window = usable.iloc[pos[train.index[0]]: i_next]          # rows <= last bar of this segment
        probs = model.filter(window).iloc[i_r - pos[train.index[0]]:]  # keep bars in [R, next R)
        seg = pd.DataFrame({
            "label": probs.idxmax(axis=1),
            "confidence": probs.max(axis=1),
            "model_id": model.model_id,
        }, index=probs.index)
        seg["actionable"] = seg["confidence"] >= config.min_confidence
        frames.append(pd.concat([seg, probs.add_prefix("p_")], axis=1))
        if progress:
            progress(f"refit {k + 1}/{len(dates)} at {R.date()} on {len(train)} rows")
    series = pd.concat(frames)
    return RegimeRun(series, models)


# --------------------------------------------------------------------------
# causal probability smoothing
# --------------------------------------------------------------------------
def smooth_probabilities(probs: pd.DataFrame, halflife_days: float) -> pd.DataFrame:
    """Causal EMA of filtered regime probabilities (rows renormalized to 1).

    The forward-filtered HMM posterior is usually very confident (max p ~ 0.98),
    so it flips between regimes in a day or two and anything blended on it
    snaps. An EMA over PAST probabilities only (``adjust=False``: value at t
    uses rows <= t) lets downstream conviction move through regime changes
    smoothly, at the cost of recognizing a new regime ~``halflife`` days later.
    ``halflife_days <= 0`` returns the input unchanged.
    """
    if halflife_days <= 0:
        return probs
    sm = probs.ewm(halflife=halflife_days, adjust=False).mean()
    return sm.div(sm.sum(axis=1), axis=0)


def ema_update(previous: dict[str, float] | None, current: dict[str, float], halflife_days: float) -> dict[str, float]:
    """One live step of :func:`smooth_probabilities` (state = yesterday's smoothed vector)."""
    if previous is None or halflife_days <= 0:
        return dict(current)
    alpha = 1 - 0.5 ** (1 / halflife_days)
    out = {k: (1 - alpha) * previous.get(k, 0.0) + alpha * current.get(k, 0.0) for k in current}
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------
def current_run_length(labels: pd.Series) -> int:
    if labels.empty:
        return 0
    last = labels.iloc[-1]
    n = 0
    for v in reversed(labels.to_numpy()):
        if v != last:
            break
        n += 1
    return n


def transition_diagnostics(model: FittedRegimeModel, label_series: pd.Series | None = None) -> dict[str, Any]:
    """Transition matrix, expected durations, and an over-persistence warning."""
    exp = model.expected_duration()
    out: dict[str, Any] = {
        "transmat": model.transmat,
        "expected_duration_bars": exp,
        "avg_duration_bars": model.state_stats["avg_duration_bars"] if model.state_stats is not None else None,
        "warning": None,
    }
    if label_series is not None and len(label_series):
        cur = str(label_series.iloc[-1])
        run = current_run_length(label_series)
        avg = out["avg_duration_bars"] if out["avg_duration_bars"] is not None else pd.Series(dtype=float)
        ref = float(np.nanmax([exp.get(cur, np.nan), avg.get(cur, np.nan)]))
        out.update({"current_regime": cur, "current_run_bars": run, "reference_duration_bars": ref})
        if np.isfinite(ref) and run > model.config.duration_warning_multiple * ref:
            out["warning"] = (f"regime '{cur}' has persisted {run} bars, > {model.config.duration_warning_multiple:g}x its "
                              f"historical duration ({ref:.1f} bars); a transition may be overdue or the model is stale")
            log.warning("regime over-persistence", extra={"ctx": {"regime": cur, "run_bars": run, "reference_bars": round(ref, 1)}})
    return out


# --------------------------------------------------------------------------
# persistence + live engine
# --------------------------------------------------------------------------
class RegimeModelStore:
    """Persists fitted models as ``<dir>/<proxy>/<train_end>.pkl`` (+ .json) and a ``latest.json`` pointer."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir)

    def save(self, model: FittedRegimeModel) -> Path:
        d = self.model_dir / model.config.proxy
        path = model.save(d / f"{model.train_end.date().isoformat()}.pkl")
        (d / "latest.json").write_text(json.dumps({"path": path.name, "model_id": model.model_id}))
        return path

    def load_latest(self, proxy: str) -> FittedRegimeModel | None:
        pointer = self.model_dir / proxy / "latest.json"
        if not pointer.exists():
            return None
        return FittedRegimeModel.load(self.model_dir / proxy / json.loads(pointer.read_text())["path"])

    def history(self, proxy: str) -> list[Path]:
        return sorted((self.model_dir / proxy).glob("*.pkl"))


class RegimeEngine:
    """Live-loop facade: refit on schedule, persist, and classify the latest bar."""

    def __init__(self, config: RegimeConfig, store: RegimeModelStore) -> None:
        self.config = config
        self.store = store

    @classmethod
    def from_config(cls, cfg: Any, proxy: str | None = None) -> RegimeEngine:
        return cls(RegimeConfig.from_settings(cfg.section("regime"), proxy), RegimeModelStore(cfg.path("paths.model_dir") / "regime"))

    def update(self, bars: pd.DataFrame, vix: pd.Series | None = None, vix3m: pd.Series | None = None) -> tuple[RegimeState, dict[str, Any]]:
        usable, rets = prepare(bars, self.config, vix, vix3m)
        latest_bar = usable.index[-1]
        model = self.store.load_latest(self.config.proxy)
        if model is not None and model.train_end > latest_bar:
            raise ValueError("persisted model was trained on data after the latest bar (clock skew or wrong input)")
        if needs_retrain(model, latest_bar):
            train = usable.iloc[-self.config.train_lookback_days:]
            if len(train) < self.config.min_train_days:
                raise ValueError(f"need {self.config.min_train_days} usable bars to fit, have {len(train)}")
            model = fit_regime_model(train, rets.loc[train.index], self.config)
            self.store.save(model)
        window = usable.loc[model.train_start:]
        probs = model.filter(window)
        pred_row = probs.iloc[-1]
        label = str(pred_row.idxmax())
        diag = transition_diagnostics(model, probs.idxmax(axis=1))
        state = RegimeState(
            as_of=latest_bar.to_pydatetime(), label=label, state_index=list(model.labels).index(label),
            confidence=float(pred_row.max()), probabilities={k: float(v) for k, v in pred_row.items()},
            features={k: float(v) for k, v in usable.iloc[-1].items()},
        )
        diag["model_id"] = model.model_id
        diag["actionable"] = state.confidence >= self.config.min_confidence
        return state, diag


def build_engines(cfg: Any) -> dict[str, RegimeEngine]:
    """Market engine plus optional sector engines (``regime.sector_proxies``)."""
    engines = {"market": RegimeEngine.from_config(cfg)}
    for sector, etf in (cfg.get("regime.sector_proxies") or {}).items():
        engines[sector] = RegimeEngine.from_config(cfg, proxy=etf)
    return engines


# --------------------------------------------------------------------------
# plotting (offline)
# --------------------------------------------------------------------------
REGIME_COLORS = {"crash": "#b2182b", "bear": "#ef8a62", "range": "#bababa", "bull": "#67a9cf", "euphoria": "#2166ac"}


def plot_regimes(bars: pd.DataFrame, run: RegimeRun, path: Path | str, title: str = "", truth: pd.Series | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    s = run.series
    close = bars["close"].reindex(s.index)
    dd = close / close.cummax() - 1
    rows = 3 if truth is not None else 2
    fig, axes = plt.subplots(rows, 1, figsize=(13, 3.2 * rows), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1][:rows]})
    ax = axes[0]
    ax.plot(close.index, close.to_numpy(), color="black", lw=1)
    ax.set_yscale("log")
    labs = s["label"].to_numpy()
    idx = s.index
    start = 0
    for i in range(1, len(labs) + 1):
        if i == len(labs) or labs[i] != labs[start]:
            ax.axvspan(idx[start], idx[min(i, len(idx) - 1)], color=REGIME_COLORS.get(labs[start], "#dddddd"), alpha=0.35, lw=0)
            start = i
    for R in sorted({m.train_end for m in run.models}):
        ax.axvline(R, color="#444", lw=0.3, alpha=0.3)
    ax.set_title(title or "Filtered (real-time) regimes")
    ax.legend(handles=[Patch(color=REGIME_COLORS.get(l, "#ddd"), alpha=0.5, label=l) for l in run.labels], loc="upper left", ncol=5, fontsize=8)
    axes[1].fill_between(dd.index, dd.to_numpy(), 0, color="#b2182b", alpha=0.5)
    axes[1].set_ylabel("drawdown")
    if truth is not None:
        t = truth.reindex(s.index)
        for lab in run.labels:
            m = (t == lab).to_numpy()
            axes[2].scatter(t.index[m], np.full(m.sum(), run.labels.index(lab)), s=2, color=REGIME_COLORS.get(lab, "#999"))
        axes[2].set_yticks(range(len(run.labels)), run.labels, fontsize=7)
        axes[2].set_ylabel("true regime")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
