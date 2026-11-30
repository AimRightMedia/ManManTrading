"""Gaussian-HMM regime model with FORWARD-FILTERED (causal) inference.

THE RULE: signals use the forward algorithm (filtering), never Viterbi or
forward-backward smoothing. ``p(state_t | x_1..x_t)`` depends only on data
up to t. Viterbi and ``predict_proba`` use the whole sequence, so the label
for bar t silently changes when future bars arrive -- a backtest built on
them looks brilliant and loses money live. In this module the only call to
a smoothing method is :meth:`FittedRegimeModel.smoothed_path_for_visualization`,
and ``tests/regime`` fails if any other appears.

Labels: after fitting, raw HMM states are ordered by their mean daily log
return over the training window (weighted by filtered state probabilities)
and assigned ``config.labels`` in that order (lowest -> "crash" ... highest ->
"euphoria"). Ordering by a property of the state, not by the arbitrary
index hmmlearn assigns, keeps label semantics stable across refits.
"""

from __future__ import annotations

import json
import logging
import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from threadpoolctl import threadpool_limits

from adesk.logging_setup import get_logger
from adesk.regime.features import DEFAULT_FEATURES, Standardizer

log = get_logger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

DEFAULT_LABELS: tuple[str, ...] = ("crash", "bear", "range", "bull", "euphoria")
RETRAIN_FREQUENCIES: tuple[str, ...] = ("daily", "weekly", "monthly", "quarterly")


@dataclass(frozen=True)
class RegimeConfig:
    proxy: str = "SPY"
    n_states: int = 5
    labels: tuple[str, ...] = DEFAULT_LABELS
    features: tuple[str, ...] = DEFAULT_FEATURES
    covariance_type: str = "full"
    n_iter: int = 200
    tol: float = 1e-4
    min_covar: float = 1e-3
    random_seed: int = 42
    n_fit_restarts: int = 5
    train_lookback_days: int = 1260
    min_train_days: int = 504
    retrain_frequency: str = "monthly"
    min_confidence: float = 0.60
    duration_warning_multiple: float = 3.0
    #: If the lowest-return state's annualized return is above this, its label
    #: (e.g. "crash") is not semantically earned: the training window had no
    #: stress episode. The model still works; a semantic warning is attached.
    worst_state_max_ann_return: float = -0.15
    #: ...and its vol must be at least this multiple of the other states' median vol.
    worst_state_min_vol_ratio: float = 1.25

    def __post_init__(self) -> None:
        if len(self.labels) != self.n_states:
            raise ValueError(f"{len(self.labels)} labels for {self.n_states} states")
        if self.retrain_frequency not in RETRAIN_FREQUENCIES:
            raise ValueError(f"retrain_frequency must be one of {RETRAIN_FREQUENCIES}")
        if self.min_train_days > self.train_lookback_days:
            raise ValueError("min_train_days cannot exceed train_lookback_days")

    @classmethod
    def from_settings(cls, regime_cfg: dict[str, Any], proxy: str | None = None) -> RegimeConfig:
        g = regime_cfg.get
        return cls(
            proxy=proxy or g("proxy", "SPY"),
            n_states=int(g("n_states", 5)),
            labels=tuple(g("labels", DEFAULT_LABELS)),
            features=tuple(g("features", DEFAULT_FEATURES)),
            covariance_type=g("covariance_type", "full"),
            n_iter=int(g("n_iter", 200)),
            tol=float(g("tol", 1e-4)),
            random_seed=int(g("random_seed", 42)),
            n_fit_restarts=int(g("n_fit_restarts", 5)),
            train_lookback_days=int(g("train_lookback_days", 1260)),
            min_train_days=int(g("min_train_days", 504)),
            retrain_frequency=g("retrain_frequency", "monthly"),
            min_confidence=float(g("min_confidence", 0.60)),
            duration_warning_multiple=float(g("duration_warning_multiple", 3.0)),
            worst_state_max_ann_return=float(g("worst_state_max_ann_return", -0.15)),
            worst_state_min_vol_ratio=float(g("worst_state_min_vol_ratio", 1.25)),
        )


@dataclass(frozen=True)
class RegimePrediction:
    as_of: pd.Timestamp
    label: str
    confidence: float                 # max filtered probability
    probabilities: dict[str, float]   # label -> filtered probability
    actionable: bool                  # confidence >= min_confidence


# --------------------------------------------------------------------------
# forward algorithm
# --------------------------------------------------------------------------
def emission_log_likelihood(X: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """log N(x_t | mu_k, Sigma_k) for every t, k. Shape (T, K)."""
    return np.column_stack([multivariate_normal(means[k], covars[k], allow_singular=True).logpdf(X) for k in range(len(means))]).reshape(len(X), len(means))


def forward_filter(log_b: np.ndarray, log_start: np.ndarray, log_trans: np.ndarray) -> np.ndarray:
    """Normalized filtered posteriors p(z_t | x_1..x_t). Row t uses rows <= t only."""
    T, K = log_b.shape
    out = np.empty((T, K))
    la = log_start + log_b[0]
    la -= logsumexp(la)
    out[0] = la
    for t in range(1, T):
        la = logsumexp(la[:, None] + log_trans, axis=0) + log_b[t]
        la -= logsumexp(la)
        out[t] = la
    return np.exp(out)


# --------------------------------------------------------------------------
# fitted model
# --------------------------------------------------------------------------
@dataclass
class FittedRegimeModel:
    config: RegimeConfig
    hmm: GaussianHMM
    standardizer: Standardizer
    state_order: list[int]            # state_order[i] = raw HMM state carrying labels[i]
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    log_likelihood: float
    fitted_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    state_stats: pd.DataFrame | None = None
    semantic_warnings: list[str] = field(default_factory=list)

    @property
    def labels(self) -> tuple[str, ...]:
        return self.config.labels

    @property
    def model_id(self) -> str:
        return f"{self.config.proxy}@{self.train_end.date().isoformat()}"

    # -- parameters in LABEL order ------------------------------------------------
    @property
    def means(self) -> np.ndarray:
        return self.hmm.means_[self.state_order]

    @property
    def covars(self) -> np.ndarray:
        return self.hmm.covars_[self.state_order]

    @property
    def startprob(self) -> np.ndarray:
        return self.hmm.startprob_[self.state_order]

    @property
    def transmat(self) -> pd.DataFrame:
        A = self.hmm.transmat_[np.ix_(self.state_order, self.state_order)]
        return pd.DataFrame(A, index=list(self.labels), columns=list(self.labels))

    def expected_duration(self) -> pd.Series:
        """Expected bars per visit, 1 / (1 - A_kk)."""
        diag = np.clip(np.diag(self.transmat.to_numpy()), 0.0, 1.0 - 1e-9)
        return pd.Series(1.0 / (1.0 - diag), index=list(self.labels), name="expected_duration_bars")

    # -- inference (causal) ----------------------------------------------------
    def filter(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        """Filtered regime probabilities for each row (label columns). Causal."""
        with threadpool_limits(1):
            return self._filter(raw_features)

    def _filter(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        X = self.standardizer.transform(raw_features[list(self.config.features)])
        if X.isna().any().any():
            raise ValueError("features contain NaN (warm-up rows must be dropped)")
        log_b = emission_log_likelihood(X.to_numpy(), self.means, self.covars)
        with np.errstate(divide="ignore"):
            post = forward_filter(log_b, np.log(self.startprob), np.log(self.transmat.to_numpy()))
        return pd.DataFrame(post, index=raw_features.index, columns=list(self.labels))

    def predict_regime(self, raw_features: pd.DataFrame) -> RegimePrediction:
        """Most likely regime for the LAST row given rows up to it, with the full probability vector."""
        probs = self.filter(raw_features).iloc[-1]
        label = str(probs.idxmax())
        conf = float(probs.max())
        return RegimePrediction(raw_features.index[-1], label, conf, {k: float(v) for k, v in probs.items()}, conf >= self.config.min_confidence)

    def smoothed_path_for_visualization(self, raw_features: pd.DataFrame) -> pd.Series:
        """OFFLINE ONLY. Viterbi path: uses the whole sequence, so it LEAKS THE FUTURE.

        Never feed this to signals, ranking, sizing or backtests.
        """
        X = self.standardizer.transform(raw_features[list(self.config.features)]).to_numpy()
        raw_path = self.hmm.predict(X)  # Viterbi -- visualization only
        inv = {raw: i for i, raw in enumerate(self.state_order)}
        return pd.Series([self.labels[inv[s]] for s in raw_path], index=raw_features.index, name="viterbi_label")

    # -- persistence ------------------------------------------------------------
    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        meta = {
            "model_id": self.model_id, "proxy": self.config.proxy, "labels": list(self.labels),
            "features": list(self.config.features), "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(), "fitted_at": self.fitted_at,
            "log_likelihood": self.log_likelihood, "state_order": self.state_order,
            "state_stats": None if self.state_stats is None else json.loads(self.state_stats.to_json(orient="index")),
            "transmat": json.loads(self.transmat.to_json(orient="index")),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return path

    @staticmethod
    def load(path: Path | str) -> FittedRegimeModel:
        with open(path, "rb") as fh:  # only ever loads files this system wrote
            obj = pickle.load(fh)
        if not isinstance(obj, FittedRegimeModel):
            raise TypeError(f"{path} is not a FittedRegimeModel")
        return obj


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def fit_regime_model(train_features: pd.DataFrame, train_returns: pd.Series, config: RegimeConfig) -> FittedRegimeModel:
    """Fit on the training window and label states by mean return.

    ``train_features`` must already exclude warm-up NaNs and must contain
    only bars at or before the fit date; ``train_returns`` are the matching
    daily log returns used solely to order states.
    """
    feats = train_features[list(config.features)]
    if len(feats) < config.n_states * 20:
        raise ValueError(f"too few training rows ({len(feats)}) for {config.n_states} states")
    std = Standardizer.fit(feats)
    X = std.transform(feats).to_numpy()
    best, best_ll = None, -np.inf
    for i in range(max(config.n_fit_restarts, 1)):
        m = GaussianHMM(
            n_components=config.n_states, covariance_type=config.covariance_type, n_iter=config.n_iter,
            tol=config.tol, min_covar=config.min_covar, random_state=config.random_seed + i,
        )
        try:
            with warnings.catch_warnings(), threadpool_limits(1):
                warnings.simplefilter("ignore")
                m.fit(X)
                ll = m.score(X)
        except (ValueError, np.linalg.LinAlgError) as exc:
            log.debug("hmm restart failed", extra={"ctx": {"restart": i, "error": exc}})
            continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("all HMM restarts failed")

    # order states by mean return using FILTERED (causal) in-sample probabilities
    identity = FittedRegimeModel(config, best, std, list(range(config.n_states)), feats.index[0], feats.index[-1], float(best_ll))
    raw_post = identity.filter(feats).to_numpy()   # columns = raw states here
    r = train_returns.reindex(feats.index).fillna(0.0).to_numpy()
    w = raw_post.sum(axis=0) + 1e-12
    mean_ret = (raw_post * r[:, None]).sum(axis=0) / w
    order = [int(i) for i in np.argsort(mean_ret)]
    model = FittedRegimeModel(config, best, std, order, feats.index[0], feats.index[-1], float(best_ll))

    post = model.filter(feats)
    var = (post.to_numpy() * (r[:, None] - mean_ret[order][None, :]) ** 2).sum(axis=0) / w[order]
    path = post.idxmax(axis=1)
    runs = (path != path.shift()).cumsum()
    run_len = path.groupby(runs).agg(["first", "size"])
    model.state_stats = pd.DataFrame(
        {
            "mean_daily_return": mean_ret[order],
            "ann_return": mean_ret[order] * 252,
            "ann_vol": np.sqrt(var) * np.sqrt(252),
            "occupancy": post.mean().to_numpy(),
            "avg_duration_bars": [run_len[run_len["first"] == lab]["size"].mean() if (run_len["first"] == lab).any() else np.nan for lab in config.labels],
            "expected_duration_bars": model.expected_duration().to_numpy(),
        },
        index=list(config.labels),
    )
    worst = config.labels[0]
    worst_ret = float(model.state_stats.loc[worst, "ann_return"])
    if worst_ret > config.worst_state_max_ann_return:
        msg = (f"lowest-return state labelled '{worst}' has annualized return {worst_ret:+.1%} "
               f"(> {config.worst_state_max_ann_return:+.0%}): the training window contains no stress episode, "
               f"so '{worst}' here means 'worst conditions seen', not an actual crash")
        model.semantic_warnings.append(msg)
    vols = model.state_stats["ann_vol"]
    vol_ratio = float(vols[worst] / vols.drop(worst).median())
    if vol_ratio < config.worst_state_min_vol_ratio:
        model.semantic_warnings.append(
            f"'{worst}' state vol is only {vol_ratio:.2f}x the other states' median "
            f"(< {config.worst_state_min_vol_ratio:g}x): a low-vol decline, not a stress regime"
        )
    if model.semantic_warnings:
        log.warning("regime label semantics weak", extra={"ctx": {"model": model.model_id, "worst_ann_return": round(worst_ret, 3), "worst_vol_ratio": round(vol_ratio, 2)}})
    log.info("regime model fitted", extra={"ctx": {"model": model.model_id, "rows": len(feats), "loglik": round(best_ll, 1)}})
    return model
