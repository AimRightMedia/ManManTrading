"""Hidden-Markov-model regime classifier.

Future responsibility:
    * Build a feature matrix (returns, realized vol, VIX term structure,
      breadth, credit spreads...) over ``regime.feature_lookback_days``.
    * Fit an ``hmmlearn`` Gaussian HMM with ``regime.n_states`` states on
      the configured retrain cadence and persist the fitted model.
    * Map raw HMM states to stable human labels (``regime.labels``) so that
      sleeve ``allowed_regimes`` stay meaningful across retrains.
    * Emit a :class:`~adesk.schemas.RegimeState` with full posterior
      probabilities; below ``regime.min_confidence`` the system stands aside.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from adesk.schemas import RegimeState

if TYPE_CHECKING:
    import pandas as pd


def build_features(prices: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    """Turn raw market series into the regime feature matrix."""
    raise NotImplementedError


class RegimeModel:
    """Wrapper around a fitted HMM plus its state-to-label mapping."""

    def __init__(self, n_states: int = 5, covariance_type: str = "full", random_seed: int = 42) -> None:
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.random_seed = random_seed
        self.state_labels: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> RegimeModel:
        """Fit the HMM and derive the state-to-label mapping."""
        raise NotImplementedError

    def predict(self, features: pd.DataFrame, as_of: datetime) -> RegimeState:
        """Classify the most recent observation."""
        raise NotImplementedError

    def needs_retrain(self, last_trained: datetime | None, now: datetime, frequency: str) -> bool:
        """True if the configured retrain cadence has elapsed."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        """Persist the fitted model and label map."""
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> RegimeModel:
        """Load a previously persisted model."""
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """Summary of state means/covariances for reports and the dashboard."""
        raise NotImplementedError
