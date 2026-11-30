from __future__ import annotations

from datetime import date

import pytest

from adesk.regime.hmm_regime import RegimeConfig
from market_sim import simulate


@pytest.fixture(scope="session")
def sim():
    return simulate(date(2019, 1, 2), date(2023, 12, 29))


@pytest.fixture(scope="session")
def fast_config():
    # light settings so the suite stays quick; the look-ahead property does not depend on them
    return RegimeConfig(covariance_type="diag", n_fit_restarts=2, n_iter=60, train_lookback_days=500, min_train_days=250, retrain_frequency="monthly")
